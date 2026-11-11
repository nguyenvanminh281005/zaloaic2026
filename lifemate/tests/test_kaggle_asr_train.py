from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.kaggle_asr_train import WhisperTrainer, move_last_decoder_layers, wer
from src.asr import wer as repo_wer

PAIRS = (["Bật đèn phòng khách 50 phần trăm!", "Mai trời có nắng không?"], ["bật đến phòng khách năm mươi phần trăm", "mai trời có nắng không"])
SNAPSHOTS = sorted(Path("models/hf/hub/models--openai--whisper-tiny/snapshots").glob("*"))


def test_standalone_wer_matches_repo_wer() -> None:
    assert abs(wer(*PAIRS) - 100 * repo_wer(*PAIRS)[0]) < 1e-9


@pytest.mark.skipif(not SNAPSHOTS, reason="needs the cached whisper-tiny")
def test_whisper_trainer_greedy_matches_generate_and_trains() -> None:
    import torch

    torch.manual_seed(0)
    trainer = WhisperTrainer(str(SNAPSHOTS[0]))
    audios = [np.random.default_rng(i).normal(0, 0.05, 16000 * (i + 1)).astype(np.float32) for i in range(2)]
    clips = [{"wave": a, "reference": "bật đèn phòng khách"} for a in audios]

    trainer.model.eval()
    with torch.inference_mode():
        expected = trainer.model.generate(trainer.features(audios), language="vi", task="transcribe", num_beams=1, do_sample=False, max_new_tokens=30)
    expected = [t.strip() for t in trainer.processor.batch_decode(expected, skip_special_tokens=True)]
    with torch.inference_mode():
        assert trainer._greedy(audios, max_new_tokens=30) == expected
    assert trainer.transcribe(clips, batch_size=2) == trainer.transcribe(clips, batch_size=1)

    trainer.model.train()
    loss = trainer.loss(clips)
    assert torch.isfinite(loss)
    loss.backward()
    assert trainer.model.model.encoder.layers[0].fc1.weight.grad is not None
    assert trainer.model.model.decoder.layers[0].fc1.weight.grad is not None

    move_last_decoder_layers(trainer.model, 1, trainer.enc_device, trainer.dec_device)
    with torch.inference_mode():
        assert trainer._greedy(audios, max_new_tokens=30) == expected
    trainer.model.train()
    assert torch.isfinite(trainer.loss(clips))


def test_find_datasets_returns_every_attached_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import zipfile

    import scripts.kaggle_asr_train as train
    from scripts.kaggle_asr_train import find_datasets

    (tmp_path / "working").mkdir()
    monkeypatch.setattr(train, "KAGGLE_WORKING", tmp_path / "working")

    for name in ("real", "synth"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.jsonl").write_text("{}\n", encoding="utf-8")
    assert find_datasets(tmp_path) == [tmp_path / "real", tmp_path / "synth"]

    zips = tmp_path / "zips"
    zips.mkdir()
    for name in ("a", "b"):
        with zipfile.ZipFile(zips / f"{name}.zip", "w") as z:
            z.writestr("manifest.jsonl", "{}\n")
    found = find_datasets(zips)
    assert len(found) == 2 and all((f / "manifest.jsonl").is_file() for f in found)


def test_find_datasets_unpacks_kernel_output_zip_beside_unpacked_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import zipfile

    import scripts.kaggle_asr_train as train
    from scripts.kaggle_asr_train import find_datasets

    monkeypatch.setattr(train, "KAGGLE_WORKING", tmp_path / "working")
    (tmp_path / "working").mkdir()
    inputs = tmp_path / "input"
    (inputs / "real").mkdir(parents=True)
    (inputs / "real" / "manifest.jsonl").write_text("{}\n", encoding="utf-8")
    with zipfile.ZipFile(inputs / "real" / "copy.zip", "w") as z:  # already unpacked beside its manifest: skipped
        z.writestr("manifest.jsonl", "{}\n")
    (inputs / "prep-vnslu").mkdir()
    with zipfile.ZipFile(inputs / "prep-vnslu" / "vnslu_asr.zip", "w") as z:
        z.writestr("manifest.jsonl", "{}\n")
    found = find_datasets(inputs)
    assert found[0] == inputs / "real" and len(found) == 2 and found[1].is_relative_to(tmp_path / "working")


def test_vnslu_normalize_matches_gold_style() -> None:
    from scripts.kaggle_vnslu_prepare import normalize, spoken_number

    assert spoken_number(21) == "hai mươi mốt" and spoken_number(105) == "một trăm lẻ năm" and spoken_number(15) == "mười lăm"
    assert normalize("tăng đèn lên 75% nhé") == "Tăng đèn lên 75 phần trăm nhé."
    assert normalize("tầm 16 giờ 38 phút đóng vòi nước số 5") == "Tầm mười sáu giờ ba mươi tám phút đóng vòi nước số 5."
    assert normalize("sau 1 ngày đặt vé?") == "Sau một ngày đặt vé?"


def test_vnslu_to_pcm16_resamples_to_16k_mono() -> None:
    import io
    import wave

    import soundfile as sf

    from scripts.kaggle_vnslu_prepare import to_pcm16

    buffer = io.BytesIO()
    sf.write(buffer, np.zeros((44100, 2), dtype="float32"), 44100, format="WAV")
    with wave.open(io.BytesIO(to_pcm16(buffer.getvalue()))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (16000, 1, 2, 16000)
