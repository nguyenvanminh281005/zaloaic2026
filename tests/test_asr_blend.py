from __future__ import annotations

from pathlib import Path

from lifemate.asr import normalize_text
from lifemate.asr.text import _tone_key
from lifemate.asr.blend import candidates, combine, filter_cands, gip_format, tokens


def test_tokens_match_canonical_normalisation():
    for t in ["Đặt báo thức 5 rưỡi, tắt đèn 30% nhé", "Chuyển 1.500.000 cho chị Hoà", "Mở VTV6 đi"]:
        assert [w for w, _, _ in tokens(t)] == normalize_text(t, canonical=True)


def test_gip_format_spells_numbers():
    assert gip_format("Đặt báo thức 5 giờ, 30%!") == "đặt báo thức năm giờ ba mươi phần trăm"


def test_swap_and_keep_numbers():
    w = "Đặt báo thức 5 giờ cho chị Quỳnh nhé."
    cands = candidates(w, [("gip", "đặt báo thức sáu giờ cho chị quỳnh nha")])
    assert {c["region"][2] for c in cands[1:]} == {_tone_key("sáu"), "nha"}  # region text is in canonical (tone-key) form
    kept = filter_cands(w, cands, keep_numbers=True)
    assert [c["region"][2] for c in kept[1:]] == ["nha"]
    for c in kept:
        c.update(lp_w=0.0, lp_g=0.0)
    kept[1].update(lp_w=1.0, lp_g=5.0)
    assert combine(w, kept, beta=1.0, tau=2.0) == "Đặt báo thức 5 giờ cho chị Quỳnh nha."
    assert combine(w, kept, beta=1.0, tau=10.0) == w


def test_rnnt_log_prob_batch_matches_single():
    import torch
    from lifemate.asr.gipformer.features import rnnt_log_prob, rnnt_log_prob_batch
    torch.manual_seed(0)
    T, V, blank = 7, 6, 0
    seqs = [[1, 2, 3], [4], [2, 5]]
    U = max(map(len, seqs))
    singles, lbs, les = [], [], []
    for s in seqs:
        logits = torch.randn(T, len(s) + 1, V)
        singles.append(rnnt_log_prob(logits, s, blank))
        lp = torch.log_softmax(logits.double(), -1)
        lb = torch.zeros(T, U + 1, dtype=torch.float64); le = torch.zeros(T, U, dtype=torch.float64)
        lb[:, :len(s) + 1] = lp[..., blank]
        le[:, :len(s)] = lp[:, :-1].gather(-1, torch.tensor(s).view(1, -1, 1).expand(T, -1, 1))[..., 0]
        lbs.append(lb); les.append(le)
    got = rnnt_log_prob_batch(torch.stack(lbs), torch.stack(les), torch.tensor([len(s) for s in seqs]))
    assert torch.allclose(got, torch.tensor(singles, dtype=torch.float64), atol=1e-9)


def test_spoken_reference_numbers():
    import importlib.util
    spec = importlib.util.spec_from_file_location("gm", Path(__file__).resolve().parents[1] / "experiments" / "asr" / "gipformer_mwer.py")
    gm = importlib.util.module_from_spec(spec); spec.loader.exec_module(gm)
    assert gm.spoken("Nạp 50 nghìn, gọi 0988999000!") == "nạp năm mươi nghìn gọi không chín tám tám chín chín chín không không không"
    assert gm.spoken("Giảm 20% còn 1.500.000") == "giảm hai mươi phần trăm còn một triệu năm trăm nghìn"


def test_reuse_scores(tmp_path):
    from lifemate.asr.blend import reuse_scores, write_rows
    old = tmp_path / "old.jsonl"
    write_rows(old, [{"audio": "a", "cands": [{"text": "x", "lp_l": -1.0}, {"text": "y", "lp_l": -2.0}]}])
    rows = [{"audio": "a", "cands": [{"text": "y"}, {"text": "z"}]}, {"audio": "b", "cands": [{"text": "x"}]}]
    assert reuse_scores(rows, [old], ["lp_l"]) == 1
    assert rows[0]["cands"][0]["lp_l"] == -2.0 and "lp_l" not in rows[0]["cands"][1] and "lp_l" not in rows[1]["cands"][0]
