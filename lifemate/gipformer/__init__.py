"""Gipformer 1.5 68M (Zipformer2 RNN-T, icefall) for inference: load a fold checkpoint, greedy decode, score a given text.

Model code = icefall f8c8578 egs/librispeech/ASR/zipformer (Apache-2.0, LICENSE.icefall), imports made package-relative,
training-only dependencies (lhotse, optim, datamodule) removed. Base model: g-group-ai-lab/gipformer1.5-68M-rnnt (MIT).
Needs only torch + sentencepiece: the Kaldi fbank and the RNN-T log-prob are re-implemented in features.py
(checked equal to kaldifeat / k2 on dev clips). The tokenizer works on UPPERCASE NFC text without punctuation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import torch

from .beam import modified_beam_search
from .decoder import Decoder
from .features import kaldi_fbank, rnnt_log_prob
from .joiner import Joiner
from .model import AsrModel
from .scaling import ScheduledFloat
from .subsampling import Conv2dSubsampling
from .zipformer import Zipformer2


def _ints(s) -> tuple:
    return tuple(map(int, str(s).split(",")))


def build_model(p: dict) -> AsrModel:
    """Same architecture as icefall zipformer/train.py:get_model, from checkpoint['model_params']."""
    dim = _ints(p["encoder_dim"])
    encoder_embed = Conv2dSubsampling(in_channels=p["feature_dim"], out_channels=dim[0], dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)))
    encoder = Zipformer2(
        output_downsampling_factor=2, downsampling_factor=_ints(p["downsampling_factor"]),
        num_encoder_layers=_ints(p["num_encoder_layers"]), encoder_dim=dim,
        encoder_unmasked_dim=_ints(p["encoder_unmasked_dim"]), query_head_dim=_ints(p["query_head_dim"]),
        pos_head_dim=_ints(p["pos_head_dim"]), value_head_dim=_ints(p["value_head_dim"]), pos_dim=p["pos_dim"],
        num_heads=_ints(p["num_heads"]), feedforward_dim=_ints(p["feedforward_dim"]),
        cnn_module_kernel=_ints(p["cnn_module_kernel"]), dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        warmup_batches=4000.0, causal=p["causal"], chunk_size=_ints(p["chunk_size"]),
        left_context_frames=_ints(p["left_context_frames"]),
    )
    assert p["use_transducer"] and not p.get("use_attention_decoder"), "only the RNN-T (+CTC) setup is supported"
    decoder = Decoder(vocab_size=p["vocab_size"], decoder_dim=p["decoder_dim"], blank_id=p["blank_id"], context_size=p["context_size"])
    joiner = Joiner(encoder_dim=max(dim), decoder_dim=p["decoder_dim"], joiner_dim=p["joiner_dim"], vocab_size=p["vocab_size"])
    return AsrModel(
        encoder_embed=encoder_embed, encoder=encoder, decoder=decoder, joiner=joiner, attention_decoder=None,
        encoder_dim=max(dim), decoder_dim=p["decoder_dim"], vocab_size=p["vocab_size"],
        use_transducer=True, use_ctc=p["use_ctc"], use_attention_decoder=False,
    )


@dataclass
class Gipformer:
    model: AsrModel
    sp: "object"  # sentencepiece.SentencePieceProcessor
    amp: torch.dtype
    device: torch.device

    @classmethod
    def load(cls, checkpoint: Path, device: str = "cuda") -> "Gipformer":
        """checkpoint = weights/fold_k/best.pt; bpe.model must sit next to it."""
        import sentencepiece as spm
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        amp = torch.bfloat16 if state["config"].get("precision") == "bf16" else torch.float16
        model = build_model(dict(state["model_params"]))
        model.load_state_dict(state["model"], strict=True)
        del state
        dev = torch.device(device)
        model.to(dev).eval()
        sp = spm.SentencePieceProcessor(model_file=str(Path(checkpoint).parent / "bpe.model"))
        return cls(model, sp, amp, dev)

    @torch.inference_mode()
    def encode(self, waves: Sequence[torch.Tensor], autocast: bool = True):
        """16 kHz mono float waves -> (encoder_out, encoder_out_lens); autocast = run in the training precision (bf16/fp16)."""
        xs = [kaldi_fbank(w.to(self.device)) for w in waves]
        lens = torch.tensor([x.shape[0] for x in xs], device=self.device)
        x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=math.log(1e-10))
        with torch.autocast(self.device.type, dtype=self.amp, enabled=autocast):
            return self.model.forward_encoder(x, lens)

    @torch.inference_mode()
    def transcribe(self, waves: Sequence[torch.Tensor]) -> List[str]:
        """Greedy RNN-T decode (max 1 symbol per frame), lowercased words."""
        enc, lens = self.encode(waves)
        with torch.autocast(self.device.type, dtype=self.amp):
            hyps = greedy_search_batch(self.model, enc, lens)
        return [" ".join(t.lower().split()) for t in self.sp.decode(hyps)]

    @torch.inference_mode()
    def nbest(self, waves: Sequence[torch.Tensor], beam: int = 4) -> List[List[Tuple[str, float]]]:
        """Modified beam search -> per wave [(lowercased text, log prob)], best first."""
        enc, lens = self.encode(waves)
        with torch.autocast(self.device.type, dtype=self.amp):
            res = modified_beam_search(self.model, enc, lens, beam, self.sp.unk_id())
        return [[(" ".join(self.sp.decode(ys).lower().split()), lp) for ys, lp in r] for r in res]

    @torch.inference_mode()
    def log_prob(self, wave: torch.Tensor, texts: Sequence[str]) -> List[float]:
        """log P(text | audio) of each text (full transducer lattice). Texts: lowercase words, numbers spelled out."""
        enc, _ = self.encode([wave], autocast=False)  # fp32, as used to tune the blend weights
        blank = self.model.decoder.blank_id
        out = []
        for text in texts:
            ys = self.sp.encode(text.upper()) if text else []
            dec = self.model.decoder(torch.tensor([[blank] + ys], device=self.device), need_pad=True).float()
            logits = self.model.joiner(enc[:, :, None, :], dec[:, None, :, :]).float()
            out.append(rnnt_log_prob(logits[0], ys, blank))
        return out


def greedy_search_batch(model: AsrModel, encoder_out: torch.Tensor, encoder_out_lens: torch.Tensor) -> List[List[int]]:
    """icefall zipformer/beam_search.py:greedy_search_batch without timestamps / blank penalty."""
    packed = torch.nn.utils.rnn.pack_padded_sequence(encoder_out, encoder_out_lens.cpu(), batch_first=True, enforce_sorted=False)
    device = next(model.parameters()).device
    blank_id = model.decoder.blank_id
    unk_id = getattr(model, "unk_id", blank_id)
    context_size = model.decoder.context_size
    batch_sizes = packed.batch_sizes.tolist()
    n = encoder_out.size(0)
    hyps = [[-1] * (context_size - 1) + [blank_id] for _ in range(n)]
    decoder_out = model.joiner.decoder_proj(model.decoder(torch.tensor(hyps, device=device, dtype=torch.int64), need_pad=False))
    enc = model.joiner.encoder_proj(packed.data)
    offset = 0
    for bs in batch_sizes:
        cur = enc[offset:offset + bs].unsqueeze(1).unsqueeze(1)
        offset += bs
        decoder_out = decoder_out[:bs]
        logits = model.joiner(cur, decoder_out.unsqueeze(1), project_input=False).squeeze(1).squeeze(1)
        emitted = False
        for i, v in enumerate(logits.argmax(dim=1).tolist()):
            if v not in (blank_id, unk_id):
                hyps[i].append(v); emitted = True
        if emitted:
            inp = torch.tensor([h[-context_size:] for h in hyps[:bs]], device=device, dtype=torch.int64)
            decoder_out = model.joiner.decoder_proj(model.decoder(inp, need_pad=False))
    sorted_ans = [h[context_size:] for h in hyps]
    return [sorted_ans[i] for i in packed.unsorted_indices.tolist()]
