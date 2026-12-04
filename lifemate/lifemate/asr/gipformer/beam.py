"""Modified beam search for the Gipformer RNN-T (max one symbol per frame, equal label sequences merged), batched over
utterances; same rule as icefall zipformer/beam_search.py:modified_beam_search. Used for MWER N-best lists."""
from __future__ import annotations

from typing import List, Tuple

import torch


@torch.no_grad()
def modified_beam_search(model, encoder_out: torch.Tensor, encoder_out_lens: torch.Tensor, beam: int = 4,
                         unk_id: int = -1) -> List[List[Tuple[List[int], float]]]:
    """encoder_out (B, T, C) -> per utterance [(token ids, log prob)] sorted best first (at most `beam`)."""
    B = encoder_out.size(0)
    blank, ctx = model.decoder.blank_id, model.decoder.context_size
    enc = model.joiner.encoder_proj(encoder_out)
    lens = encoder_out_lens.tolist()
    hyps = [{(): 0.0} for _ in range(B)]
    for t in range(max(lens)):
        flat = [(b, ys, lp) for b in range(B) if lens[b] > t for ys, lp in hyps[b].items()]
        hist = [([-1] * (ctx - 1) + [blank] + list(ys))[-ctx:] for _, ys, _ in flat]
        dec = model.joiner.decoder_proj(model.decoder(torch.tensor(hist, device=enc.device), need_pad=False))  # (N, 1, J)
        cur = enc[[b for b, _, _ in flat], t]  # (N, J)
        logits = model.joiner(cur[:, None, None, :], dec[:, None, :, :], project_input=False)[:, 0, 0]  # (N, V)
        scores = torch.log_softmax(logits.float(), -1) + torch.tensor([lp for _, _, lp in flat], device=enc.device)[:, None]
        V = scores.size(1)
        i = 0
        while i < len(flat):
            b = flat[i][0]
            j = i
            while j < len(flat) and flat[j][0] == b:
                j += 1
            top = scores[i:j].reshape(-1).topk(min(beam, (j - i) * V))
            new = {}
            for s, k in zip(top.values.tolist(), top.indices.tolist()):
                ys = flat[i + k // V][1]
                tok = k % V
                if tok != blank and tok != unk_id:
                    ys = ys + (tok,)
                new[ys] = s if ys not in new else float(torch.logaddexp(torch.tensor(new[ys]), torch.tensor(s)))
            hyps[b] = new
            i = j
    return [sorted(((list(ys), lp) for ys, lp in h.items()), key=lambda x: -x[1]) for h in hyps]
