"""The few helpers the Zipformer files need from icefall/utils.py (icefall f8c8578, Apache-2.0, see LICENSE.icefall)."""
from __future__ import annotations

from contextlib import contextmanager

import torch


@contextmanager
def torch_autocast(device_type="cuda", **kwargs):
    with torch.amp.autocast(device_type=device_type, **kwargs):
        yield


def add_sos(ragged: "k2.RaggedTensor", sos_id: int) -> "k2.RaggedTensor":
    """Prepend sos_id to every sublist of a 2-axis ragged tensor (training only, needs k2)."""
    import k2
    pad = torch.full((ragged.tot_size(0), 1), sos_id, device=ragged.device, dtype=ragged.dtype)
    return k2.ragged.cat([k2.RaggedTensor(pad), ragged], axis=1)


def make_pad_mask(lengths: torch.Tensor, max_len: int = 0, pad_left: bool = False) -> torch.Tensor:
    """True at padded positions."""
    assert lengths.ndim == 1, lengths.ndim
    max_len = max(max_len, lengths.max())
    n = lengths.size(0)
    expanded = torch.arange(0, max_len, device=lengths.device).unsqueeze(0).expand(n, max_len)
    if pad_left:
        return expanded < (max_len - lengths).unsqueeze(1)
    return expanded >= lengths.unsqueeze(-1)


def time_warp(*args, **kwargs):
    raise NotImplementedError("time_warp is a training-time augmentation; this package only runs inference")
