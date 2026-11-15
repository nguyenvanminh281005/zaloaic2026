"""Pure-torch replacements for the two k2 / kaldifeat calls used at inference, so Gipformer runs on any torch version.

kaldi_fbank: Kaldi/kaldifeat log-mel fbank with the options Gipformer was trained with (80 bins, 25/10 ms, dither 0,
snip_edges False, povey window, preemph 0.97, DC removal, high_freq -400, power spectrum).
rnnt_log_prob: log P(y | x) of an RNN-T over the full lattice (what k2.rnnt_loss returns, negated).
"""
from __future__ import annotations

import math

import torch

_EPS = torch.finfo(torch.float32).eps


def _mel(f):
    return 1127.0 * torch.log(1.0 + f / 700.0)


def _mel_banks(num_bins: int, padded: int, sr: float, low: float, high: float) -> torch.Tensor:
    nfft = padded // 2
    if high <= 0:
        high += sr / 2
    mel_low, mel_high = _mel(torch.tensor(low, dtype=torch.float64)), _mel(torch.tensor(high, dtype=torch.float64))
    delta = (mel_high - mel_low) / (num_bins + 1)
    mel = _mel(torch.arange(nfft, dtype=torch.float64) * (sr / padded))
    b = torch.arange(num_bins, dtype=torch.float64)[:, None]
    left, center, right = mel_low + b * delta, mel_low + (b + 1) * delta, mel_low + (b + 2) * delta
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    w = torch.where(mel <= center, up, down)
    w = torch.where((mel > left) & (mel < right), w, torch.zeros_like(w))
    return w.float()  # (num_bins, nfft)


_BANKS = {}


def kaldi_fbank(wave: torch.Tensor, sr: int = 16000, num_bins: int = 80, high_freq: float = -400.0) -> torch.Tensor:
    """(num_samples,) float wave -> (num_frames, num_bins) log mel energies, same as kaldifeat.Fbank with Gipformer's options."""
    wave = wave.float()
    shift, length = int(sr * 0.010), int(sr * 0.025)
    padded = 1 << math.ceil(math.log2(length))
    n = wave.numel()
    num_frames = (n + shift // 2) // shift
    if num_frames == 0:
        return wave.new_zeros(0, num_bins)
    # snip_edges=False: frame i is centred at i*shift + shift/2, out-of-range samples are reflected
    start = torch.arange(num_frames, device=wave.device) * shift + shift // 2 - length // 2
    idx = start[:, None] + torch.arange(length, device=wave.device)[None, :]
    idx = torch.where(idx < 0, -idx - 1, idx)
    idx = torch.where(idx >= n, 2 * n - 1 - idx, idx)
    frames = wave[idx]
    frames = frames - frames.mean(dim=1, keepdim=True)
    prev = torch.cat([frames[:, :1], frames[:, :-1]], dim=1)
    frames = frames - 0.97 * prev
    window = (0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(length, device=wave.device, dtype=torch.float64) / (length - 1))) ** 0.85
    frames = frames * window.float()
    spec = torch.fft.rfft(frames, n=padded).abs() ** 2  # (frames, padded/2 + 1)
    key = (num_bins, padded, sr, high_freq, str(wave.device))
    if key not in _BANKS:
        _BANKS[key] = _mel_banks(num_bins, padded, sr, 20.0, high_freq).to(wave.device)
    mel = spec[:, : padded // 2] @ _BANKS[key].T
    return torch.clamp(mel, min=_EPS).log()


def rnnt_log_prob(logits: torch.Tensor, ys, blank: int) -> float:
    """logits (T, U+1, V) of one utterance, ys = U label ids -> log P(ys | x), summed over all alignments (float64)."""
    lp = torch.log_softmax(logits.double(), dim=-1)
    T, U1, _ = lp.shape
    lp_blank = lp[:, :, blank]  # (T, U+1)
    if U1 > 1:
        lp_emit = lp[:, :-1, :].gather(-1, torch.as_tensor(ys, device=lp.device).view(1, -1, 1).expand(T, -1, 1))[..., 0]  # (T, U)
    alpha = torch.full((U1,), -math.inf, dtype=torch.float64, device=lp.device)
    alpha[0] = 0.0
    for u in range(1, U1):
        alpha[u] = alpha[u - 1] + lp_emit[0, u - 1]
    for t in range(1, T):
        stay = alpha + lp_blank[t - 1]
        # alpha_t[u] = logaddexp(stay[u], alpha_t[u-1] + emit[t, u-1]): a scan along u, done as a cumulative logsumexp
        if U1 > 1:
            c = torch.cat([torch.zeros(1, dtype=torch.float64, device=lp.device), torch.cumsum(lp_emit[t], 0)])  # c[u] = sum emit[t, :u]
            alpha = torch.logcumsumexp(stay - c, 0) + c
        else:
            alpha = stay
    return float(alpha[-1] + lp_blank[T - 1, -1])


def rnnt_log_prob_batch(lp_blank: torch.Tensor, lp_emit: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Differentiable batched version of rnnt_log_prob for N label sequences of one utterance.

    lp_blank (N, T, U+1): log P(blank | t, u); lp_emit (N, T, U): log P(y_u | t, u), padded with anything past lens[n];
    lens (N,) label lengths -> (N,) log P(y | x). The scan along u is causal, so padding past lens[n] never leaks in.
    """
    N, T, U1 = lp_blank.shape
    lp_blank, lp_emit = lp_blank.double(), lp_emit.double()
    zero = lp_blank.new_zeros(N, 1)
    alpha = torch.cat([zero, torch.cumsum(lp_emit[:, 0], -1)], -1)
    for t in range(1, T):
        stay = alpha + lp_blank[:, t - 1]
        c = torch.cat([zero, torch.cumsum(lp_emit[:, t], -1)], -1)
        alpha = torch.logcumsumexp(stay - c, -1) + c
    idx = lens.long().view(N, 1)
    return (alpha.gather(1, idx) + lp_blank[:, T - 1].gather(1, idx))[:, 0]
