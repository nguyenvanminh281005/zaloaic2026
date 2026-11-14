from __future__ import annotations

from src.asr import _tone_key, normalize_text
from src.asr_blend import candidates, combine, filter_cands, gip_format, tokens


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
