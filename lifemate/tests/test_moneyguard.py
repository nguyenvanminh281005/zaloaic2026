from __future__ import annotations

from src.moneyguard import MoneyGuard, bill_types

TRANSFER = "Chuyển hai triệu cho Lan, trừ tài khoản thanh toán, nếu không đủ thì lấy tiết kiệm."
BILL = "Trả tiền điện bằng ví, ví không đủ thì trừ ngân hàng."


def balances(checking: int, savings: int) -> list:
    return [{"name": "banking.get_balance", "result": {"ok": True, "accounts": [
        {"id": "acc_1", "name": "Tài khoản thanh toán", "balance": checking}, {"id": "acc_2", "name": "Tài khoản tiết kiệm", "balance": savings}]}}]


def test_transfer_uses_checking_only_when_it_covers_the_amount() -> None:
    call = {"name": "banking.transfer", "arguments": {"from_account_id": "acc_2", "amount": 2_000_000}}
    assert MoneyGuard(TRANSFER).apply(call, balances(5_000_000, 9_000_000)) == ["banking.transfer.from_account_id: acc_2 -> acc_1"]
    call = {"name": "banking.transfer", "arguments": {"from_account_id": "acc_1", "amount": 2_000_000}}
    assert MoneyGuard(TRANSFER).apply(call, balances(1_000_000, 9_000_000)) == ["banking.transfer.from_account_id: acc_1 -> acc_2"]


def test_without_the_balances_or_the_template_the_call_is_left_alone() -> None:
    call = {"name": "banking.transfer", "arguments": {"from_account_id": "acc_2", "amount": 2_000_000}}
    assert MoneyGuard(TRANSFER).apply(call, []) == []  # balances not read yet
    assert MoneyGuard("Chuyển hai triệu cho Lan.").apply(call, balances(5_000_000, 9_000_000)) == []  # no fallback in the request
    assert call["arguments"]["from_account_id"] == "acc_2"


def test_bill_source_follows_the_wallet_balance() -> None:
    log = [{"name": "bill_payment.list_bills", "result": {"ok": True, "bills": [{"id": "b_1", "type": "electricity", "amount": 300_000}]}},
           {"name": "ewallet.get_balance", "result": {"ok": True, "balance": 100_000}}]
    call = {"name": "bill_payment.pay", "arguments": {"bill_id": "b_1", "source": "ewallet"}}
    assert MoneyGuard(BILL).apply(call, log) == ["bill_payment.pay.source: ewallet -> bank"]
    log[1]["result"]["balance"] = 500_000
    call = {"name": "bill_payment.pay", "arguments": {"bill_id": "b_1", "source": "bank"}}
    assert MoneyGuard(BILL).apply(call, log) == ["bill_payment.pay.source: bank -> ewallet"]


def test_bill_types_are_read_from_the_request() -> None:
    assert bill_types("đúng tiền điện, tiền nước, tiền mạng") == ["electricity", "water", "internet"]
    assert bill_types("tiền điện thoại") == ["phone"]
