"""Code guard for the money fallbacks of the data's templates: which account or wallet pays, decided by the balances the agent already read.

Two request templates (64 train samples, 4% of train) make the source of the money depend on a comparison the 4B model often gets wrong:
  transfers  "... trừ (vào) tài khoản thanh toán, (nếu) không đủ (cả hai) thì lấy (từ) tiết kiệm"
             gold: the checking account when its balance covers ALL the transfers of the request, else the savings account (for every transfer)
  bills      "... trả bằng ví (điện tử), ví (mà) không đủ / thiếu thì (trừ / lấy / trả) ngân hàng"
             gold: source "ewallet" when the wallet balance covers the bill, else "bank"
Checked against every gold call of train (tools/moneyguard_eval.py gold): the rules reproduce the gold choice and change no gold call.

The guard only rewrites from_account_id of banking.transfer or source of bill_payment.pay, only when the request matches the template and the
needed balances are already in this sample's tool results (the agent's own banking.get_balance / ewallet.get_balance / bill_payment.list_bills
calls); otherwise it leaves the call alone. The total of the transfers comes from the bill types the request names ("đúng tiền điện, ...
tiền nước") looked up in the list_bills result, since the model sends one transfer per step. Used by src/agent.py (AgentConfig.moneyguard).
"""
from __future__ import annotations

import re
import unicodedata

NEG = r"(?:không|hổng|chưa|ko)\s+đủ|thiếu"
_TRANSFER = re.compile(r"thanh\s+toán.*?(?:" + NEG + r").*?tiết\s+kiệm|tiết\s+kiệm.*?(?:" + NEG + r")", re.S)
_BILL = re.compile(r"\bví\b.*?(?:" + NEG + r").*?ngân\s+hàng", re.S)
# bill words -> bill type of bill_payment.list_bills; "điện" alone is electricity, "điện thoại" phone, "điện hình" (an ASR slip for
# "truyền hình", seen on dev) tv
BILL_WORDS = [(re.compile(r"điện\s+thoại"), "phone"), (re.compile(r"(?:truyền|điện|chuyền)\s+hình"), "tv"), (re.compile(r"\b(?:mạng|internet|wifi|wi-fi)\b"), "internet"),
              (re.compile(r"\bnước\b"), "water"), (re.compile(r"\bđiện\b(?!\s+(?:thoại|hình))"), "electricity")]


def _norm(text):
    return unicodedata.normalize("NFC", text or "").lower()


def bill_types(text):
    """Bill types named after "tiền" in the request, in order, each once."""
    t = _norm(text)
    out = []
    for m in re.finditer(r"tiền\s+((?:\w+\s*){1,3})", t):
        chunk = m.group(1)
        for rx, typ in BILL_WORDS:
            if rx.match(chunk.strip()) and typ not in out:
                out.append(typ)
                break
    return out


def _last(log, name):
    for e in reversed(log):
        if e.get("name") == name and isinstance(e.get("result"), dict) and e["result"].get("ok"):
            return e["result"]
    return None


class MoneyGuard:
    def __init__(self, text):
        t = _norm(text)
        self.transfer_rule = bool(_TRANSFER.search(t)) and "tiết kiệm" in t
        self.bill_rule = bool(_BILL.search(t))
        self.types = bill_types(text)
        self.choice = None  # the account chosen for the first transfer, kept for the others

    def _accounts(self, log):
        r = _last(log, "banking.get_balance")
        if not r:
            return None, None
        acc = r.get("accounts") or []
        chk = [a for a in acc if "thanh toán" in _norm(a.get("name"))]
        sav = [a for a in acc if "tiết kiệm" in _norm(a.get("name"))]
        return (chk[0] if len(chk) == 1 else None), (sav[0] if len(sav) == 1 else None)

    def _bill_amounts(self, log):
        r = _last(log, "bill_payment.list_bills")
        if not r:
            return {}
        return {b.get("type"): b.get("amount") for b in r.get("bills") or [] if isinstance(b.get("amount"), (int, float))}, \
            {b.get("id"): b.get("amount") for b in r.get("bills") or [] if isinstance(b.get("amount"), (int, float))}

    def apply(self, call, log):
        """Fix one call in place before it runs; returns notes (empty when nothing changed)."""
        a = call.get("arguments")
        if not isinstance(a, dict):
            return []
        name = call.get("name")
        if name == "banking.transfer" and self.transfer_rule:
            chk, sav = self._accounts(log)
            if not chk or not sav:
                return []
            if self.choice is None:
                bills = self._bill_amounts(log)
                by_type = bills[0] if bills else {}
                if self.types and all(t in by_type for t in self.types):
                    total = sum(by_type[t] for t in self.types)
                elif isinstance(a.get("amount"), (int, float)):
                    total = a["amount"]  # no bill named: the transfer itself
                else:
                    return []
                self.choice = chk["id"] if chk["balance"] >= total else sav["id"]
            if a.get("from_account_id") != self.choice:
                old = a.get("from_account_id")
                a["from_account_id"] = self.choice
                return [f"banking.transfer.from_account_id: {old} -> {self.choice}"]
            return []
        if name == "bill_payment.pay" and self.bill_rule and a.get("source") in ("ewallet", "bank"):
            w = _last(log, "ewallet.get_balance")
            bills = self._bill_amounts(log)
            amount = bills[1].get(a.get("bill_id")) if bills else None
            if not w or not isinstance(w.get("balance"), (int, float)) or amount is None:
                return []
            want = "ewallet" if w["balance"] >= amount else "bank"
            if a["source"] != want:
                old = a["source"]
                a["source"] = want
                return [f"bill_payment.pay.source: {old} -> {want}"]
        return []
