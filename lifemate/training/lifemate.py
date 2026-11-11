"""LifeMate baseline: PhoWhisper ASR -> Qwen3 tool-calling agent on zaic_tools -> local scoring.

Subcommands (--data is the folder that holds train/):
  asr       transcribe final + history user audio of the benchmark samples      (GPU)
  llm       run the agent on the benchmark samples, --mode gold|asr             (GPU)
  score     score a predictions file against the train labels                   (CPU)
  submission merge prediction shards of a test split into submission.jsonl        (CPU)
  selftest  run the agent with an oracle / do-nothing backend, no model needed  (CPU)

The metric is a local re-implementation of docs/COMPETITION_GUIDE.md section 7 (the official scorer is not shipped).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tool_rename  # noqa: E402
from timeguard import TimeGuard  # noqa: E402
from moneyguard import MoneyGuard  # noqa: E402
import namehint  # noqa: E402

sys.dont_write_bytecode = True  # never write __pycache__ into the data folder

# Train samples quoted in the few-shot block; always excluded from the benchmark.
FEWSHOT_IDS = ("train_0568", "train_0268", "train_0025", "train_0036", "train_1134")
BENCH_N = 300        # size of the held-out benchmark; --shots never retrieves from it
# Free-text argument names scored by token F1 (docs section 7.3), on top of the catalog's x-match: fuzzy.
FREE_TEXT_KEYS = {"address", "body", "content", "dropoff", "label", "location", "name", "note", "pickup", "subject", "text", "title"}
MAX_STEPS = 8        # assistant turns per sample (gold has at most 6 calls)
OBS_CHARS = 6000     # tool results longer than this are truncated in the prompt
WD = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]


# ---------------------------------------------------------------- data
def load_rows(data, split="train"):
    with open(os.path.join(data, split, f"{split}.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def bench_ids(rows, n, seed=2026):
    pool = [r["id"] for r in rows if r["id"] not in FEWSHOT_IDS]
    return random.Random(seed).sample(pool, n) if n < len(pool) else pool


def load_catalog(data, split="train"):
    with open(os.path.join(data, split, f"{split}_tools_catalog.json"), encoding="utf-8") as f:
        return {t["name"]: t for a in json.load(f)["apps"] for t in a["tools"]}


def tool_env(data, sample_id, split="train"):
    path = os.path.join(data, split)  # each split ships its own zaic_tools; one process uses one of them
    if path not in sys.path:
        sys.path.insert(0, path)
    from zaic_tools import ToolEnv
    return ToolEnv(split, sample_id, root=data)


# ---------------------------------------------------------------- retrieval few-shot (--shots K)
SHOTS_HEAD = ("SIMILAR SOLVED REQUESTS (real examples with the correct calls; their IDs, dates and names belong to other situations: "
              "take real IDs from tool results and resolve dates from the table above):")


def _installed(item):
    return {t for a in item["context"]["installed_apps"].values() for t in a.get("tools", [])} | {"sys.ask_missing_info"}


def _words(s):
    w = _fold_tokens(s)
    return w + [f"{a}_{b}" for a, b in zip(w, w[1:])]


class ShotBank:
    """BM25 (words + word pairs, accents folded) over the request text of labelled train rows."""

    def __init__(self, rows, k1=1.2, b=0.75):
        self.rows, self.k1, self.b = rows, k1, b
        self.docs = [Counter(_words(r["audio_text"])) for r in rows]
        self.size = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.size) / len(rows)
        df = Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (len(rows) - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tools = [{c["name"] for c in r["label"]["tool_calls"]} for r in rows]

    def top_k(self, item, text, k):
        """Most similar rows whose gold calls only use tools installed for `item`."""
        q = Counter(_words(text))
        ok = _installed(item)
        scored = []
        for i, r in enumerate(self.rows):
            if r["id"] == item["id"] or r["id"] in (item.get("src"), item.get("src_real")) or not self.tools[i] <= ok:  # src, src_real: a synthetic sample never sees the row it came from
                continue
            d, norm = self.docs[i], self.k1 * (1 - self.b + self.b * self.size[i] / self.avg)
            sc = sum(qf * self.idf[w] * d[w] * (self.k1 + 1) / (d[w] + norm) for w, qf in q.items() if w in d)
            if sc > 0:
                scored.append((-sc, i))
        scored.sort()
        return [self.rows[i] for _, i in scored[:k]]


TURNS_HEAD = ("The chat starts with {n} SOLVED EXAMPLES from other situations: their user messages begin with [EXAMPLE], and they show the correct "
              "calls and the real tool results. Their IDs, dates and names belong to those situations: take real IDs from tool results and "
              "resolve dates from the table above.")
SHOT_OBS_CHARS = 1500  # tool results inside an example are cut here (a real result is cut at OBS_CHARS)


def shot_turns(shots, cache):
    """Retrieved train rows as real chat turns in the model's own tool format: the request, then each gold call with the result the
    simulator gave for it (`cache`: id -> results, from `shotcache`), then a short reply. Same header facts as render_shots."""
    msgs = []
    for i, r in enumerate(shots, 1):
        now = dt.datetime.fromisoformat(r["context"]["current_time"])
        head = f"[EXAMPLE {i}] Today is {now.date().isoformat()} ({TEXT['en']['weekdays'][now.weekday()]})."
        prev = [h["audio_text"] for h in r["history"] if h["role"] == "user"]
        had = list(dict.fromkeys(c["name"] for h in r["history"] for c in h.get("tool_calls") or []))
        if prev:
            head += f' Earlier user turn: "{prev[-1]}".'
        if had:
            head += f" The history already holds results of: {', '.join(had)}."
        msgs.append({"role": "user", "content": f"{head}\n{r['audio_text']}"})
        calls = r["label"]["tool_calls"]
        for c, res in zip(calls, cache[r["id"]]):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c.get("arguments") or {}}}]})
            msgs.append({"role": "tool", "content": json.dumps(res, ensure_ascii=False)[:SHOT_OBS_CHARS]})
        msgs.append({"role": "assistant", "content": "Xong." if calls else "Mình không làm được yêu cầu này."})
    return msgs


def render_shots(shots):
    out = [SHOTS_HEAD]
    for i, r in enumerate(shots, 1):
        now = dt.datetime.fromisoformat(r["context"]["current_time"])
        prev = [h["audio_text"] for h in r["history"] if h["role"] == "user"]
        had = list(dict.fromkeys(c["name"] for h in r["history"] for c in h.get("tool_calls") or []))
        head = f"[R{i}] Today is {now.date().isoformat()} ({TEXT['en']['weekdays'][now.weekday()]}). "
        if prev:
            head += f'Earlier user turn: "{prev[-1]}". '
        if had:
            head += f"The history already holds results of: {', '.join(had)}. "
        out.append(f'{head}User: "{r["audio_text"]}"')
        calls = r["label"]["tool_calls"]
        out += [f" → {c['name']} {json.dumps(c['arguments'], ensure_ascii=False)}" for c in calls]
        out.append(" → done." if calls else " → no tool call.")
    return "\n".join(out)


# ---------------------------------------------------------------- optional-argument filter (--opt_filter THR)
class OptFilter:
    """Drops optional arguments that the gold calls of a tool almost never pass.

    Rates are measured per (tool, parameter) on the labelled pool (train labels, benchmark ids excluded): a key goes when it appears in
    fewer than `thr` of that tool's gold calls. Required parameters and x-one-of groups are never touched, and tools seen fewer than
    `min_calls` times (e.g. the 34 tools that exist only in public_test) are left alone, because the rates would be guesses."""

    def __init__(self, rows, cat, thr, min_calls=10):
        self.cat, self.thr, self.min_calls = cat, thr, min_calls
        self.tot, self.pres = Counter(), Counter()
        for r in rows:
            for c in r["label"]["tool_calls"]:
                self.tot[c["name"]] += 1
                for k in c.get("arguments") or {}:
                    self.pres[(c["name"], k)] += 1

    def apply(self, call, text=None):
        """Removes the rare optional keys from call["arguments"] in place and returns them as ["tool.key", ...]. With `text` (the request,
        --opt_keep_said): a key whose string value the user said word for word stays (gold passes smart_home.get_status.room in 7% of its
        calls, but always when the request names the room)."""
        t, n = self.cat.get(call["name"]), self.tot[call["name"]]
        if not t or n < self.min_calls:
            return []
        p = t["parameters"]
        keep = set(p.get("required", [])) | {k for g in p.get("x-one-of") or [] for k in g}
        said = (lambda v: isinstance(v, str) and len(v) >= 3 and v.lower() in text.lower()) if text else (lambda v: False)
        gone = [k for k in list(call.get("arguments") or {}) if k not in keep and self.pres[(call["name"], k)] / n < self.thr
                and not said(call["arguments"][k])]
        for k in gone:
            del call["arguments"][k]
        return [f"{call['name']}.{k}" for k in gone]


# ---------------------------------------------------------------- date hints (en4)
_WD = {"hai": 0, "ba": 1, "tư": 2, "năm": 3, "sáu": 4, "bảy": 5}
_UNIT = {"một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}
_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _vn_number(words):
    """1..31 from digits or Vietnamese words ("hai mốt", "hai mươi lăm", "mười ba"); None when it is not a number."""
    w = words.split()
    if not w:
        return None
    if len(w) == 1:
        return int(w[0]) if w[0].isdigit() else 10 if w[0] == "mười" else _UNIT.get(w[0])
    if w[0] == "mười":
        return 10 + _UNIT[w[1]] if w[1] in _UNIT else None
    if w[0] in _UNIT and _UNIT[w[0]] in (2, 3):
        if w[1] in ("mươi", "chục"):
            return _UNIT[w[0]] * 10 + (_UNIT.get(w[2], 0) if len(w) > 2 else 0)
        if w[1] in ("mốt", "lăm", "tư"):
            return _UNIT[w[0]] * 10 + _UNIT[w[1]]
    return None


def resolve_dates(text, now):
    """[(phrase, date)] for the date words in the request. Measured on the 1,545 train labels: "thứ X tuần sau" (Monday-start
    weeks) matches the gold date in 8 of 9 samples, a bare "thứ X" (the next such weekday after today) in 22 of 26."""
    t, today, out = text.lower(), now.date(), []
    monday = today - dt.timedelta(days=today.weekday())
    for m in re.finditer(r"thứ (hai|ba|tư|năm|sáu|bảy)\s+tuần\s+(sau|tới)", t):
        out.append((m.group(0), monday + dt.timedelta(days=7 + _WD[m.group(1)])))
    for m in re.finditer(r"chủ nhật\s+tuần\s+(sau|tới)", t):
        out.append((m.group(0), monday + dt.timedelta(days=13)))
    for m in re.finditer(r"thứ (hai|ba|tư|năm|sáu|bảy)(?!\s+tuần)", t):
        out.append((m.group(0), today + dt.timedelta(days=(_WD[m.group(1)] - today.weekday()) % 7 or 7)))
    for m in re.finditer(r"chủ nhật(?!\s+tuần)", t):
        out.append((m.group(0), today + dt.timedelta(days=(6 - today.weekday()) % 7 or 7)))
    for m in re.finditer(r"(\d{1,2}|[a-zà-ỹ]+(?: [a-zà-ỹ]+){0,2})\s+tháng\s+(\d{1,2}|mười một|mười hai|mười|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín)\b", t):
        words = m.group(1).split()  # up to three words before "tháng": keep the longest tail that is a number ("tám giờ sáng hai mốt")
        d = next((n for k in (3, 2, 1) if len(words) >= k and (n := _vn_number(" ".join(words[-k:])))), None)
        mo = _vn_number(m.group(2))
        if d and mo and 1 <= d <= 31 and 1 <= mo <= 12:
            try:
                out.append((f"{d} tháng {mo}", dt.date(today.year, mo, d)))
            except ValueError:
                pass
    return out


def date_hint(text, now):
    found = resolve_dates(text, now)
    if not found:
        return ""
    return "\n\n[Date hints from the words of the request: " + "; ".join(
        f'"{p}" = {_NAMES[d.weekday()]} {d.isoformat()}' for p, d in found) + "]"


# ---------------------------------------------------------------- prompt
FEWSHOT = """VÍ DỤ (minh hoạ cách làm; dữ liệu của người dùng hiện tại sẽ khác):
[1] Người dùng: "Trả giùm em tiền điện tháng chín đi, trừ thẳng vô ví điện tử nha."
 → bill_payment.list_bills {}  ⇒ bill_01 nước, bill_02 truyền hình, bill_03 điện EVN 812000 chưa trả
 → bill_payment.pay {"bill_id": "bill_03", "source": "ewallet"}
 → xong.
[2] Hôm nay 2026-11-07. Người dùng: "Đặt báo thức năm giờ sáng mai giúp em, rồi gửi Tuấn chút tiền qua ví nha."
 → contacts.search {"query": "Tuấn"}  ⇒ 1 kết quả: c_04 Tuấn (anh trai)
 → alarm.create {"time": "2026-11-08T05:00:00+07:00"}
 → sys.ask_missing_info {"tool_name": "ewallet.transfer", "params": ["amount"]}   (không nói số tiền, không tự đoán)
 → xong.
[3] Hôm nay 2026-11-27. Người dùng: "Nếu mai mưa thì huỷ lịch đá bóng sáng mai với gọi cho bạn Minh nhé, còn không mưa thì thôi ạ."
 → weather.get_forecast {"date": "2026-11-28"}  ⇒ rain: true   (nếu rain: false thì dừng ngay, không gọi gì thêm)
 → calendar.list_events {}  ⇒ evt_01 "đá bóng" 2026-11-28 09:00, evt_02 "đi chơi công viên"
 → calendar.cancel_event {"event_id": "evt_01"}
 → contacts.search {"query": "Minh"}  ⇒ 2 kết quả: c_05 Minh (đồng nghiệp), c_08 Minh (khách hàng)
 → sys.ask_missing_info {"tool_name": "phone.call", "params": ["contact_id"]}   (không rõ Minh nào, không đoán)
 → xong.
[4] Người dùng: "Tắt đèn phòng làm việc đi à thôi khỏi, không cần."
 → không gọi tool nào (người dùng đổi ý).
[5] Lịch sử: trợ lý đã gọi smart_home.get_status, kết quả có đèn phòng khách id light_living đang bật.
    Người dùng: "Thảo nào. Em tắt cái đèn ấy đi, rồi bỏ luôn hẹn giờ bật nó buổi sáng giúp chị nhé."
 → smart_home.light_set {"device_id": "light_living", "power": "off"}   (ID lấy từ lịch sử, không gọi lại get_status)
 → home_automation.list_rules {}  ⇒ ... rule_39: light_living bật lúc 06:15 "Bật đèn phòng khách buổi sáng" ...
 → home_automation.delete_rule {"rule_id": "rule_39"}
 → xong."""

RULES = """QUY TẮC:
1. Chỉ dùng các tool được cung cấp. Nếu yêu cầu cần ứng dụng không có trong danh sách tool, hoặc là chuyện phiếm/khen/cảm ơn/hỏi han, hoặc người dùng đổi ý/phủ định ("thôi khỏi", "đừng", "cứ để đó"): KHÔNG gọi tool nào, chỉ trả lời ngắn.
2. Không bịa ID. Mọi ID (device_id, contact_id, bill_id, event_id, ...) phải lấy từ kết quả tool đã gọi hoặc từ kết quả tool trong lịch sử hội thoại. Nếu lịch sử đã có kết quả tra cứu cần thiết thì dùng lại, không gọi lại.
3. Tìm danh bạ: query là đúng tên người dùng nói (ví dụ "Sếp Dũng", "Minh").
4. Nếu tra cứu ra từ 2 kết quả trở lên mà người dùng không nói rõ là ai/cái nào: không đoán, gọi sys.ask_missing_info với tool_name là tool định gọi và params là tên tham số ID cần chọn. Nếu thiếu thông tin bắt buộc không suy ra được (ví dụ "chuyển chút tiền" mà không có số tiền): gọi sys.ask_missing_info với params là tên tham số còn thiếu. Các việc khác trong câu vẫn làm bình thường.
5. Câu điều kiện ("nếu mai mưa thì ..."): gọi tool kiểm tra trước, đọc kết quả; nếu điều kiện không thoả thì dừng, không gọi thêm tool nào.
6. Thời điểm dùng ISO 8601 có múi giờ, ví dụ 2026-11-08T05:00:00+07:00; ngày dạng YYYY-MM-DD. Tiền là số nguyên đồng (100 nghìn = 100000, 1 triệu rưỡi = 1500000).
7. Chỉ gọi tool thật sự cần; không gọi tool tra cứu thừa. Khi đã làm xong, trả lời một câu ngắn và không gọi tool nữa."""

# English version of the same prompt (--lang en). User speech, quoted data and the catalog descriptions stay Vietnamese.
FEWSHOT_EN = """EXAMPLES (to show the method; the current user's data will be different):
[1] User: "Trả giùm em tiền điện tháng chín đi, trừ thẳng vô ví điện tử nha."
 → bill_payment.list_bills {}  ⇒ bill_01 water, bill_02 TV, bill_03 electricity EVN 812000 unpaid
 → bill_payment.pay {"bill_id": "bill_03", "source": "ewallet"}
 → done.
[2] Today is 2026-11-07. User: "Đặt báo thức năm giờ sáng mai giúp em, rồi gửi Tuấn chút tiền qua ví nha."
 → contacts.search {"query": "Tuấn"}  ⇒ 1 match: c_04 Tuấn (older brother)
 → alarm.create {"time": "2026-11-08T05:00:00+07:00"}
 → sys.ask_missing_info {"tool_name": "ewallet.transfer", "params": ["amount"]}   (no amount was given, do not guess)
 → done.
[3] Today is 2026-11-27. User: "Nếu mai mưa thì huỷ lịch đá bóng sáng mai với gọi cho bạn Minh nhé, còn không mưa thì thôi ạ."
 → weather.get_forecast {"date": "2026-11-28"}  ⇒ rain: true   (if rain: false, stop right here and call nothing else)
 → calendar.list_events {}  ⇒ evt_01 "đá bóng" 2026-11-28 09:00, evt_02 "đi chơi công viên"
 → calendar.cancel_event {"event_id": "evt_01"}
 → contacts.search {"query": "Minh"}  ⇒ 2 matches: c_05 Minh (colleague), c_08 Minh (customer)
 → sys.ask_missing_info {"tool_name": "phone.call", "params": ["contact_id"]}   (unclear which Minh, do not guess)
 → done.
[4] User: "Tắt đèn phòng làm việc đi à thôi khỏi, không cần."
 → no tool call (the user changed their mind).
[5] History: the assistant already called smart_home.get_status; the result has the living-room light id light_living, currently on.
    User: "Thảo nào. Em tắt cái đèn ấy đi, rồi bỏ luôn hẹn giờ bật nó buổi sáng giúp chị nhé."
 → smart_home.light_set {"device_id": "light_living", "power": "off"}   (ID taken from the history, get_status is not called again)
 → home_automation.list_rules {}  ⇒ ... rule_39: light_living turns on at 06:15 "Bật đèn phòng khách buổi sáng" ...
 → home_automation.delete_rule {"rule_id": "rule_39"}
 → done."""

RULES_EN = """RULES:
1. Only use the tools provided. If the request needs an app that is not in the tool list, or is small talk/praise/thanks/greetings, or the user changes their mind or cancels ("thôi khỏi", "đừng", "cứ để đó"): call NO tool, just reply briefly.
2. Never invent IDs. Every ID (device_id, contact_id, bill_id, event_id, ...) must come from the result of a tool you called or from a tool result in the conversation history. If the history already holds the lookup result you need, reuse it; do not call it again.
3. Contact search: the query is exactly the name the user said (e.g. "Sếp Dũng", "Minh").
4. If a lookup returns 2 or more matches and the user did not make clear which one: do not guess; call sys.ask_missing_info with tool_name = the tool you were going to call and params = the name of the ID parameter to choose. If required information is missing and cannot be inferred (e.g. "chuyển chút tiền" with no amount): call sys.ask_missing_info with params = the names of the missing parameters. Still carry out the other tasks in the request as usual.
5. Conditional requests ("nếu mai mưa thì ...", i.e. "if it rains tomorrow then ..."): call the checking tool first and read its result; if the condition is not met, stop and call no more tools.
6. Times are ISO 8601 with timezone, e.g. 2026-11-08T05:00:00+07:00; dates are YYYY-MM-DD. Money is an integer number of VND (100 nghìn = 100000, 1 triệu rưỡi = 1500000).
7. Only call the tools you really need; no unnecessary lookups. When finished, reply with one short sentence and call no more tools.
8. The user speaks Vietnamese: write free-text argument values (message content, note text, titles, search queries) in Vietnamese."""

TEXT = {
    "vi": {"weekdays": WD, "days": {-1: "hôm qua", 0: "hôm nay", 1: "ngày mai", 2: "ngày kia"}, "rules": RULES, "fewshot": FEWSHOT,
           "intro": "Bạn là LifeMate, trợ lý giọng nói điều khiển các ứng dụng trên thiết bị của người dùng. "
                    "Hãy thực hiện yêu cầu CUỐI CÙNG của người dùng bằng cách gọi tool. Bạn được chấm theo các tool call và trạng thái "
                    "ứng dụng sau cùng, không chấm câu trả lời. Lời người dùng là bản nhận dạng giọng nói nên có thể sai chính tả.",
           "context": "NGỮ CẢNH:\n- Bây giờ: {now} ({wd}), múi giờ {tz}\n- Các ngày: {days}\n"
                      "- Người dùng: {name}; nhà: {home}; cơ quan: {work}; thành phố: {city}; vị trí: {lat},{lng}",
           "one_of": " (bắt buộc có một trong: {})",
           "dupe": "call này đã được thực hiện ở trên, không gọi lại", "rejected": "{} (call CHƯA được thực hiện, hãy sửa lại)",
           "bad_json": "tool_call không phải JSON hợp lệ: "},
    "en": {"weekdays": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
           "days": {-1: "yesterday", 0: "today", 1: "tomorrow", 2: "day after tomorrow"}, "rules": RULES_EN, "fewshot": FEWSHOT_EN,
           "intro": "You are LifeMate, a voice assistant that controls the apps on the user's device. "
                    "Carry out the user's LAST request by calling tools. You are scored on the tool calls and the final app state, "
                    "not on your reply. The user's words are a Vietnamese speech-recognition transcript and may contain errors.",
           "context": "CONTEXT:\n- Now: {now} ({wd}), timezone {tz}\n- Dates: {days}\n"
                      "- User: {name}; home: {home}; work: {work}; city: {city}; location: {lat},{lng}",
           "one_of": " (requires one of: {})",
           "dupe": "this call was already made above; do not call it again", "rejected": "{} (the call was NOT executed, fix it)",
           "bad_json": "tool_call is not valid JSON: "},
}


# v2 prompts (--lang en2 / vi2): same task, rules rewritten from what the train gold calls actually do (measured on the 1545 labels):
# optional params are rarely passed (reminders.create.repeat 0%, alarm.create.label 1%, get_status room/floor/type 2-8%),
# light_set carries power in 93% of calls, a required slot that is not stated goes to sys.ask_missing_info, and a date reminder
# is appended to the last user turn so relative dates are resolved against the table.
RULES_V2_EN = """RULES:
1. Only use the tools provided. If the request needs an app that is not in the tool list, or is small talk/praise/thanks/greetings, or the user changes their mind or cancels ("thôi khỏi", "đừng", "cứ để đó"): call NO tool, just reply briefly.
2. Never invent IDs. Every ID (device_id, contact_id, bill_id, event_id, ...) must come from the result of a tool you called or from a tool result in the conversation history. If the history already holds the lookup result you need, reuse it; do not call it again.
3. Contact search: the query is exactly the name the user said (e.g. "Sếp Dũng", "Minh"). Places: "nhà" / "ở nhà" = the home address in the profile, "cơ quan" / "chỗ làm" = the work address; use no other default places.
4. Optional parameters: pass an optional parameter ONLY when the user said its value. Never add on your own: note, label, repeat, location, attendees, payment, priority, cc, color, type, room/floor filters, date ranges. Read/list tools (smart_home.get_status, calendar.list_events, bill_payment.list_bills, home_security.list_alerts, ...) are called with empty arguments unless the user named a filter (a room, a day, a bill type). Weather: give the date and leave location empty unless the user names another place.
5. Lights (smart_home.light_set): put power "on" when the user says turn on / bật / mở (also when a brightness is given together with it) and power "off" for tắt. If the user only asks to raise/lower the brightness with no on/off word, send brightness without power. The device_id comes from smart_home.get_status.
6. Missing information: if a REQUIRED parameter of the tool you need cannot be filled from the request, the profile, the history or a tool result (an amount, a time, message content, the vehicle type of a ride, the dose times of a medicine, ...), do not guess and do not use a default value: call sys.ask_missing_info with tool_name = the tool you wanted to call and params = the names of the missing parameters. If a lookup returns 2 or more matches and the user did not make clear which one, ask the same way with params = the ID parameter to choose (e.g. ["contact_id"]). Asking does NOT end the request: still carry out every other part that has all its information. Do not ask when the value can be inferred.
7. Conditional requests ("nếu mai mưa thì ...", i.e. "if it rains tomorrow then ..."): call the checking tool first and read its result; if the condition is not met, stop and call no more tools.
8. Dates and times: never compute a date yourself, copy it from the Dates table. "hôm nay/mai/kia" are the table rows; a bare weekday name ("chủ nhật", "thứ Sáu") is the nearest upcoming such day in the table (today only if the request is clearly about today). Hours: "tám giờ tối" = 20:00, "tám rưỡi sáng" = 08:30, "8 giờ kém 15 tối" = 19:45. Times are ISO 8601 with timezone, e.g. 2026-11-08T05:00:00+07:00; dates are YYYY-MM-DD. Money is an integer number of VND (100 nghìn = 100000, 1 triệu rưỡi = 1500000).
9. Do every part of the request. A request with several parts ("... rồi ...", "... và ...", a search followed by play/save/add/send) needs all of them; do not stop after the first one, and when a lookup is needed for an ID, do it and then act on the result.
10. Only call the tools you really need; no unnecessary lookups. When finished, reply with one short sentence and call no more tools.
11. The user speaks Vietnamese: write free-text argument values (message content, note text, titles, search queries) in Vietnamese."""

FEWSHOT_V2_EN = FEWSHOT_EN + """
[6] Today is Friday 2026-12-11. User: "Bật đèn phòng ngủ sáu mươi phần trăm, rồi nhắc tôi họp lúc chín giờ sáng chủ nhật."
 → smart_home.get_status {}  ⇒ ... light_bedroom (phòng ngủ), currently off ...
 → smart_home.light_set {"device_id": "light_bedroom", "power": "on", "brightness": 60}   (turn on + brightness; no color; get_status had no filter)
 → reminders.create {"content": "họp", "time": "2026-12-13T09:00:00+07:00"}   (Sunday = 2026-12-13 from the Dates table; no repeat, user did not ask)
 → done."""

RULES_V2_VI = """QUY TẮC:
1. Chỉ dùng các tool được cung cấp. Nếu yêu cầu cần ứng dụng không có trong danh sách tool, hoặc là chuyện phiếm/khen/cảm ơn/hỏi han, hoặc người dùng đổi ý/phủ định ("thôi khỏi", "đừng", "cứ để đó"): KHÔNG gọi tool nào, chỉ trả lời ngắn.
2. Không bịa ID. Mọi ID (device_id, contact_id, bill_id, event_id, ...) phải lấy từ kết quả tool đã gọi hoặc từ kết quả tool trong lịch sử hội thoại. Nếu lịch sử đã có kết quả tra cứu cần thiết thì dùng lại, không gọi lại.
3. Tìm danh bạ: query là đúng tên người dùng nói (ví dụ "Sếp Dũng", "Minh"). Địa điểm: "nhà" / "ở nhà" = địa chỉ nhà trong hồ sơ, "cơ quan" / "chỗ làm" = địa chỉ cơ quan; không có địa điểm mặc định nào khác.
4. Tham số tuỳ chọn: CHỈ truyền khi người dùng nói rõ giá trị đó. Không tự thêm: note, label, repeat, location, attendees, payment, priority, cc, color, type, bộ lọc phòng/tầng, khoảng ngày. Tool đọc/liệt kê (smart_home.get_status, calendar.list_events, bill_payment.list_bills, home_security.list_alerts, ...) gọi với tham số rỗng trừ khi người dùng nêu bộ lọc (một phòng, một ngày, một loại hoá đơn). Thời tiết: truyền ngày, để trống location trừ khi người dùng nói địa điểm khác.
5. Đèn (smart_home.light_set): truyền power "on" khi người dùng nói bật / mở (kể cả khi kèm độ sáng) và power "off" khi nói tắt. Nếu chỉ nói tăng/giảm độ sáng mà không có từ bật/tắt thì chỉ truyền brightness, không truyền power. device_id lấy từ smart_home.get_status.
6. Thiếu thông tin: nếu một tham số BẮT BUỘC của tool cần gọi không thể điền từ lời yêu cầu, hồ sơ, lịch sử hay kết quả tool (số tiền, thời gian, nội dung tin nhắn, loại xe của chuyến đi, giờ uống thuốc, ...) thì không đoán và không dùng giá trị mặc định: gọi sys.ask_missing_info với tool_name là tool định gọi và params là tên các tham số còn thiếu. Nếu tra cứu ra từ 2 kết quả trở lên mà người dùng không nói rõ là ai/cái nào thì hỏi tương tự với params là tham số ID cần chọn (ví dụ ["contact_id"]). Hỏi KHÔNG kết thúc yêu cầu: vẫn làm mọi phần khác đã đủ thông tin. Không hỏi khi giá trị có thể suy ra được.
7. Câu điều kiện ("nếu mai mưa thì ..."): gọi tool kiểm tra trước, đọc kết quả; nếu điều kiện không thoả thì dừng, không gọi thêm tool nào.
8. Ngày giờ: không tự tính ngày, hãy chép từ bảng Các ngày. "hôm nay/mai/kia" là các dòng trong bảng; tên thứ đứng một mình ("chủ nhật", "thứ Sáu") là ngày đó gần nhất sắp tới trong bảng (chỉ lấy hôm nay nếu yêu cầu rõ ràng nói về hôm nay). Giờ: "tám giờ tối" = 20:00, "tám rưỡi sáng" = 08:30, "8 giờ kém 15 tối" = 19:45. Thời điểm dùng ISO 8601 có múi giờ, ví dụ 2026-11-08T05:00:00+07:00; ngày dạng YYYY-MM-DD. Tiền là số nguyên đồng (100 nghìn = 100000, 1 triệu rưỡi = 1500000).
9. Làm đủ mọi phần của yêu cầu. Yêu cầu có nhiều phần ("... rồi ...", "... và ...", tìm kiếm rồi phát/lưu/thêm/gửi) cần làm hết; không dừng sau phần đầu, và khi cần tra cứu ID thì tra rồi hành động theo kết quả.
10. Chỉ gọi tool thật sự cần; không gọi tool tra cứu thừa. Khi đã làm xong, trả lời một câu ngắn và không gọi tool nữa."""

FEWSHOT_V2_VI = FEWSHOT + """
[6] Hôm nay Thứ Sáu 2026-12-11. Người dùng: "Bật đèn phòng ngủ sáu mươi phần trăm, rồi nhắc tôi họp lúc chín giờ sáng chủ nhật."
 → smart_home.get_status {}  ⇒ ... light_bedroom (phòng ngủ), đang tắt ...
 → smart_home.light_set {"device_id": "light_bedroom", "power": "on", "brightness": 60}   (bật + độ sáng; không có color; get_status không có bộ lọc)
 → reminders.create {"content": "họp", "time": "2026-12-13T09:00:00+07:00"}   (chủ nhật = 2026-12-13 theo bảng ngày; không có repeat vì người dùng không nói)
 → xong."""

TEXT["en2"] = {**TEXT["en"], "rules": RULES_V2_EN, "fewshot": FEWSHOT_V2_EN, "date_note": "\n\n[Date reminder: {days}]"}
# en3: the EN prompt with a 22-day date table whose rows carry the week ("next week" = the week after the current Monday-Sunday one),
# because 34 train samples (2%) need dates up to 26 days out ("thứ sáu tuần sau", chuyến bay, hạn việc) and the 9-day table stopped at +7.
TEXT["en3"] = {**TEXT["en"], "span": (-1, 22), "weeks": {-1: "last week", 0: "this week", 1: "next week", 2: "week after next"},
               "context": TEXT["en"]["context"].replace("- Dates: {days}\n", "- Dates: {days}\n"
                          "- Weeks run Monday to Sunday: \"thứ X tuần sau\" is weekday X of the next week in the table\n")}
TEXT["en4"] = {**TEXT["en3"], "resolve_dates": True}  # en3 + date hints computed from the request text
# en4j (11/11 experiment, json_exp.sh): en4 with the user's situation and the last request as JSON objects (arXiv 2411.10541 asks whether the
# prompt format matters); the rules, the examples, the history and the tools are unchanged
TEXT["en4j"] = {**TEXT["en4"], "json": True,
                "intro": TEXT["en"]["intro"] + " The CONTEXT is a JSON object. The last user message is a JSON object too: \"transcript\" is what the "
                         "speech recognizer heard (the user's request), \"date_hints\" lists dates computed from words of it, "
                         "\"other_transcripts\" are its other candidates."}
TEXT["vi2"] = {**TEXT["vi"], "rules": RULES_V2_VI, "fewshot": FEWSHOT_V2_VI, "date_note": "\n\n[Nhắc ngày: {days}]"}


def date_table(now, lang="vi"):
    t = TEXT[lang]
    lo, hi = t.get("span", (-1, 8))
    monday = now.date() - dt.timedelta(days=now.date().weekday())  # weeks run Monday to Sunday
    out = []
    for k in range(lo, hi):
        d = now.date() + dt.timedelta(days=k)
        label = [t["days"][k]] if k in t["days"] else []
        if t.get("weeks") and (d - monday).days // 7 in t["weeks"]:
            label.append(t["weeks"][(d - monday).days // 7])
        out.append(f"{t['weekdays'][d.weekday()]} {d.isoformat()}" + (f" ({', '.join(label)})" if label else ""))
    return "; ".join(out)


def json_context(item, lang):
    """--lang en4j: the CONTEXT block as one JSON object (the facts of the user's situation), instead of bullet lines."""
    t = TEXT[lang]
    c = item["context"]
    p = c.get("user_profile") or {}
    now = dt.datetime.fromisoformat(c["current_time"])
    loc = c.get("location") or {}
    obj = {"now": c["current_time"], "weekday": t["weekdays"][now.weekday()], "timezone": c.get("timezone"),
           "dates": date_table(now, lang).split("; "), "weeks_run": "Monday to Sunday: \"thứ X tuần sau\" is weekday X of the next week in dates",
           "user": {"name": p.get("name"), "home_address": p.get("home_address"), "work_address": p.get("work_address"), "city": p.get("city")},
           "location": {"lat": loc.get("lat"), "lng": loc.get("lng")}}
    return "CONTEXT (JSON):\n" + json.dumps(obj, ensure_ascii=False)


def system_prompt(item, lang="vi", shots=None, turns=False):
    t = TEXT[lang]
    c = item["context"]
    p = c.get("user_profile") or {}
    now = dt.datetime.fromisoformat(c["current_time"])
    loc = c.get("location") or {}
    ctx = json_context(item, lang) if t.get("json") else t["context"].format(now=c["current_time"], wd=t["weekdays"][now.weekday()], tz=c.get("timezone"),
                              days=date_table(now, lang), name=p.get("name"), home=p.get("home_address"),
                              work=p.get("work_address"), city=p.get("city"), lat=loc.get("lat"), lng=loc.get("lng"))
    extra = (f"\n\n{TURNS_HEAD.format(n=len(shots))}" if turns else f"\n\n{render_shots(shots)}") if shots else ""
    return f"{t['intro']}\n\n{ctx}\n\n{t['rules']}\n\n{t['fewshot']}{extra}"


def _clean(s):
    if isinstance(s, dict):
        return {k: _clean(v) for k, v in s.items() if not k.startswith("x-")}
    if isinstance(s, list):
        return [_clean(v) for v in s]
    return s


def tool_specs(item, cat, lang="vi"):
    names = [t for a in item["context"]["installed_apps"].values() for t in a.get("tools", [])] + ["sys.ask_missing_info"]
    out = []
    for n in dict.fromkeys(names):
        t = cat.get(n)
        if not t:
            continue
        desc = t.get("description", "")
        groups = t["parameters"].get("x-one-of")
        if groups:
            desc += TEXT[lang]["one_of"].format(" / ".join(" + ".join(g) for g in groups))
        out.append({"type": "function", "function": {"name": n, "description": desc, "parameters": _clean(t["parameters"])}})
    return out


ALTS_HEAD = ("\n\n[The request above is the speech recognizer's best transcript. Its other candidates for the SAME audio (they differ where the "
             "recognizer was unsure: names, numbers, rare words):")


def alts_block(alts):
    """--nbest: the recognizer's other hypotheses of the final request, after its best one."""
    return ALTS_HEAD + "".join(f"\n{i}) {t}" for i, t in enumerate(alts, 2)) + "]" if alts else ""


def build_messages(item, final_text, hist_texts, lang="vi", shots=None, hints=False, shot_msgs=None, alts=None):
    msgs = [{"role": "system", "content": system_prompt(item, lang, shots, turns=bool(shot_msgs))}, *(shot_msgs or [])]
    for i, h in enumerate(item["history"]):
        if h["role"] == "user":
            msgs.append({"role": "user", "content": hist_texts.get(i, "")})
            continue
        calls = h.get("tool_calls") or []
        if calls:
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": c["name"], "arguments": c.get("arguments") or {}}} for c in calls]})
            for r in h.get("tool_results") or []:
                msgs.append({"role": "tool", "content": json.dumps(r, ensure_ascii=False)[:OBS_CHARS]})
        msgs.append({"role": "assistant", "content": h.get("text") or ""})
    note = TEXT[lang].get("date_note", "")
    if note:  # v2: repeat the date table right before the generation point
        note = note.format(days=date_table(dt.datetime.fromisoformat(item["context"]["current_time"]), lang))
    if TEXT[lang].get("resolve_dates"):
        note += date_hint(final_text, dt.datetime.fromisoformat(item["context"]["current_time"]))
    if hints:
        note += offset_hint(final_text)
    if TEXT[lang].get("json"):
        obj = {"transcript": final_text}
        found = resolve_dates(final_text, dt.datetime.fromisoformat(item["context"]["current_time"])) if TEXT[lang].get("resolve_dates") else []
        if found:
            obj["date_hints"] = [{"phrase": ph, "date": f"{_NAMES[d.weekday()]} {d.isoformat()}"} for ph, d in found]
        if hints and offset_hint(final_text).strip():
            obj["offset_hint"] = offset_hint(final_text).strip().strip("[]")
        if alts:
            obj["other_transcripts"] = list(alts)
        msgs.append({"role": "user", "content": json.dumps(obj, ensure_ascii=False)})
        return msgs
    msgs.append({"role": "user", "content": final_text + alts_block(alts) + note})
    return msgs


# ---------------------------------------------------------------- agent
# Guards (--guards): what the model does when it is lost, seen on the public test (plain-text questions, calls to tools that are
# not installed, empty look-ups retried until the step cap).
NUDGE = ("Do not ask the user in plain text. If a required value is missing, or a lookup returned several candidates and the user "
         "did not say which one, call sys.ask_missing_info with tool_name (the tool you were about to call) and params (the names "
         "of the missing parameters). If the request is already fully handled, reply with one short statement and no question.")
EMPTY_HINT = ("Nothing was found. The request text comes from speech recognition, so names may be misspelled: retry at most once "
              "with a different or shorter value, or with no filter to list everything and pick the closest match. If there is still "
              "nothing, call sys.ask_missing_info or stop.")
RECHECK = ("Before you finish: every tool in the tool list is installed on this device, including tools you may not have seen before; "
           "read their names and descriptions. If one of them can carry out the request, call it now. If the user cancels or changes "
           "their mind, is only chatting or thanking, or no listed tool fits, reply with one short sentence and call no tool.")
UNAVAILABLE_HINT = "This tool is not available for this user. Use only the available tools; if none can do the request, answer without calling tools."
# Rules (--rules): small code-level fixes found on the benchmark failures and on the public run (docs/RESULTS.md, "Chẩn đoán lại").
_MAIL = re.compile(r"\b(?:email|e-mail|mail|thư)\b", re.I)
_MAIL_ACT = re.compile(r"soạn|nháp|viết|draft|gửi", re.I)
_MAIL_NEG = re.compile(r"đổi|sửa|cập nhật", re.I)
_EXPLICIT_DATE = re.compile(r"\d+\s*/\s*\d+|\d+\s+tháng|tháng\s+\w+|thứ\s+(?:hai|ba|tư|năm|sáu|bảy)|chủ nhật|tuần\s+(?:sau|tới|này|trước)", re.I)
_ROLE_CUT = re.compile(r"\s+(?:bên|ở|của|đồng nghiệp|khách hàng)\b.*$", re.I)
_EARLIER, _LATER = ("trước", "sớm"), ("sau", "muộn", "trễ")
_OFFSET = re.compile(r"\b(trước|sớm|sau|muộn|trễ)\b([^.,;?!]{0,40}?)\b(nửa tiếng|(?:\d+|[a-zà-ỹ]+(?: [a-zà-ỹ]+){0,3})\s*(?:tiếng|phút)(?:\s*rưỡi)?)", re.I)
PLACE_TOOLS = {"public_transit.next_departures", "public_transit.find_routes", "train_bus_tickets.search", "flights.search",
               "maps.search_place", "parking.find"}
KEYWORD_TOOLS = {"grocery.search", "recipes.search", "ecommerce.search"}
EMPTY_HINTS = {
    "contacts.search": ("Nothing matched. The search compares ONE field (name, relation or phone) as a substring, so a name plus a role "
                        "word never matches, and speech recognition may have changed the name. Your next contacts.search must have NO "
                        "query (the whole address book); then pick the contact whose name sounds closest. Do not guess other names."),
    "stocks.get_quote": ("No such symbol. Do not invent tickers: call stocks.get_portfolio to see the symbols the user holds and pick "
                         "the one that matches what the user said. If it is not there, call sys.ask_missing_info with params [\"symbol\"]."),
    "event_tickets.search": "Nothing found. The query is optional: call event_tickets.search again with NO query to list all events, then pick the closest title.",
}
EMPTY_HINT_KEYWORD = ("Nothing found. Retry once with a single common keyword (a noun only, e.g. 'trứng'). If there is still nothing, "
                      "call sys.ask_missing_info or stop.")
EMPTY_HINT_PLACE = ("Nothing found. The place name comes from speech recognition and may be distorted: correct it to the most plausible real "
                    "Vietnamese place name and retry ONCE (e.g. 'Hồ Tầy' is 'Hồ Tây'); never try a list of different cities or airports. "
                    "If there is still nothing, call sys.ask_missing_info or stop.")
BLOCKED_SEARCH = "this tool already found nothing twice: do not search again; call sys.ask_missing_info for the missing value or finish"


def empty_hint(name):
    if name in EMPTY_HINTS:
        return EMPTY_HINTS[name]
    return EMPTY_HINT_KEYWORD if name in KEYWORD_TOOLS else EMPTY_HINT_PLACE if name in PLACE_TOOLS else EMPTY_HINT


def _vn_int(ws):
    """Whole number below 1000 from digits or Vietnamese words ("mười lăm" 15, "bốn mươi lăm" 45, "một trăm hai mươi" 120); None if it is not one."""
    ws = list(ws)
    if len(ws) == 1 and ws[0].isdigit():
        return int(ws[0])
    total = 0
    if len(ws) >= 2 and ws[1] == "trăm" and ws[0] in _UNIT:
        total, ws = _UNIT[ws[0]] * 100, ws[2:]
        if ws and ws[0] in ("lẻ", "linh"):
            ws = ws[1:]
    if not ws:
        return total or None
    unit = lambda rest: 0 if not rest else _UNIT[rest[0]] if len(rest) == 1 and rest[0] in _UNIT else None
    if ws[0] == "mười":
        v = unit(ws[1:])
        return None if v is None else total + 10 + v
    if len(ws) >= 2 and ws[0] in _UNIT and ws[1] == "mươi":
        v = unit(ws[2:])
        return None if v is None else total + _UNIT[ws[0]] * 10 + v
    return total + _UNIT[ws[0]] if len(ws) == 1 and ws[0] in _UNIT else None


def offset_hint(text):
    """Line appended to the request: each "before/after N minutes" phrase as a signed duration (the model keeps adding where it should
    subtract: 14 of the 30 benchmark samples with such a phrase lose points)."""
    out = []
    for m in _OFFSET.finditer(text.lower()):
        dur = m.group(3)
        if dur == "nửa tiếng":
            minutes = 30
        else:
            words = re.sub(r"\s*rưỡi$", "", dur).rsplit(None, 1)
            unit = words[1] if len(words) == 2 else None
            num = None
            if unit:
                ws = words[0].split()
                num = next((n for k in (4, 3, 2, 1) if len(ws) >= k and (n := _vn_int(ws[-k:]))), None)
            elif dur[0].isdigit():
                num = int(re.match(r"\d+", dur).group())
                unit = "tiếng" if "tiếng" in dur else "phút"
            if not num:
                continue
            minutes = num * (60 if unit == "tiếng" else 1) + (30 if dur.endswith("rưỡi") else 0)
        way = "EARLIER" if m.group(1) in _EARLIER else "LATER"
        out.append(f'"{m.group(0).strip()}" = {minutes} minutes {way}')
    if not out:
        return ""
    return ("\n\n[Time offset hints from the words of the request: " + "; ".join(out) +
            ". Apply each offset to the time it refers to (the event, pickup or deadline time), not to the current time]")


_ASKING = re.compile(r"\?|(?:bạn|anh|chị|cô|chú|bác|em)\s+(?:có\s+)?muốn|cần biết|cho (?:em|tôi|mình) biết|nói rõ", re.I)
_CLOSING = re.compile(r"(?:cần|giúp|làm|muốn) gì (?:thêm|nữa)|còn gì (?:nữa|khác)", re.I)


def _is_empty(res):
    """A successful look-up with nothing in it: {"ok": true, "contacts": []} or {"ok": true, "done": false, "message": "không tìm thấy ..."}."""
    if not isinstance(res, dict) or res.get("ok") is not True:
        return False
    if res.get("done") is False:
        return True
    lists = [v for v in res.values() if isinstance(v, list)]
    return bool(lists) and not any(lists)


TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


FUNC_RE = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?(?:</parameter>|$)", re.S)


def param_types(tools):
    return {t["function"]["name"]: {k: v.get("type") for k, v in (t["function"]["parameters"].get("properties") or {}).items()}
            for t in tools or []}


def xml_call(raw, ptypes):
    """Qwen3.5 tool call; a value is JSON unless the schema says string (then it is the raw text)."""
    m = FUNC_RE.search(raw)
    if not m:
        raise ValueError(raw)
    name, args = m.group(1), {}
    for k, v in PARAM_RE.findall(m.group(2)):
        if (ptypes or {}).get(name, {}).get(k) == "string":
            args[k] = v
            continue
        try:
            args[k] = json.loads(v)
        except ValueError:
            low = v.strip().lower()  # Qwen3.5 writes Python-style True/False/None
            args[k] = json.loads(low) if low in ("true", "false", "null") else v
    return {"name": name, "arguments": args}


def strip_think(txt, opened):
    """Reasoning models: the answer is what follows </think>. `opened`: the prompt already ends with <think> (Qwen3-Thinking
    templates do this), so a block that never closes (cut by max_new) leaves no answer."""
    if "</think>" in txt:
        return txt.split("</think>", 1)[1].strip(), False
    if opened or txt.lstrip().startswith("<think>"):
        return "", True
    return txt, False


def parse_calls(text, ptypes=None):
    calls, bad = [], []
    for m in TOOL_RE.finditer(text):
        raw = m.group(1).strip()
        if not raw:
            continue
        try:
            if raw.startswith("<function="):
                calls.append(xml_call(raw, ptypes))
                continue
            j = json.loads(raw)
            args = j.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args) if args.strip() else {}
            if not isinstance(j.get("name"), str) or not isinstance(args, dict):
                raise ValueError
            calls.append({"name": j["name"], "arguments": args})
        except Exception:
            bad.append(raw[:300])
    return calls, bad


class Episode:
    """One sample: its ToolEnv (created once), the chat so far, and the guards around every call."""

    def __init__(self, item, data, cat, final_text, hist_texts, lang="vi", shots=None, optf=None, split="train", guards=False, rules=False, hints=False, shot_msgs=None, renamer=None, recheck=False, timeguard=False, moneyguard=False, alts=None):
        self.item, self.text = item, TEXT[lang]
        self.rn, self.recheck, self.rechecked = renamer, recheck, 0  # --rename: the model sees other tool names; --recheck: one second look
        self.guards, self.nudged, self.stall, self.stalled_out, self.empties = guards, 0, 0, False, Counter()
        self.env = tool_env(data, item["id"], split)
        self.tools = tool_specs(item, cat, lang)
        self.ptypes = param_types(self.tools)
        self.gen_tokens, self.truncated = 0, 0
        self.optf, self.dropped = optf, []
        self.tguard, self.time_fixed = (TimeGuard(item["context"]["current_time"]) if timeguard else None), []  # --timeguard (timeguard.py)
        self.mguard, self.money_fixed = (MoneyGuard(final_text) if moneyguard else None), []  # --moneyguard (moneyguard.py)
        self.rules, self.blocked = rules, 0
        self.mail_req = bool(_MAIL.search(final_text) and _MAIL_ACT.search(final_text) and not _MAIL_NEG.search(final_text))
        self.explicit_date = bool(_EXPLICIT_DATE.search(final_text))
        self.msgs = build_messages(item, final_text, hist_texts, lang, shots, hints, shot_msgs, alts)
        self.changed = bool(hints and offset_hint(final_text))  # did any rule alter this episode (for replaying an older run)
        self.transcript = final_text
        self.done, self.steps, self.rejected, self.dupes = False, 0, 0, 0
        self.name_hinted = 0
        self.seen, self.raw, self.prompt_tokens = set(), [], 0
        self.available = [t["function"]["name"] for t in self.tools]

    def view(self):
        """The chat and tool list as the model sees them (renamed with --rename)."""
        return (self.rn.msgs(self.msgs), self.rn.tools(self.tools)) if self.rn else (self.msgs, self.tools)

    def apply_rules(self, c):
        """--rules, on one parsed call before the repeat check, validation and execution; True when it changed the call."""
        a, name, hit = c.get("arguments"), c["name"], False
        if not isinstance(a, dict):
            return False
        if name == "contacts.search" and a.get("query"):
            if self.mail_req or self.empties[name] >= 1:  # a mail draft lists the whole address book (9 of 9 in train); after an empty result no more guesses
                del a["query"]
                hit = True
            else:
                cut = _ROLE_CUT.sub("", a["query"]).strip()  # the search matches one field, "Minh đồng nghiệp" can never match
                if cut and cut != a["query"]:
                    a["query"], hit = cut, True
        elif name == "calendar.list_events" and not self.explicit_date:
            for k in ("date_from", "date_to"):
                hit |= a.pop(k, None) is not None
        return hit

    def step(self, text):
        self.raw.append(text)
        self.steps += 1
        calls, bad = parse_calls(self.rn.back(text) if self.rn else text, self.ptypes)
        if self.optf:  # before the duplicate check, validate and execution, so the log, the state and the chat all see the same call
            for c in calls:
                self.dropped += self.optf.apply(c, self.transcript if getattr(self, "opt_keep_said", False) else None)
        if self.rules:
            for c in calls:
                self.changed |= self.apply_rules(c)
        if self.tguard:  # the request states a clock time and the call has another: before the repeat check, validation and execution as well
            for c in calls:
                notes = self.tguard.apply(c, self.transcript)
                self.time_fixed += notes
                self.changed |= bool(notes)
        content = TOOL_RE.sub("", text).strip()
        if not calls and not bad:
            self.msgs.append({"role": "assistant", "content": content})
            if self.recheck and not self.rechecked and self.steps == 1 and self.steps < MAX_STEPS:  # no tool at all on the first step:
                self.rechecked = 1                                                                # point at the tool list once
                self.changed = True
                self.msgs.append({"role": "user", "content": RECHECK})
                return
            asked = any(c["name"] == "sys.ask_missing_info" for c in self.env.get_tool_calls())
            if self.guards and getattr(self, "nudge_on", True) and not self.nudged and not asked and self.steps < MAX_STEPS and _ASKING.search(content) \
                    and not _CLOSING.search(content):  # a plain-text question is not an ask: send it back once
                self.nudged += 1
                self.msgs.append({"role": "user", "content": NUDGE})
                return
            self.done = True
            return
        self.msgs.append({"role": "assistant", "content": content,
                          "tool_calls": [{"type": "function", "function": c} for c in calls]})
        executed = 0
        for c in calls:
            key = json.dumps(c, sort_keys=True, ensure_ascii=False)
            if key in self.seen:  # exact repeat: never re-run it
                self.dupes += 1
                res = {"ok": False, "error": self.text["dupe"]}
            elif self.rules and self.empties[c["name"]] >= 2:  # two empty answers from this tool: guessing on is what burned the step cap
                self.blocked += 1
                self.changed = True
                res = {"ok": False, "error": BLOCKED_SEARCH}
            else:
                if self.mguard:  # just before it runs, so the balances read by earlier calls of this step are in the log; c is shared with the chat
                    notes = self.mguard.apply(c, self.env.log)
                    self.money_fixed += notes
                    self.changed |= bool(notes)
                v = self.env.validate(c["name"], c["arguments"])  # schema check, not logged
                if not v["ok"]:
                    self.rejected += 1
                    res = {"ok": False, "error": self.text["rejected"].format(v["error"])}
                    if self.guards and ("không thuộc app đã cài" in v["error"] or "không có trong catalog" in v["error"]):
                        res.update({"available_tools": self.available, "hint": UNAVAILABLE_HINT})
                else:
                    res = self.env.call(c["name"], c["arguments"])
                    self.seen.add(key)
                    executed += 1
                    if getattr(self, "name_hint", False) and res.get("ok"):  # --name_hint (namehint.py): chat copy only, like the hints below
                        nh = namehint.hint(res, self.transcript)
                        if nh:
                            res = {**res, "hint": nh}
                            self.name_hinted += 1
                            self.changed = True
                    if self.guards and _is_empty(res):  # the hint goes into the chat only; the logged result is untouched
                        self.empties[c["name"]] += 1
                        res = {**res, "hint": empty_hint(c["name"]) if self.rules else EMPTY_HINT}
                        self.changed |= self.rules
            self.msgs.append({"role": "tool", "content": json.dumps(res, ensure_ascii=False)[:OBS_CHARS]})
        for b in bad:
            self.msgs.append({"role": "tool", "content": json.dumps(
                {"ok": False, "error": self.text["bad_json"] + b}, ensure_ascii=False)})
        if self.guards:
            self.stall = self.stall + 1 if calls and not executed else 0  # a step that only repeated or got rejected
            if self.stall >= 2 or max(self.empties.values(), default=0) >= 4:  # lost: stop instead of burning the step cap
                self.stalled_out = self.done = True
        if self.steps >= MAX_STEPS:
            self.done = True


def run_agent(eps, backend, tag):
    step = 0
    while True:
        act = [e for e in eps if not e.done]
        if not act:
            return
        t = time.time()
        outs = backend.generate(act)
        for e, o in zip(act, outs):
            e.step(o)
        step += 1
        print(f"[{tag}] step {step}: {len(act)} active, {time.time() - t:.1f}s; {sum(e.done for e in eps)}/{len(eps)} samples finished", flush=True)
        if step == 1:
            for e, o in list(zip(act, outs))[:3]:
                print(f"[{tag}]   {e.item['id']} | {e.transcript[:80]!r} -> {o[:300]!r}", flush=True)


class OracleBackend:
    """Emits the gold calls on the first turn (selftest of the agent loop + scorer)."""

    def generate(self, eps):
        out = []
        for e in eps:
            gold = e.item["label"]["tool_calls"]
            if e.steps == 0 and gold:
                out.append("".join(f"<tool_call>\n{json.dumps(c, ensure_ascii=False)}\n</tool_call>" for c in gold))
            else:
                out.append("Dạ xong.")
        return out


class EmptyBackend:
    def generate(self, eps):
        return ["Dạ." for _ in eps]


class HFBackend:
    """transformers generate, greedy, one prompt at a time (fp16: T4 has no bf16).

    Batching padded prompts made sdpa allocate the full attention matrix on T4 (OOM); batch size 1 is also what the
    30 s/sample rule sees. The prompt is prefilled in chunks (see chunked_generate)."""

    def __init__(self, model, max_new=384, dtype="float16", template_kwargs=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        kw = dict(dtype=getattr(torch, dtype), device_map="cuda:0", attn_implementation="sdpa")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model, **kw).eval()
        except ValueError:  # vision-language checkpoint (Qwen3-VL): load all of it, only the text path is used
            self.model = AutoModelForImageTextToText.from_pretrained(model, **kw).eval()
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        # some repos (Qwen3.5) ship no generation_config.json, so name the stop tokens explicitly
        stops = [self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
        self.stop = [i for i in stops if i is not None and i != self.tok.unk_token_id]
        self.tkw = template_kwargs or {}
        self.max_new, self.ooms, self.calls, self.chunk = max_new, 0, 0, 1024

    def render(self, e):
        msgs, tools = e.view()
        return self.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False, **self.tkw)

    def new_cache(self):
        from transformers import DynamicCache
        cfg = self.model.config.get_text_config()
        if "linear_attention" in (getattr(cfg, "layer_types", None) or []):  # hybrid (Gated DeltaNet) layers need their own state
            return DynamicCache(config=cfg)
        return DynamicCache()

    def chunked_generate(self, ids):
        """Prefill the prompt in chunks into a KV cache, then generate: attention memory is chunk x L instead of L x L
        (on T4 sdpa with GQA uses the math kernel, which OOMs above ~4.4k prompt tokens in one pass)."""
        cache = self.new_cache()
        with self.torch.no_grad():
            for s in range(0, ids.shape[1] - 1, self.chunk):
                self.model(input_ids=ids[:, s:min(s + self.chunk, ids.shape[1] - 1)], past_key_values=cache,
                           use_cache=True, logits_to_keep=1)
            return self.model.generate(input_ids=ids, past_key_values=cache, max_new_tokens=self.max_new, do_sample=False,
                                       temperature=None, top_p=None, top_k=None, pad_token_id=self.pad, eos_token_id=self.stop)

    def generate(self, eps):
        torch = self.torch
        outs = []
        for e in eps:
            prompt = self.render(e)
            ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
            e.prompt_tokens = max(e.prompt_tokens, ids.shape[1])
            try:
                g = self.chunked_generate(ids.cuda())
                e.gen_tokens += g.shape[1] - ids.shape[1]
                txt = self.tok.decode(g[0, ids.shape[1]:], skip_special_tokens=False)
                txt, cut = strip_think(re.split(r"<\|im_end\|>|<\|endoftext\|>", txt)[0], prompt.rstrip().endswith("<think>"))
                e.truncated += cut
                outs.append(txt)
            except torch.OutOfMemoryError:
                self.ooms += 1
                torch.cuda.empty_cache()
                print(f"OOM on {e.item['id']} at {ids.shape[1]} prompt tokens; sample stops here", flush=True)
                outs.append("")
            self.calls += 1
            if self.calls % 50 == 0:
                print(f"  ... {self.calls} generations", flush=True)
        return outs


class VLLMBackend:
    """Client of an OpenAI-compatible vLLM server (`vllm serve`). The prompt is rendered here with the model's own chat template and sent as
    raw text to /v1/completions, so the server sees the same tokens as the HF backend does; greedy (temperature 0). The episodes of one
    step are sent in parallel and the server batches them."""

    def __init__(self, url, model, tokenizer=None, max_new=384, template_kwargs=None, concurrency=128, timeout=900, temperature=0.0, sample_seed=0):
        from transformers import AutoTokenizer
        self.temperature, self.sample_seed = temperature, sample_seed  # > 0: sampled runs for voting (tools/vote.py), seeded per sample and step
        self.url, self.model = url.rstrip("/"), model
        try:  # the HF cache first: nothing is downloaded (or even looked up on the Hub) when the files are already there
            self.tok = AutoTokenizer.from_pretrained(tokenizer or model, local_files_only=True)
        except Exception:
            self.tok = AutoTokenizer.from_pretrained(tokenizer or model)
        self.tkw, self.max_new, self.concurrency, self.timeout = template_kwargs or {}, max_new, concurrency, timeout
        self.calls = self.errors = 0
        try:
            served = [m["id"] for m in self._request("/models", None)["data"]]
        except Exception as e:
            raise SystemExit(f"no vLLM server answers at {self.url}/models ({e}); start it first (run/serve_vllm.sh) or pass --vllm_url")
        if model not in served:
            raise SystemExit(f"the vLLM server at {self.url} serves {served}, not {model!r}: pass --vllm_model with one of them")

    def _request(self, path, body):
        import urllib.request
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("VLLM_API_KEY", "EMPTY")})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def render(self, e):
        msgs, tools = e.view()
        return self.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False, **self.tkw)

    def _one(self, e):
        prompt = self.render(e)
        body = {"model": self.model, "prompt": prompt, "max_tokens": self.max_new, "temperature": 0.0, "top_p": 1.0,
                "stop": ["<|im_end|>", "<|endoftext|>"], "skip_special_tokens": False, "add_special_tokens": False}
        if self.temperature > 0:  # the same seed for the same sample, step and run: a sampled run is reproducible
            import zlib
            body.update(temperature=self.temperature, top_p=0.95, seed=zlib.crc32(f"{self.sample_seed}:{e.item['id']}:{e.steps}".encode()) & 0x7FFFFFFF)
        for attempt in range(4):
            try:
                r = self._request("/completions", body)
                break
            except Exception as err:  # server busy or restarting: wait and try again; a prompt the server refuses ends the sample
                if attempt == 3 or "400" in str(err):
                    self.errors += 1
                    print(f"request failed for {e.item['id']}: {err}; sample stops here", flush=True)
                    return ""
                time.sleep(2 ** attempt)
        use = r.get("usage") or {}
        e.prompt_tokens = max(e.prompt_tokens, use.get("prompt_tokens", 0))
        e.gen_tokens += use.get("completion_tokens", 0)
        txt, cut = strip_think(r["choices"][0]["text"], prompt.rstrip().endswith("<think>"))
        e.truncated += cut
        return txt

    def generate(self, eps):
        if len(eps) == 1:
            outs = [self._one(eps[0])]
        else:
            import threading
            from concurrent.futures import ThreadPoolExecutor
            n, done, t0, lock = len(eps), [0], time.time(), threading.Lock()
            last = [t0]
            print(f"  [vllm] sending {n} prompts, {min(self.concurrency, n)} at a time", flush=True)

            def work(e):
                out = self._one(e)
                with lock:  # a line every 20 s (and at the end), so a long step is not silent
                    done[0] += 1
                    if time.time() - last[0] >= 20 or done[0] == n:
                        last[0] = time.time()
                        print(f"  [vllm] {done[0]}/{n} answered, {time.time() - t0:.0f}s", flush=True)
                return out

            with ThreadPoolExecutor(max_workers=min(self.concurrency, n)) as pool:
                outs = list(pool.map(work, eps))
        before = self.calls
        self.calls += len(eps)
        if self.calls // 100 > before // 100:
            print(f"  ... {self.calls} generations", flush=True)
        return outs


# ---------------------------------------------------------------- metric
def _fold_tokens(s):
    t = unicodedata.normalize("NFD", str(s).lower().replace("đ", "d"))
    return re.findall(r"[^\W_]+", "".join(c for c in t if not unicodedata.combining(c)))


def token_f1(a, b):
    ta, tb = _fold_tokens(a), _fold_tokens(b)
    if not ta or not tb:
        return float(ta == tb)
    ov = sum((Counter(ta) & Counter(tb)).values())
    if ov == 0:
        return 0.0
    p, r = ov / len(ta), ov / len(tb)
    return 2 * p * r / (p + r)


def _canon(v):
    if isinstance(v, str):
        return " ".join(v.lower().split())
    if isinstance(v, list):
        out = [_canon(x) for x in v]
        return sorted(out, key=str) if all(not isinstance(x, (dict, list)) for x in out) else out
    if isinstance(v, dict):
        return {k: _canon(x) for k, x in v.items()}
    return v


def call_match(p, g, fuzzy):
    if p.get("name") != g.get("name"):
        return False
    pa, ga = p.get("arguments") or {}, g.get("arguments") or {}
    for k in set(pa) | set(ga):
        if k in fuzzy:
            if (k in pa) != (k in ga) or (k in pa and token_f1(pa[k], ga[k]) <= 0.6):
                return False
        elif _canon(pa.get(k)) != _canon(ga.get(k)):
            return False
    return True


def score_one(pred_calls, pred_hash, gold_calls, gold_hash, cat):
    if not gold_calls:
        return (1.0 if not pred_calls else 0.0), 0, len(pred_calls)
    used, m = set(), 0
    for p in pred_calls:
        t = cat.get(p.get("name"), {})
        fuzzy = FREE_TEXT_KEYS | {k for k, v in (t.get("parameters") or {}).get("properties", {}).items() if v.get("x-match") == "fuzzy"}
        for i, g in enumerate(gold_calls):
            if i not in used and call_match(p, g, fuzzy):
                used.add(i)
                m += 1
                break
    u = len(pred_calls) - m
    if pred_hash != gold_hash or m == 0:
        return 0.0, m, u
    prec, rec = m / (m + u), m / len(gold_calls)
    return 2 * prec * rec / (prec + rec), m, u


def score_file(data, pred_path, out_path=None):
    rows = {r["id"]: r for r in load_rows(data)}
    cat = load_catalog(data)
    preds = [json.loads(l) for l in open(pred_path, encoding="utf-8") if l.strip()]
    per = []
    for p in preds:
        r = rows[p["id"]]
        gold = r["label"]["tool_calls"]
        env = tool_env(data, r["id"])
        for c in gold:
            env.call(c["name"], c["arguments"])
        s, m, u = score_one(p["tool_calls"], p["state_hash"], gold, env.get_state_hash(), cat)
        per.append({"id": r["id"], "score": s, "M": m, "U": u, "G": len(gold), "hash_ok": p["state_hash"] == env.get_state_hash(),
                    "empty_gold": not gold, "ask": any(c["name"] == "sys.ask_missing_info" for c in gold),
                    "conditional": bool(re.search(r"\b(nếu|nhỡ|hễ)\b", r["audio_text"].lower())),
                    "history": bool(r["history"]), "n_pred": len(p["tool_calls"]), "steps": p.get("steps"),
                    "rejected": p.get("rejected", 0), "gen_tokens": p.get("gen_tokens"), "truncated": p.get("truncated", 0)})
    def agg(sel):
        if not sel:
            return None
        ne = [x for x in sel if not x["empty_gold"]]
        return {"n": len(sel), "score": round(100 * sum(x["score"] for x in sel) / len(sel), 2),
                "hash_match_nonempty": round(sum(x["hash_ok"] for x in ne) / len(ne), 3) if ne else None}
    rep = {"all": agg(per)}
    for k in ("empty_gold", "ask", "conditional", "history"):
        rep[k] = agg([x for x in per if x[k]])
        rep["not_" + k] = agg([x for x in per if not x[k]])
    for b, f in (("gold_1call", lambda g: g == 1), ("gold_2_3calls", lambda g: g in (2, 3)), ("gold_4plus", lambda g: g >= 4)):
        rep[b] = agg([x for x in per if f(x["G"])])
    rep["pred_empty_when_gold_nonempty"] = sum(1 for x in per if not x["empty_gold"] and x["n_pred"] == 0)
    rep["pred_nonempty_when_gold_empty"] = sum(1 for x in per if x["empty_gold"] and x["n_pred"] > 0)
    rep["rejected_calls_total"] = sum(x["rejected"] or 0 for x in per)
    rep["avg_pred_calls"] = round(sum(x["n_pred"] for x in per) / len(per), 2)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"report": rep, "per_sample": per}, f, ensure_ascii=False, indent=1)
    return rep


# ---------------------------------------------------------------- commands
def _norm_words(s):
    return re.sub(r"[^\w\s]", " ", s.lower()).split()


def _wer(refs, hyps):
    e = n = 0
    for r, h in zip(refs, hyps):
        r, h = _norm_words(r), _norm_words(h)
        d = list(range(len(h) + 1))
        for i in range(1, len(r) + 1):
            prev, d[0] = d[:], i
            for j in range(1, len(h) + 1):
                d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        e, n = e + d[len(h)], n + len(r)
    return e / max(n, 1)


def cmd_asr(a):
    import wave
    import numpy as np
    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration
    split = getattr(a, "split", "train")
    rows = {r["id"]: r for r in load_rows(a.data, split)}
    jobs = []
    pick = sorted(read_ids(a.select) & set(rows)) if getattr(a, "select", None) else None   # --select FILE: exactly these ids
    for sid in (pick if pick is not None else bench_ids(list(rows.values()), a.n) if split == "train" else list(rows)):
        r = rows[sid]
        jobs.append((f"{sid}#final", r["audio"], r.get("audio_text", "")))
        for i, h in enumerate(r["history"]):
            if h["role"] == "user":
                jobs.append((f"{sid}#h{i}", h["audio"], h.get("audio_text", "")))

    def load(rel):
        w = wave.open(os.path.join(a.data, split, rel))
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768

    proc = AutoProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
    audio = {k: load(p) for k, p, _ in jobs}
    gen_kw = {"language": a.language, "task": "transcribe"} if getattr(a, "language", None) else {}
    jobs.sort(key=lambda j: len(audio[j[0]]))
    out, t0 = {}, time.time()
    nb, alts = getattr(a, "nbest", 0) or 0, {}
    for b in range(0, len(jobs), a.batch):
        chunk = jobs[b:b + a.batch]
        feats = proc([audio[k] for k, _, _ in chunk], sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            ids = model.generate(feats.cuda().half(), max_new_tokens=getattr(a, "max_new", 160), num_beams=1, do_sample=False, **gen_kw)
        for (k, _, _), txt in zip(chunk, proc.batch_decode(ids, skip_special_tokens=True)):
            out[k] = txt.strip()
        if nb > 1:  # a beam search next to the greedy pass: its hypotheses that differ in words from the greedy text and from each other
            beams = max(5, nb)
            with torch.no_grad():
                ids = model.generate(feats.cuda().half(), max_new_tokens=getattr(a, "max_new", 160), num_beams=beams, num_return_sequences=nb,
                                     do_sample=False, **gen_kw)
            hyps = proc.batch_decode(ids, skip_special_tokens=True)
            for j, (k, _, _) in enumerate(chunk):
                seen, keep = {tuple(_norm_words(out[k]))}, []
                for h in hyps[j * nb:(j + 1) * nb]:
                    key = tuple(_norm_words(h))
                    if key and key not in seen:
                        seen.add(key)
                        keep.append(h.strip())
                alts[k] = keep[:nb - 1]
        if b // a.batch % 10 == 0:
            print(f"[asr] {len(out)}/{len(jobs)} clips {time.time() - t0:.0f}s", flush=True)
    finals = [j for j in jobs if j[0].endswith("#final")]
    meta = {"model": a.model, "clips": len(jobs), "seconds": round(time.time() - t0, 1),
            "wer_final_raw": round(_wer([j[2] for j in finals], [out[j[0]] for j in finals]), 4) if split == "train" else None}
    print("[asr] done", json.dumps(meta), flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "text": out, **({"alts": alts} if nb > 1 else {})}, f, ensure_ascii=False, indent=1)


def read_ids(path):
    with open(path, encoding="utf-8") as f:
        return {l.strip() for l in f if l.strip()}


def make_episodes(a, rows, cat, ids):
    split = getattr(a, "split", "train")
    asr_file = json.load(open(a.asr, encoding="utf-8")) if a.mode == "asr" else None
    asr = asr_file["text"] if asr_file else None
    nbest = getattr(a, "nbest", 0) or 0  # --nbest K: up to K-1 other hypotheses of the final request (the "alts" of the ASR file) follow it
    all_alts = (asr_file.get("alts") or {}) if asr_file and nbest > 1 else {}
    if nbest > 1 and asr_file and not asr_file.get("alts"):
        raise SystemExit(f"--nbest {nbest}: {a.asr} has no \"alts\" (lifemate.py asr --nbest N writes them)")
    lang, k, bank, optf = getattr(a, "lang", "vi"), getattr(a, "shots", 0), None, None
    thr = getattr(a, "opt_filter", 0)
    if k or thr:
        train = rows if split == "train" else {r["id"]: r for r in load_rows(a.data)}  # the labels live in train only
        mode = getattr(a, "pool", "nobench")
        if split != "train" or mode == "all":  # real submission: learn from every labelled train row
            held = set()
        elif mode in ("loo", "unseen"):
            if mode == "unseen" and not getattr(a, "select", None):
                raise SystemExit("--pool unseen needs --select FILE")
            # scoring the --select ids: loo = every other train row (a sample never retrieves itself),
            held = set(FEWSHOT_IDS)  # unseen = also without the selected rows and the --exclude rows (e.g. rows whose history uses the new tools)
            if mode == "unseen":
                held |= read_ids(a.select) | (read_ids(a.exclude) if getattr(a, "exclude", None) else set())
        else:  # benchmarking on train: never learn from the benchmark ids
            held = set(bench_ids(list(rows.values()), BENCH_N)) | set(FEWSHOT_IDS)
        pool = [r for r in train.values() if r["id"] not in held and not r.get("src")]  # synthetic rows (tools/synth_build.py) are never examples
        if k:
            if not lang.startswith("en"):
                raise SystemExit("--shots needs an English --lang (the examples block is English)")
            bank = ShotBank(pool)
        if thr:
            optf = OptFilter(pool, cat, thr)
        known = {c["name"].split(".")[0] for r in pool for c in r["label"]["tool_calls"]}  # apps with at least one labelled call in the pool (--recheck_new)
    turns = getattr(a, "shot_format", "arrows") == "turns"
    if turns:
        if not bank:
            raise SystemExit("--shot_format turns needs --shots K")
        with open(a.shot_cache, encoding="utf-8") as f:
            cache = json.load(f)
    eps = []
    for sid in ids:
        r = rows[sid]
        if asr is None:
            final = r["audio_text"]
            hist = {i: h.get("audio_text", "") for i, h in enumerate(r["history"]) if h["role"] == "user"}
        else:
            final = asr[f"{sid}#final"]
            hist = {i: asr.get(f"{sid}#h{i}", "") for i, h in enumerate(r["history"]) if h["role"] == "user"}
        shots = bank.top_k(r, final, k) if bank else None
        rn = None
        if getattr(a, "rename", 0):  # same new names for every part of this sample's prompt, different ones per sample
            rn = tool_rename.Renamer(tool_rename.make_map(cat, f"{a.rename}:{sid}", a.rename_frac, a.rename_verb_p))
        eps.append(Episode(r, a.data, cat, final, hist, lang, shots, optf, split, getattr(a, "guards", False), getattr(a, "rules", False),
                           getattr(a, "offset_hint", False), shot_turns(shots, cache) if turns and shots else None, rn,
                           getattr(a, "recheck", False) or (getattr(a, "recheck_new", False) and bool(k or thr)
                                                            and any(t.split(".")[0] not in known for t in _installed(r) - {"sys.ask_missing_info"})),
                           getattr(a, "timeguard", False), getattr(a, "moneyguard", False),
                           all_alts.get(f"{sid}#final", [])[:nbest - 1] if nbest > 1 else None))
        eps[-1].nudge_on = not getattr(a, "no_nudge", False)
        eps[-1].opt_keep_said = getattr(a, "opt_keep_said", False)
        eps[-1].name_hint = getattr(a, "name_hint", False)
    return eps


def write_preds(eps, path):
    with open(path, "w", encoding="utf-8") as f:
        for e in eps:
            f.write(json.dumps({"id": e.item["id"], "tool_calls": e.env.get_tool_calls(), "state_hash": e.env.get_state_hash(),
                                "steps": e.steps, "rejected": e.rejected, "dupes": e.dupes, "prompt_tokens": e.prompt_tokens,
                                "gen_tokens": e.gen_tokens, "truncated": e.truncated, "opt_dropped": e.dropped,
                                "nudged": e.nudged, "stalled_out": e.stalled_out, "blocked": e.blocked,
                                "rechecked": e.rechecked, "time_fixed": e.time_fixed, "money_fixed": getattr(e, "money_fixed", []), "name_hinted": getattr(e, "name_hinted", 0), "hidden_calls": e.rn.hidden if e.rn else 0,
                                "transcript": e.transcript, "raw": e.raw}, ensure_ascii=False) + "\n")


class APIBackend:
    """Reference measurement with an external LLM API (an OpenAI-compatible /chat/completions endpoint) on dev and unseen_apps ONLY.

    Never public_test or private_test: cmd_llm refuses any id that is not a train id (competition rules 5.2: no external service on them).
    The chat and the tool list of an episode go out as they are, with the dots of tool names written as "__" (providers reject dots); the
    reply's tool_calls come back as <tool_call>{json}</tool_call> text, so the agent loop (optional-argument filter, guards, rules, ToolEnv)
    is the one our own models run in. The key is read from an environment variable, never from the command line."""

    def __init__(self, base_url, model, key_env, max_new=384, concurrency=8, timeout=300, temperature=0.0, max_input_tokens=0, template_kwargs=None):
        import threading
        key = os.environ.get(key_env or "")
        if not key:
            raise SystemExit(f"no API key: export the environment variable {key_env} in the shell (do not put a key on the command line)")
        if not model:
            raise SystemExit("--api_model is required with --backend api")
        self.url, self.model, self.key, self.timeout = base_url.rstrip("/"), model, key, timeout
        self.max_new, self.concurrency, self.temperature, self.max_in = max_new, concurrency, temperature, max_input_tokens
        self.max_key, self.send_temp = "max_tokens", True
        self.tkw = template_kwargs or {}  # sent as chat_template_kwargs (vLLM's OpenAI server reads it, e.g. Gemma 4 / Qwen enable_thinking); only when given
        self.calls = self.errors = self.in_tokens = self.out_tokens = self.raw_tool_text = 0
        self.lock = threading.Lock()
        self._ids = 0

    @staticmethod
    def enc(name):
        return name.replace(".", "__")

    @staticmethod
    def dec(name):
        return name.replace("__", ".")

    def wire(self, msgs):
        """Our chat as the API wants it: tool calls get ids, every tool message answers one of them."""
        out, pending = [], []

        def close():
            while pending:
                out.append({"role": "tool", "tool_call_id": pending.pop(0), "content": "(no result)"})

        for m in msgs:
            if m["role"] == "tool":
                if pending:
                    out.append({"role": "tool", "tool_call_id": pending.pop(0), "content": m["content"]})
                else:  # an extra note (a malformed call): not an answer to any call
                    out.append({"role": "user", "content": "[tool note] " + m["content"]})
                continue
            close()
            if m["role"] == "assistant" and m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    with self.lock:
                        self._ids += 1
                        cid = f"call_{self._ids}"
                    f = c["function"]
                    args = f["arguments"] if isinstance(f["arguments"], str) else json.dumps(f["arguments"], ensure_ascii=False)
                    calls.append({"id": cid, "type": "function", "function": {"name": self.enc(f["name"]), "arguments": args}})
                    pending.append(cid)
                out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": calls})
            else:
                out.append({"role": m["role"], "content": m.get("content") or ""})
        close()
        return out

    def _post(self, body):
        import urllib.error
        import urllib.request
        data = json.dumps(body).encode()
        req = urllib.request.Request(self.url + "/chat/completions", data=data, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.key})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def _one(self, e):
        import urllib.error
        msgs, tools = e.view()
        body = {"model": self.model, "messages": self.wire(msgs), "tool_choice": "auto",
                "tools": [{"type": "function", "function": {**t["function"], "name": self.enc(t["function"]["name"])}} for t in tools]}
        if self.tkw:
            body["chat_template_kwargs"] = self.tkw
        for attempt in range(6):
            for k in ("max_tokens", "max_completion_tokens"):
                body.pop(k, None)
            body[self.max_key] = self.max_new
            if self.send_temp:
                body["temperature"] = self.temperature
            else:
                body.pop("temperature", None)
            try:
                r = self._post(body)
                break
            except urllib.error.HTTPError as err:
                detail = err.read().decode(errors="replace")[:600]
                if err.code == 400 and "max_tokens" in body and "max_completion_tokens" in detail:  # decided by this request, not by a flag another thread may have flipped
                    self.max_key = "max_completion_tokens"; continue
                if err.code == 400 and "temperature" in body and "temperature" in detail:
                    self.send_temp = False; continue
                if err.code in (408, 409, 429, 500, 502, 503, 504) and attempt < 5:
                    time.sleep(min(60, 2 ** attempt * (3 if err.code == 429 else 1)))
                    continue
                with self.lock:
                    self.errors += 1
                print(f"API error {err.code} for {e.item['id']}: {detail[:300]}; the sample stops here", flush=True)
                return ""
            except Exception as err:  # network trouble: wait and try again
                if attempt == 5:
                    with self.lock:
                        self.errors += 1
                    print(f"API request failed for {e.item['id']}: {err}; the sample stops here", flush=True)
                    return ""
                time.sleep(2 ** attempt)
        use = r.get("usage") or {}
        with self.lock:
            self.calls += 1
            self.in_tokens += use.get("prompt_tokens", 0)
            self.out_tokens += use.get("completion_tokens", 0)
        e.prompt_tokens = max(e.prompt_tokens, use.get("prompt_tokens", 0))
        e.gen_tokens += use.get("completion_tokens", 0)
        choice = (r.get("choices") or [{}])[0]
        e.truncated += choice.get("finish_reason") == "length"
        m = choice.get("message") or {}
        text = m.get("content") or ""
        if "<|tool_call>" in text or "<tool_call|>" in text:  # the server's tool parser left a native call in the text (a parser bug): it is not counted as a call
            with self.lock:
                self.raw_tool_text += 1
                if self.raw_tool_text <= 3:
                    print(f"WARNING {e.item['id']}: a tool call came back as text, not parsed by the server: {text[:200]!r}", flush=True)
        back = {self.enc(t["function"]["name"]): t["function"]["name"] for t in tools}
        for tc in m.get("tool_calls") or []:
            f = tc.get("function") or {}
            try:
                args = json.loads(f.get("arguments") or "{}")
            except ValueError:
                args = f.get("arguments")  # reaches parse_calls as a bad call
            if isinstance(args, dict):  # a tool name inside the arguments (sys.ask_missing_info.tool_name) comes back in the "__" spelling the model saw
                args = {k: back.get(v, v) if isinstance(v, str) else v for k, v in args.items()}
            text += "\n<tool_call>\n" + json.dumps({"name": self.dec(f.get("name", "")), "arguments": args}, ensure_ascii=False) + "\n</tool_call>"
        return text.strip()

    def generate(self, eps):
        if self.max_in and self.in_tokens >= self.max_in:
            raise SystemExit(f"stopped: {self.in_tokens:,} input tokens sent, the cap --api_max_input_tokens is {self.max_in:,}")
        from concurrent.futures import ThreadPoolExecutor
        n, done, t0 = len(eps), [0], time.time()
        import threading
        print(f"  [api] sending {n} prompts, {max(1, min(self.concurrency, n))} at a time", flush=True)
        stop = threading.Event()

        def beat():  # a line every 15 s even when nothing came back, so a stuck server shows
            while not stop.wait(15):
                print(f"  [api] this step: {done[0]}/{n} answered, {time.time() - t0:.0f}s", flush=True)

        def work(e):
            out = self._one(e)
            with self.lock:
                done[0] += 1
            return out

        threading.Thread(target=beat, daemon=True).start()
        try:
            with ThreadPoolExecutor(max_workers=max(1, min(self.concurrency, n))) as ex:
                outs = list(ex.map(work, eps))
        finally:
            stop.set()
        print(f"  [api] this step: {n}/{n} answered, {time.time() - t0:.0f}s", flush=True)
        print(f"  [api] {self.calls} calls, {self.errors} errors, {self.in_tokens:,} input and {self.out_tokens:,} output tokens so far"
              + (f", {self.raw_tool_text} answers with an unparsed tool call in the text" if self.raw_tool_text else ""), flush=True)
        return outs


COMPLETE_FORMAT = """# How to answer
You are the assistant in the conversation below. Write ONLY your next assistant message.
- To call tools, write one line per call, exactly: <tool_call>{"name": "<tool name>", "arguments": {<arguments as JSON>}}</tool_call>
  Use only the tools listed above, with their exact names and parameter names. Several independent calls may go in one message.
  After your calls you will see their results and be asked for your next message.
- When the request is fully handled, or no tool can do it, write one short plain-text sentence with no tool call. That ends the turn.
- Write only YOUR message: never write a [tool result], [user] or [assistant] line yourself; the real results come back after your calls.
- Do only what the user asked. No extra actions they did not ask for (notes, tasks, reminders, savings, acknowledging alerts, a schedule
  time on an immediate booking). Never guess an id: take it from a tool result, and call the list or search tool first if you have none.
- No explanation, no markdown, no code fences around the calls."""
_NEXT_TURN = re.compile(r"\[(?:tool result|user|assistant)\]")


class CompleteBackend(APIBackend):
    """A text-only completion endpoint (POST {url}/llm/complete with {"provider", "prompt", "task"}, answer {"err", "mess", "data": {"text",
    "usage"}}): the chat, the tool list and the answer format go out as one plain-text prompt, and <tool_call>{json}</tool_call> lines come
    back, which parse_calls reads. The same refusal of the test splits as APIBackend (cmd_llm). Several URLs: requests rotate over them, and
    a failed request is retried on the next one. --api_render qwen sends the Qwen3.5 chat template text instead (what our own model reads)."""

    def __init__(self, urls, provider, task, render="plain", tokenizer=None, concurrency=8, timeout=120, max_input_tokens=0, template_kwargs=None):
        import itertools
        import threading
        self.urls = [u.strip().rstrip("/") for u in urls.split(",") if u.strip()]
        if not self.urls:
            raise SystemExit("--complete_urls is empty")
        self.provider, self.task, self.render_mode, self.timeout = provider, task, render, timeout
        self.concurrency, self.max_in = concurrency, max_input_tokens
        self.calls = self.errors = self.in_tokens = self.out_tokens = 0
        self.cost, self.overrun = 0.0, 0
        import urllib.request  # a direct connection: the endpoint is internal, and urllib (unlike curl) ignores a CIDR no_proxy and would
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # send it through http_proxy; COMPLETE_USE_PROXY=1 keeps the env
        if os.environ.get("COMPLETE_USE_PROXY") == "1":
            self.opener = urllib.request.build_opener()
        self.lock, self.rr = threading.Lock(), itertools.count()
        if render == "qwen":
            from transformers import AutoTokenizer
            name = tokenizer or os.environ.get("TOKENIZER", "Qwen/Qwen3.5-4B")
            try:
                self.tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
            except Exception:
                self.tok = AutoTokenizer.from_pretrained(name)
            self.tkw = template_kwargs or {}

    @staticmethod
    def plain(msgs, tools):
        out = [msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else "", "", "# Tools (JSON schemas)"]
        out += [json.dumps(t["function"], ensure_ascii=False) for t in tools]
        out += ["", COMPLETE_FORMAT, "", "# Conversation"]
        for m in msgs[1:] if msgs and msgs[0]["role"] == "system" else msgs:
            if m["role"] == "tool":
                out.append("[tool result] " + m["content"])
                continue
            line = f"[{m['role']}] {m.get('content') or ''}".rstrip()
            for c in m.get("tool_calls") or []:
                f = c["function"]
                args = f["arguments"] if isinstance(f["arguments"], dict) else json.loads(f["arguments"] or "{}")
                line += "\n<tool_call>" + json.dumps({"name": f["name"], "arguments": args}, ensure_ascii=False) + "</tool_call>"
            out.append(line)
        out += ["", "[assistant] (your next message)"]
        return "\n".join(out)

    def prompt(self, e):
        msgs, tools = e.view()
        if self.render_mode == "qwen":
            return self.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False, **self.tkw)
        return self.plain(msgs, tools)

    def _post(self, url, body):
        import urllib.request
        req = urllib.request.Request(url + "/llm/complete", data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
        with self.opener.open(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def _one(self, e):
        prompt = self.prompt(e)
        body = {"provider": self.provider, "prompt": prompt, "task": self.task}
        err = None
        for attempt in range(6):
            url = self.urls[next(self.rr) % len(self.urls)]
            try:
                r = self._post(url, body)
                if r.get("err", 0) == 0 and isinstance(r.get("data"), dict):
                    break
                err = f"err {r.get('err')}: {str(r.get('mess'))[:300]}"
            except Exception as x:  # network trouble or a busy server: wait and try again, on the next URL
                err = f"{url}: {x}"
            print(f"  [complete] {e.item['id']} attempt {attempt + 1} failed ({str(err)[:160]})", flush=True)
            if attempt == 5:
                with self.lock:
                    self.errors += 1
                print(f"request failed for {e.item['id']}: {err}; the sample stops here", flush=True)
                return ""
            time.sleep(min(30, 2 ** attempt))
        d = r["data"]
        use = d.get("usage") or {}
        with self.lock:
            self.calls += 1
            self.in_tokens += use.get("inputTokenCount", 0) or 0
            self.out_tokens += use.get("outputTokenCount", 0) or 0
            try:
                self.cost += float(use.get("estimatedCost") or 0)
            except ValueError:
                pass
        e.prompt_tokens = max(e.prompt_tokens, use.get("inputTokenCount", 0) or 0)
        e.gen_tokens += use.get("outputTokenCount", 0) or 0
        text, cut = strip_think(d.get("text") or "", prompt.rstrip().endswith("<think>"))  # a reasoning model: keep what follows </think>
        e.truncated += cut
        text = re.sub(r"^```\w*\s*|\s*```$", "", text.strip())  # a fenced answer despite the instructions
        if text.startswith("[assistant]"):
            text = text[len("[assistant]"):].strip()
        cut = _NEXT_TURN.search(text)  # the model went on to write the tool results (made up) and its next turns: keep its own message only
        if cut:
            with self.lock:
                self.overrun += 1
            text = text[:cut.start()].strip()
        return text

    def generate(self, eps):
        outs = super().generate(eps)
        print(f"  [complete] estimated cost so far {self.cost:.4f}; {self.overrun} answers cut where the model wrote the next turn itself", flush=True)
        return outs


def api_dry_run(a, eps):
    """--dry_run with --backend api: render the prompts, count tokens, say what would leave the machine; nothing is sent."""
    from transformers import AutoTokenizer
    name = a.tokenizer or os.environ.get("TOKENIZER", "Qwen/Qwen3.5-4B")
    try:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(name)
    tkw = json.loads(getattr(a, "template_kwargs", None) or "{}")
    lens = []
    for e in eps:
        msgs, tools = e.view()
        lens.append(len(tok(tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False, **tkw), add_special_tokens=False).input_ids))
    lens.sort()
    n, mean = len(lens), sum(lens) / len(lens)
    steps = 3.4  # mean steps per sample in our own runs
    print(f"[dry run] {n} samples, first prompt {mean:,.0f} tokens on average (p90 {lens[int(.9 * n)]:,}, max {lens[-1]:,}), Qwen tokenizer")
    print(f"[dry run] every step sends the whole chat again: about {n * steps * mean * 1.08 / 1e6:.1f} million input tokens and {n * 100 / 1e3:.0f} thousand output tokens "
          f"(estimate; the provider's tokenizer differs, and prompt caching, if it has it, lowers the billed input)")
    print("[dry run] what would be sent per request: the system prompt (rules, date table, the tool schemas of the installed apps, "
          f"{'the retrieved train examples with their gold calls, ' if getattr(a, 'shots', 0) else ''}the user's profile and location), the chat history with its tool "
          "results, and the request text. All of it is competition train data. Nothing was sent.")


def cmd_llm(a):
    split = getattr(a, "split", "train")
    rows = {r["id"]: r for r in load_rows(a.data, split)}
    cat = load_catalog(a.data, split)
    ids = bench_ids(list(rows.values()), a.n) if split == "train" else list(rows)  # a test split is run in full
    if getattr(a, "select", None):  # an explicit id list taken from the whole train split, not only from the random benchmark sample
        with open(a.select, encoding="utf-8") as f:
            ids = [i for i in (l.strip() for l in f) if i in rows]
    if getattr(a, "ids", None):  # only these benchmark ids (one per line)
        keep = {l.strip() for l in open(a.ids, encoding="utf-8") if l.strip()}
        ids = [i for i in ids if i in keep]
    if getattr(a, "limit", 0):  # first K of the random benchmark ids (still a random sample)
        ids = ids[:a.limit]
    shard = getattr(a, "shard", None)
    if shard:  # "i/k": this process runs every k-th sample starting at i (one shard per GPU), scored after merging
        i, k = map(int, shard.split("/"))
        ids = ids[i::k]
    use_api = getattr(a, "backend", "hf") in ("api", "complete") and a.model not in ("oracle", "empty")
    if use_api:  # an external service is allowed for development data and reference runs, never on the test splits (rules 5.2)
        if split != "train" or any(not i.startswith("train_") for i in ids):
            raise SystemExit("refused: an external API is never run on public_test or private_test (competition rules 5.2); use dev and unseen_apps")
        if getattr(a, "asr", None) and "pub" in os.path.basename(a.asr).lower():
            raise SystemExit("refused: --asr points at the public_test transcripts; an external API is never run on them")
        if getattr(a, "dry_run", False):
            eps = make_episodes(a, rows, cat, ids)
            if a.backend == "complete" and a.api_render == "plain":  # what one request carries, to read before anything is sent
                ex = a.out.replace(".jsonl", "") + "_prompt_example.txt"
                os.makedirs(os.path.dirname(ex) or ".", exist_ok=True)
                with open(ex, "w", encoding="utf-8") as f:
                    f.write(CompleteBackend.plain(*eps[0].view()))
                lens = sorted(len(CompleteBackend.plain(*e.view())) for e in eps)
                print(f"[dry run] plain prompt {sum(lens) / len(lens):,.0f} characters on average (max {lens[-1]:,}); the first one is in {ex}")
            return api_dry_run(a, eps)
    backend = {"oracle": OracleBackend, "empty": EmptyBackend}.get(a.model)
    tkw = json.loads(getattr(a, "template_kwargs", None) or "{}")
    if backend:
        backend = backend()
    elif use_api and a.backend == "complete":
        backend = CompleteBackend(a.complete_urls, a.complete_provider, a.complete_task, a.api_render, a.tokenizer, a.api_concurrency,
                                  timeout=a.api_timeout, max_input_tokens=a.api_max_input_tokens, template_kwargs=tkw)
    elif use_api:
        backend = APIBackend(a.api_base_url, a.api_model, a.api_key_env, getattr(a, "max_new", 384), a.api_concurrency, temperature=a.api_temperature,
                             max_input_tokens=a.api_max_input_tokens, template_kwargs=tkw)
    elif getattr(a, "backend", "hf") == "vllm":
        backend = VLLMBackend(a.vllm_url, a.vllm_model or a.model, a.tokenizer or a.model, getattr(a, "max_new", 384), tkw, a.concurrency,
                              temperature=getattr(a, "temperature", 0.0), sample_seed=getattr(a, "sample_seed", 0))
    else:
        backend = HFBackend(a.model, getattr(a, "max_new", 384), getattr(a, "dtype", "float16"), tkw)
    eps = make_episodes(a, rows, cat, ids)
    print(f"[{a.mode}] {len(eps)} samples ready, starting", flush=True)
    t0 = time.time()
    try:
        run_agent(eps, backend, a.mode)
    finally:  # keep whatever finished if the run dies part-way
        write_preds(eps, a.out)
    total = time.time() - t0
    lat = []
    for sid in ids[:a.latency_n]:  # one sample at a time, as the 30 s/sample rule sees it
        (e,) = make_episodes(a, rows, cat, [sid])
        t = time.time()
        while not e.done:
            e.step(backend.generate([e])[0])
        lat.append(round(time.time() - t, 2))
    if shard:
        print(f"[{a.mode}] shard {shard} done: {len(eps)} samples, {total:.1f}s", flush=True)
        return
    if split != "train":  # no labels to score against: the file goes to `submission`
        print(f"[{a.mode}] {split}: {len(eps)} samples in {total:.1f}s, predictions in {a.out}", flush=True)
        return
    rep = score_file(a.data, a.out, a.out.replace(".jsonl", "_scores.json"))
    rep["llm_seconds_total_batched"] = round(total, 1)
    rep["latency_bs1_seconds"] = lat
    print(f"[{a.mode}] REPORT " + json.dumps(rep, ensure_ascii=False), flush=True)
    with open(a.out.replace(".jsonl", "_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)


def cmd_shotcache(a):
    """Replay the gold calls of every train row through its own ToolEnv and keep the results: the tool results that a turn-format example
    shows. Runs in a train-only process (a process can import only one split's zaic_tools); the llm commands read the file."""
    out = {}
    for r in load_rows(a.data, "train"):
        env = tool_env(a.data, r["id"], "train")
        out[r["id"]] = [env.call(c["name"], c.get("arguments") or {}) for c in r["label"]["tool_calls"]]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"[shotcache] {len(out)} rows, {sum(len(v) for v in out.values())} results -> {a.out}", flush=True)


class ReplayBackend:
    """Feeds the recorded model outputs of an earlier run back to the episodes. Greedy decoding makes a run a pure function of the chat,
    so an episode in which no rule changed anything must end exactly as recorded, and only the changed ones need the GPU again."""

    def __init__(self, recs):
        self.recs = recs

    def generate(self, eps):
        out = []
        for e in eps:
            raw = self.recs[e.item["id"]].get("raw") or []
            out.append(raw[e.steps] if e.steps < len(raw) else "")
        return out


def cmd_affected(a):
    """Replay the recorded outputs of --preds through the current code with --rules: ids whose chat the rules would change go to --out,
    and every other episode must reproduce its recorded calls exactly (reported as drift, must be 0)."""
    split = getattr(a, "split", "train")
    rows = {r["id"]: r for r in load_rows(a.data, split)}
    cat = load_catalog(a.data, split)
    recs = {}
    for p in a.preds:
        with open(p, encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                recs[r["id"]] = r
    a.rules = True
    ids = sorted(recs)
    eps = make_episodes(a, rows, cat, ids)
    run_agent(eps, ReplayBackend(recs), "replay")
    hit = [e.item["id"] for e in eps if e.changed]
    drift = [e.item["id"] for e in eps if not e.changed and e.env.get_tool_calls() != recs[e.item["id"]]["tool_calls"]]
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(hit) + "\n")
    print(f"[affected] {len(ids)} recorded, {len(hit)} changed by the rules, replay drift on unchanged episodes: {len(drift)} {drift[:10]}", flush=True)


def cmd_submission(a):
    """Merge prediction shards into submission.jsonl: exactly one {id, tool_calls, state_hash} line per sample of the split."""
    order = [r["id"] for r in load_rows(a.data, a.split)]
    got = {}
    for path in a.preds:
        for l in open(path, encoding="utf-8"):
            if l.strip():
                p = json.loads(l)
                if p["id"] in got:
                    raise SystemExit(f"duplicate id {p['id']} in {path}")
                got[p["id"]] = {"id": p["id"], "tool_calls": p["tool_calls"], "state_hash": p["state_hash"]}
    missing = [i for i in order if i not in got]
    extra = [i for i in got if i not in set(order)]
    if missing or extra:
        raise SystemExit(f"{len(missing)} samples missing (e.g. {missing[:3]}), {len(extra)} unknown ids (e.g. {extra[:3]})")
    with open(a.out, "w", encoding="utf-8") as f:
        for i in order:
            f.write(json.dumps(got[i], ensure_ascii=False) + "\n")
    n_empty = sum(not got[i]["tool_calls"] for i in order)
    print(f"{a.out}: {len(order)} lines, {n_empty} empty, {sum(len(got[i]['tool_calls']) for i in order)} calls", flush=True)


def cmd_score(a):
    print("REPORT " + json.dumps(score_file(a.data, a.preds, a.out), ensure_ascii=False), flush=True)


def cmd_selftest(a):
    for name in ("oracle", "empty"):
        ns = argparse.Namespace(data=a.data, n=a.n, mode="gold", asr=None, model=name, out=os.path.join(a.workdir, f"self_{name}.jsonl"),
                                latency_n=0, lang=a.lang, shots=a.shots, opt_filter=a.opt_filter)
        cmd_llm(ns)
    if a.render_model:  # check the chat template renders and how long prompts are (tokenizer only)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.render_model)
        rows = {r["id"]: r for r in load_rows(a.data)}
        cat = load_catalog(a.data)
        ids = bench_ids(list(rows.values()), a.n)
        ns = argparse.Namespace(data=a.data, mode="gold", asr=None, lang=a.lang, shots=a.shots)
        lens = []
        for e in make_episodes(ns, rows, cat, ids):
            txt = tok.apply_chat_template(e.msgs, tools=e.tools, add_generation_prompt=True, tokenize=False)
            lens.append(len(tok(txt, add_special_tokens=False).input_ids))
        lens.sort()
        print(f"prompt tokens at step 1: median {lens[len(lens) // 2]}, p95 {lens[int(.95 * len(lens))]}, max {lens[-1]}")
        print(txt[-1500:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("asr")
    s.add_argument("--data", required=True); s.add_argument("--n", type=int, default=300)
    s.add_argument("--model", default="vinai/PhoWhisper-medium"); s.add_argument("--batch", type=int, default=16)
    s.add_argument("--out", required=True)
    s.add_argument("--language", help="force the transcription language, e.g. vi (the default is Whisper's own detection)")
    s.add_argument("--split", default="train", choices=["train", "public_test", "private_test"])
    s.add_argument("--max_new", type=int, default=160)
    s.add_argument("--select", help="file with one sample id per line: transcribe only these (default: the benchmark ids)")
    s.add_argument("--nbest", type=int, default=0, help="also write \"alts\": up to N-1 other hypotheses per clip from a beam search (the text stays the greedy one)")
    s = sub.add_parser("llm")
    s.add_argument("--data", required=True); s.add_argument("--n", type=int, default=300)
    s.add_argument("--mode", choices=["gold", "asr"], required=True); s.add_argument("--asr")
    s.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    s.add_argument("--latency_n", type=int, default=0); s.add_argument("--out", required=True)
    s.add_argument("--lang", choices=sorted(TEXT), default="vi"); s.add_argument("--shard", help="i/k: run only ids[i::k]")
    s.add_argument("--shots", type=int, default=0, help="K retrieved similar train examples in the system prompt (BM25), 0 = off")
    s.add_argument("--max_new", type=int, default=384, help="generated tokens per step (reasoning models need thousands)")
    s.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    s.add_argument("--template_kwargs", help='JSON for apply_chat_template, e.g. {"enable_thinking": false} for Qwen3.5')
    s.add_argument("--limit", type=int, default=0, help="only the first K benchmark ids")
    s.add_argument("--ids", help="file with benchmark ids to keep, one per line")
    s.add_argument("--split", default="train", choices=["train", "public_test", "private_test"],
                   help="split to run; a test split is run in full, retrieval and filter statistics always come from train")
    s.add_argument("--opt_filter", type=float, default=0.0,
                   help="drop optional args that gold passes in fewer than THR of a tool's calls (e.g. 0.2); 0 = off")
    s.add_argument("--guards", action="store_true",
                   help="loop guards: send a plain-text question back once, tell the model which tools exist, hint on empty look-ups, "
                        "stop after two steps that only repeat or get rejected")
    s.add_argument("--pool", choices=["nobench", "all", "loo", "unseen"], default="nobench",
                   help="rows behind --shots/--opt_filter: nobench (train minus the 300 benchmark ids, for scoring on train) "
                        "or all (every train row, for public/private test runs; scoring the benchmark with it inflates the filter, "
                        "whose statistics would then include the scored rows); with --select: loo (every other train row, so the "
                        "tools of the selected rows are seen) or unseen (train without the selected rows, so their tools are new)")
    s.add_argument("--backend", choices=["hf", "vllm", "api", "complete"], default="hf", help="hf: load the model here; vllm: call a running vLLM server; "
                   "api: an external LLM API, reference runs on dev and unseen_apps only (--model api; refuses public_test); "
                   "complete: the same with a text-only /llm/complete endpoint (CompleteBackend)")
    s.add_argument("--vllm_url", default=os.environ.get("VLLM_URL", "http://127.0.0.1:8000/v1"))
    s.add_argument("--vllm_model", help="model name the vLLM server serves (default: --model)")
    s.add_argument("--tokenizer", help="where to load the tokenizer and chat template for --backend vllm (default: --model, from the HF cache)")
    s.add_argument("--concurrency", type=int, default=128, help="parallel requests to the vLLM server")
    s.add_argument("--api_base_url", default="https://api.openai.com/v1", help="--backend api: base URL of an OpenAI-compatible endpoint")
    s.add_argument("--api_model", help="--backend api: the provider's model name")
    s.add_argument("--api_key_env", default="OPENAI_API_KEY", help="--backend api: NAME of the environment variable holding the key (never the key itself)")
    s.add_argument("--api_concurrency", type=int, default=8, help="--backend api: parallel requests")
    s.add_argument("--api_max_input_tokens", type=int, default=0, help="--backend api: stop once this many input tokens were sent (0 = no cap)")
    s.add_argument("--api_temperature", type=float, default=0.0)
    s.add_argument("--dry_run", action="store_true", help="--backend api/complete: count tokens and say what would be sent; call nothing")
    s.add_argument("--complete_urls", default="http://10.30.22.49:24000,http://10.30.22.48:24000", help="--backend complete: base URLs, comma-separated (rotated)")
    s.add_argument("--complete_provider", default="HAYLM", help="--backend complete: the provider field of the request")
    s.add_argument("--api_timeout", type=int, default=120, help="--backend complete: seconds to wait for one answer before trying again")
    s.add_argument("--complete_task", default="dev-eval", help="--backend complete: the task field of the request (a label)")
    s.add_argument("--api_render", choices=["plain", "qwen"], default="plain",
                   help="--backend complete: plain (system prompt, tool schemas, answer format and the chat as text) or qwen (the Qwen3.5 chat template text)")
    s.add_argument("--shot_format", choices=["arrows", "turns"], default="arrows",
                   help="how the --shots examples are shown: arrows (compact lines inside the system prompt) or turns (real chat turns in the "
                        "model's tool format, with the real tool results; needs --shot_cache)")
    s.add_argument("--shot_cache", help="shotcache output: the tool results of every train row's gold calls")
    s.add_argument("--offset_hint", action="store_true",
                   help="with the request, spell out each 'before/after N minutes' phrase as a signed duration (measured: not a gain, see RESULTS.md)")
    s.add_argument("--no_nudge", action="store_true", help="with --guards: do not send a plain-text question back")
    s.add_argument("--nbest", type=int, default=0, help="with --mode asr: show up to K-1 other ASR hypotheses of the final request (the ASR file's \"alts\")")
    s.add_argument("--recheck_new", action="store_true", help="--recheck only for samples with an app installed that no example-pool row ever calls (a new app)")
    s.add_argument("--name_hint", action="store_true", help="after a read that lists named entries, a hint with the names that sound closest to "
                   "a capitalised word of the request (namehint.py; chat only)")
    s.add_argument("--opt_keep_said", action="store_true", help="with --opt_filter: keep a rare optional argument whose value the request says word for word")
    s.add_argument("--rules", action="store_true",
                   help="code-level rules: no query on contacts.search for a mail draft or after an "
                        "empty result, role words cut from contact queries, no date range on list_events unless the request has a date, "
                        "tool-specific hints for empty results, a tool is blocked after two empty answers")
    s.add_argument("--select", help="file with train ids to run, one per line (any train id, not limited to the benchmark sample)")
    s.add_argument("--exclude", help="--pool unseen: more train ids to keep out of the retrieval and filter pool, one per line")
    s.add_argument("--rename", type=int, default=0,
                   help="seed > 0: the model sees every app (and some tools) under another name, mapped back before the simulator; "
                        "a call to a hidden original name is rejected. Offline test of unfamiliar tool names (tool_rename.py)")
    s.add_argument("--rename_frac", type=float, default=1.0, help="with --rename: share of the apps that get a new name")
    s.add_argument("--rename_verb_p", type=float, default=0.5, help="with --rename: chance that the tool part changes too")
    s.add_argument("--recheck", action="store_true",
                   help="when the model answers without any tool call on the first step, ask it once to look at the tool list again")
    s.add_argument("--timeguard", action="store_true",
                   help="fix the time of a call when the request states one plainly and the model wrote another (timeguard.py); logged as time_fixed in the preds")
    s.add_argument("--temperature", type=float, default=0.0, help="vllm backend: sampling temperature (0 = greedy, the default); for voting runs")
    s.add_argument("--sample_seed", type=int, default=0, help="vllm backend with --temperature: seed of this run (each sample and step gets its own)")
    s.add_argument("--moneyguard", action="store_true",
                   help="pick the account / wallet of the money-fallback templates from the balances already read (moneyguard.py); logged as money_fixed")
    s = sub.add_parser("shotcache")
    s.add_argument("--data", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("affected")
    s.add_argument("--data", required=True); s.add_argument("--split", default="train", choices=["train", "public_test", "private_test"])
    s.add_argument("--preds", nargs="+", required=True); s.add_argument("--out", required=True)
    s.add_argument("--mode", choices=["gold", "asr"], required=True); s.add_argument("--asr")
    s.add_argument("--lang", choices=sorted(TEXT), default="vi"); s.add_argument("--shots", type=int, default=0)
    s.add_argument("--opt_filter", type=float, default=0.0); s.add_argument("--guards", action="store_true")
    s.add_argument("--pool", choices=["nobench", "all", "loo", "unseen"], default="nobench")
    s.add_argument("--offset_hint", action="store_true")
    s = sub.add_parser("submission")
    s.add_argument("--data", required=True); s.add_argument("--split", default="public_test")
    s.add_argument("--preds", nargs="+", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--data", required=True); s.add_argument("--preds", required=True); s.add_argument("--out")
    s = sub.add_parser("selftest")
    s.add_argument("--data", required=True); s.add_argument("--n", type=int, default=300)
    s.add_argument("--workdir", required=True); s.add_argument("--render_model")
    s.add_argument("--shots", type=int, default=0); s.add_argument("--lang", choices=sorted(TEXT), default="vi")
    s.add_argument("--opt_filter", type=float, default=0.0)
    a = ap.parse_args()
    {"asr": cmd_asr, "llm": cmd_llm, "score": cmd_score, "selftest": cmd_selftest, "submission": cmd_submission, "affected": cmd_affected, "shotcache": cmd_shotcache}[a.cmd](a)


if __name__ == "__main__":
    main()
