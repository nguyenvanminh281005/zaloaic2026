from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any, Dict, List

import jinja2
import jinja2.exceptions
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

from lifemate.agent.loop import AgentConfig, run_agent
from lifemate.data import DEFAULT_ROOT, gold_transcripts, load_catalog, load_samples, read_ids, tool_specs
from lifemate.tools.sandbox import open_env
from lifemate.agent.examples import ExampleBank
from lifemate.agent.backends import MockLLM, Prompt
from lifemate.agent.prompts import BLOCKED_SEARCH, DUPLICATE_ERROR, EMPTY_HINT, EMPTY_HINT_KEYWORD, EMPTY_HINT_PLACE, EMPTY_HINTS, INVALID_SUFFIX, NUDGE, UNAVAILABLE_HINT

START, END = "<!-- prompt-real:start -->", "<!-- prompt-real:end -->"
GENERATION = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Recorder(MockLLM):
    """MockLLM that keeps every prompt it is asked, so the real prompts of a run can be rendered afterwards."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.seen: List[Prompt] = []

    def generate(self, prompt: Prompt):
        self.seen.append(prompt)
        return super().generate(prompt)


def render(template: str, prompt: Prompt) -> str:
    """What transformers' apply_chat_template(messages, tools=tools, add_generation_prompt=True, enable_thinking=False) returns for Qwen3.5."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )

    def raise_exception(message: str) -> None:
        raise jinja2.exceptions.TemplateError(message)

    return env.from_string(template).render(messages=prompt.messages, tools=prompt.tools, add_generation_prompt=True, enable_thinking=False, raise_exception=raise_exception)


def shorten_tools(text: str, keep: int) -> str:
    """Keep the first `keep` tool lines between <tools> and </tools>, say how many more there are."""
    head, rest = text.split("<tools>", 1)
    body, tail = rest.split("</tools>", 1)
    lines = [l for l in body.split("\n") if l]
    more = len(lines) - keep
    shown = "\n".join(lines[:keep]) + (f"\n… ({more} tool nữa, mỗi tool một dòng JSON cùng dạng)" if more > 0 else "")
    return head + "<tools>\n" + shown + "\n</tools>" + tail


def pre(text: str) -> str:
    return f"<pre>{html.escape(text)}</pre>"


def fragment(sample_id: str, template: str, root: Path) -> str:
    samples = {s["id"]: s for s in load_samples(root, "train")}
    sample = samples[sample_id]
    specs = tool_specs(load_catalog(root, "train"))
    gold = gold_transcripts(list(samples.values()))
    bank = ExampleBank(load_samples(root, "train", [i for i in read_ids("splits/train_fit.txt") if i != sample_id]))
    llm = Recorder.from_samples([sample], 1)
    env = open_env(root, "train", sample_id)
    run_agent(sample, llm, env, specs, gold, AgentConfig(), bank=bank)
    first, second = render(template, llm.seen[0]), render(template, llm.seen[1])
    assert first.endswith(GENERATION) and second.startswith(first[: -len(GENERATION)]), "step 2 must extend the step 1 prompt"
    delta = second[len(first) - len(GENERATION):]
    n_tools = len(llm.seen[0].tools)
    out = [START]
    out.append(f"<h3>2.1 Prompt nguyên văn cho một mẫu thật ({html.escape(sample_id)})</h3>")
    out.append(
        f'<p class="lead">Câu cần xử lý: <b>"{html.escape(sample["audio_text"])}"</b>. Chuỗi dưới đây dựng bằng chính code của repo (<code>lifemate/agent/loop.py</code>, <code>lifemate/agent/prompts.py</code>, '
        "<code>lifemate/agent/dates.py</code>, <code>lifemate/agent/specs.py</code>) rồi đưa qua chat template của Qwen3.5-4B (<code>enable_thinking=false</code>), tức đúng chuỗi mà model nhận ở bước 1. "
        f"Mẫu này có {n_tools} tool đã cài; ở đây chỉ in 3 tool đầu, bản đầy đủ nằm trong phần gập bên dưới. Dựng lại bằng <code>scripts/render_prompt.py</code>.</p>"
    )
    out.append(
        '<p class="small"><b>Lưu ý:</b> mọi điểm benchmark và public đo bằng pipeline Kaggle (<code>baseline/lifemate.py</code>). Nó dùng cùng system prompt, ví dụ truy hồi và bảng ngày, '
        'nhưng phần mô tả tool khác một chút: không có câu "Trả về: ..." ở cuối mô tả (62 trên 122 tool public có trường <code>returns</code>), và giữ nguyên các khóa còn lại của schema. '
        "Prompt dưới đây là bản của <code>src/</code>, bản sẽ chạy trong Docker.</p>"
    )
    out.append("<ol class=\"tight\"><li><b>Khối <code>&lt;tools&gt;</code></b> do template Qwen sinh ra từ tham số <code>tools=</code>, kèm định dạng gọi tool <code>&lt;tool_call&gt;&lt;function=…&gt;</code>.</li>"
               "<li><b>System prompt của hệ thống</b>: INTRO, CONTEXT (giờ, bảng ngày 23 dòng, hồ sơ), 8 luật, 5 ví dụ cố định, 3 ví dụ truy hồi BM25.</li>"
               "<li><b>History</b>: lượt user, lời gọi tool của assistant, kết quả tool, câu trả lời.</li>"
               "<li><b>Câu cuối</b> của user (transcript) cộng gợi ý ngày nếu có cụm ngày.</li>"
               "<li><b>Lời mở đầu lượt assistant</b> với suy nghĩ rỗng (<code>&lt;think&gt;\\n\\n&lt;/think&gt;</code>).</li></ol>")
    out.append('<details class="twin" open><summary>Prompt bước 1 (rút gọn khối tool)</summary>' + pre(shorten_tools(first, 3)) + "</details>")
    out.append(f'<details class="twin"><summary>Prompt bước 1, đầy đủ {n_tools} tool ({len(first):,} ký tự)</summary>' + pre(first) + "</details>")
    out.append('<details class="twin"><summary>Bước 2: phần được thêm vào sau khi model gọi tool (lời gọi của model rồi kết quả tool)</summary>'
               "<p class=\"small\">Toàn bộ prompt bước 1 được giữ nguyên (prefix caching của vLLM tận dụng điều này), phần dưới đây nối thêm vào cuối, trước lời mở đầu lượt assistant mới.</p>"
               + pre(delta) + "</details>")
    rows = [
        ("NUDGE", NUDGE, "model trả lời chữ có dấu hỏi thay vì gọi <code>sys.ask_missing_info</code>; gửi lại đúng một lần như tin nhắn user"),
        ("EMPTY_HINT", EMPTY_HINT, "kết quả tra cứu rỗng (tool không có gợi ý riêng); nằm trong trường <code>hint</code> của kết quả gửi cho model, không vào log"),
        ("EMPTY_HINTS['contacts.search']", EMPTY_HINTS["contacts.search"], "danh bạ rỗng"),
        ("EMPTY_HINTS['stocks.get_quote']", EMPTY_HINTS["stocks.get_quote"], "mã cổ phiếu không có"),
        ("EMPTY_HINTS['event_tickets.search']", EMPTY_HINTS["event_tickets.search"], "tìm sự kiện rỗng"),
        ("EMPTY_HINT_KEYWORD", EMPTY_HINT_KEYWORD, "grocery.search, recipes.search, ecommerce.search rỗng"),
        ("EMPTY_HINT_PLACE", EMPTY_HINT_PLACE, "tra cứu địa điểm rỗng (xe buýt, vé tàu xe, chuyến bay, bản đồ, bãi đỗ)"),
        ("BLOCKED_SEARCH", BLOCKED_SEARCH, "lời gọi thứ ba tới một tool đã trả rỗng hai lần; lời gọi không được chạy"),
        ("UNAVAILABLE_HINT", UNAVAILABLE_HINT, "gọi tool không thuộc app đã cài; kèm danh sách <code>available_tools</code>"),
        ("DUPLICATE_ERROR", DUPLICATE_ERROR, "lặp lại đúng một lời gọi đã chạy"),
        ("INVALID_SUFFIX", INVALID_SUFFIX, "nối vào lỗi schema của <code>env.validate</code>; lời gọi bị từ chối không chạy"),
    ]
    body = "".join(f"<tr><td><code>{html.escape(k)}</code></td><td>{html.escape(v)}</td><td>{w}</td></tr>" for k, v, w in rows)
    out.append('<details class="twin"><summary>Thông điệp guard và gợi ý (nguyên văn trong <code>lifemate/agent/prompts.py</code>)</summary>'
               f"<div class=\"tblwrap\"><table class=\"tbl\"><thead><tr><th>Tên</th><th>Nội dung</th><th>Khi nào</th></tr></thead><tbody>{body}</tbody></table></div></details>")
    out.append(END)
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the real prompt of one train sample into docs/report.html")
    parser.add_argument("--id", default="train_0070")
    parser.add_argument("--template", type=Path, required=True, help="chat_template.jinja of Qwen/Qwen3.5-4B")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--report", type=Path, default=Path("docs/report.html"))
    args = parser.parse_args()
    text = fragment(args.id, args.template.read_text(encoding="utf-8"), args.root)
    page = args.report.read_text(encoding="utf-8")
    if START in page:
        head, rest = page.split(START, 1)
        page = head + text + rest.split(END, 1)[1]
    else:
        marker = '<section id="prompt">'
        start = page.index(marker)
        end = page.index("</section>", start)
        page = page[:end] + text + "\n" + page[end:]
    args.report.write_text(page, encoding="utf-8")
    print(f"wrote {len(text):,} characters into {args.report}")


if __name__ == "__main__":
    main()
