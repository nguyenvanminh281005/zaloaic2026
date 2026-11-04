"""Create a reviewable inventory of the reported regressions, without running an LLM.

Question IDs and gold answers live only in this audit/test layer. This report is NOT
an evaluation result: use eval_hard.py with the generated IDs to measure the model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


FIXES = {
    "time_price": "planner: quý; find_value_changes: mốc đổi giá; pct_change(sau,trước), N ngày gồm ngày tăng",
    "status": "planner: bỏ toàn đơn huỷ/trả cho bán hàng; giữ luật riêng của giá/công nợ/tỉ lệ huỷ",
    "units": "aggregate từng dòng; check_unit; đơn vị cơ bản theo danh mục; floordiv/mod cho chẵn/lẻ",
    "missing": "check_value_exists/check_unit + schema/README; thiếu thuộc tính => unanswerable, không dùng proxy",
    "debt": "attach_sum/LEFT JOIN khoản trả đã tổng hợp theo đơn; tổng sau giảm − đã trả, chỉ phần dương; ngày trả > ngày mua",
    "inventory": "latest_rows sau lọc ngày; tồn cuối × giá vốn cơ bản; tồn lô = nhập − bán + trả; hạn dùng và giá nhập lô",
    "threshold": "between gồm hai đầu; nhóm trước, lọc tổng/count_distinct sau, đếm nhóm; repair_count_groups",
    "shares": "tử số lọc đúng nhóm/kênh/mặt hàng; mẫu số cả shop cùng kỳ; nhóm khách từ danh mục khách",
    "shape": "list theo thứ tự nhiều yêu cầu/tháng/kênh; top K; không cộng gộp các số được hỏi riêng",
    "profit": "lời gộp = lãi gộp, doanh thu dòng − số lượng đơn vị bán × giá vốn đơn vị bán",
    "unsold": "đã bán hợp lệ trước kỳ trừ tập bán trong kỳ; không đồng nhất trạng thái hàng và trạng thái đơn",
    "language": "normalize revenue thành doanh thu, bảo toàn tên riêng",
    "pharmacy": "OTC là phần bù SKU kê đơn trong mọi sản phẩm; hoạt chất khớp tổ hợp đầy đủ; không nhân dòng lô",
}


def read_jsonl(path):
    return {r["id"]: r for line in path.read_text(encoding="utf-8").splitlines() if line.strip() for r in [json.loads(line)]}


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=root / "train/train")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs/reported_cases")
    args = parser.parse_args()
    groups = json.loads((root / "tests/fixtures/reported_cases.json").read_text(encoding="utf-8"))
    questions = read_jsonl(args.train_dir / "questions.jsonl")
    answers = read_jsonl(args.train_dir / "answers.jsonl")
    ids = [qid for group in groups.values() for qid in group]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate reported ID")
    missing = set(ids) - (questions.keys() & answers.keys())
    if missing:
        raise ValueError(f"Missing questions/answers: {sorted(missing)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    records = []
    for group, group_ids in groups.items():
        for qid in group_ids:
            records.append({**questions[qid], "gold": answers[qid], "family": group,
                            "change_to_verify": FIXES[group], "model_status": "not_rerun"})
    (args.output_dir / "cases.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Rà soát các case được báo lỗi", "",
             f"Đối chiếu {len(ids)} ID với questions.jsonl và answers.jsonl. Đây là danh mục kiểm chứng, **chưa phải kết quả chạy lại mô hình**.", "",
             "Một số ghi chú không khớp câu gốc: q_238225519d3a hỏi hàng ế; q_63501211fe59 hỏi hiệu ứng tăng giá nước tương; "
             "q_05b478fbe670 cũng hỏi hiệu ứng tăng giá, không phải đếm theo ngưỡng. "
             "q_59ababa26d62 hỏi còn thiếu, cần tổng phải trả sau giảm giá. q_14e3b0722461 hỏi tồn hộp/gói, không phải lọc hoạt chất.", "",
             "## Nhóm ưu tiên", "", "| Business | Tổng câu trong train | Type đáp án |", "|---|---:|---|"]
    for business in ("biz_121", "biz_109", "biz_119"):
        selected = [q for q in questions.values() if q["business_id"] == business]
        types = Counter(answers[q["id"]]["type"] for q in selected)
        lines.append(f"| {business} | {len(selected)} | {dict(types)} |")
    lines += ["", "## Từng case", "", "| ID | Business | Câu gốc | Gold | Thay đổi cần kiểm chứng |", "|---|---|---|---|---|"]
    for r in records:
        gold = r["gold"]
        expected = json.dumps({k: gold[k] for k in ("type", "answer") if k in gold}, ensure_ascii=False)
        cells = [r["id"], r["business_id"], r["question"], expected, r["change_to_verify"]]
        lines.append("| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in cells) + " |")
    lines += ["", "## Chạy lại", "", "```powershell",
              "python -m pytest tests/test_business_logic_regressions.py tests/test_aggregate_tool.py tests/test_agent_tools.py tests/test_plan_repair.py -q",
              "python scripts/verify_reported_sources.py",
              "python scripts/eval_hard.py --mode llm --train-dir train/train --ids outputs/reported_cases/ids.txt --output-dir outputs/reported_cases/llm",
              "```", "", "Nếu có trace cũ, dùng --mode replay --replay-logs <logs>. Replay không đo tác động của prompt mới; cần chạy LLM để đo đầy đủ.", ""]
    (args.output_dir / "AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"reported_cases": len(ids), "businesses": dict(Counter(questions[q]["business_id"] for q in ids)),
                      "model_status": "not_rerun", "report": str(args.output_dir / "AUDIT.md")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
