"""Export deterministic tool artifacts: python -m scripts.export_data_contract."""
import json
from pathlib import Path

from src.data_contract import action_schema, DESCRIPTIONS
from src.data_prompts import AgentInput, DataAgentTurn, inference_system_prompt, OUTPUT_CONTRACT
from src.data_guidance import BUSINESS_GUIDE, WORKFLOW_GUIDE, REFERENCE_IDS
from src.data_examples import cached_examples, example_reference_text


def main():
    docs = Path(__file__).resolve().parents[1] / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "data-agent-tools.schema.json").write_text(json.dumps(action_schema(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (docs / "data-agent-tool-descriptions.json").write_text(json.dumps(DESCRIPTIONS, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    def save(name, value):
        (docs / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (docs / "data-agent-system-prompt.txt").write_text(inference_system_prompt() + "\n", encoding="utf-8")
    (docs / "data-agent-business-guide.md").write_text(BUSINESS_GUIDE + "\n", encoding="utf-8")
    (docs / "data-agent-workflows.md").write_text(WORKFLOW_GUIDE + "\n", encoding="utf-8")
    save("data-agent-input.schema.json", AgentInput.model_json_schema(by_alias=True))
    save("data-agent-turn.schema.json", DataAgentTurn.model_json_schema())
    save("data-agent-output-contract.json", OUTPUT_CONTRACT)
    save("data-agent-input-template.json", {
        "question_id": "{{QUESTION_ID}}", "question": "{{QUESTION}}", "as_of_date": "{{AS_OF_DATE_ISO_OR_NULL}}", "source_id": "{{SOURCE_ID}}",
        "source_context": {"description": None, "schema": None, "readme": None, "business_rules": None, "timezone": None},
        "available_sources": [{"source_id": "{{SOURCE_ID}}", "description": "{{BACKEND_SOURCE_DESCRIPTION}}"}],
        "reference_sources": REFERENCE_IDS, "submission_type_hint": None,
        "runtime_limits": {"max_calls": 40, "max_output_tokens": 4096, "timeout_seconds": 600.0}})
    examples = cached_examples()
    save("data-agent-examples.json", examples)
    text = "# Ba ví dụ giả lập đã chạy qua engine\n\nKhông phải dữ liệu hay đáp án thật. Mỗi example có input hoàn chỉnh, fixture_sources, chuỗi action hợp lệ, observation thật từ fixture và expected_submission. ID chỉ dùng trong registry fixture; bước sau đọc result_id của bước trước qua input_bindings. Backend không dùng các expected_submission này để trả lời câu hỏi thật.\n\n"
    for index, example in enumerate(examples, 1):
        save(f"data-agent-example-{index}.input.json", example["input"])
        (docs / f"data-agent-example-{index}.reference.txt").write_text(example_reference_text(index-1) + "\n", encoding="utf-8")
        text += f"## {example['title']}\n\nInput: [JSON hoàn chỉnh](data-agent-example-{index}.input.json). Dữ liệu: xem fixture_sources trong [bundle thực thi](data-agent-examples.json).\n\n"
        text += "Kế hoạch ngắn: " + "; ".join(example["short_plan"]) + ".\n\n"
        text += "| Bước | Tool | ID đầu vào đọc từ bước |\n|---|---|---|\n"
        for step in example["expected_actions"]:
            bindings = "; ".join(f"{b['argument_path']} ← bước {b['from_step']}.result_id" for b in step["input_bindings"]) or "Không có ID kết quả trước"
            text += f"| {step['step']} | {step['action']['tool']} | {bindings} |\n"
        text += "\nKết quả chỉ của fixture:\n\n```json\n" + json.dumps(example["expected_submission"], ensure_ascii=False, indent=2) + "\n```\n\n"
    text += "Mọi action cụ thể nằm trong expected_actions của bundle JSON, đã được schema validator và engine thực thi. Không dùng placeholder L1/L2. Hạn chế: không có extract_scalar hay date_add trong conditions; ví dụ dùng match list một dòng hoặc derive cột mốc trước khi ghép.\n"
    (docs / "data-agent-examples.md").write_text(text, encoding="utf-8")
    print("Exported 15-tool contract, inference prompt, typed input, reference guides and 3 executed synthetic examples.")


if __name__ == "__main__": main()
