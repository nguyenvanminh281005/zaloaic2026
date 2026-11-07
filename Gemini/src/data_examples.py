"""Executable synthetic examples. Never load real questions, sources or labels."""
from __future__ import annotations

from copy import deepcopy
from datetime import date
from functools import lru_cache
import json

from src.data_contract import action_schema
from src.data_engine import DataEngine, wire
from src.data_prompts import build_agent_input
from src.data_schema import SchemaValidator


def literal(value): return {"literal": value}
def column(name): return {"column": name}
def side(which, name): return {"side": which, "column": name}
def expr(op, *args): return {"op": op, "args": list(args)}
def sort_key(name): return {"column": name, "direction": "asc", "nulls": "last"}
def project(which, name, alias=None): return {"side": which, "column": name, "as": alias or name}
def agg(op, name, alias): return {"op": op, "column": name, "as": alias}
def day(value): return date.fromisoformat(value)


def table(types, rows):
    return {"schema": [{"name": name, "data_type": typ} for name, typ in types.items()], "rows": rows}


def source(description, rulebook, tables):
    return {"description": description, "readme": "VÍ DỤ GIẢ LẬP. Không phải dữ liệu thật. " + description,
            "rulebook": rulebook, "timezone": None, "documents": [], "tables": tables}


class Example:
    def __init__(self, title, question, sources, plan):
        self.engine = DataEngine(sources, question, submission_type="table")
        self.input = build_agent_input(self.engine)
        self.title, self.plan, self.trace, self.result_steps = title, plan, [], {}

    def call(self, tool, **arguments):
        action = {"tool": tool, "arguments": arguments}
        SchemaValidator(action_schema()).validate(action)
        bindings = []
        def scan(value, path):
            if isinstance(value, str) and value in self.result_steps:
                bindings.append({"argument_path": path, "from_step": self.result_steps[value], "field": "result_id"})
            elif isinstance(value, dict):
                for key, item in value.items(): scan(item, path + "." + key)
            elif isinstance(value, list):
                for index, item in enumerate(value): scan(item, f"{path}[{index}]")
        scan(arguments, "arguments")
        result = self.engine.call(tool, arguments)
        if not result["ok"]: raise AssertionError({"action": action, "result": result})
        step = len(self.trace) + 1
        self.trace.append({"step": step, "action": deepcopy(action), "input_bindings": bindings, "observation": deepcopy(result)})
        if "result_id" in result: self.result_steps[result["result_id"]] = step
        return result.get("result_id")

    def export(self):
        return {"example_only": True, "title": self.title, "input": self.input, "short_plan": self.plan,
                "fixture_sources": wire(self.engine.sources), "expected_actions": self.trace,
                "expected_submission": self.engine.submission,
                "id_rule": "Every ID in a later action was read from a previous real fixture tool observation; input_bindings records the origin. Regenerate/replay using newly returned IDs, never paste these IDs into another registry."}


def counts_and_ratio():
    catalog = table({"entity_id": "string"}, [{"entity_id": value} for value in ("a", "b", "c", "d")])
    events = [{"event_id": event, "entity_id": who, "day": day("2026-01-02")} for who, event in
              [("a", "a1"), ("a", "a1"), ("a", "a2"), ("a", "a3"), ("b", "b1"), ("b", "b2"), ("d", "d1"), ("d", "d1"), ("outside", "x1"), ("outside", "x2")]]
    sources = {"demo_events": source("Danh mục hợp lệ và dòng chi tiết sự kiện; có dòng lặp mã sự kiện.",
        "Danh mục entity_id duy nhất là toàn bộ tổng thể. Đếm event_id khác nhau trong kỳ, chỉ tính entity thuộc danh mục. Nguồn đầy đủ từ 2026-01-01 tới 2026-01-03. Tỷ lệ trên toàn danh mục, gồm không hoạt động; phần trăm làm tròn 2 số lẻ.",
        {"entities": catalog, "events": table({"event_id": "string", "entity_id": "string", "day": "date"}, events)})}
    ex = Example("Ví dụ 1 — số đối tượng đạt N sự kiện và tỷ lệ", {"id": "demo_count_ratio", "business_id": "demo_events", "question": "Từ 2026-01-01 đến hết 2026-01-03, có bao nhiêu đối tượng trong danh mục đạt ít nhất 2 sự kiện khác nhau? Trả bảng một dòng gồm qualified_count, total_entities, qualified_pct, theo đúng thứ tự.", "as_of_date": "2026-01-10"}, sources,
                 ["Giới hạn sự kiện về đúng tổng thể và kỳ", "Đếm distinct sự kiện theo đối tượng rồi đếm đối tượng đạt 2", "Tính tỷ lệ trên toàn danh mục bằng tool"])
    call = ex.call
    call("inspect_source", source_id="demo_events")
    entities = call("load_list", source_id="demo_events", table_name="entities")
    events = call("load_list", source_id="demo_events", table_name="events")
    scoped = call("match_records", left_id=events, right_id=entities, conditions=expr("eq", side("left", "entity_id"), side("right", "entity_id")), mode="semi", cardinality="many_to_one", projection=[project("left", c) for c in ("event_id", "entity_id", "day")])
    scoped = call("get_list", list_id=scoped, conditions=expr("between", column("day"), literal("2026-01-01"), literal("2026-01-03")), flag=0)
    counts = call("group_by", list_id=scoped, keys=["entity_id"], aggregations=[agg("count_distinct", "event_id", "event_count")])
    qualified = call("get_list", list_id=counts, conditions=expr("ge", column("event_count"), literal(2)), flag=0)
    numerator = call("group_by", list_id=qualified, keys=[], aggregations=[agg("count", None, "qualified_count")])
    denominator = call("group_by", list_id=entities, keys=[], aggregations=[agg("count", None, "total_entities")])
    joined = call("match_records", left_id=numerator, right_id=denominator, conditions=literal(True), mode="inner", cardinality="one_to_one", projection=[project("left", "qualified_count"), project("right", "total_entities")])
    call("valid_list", list_id=joined, conditions=expr("and", expr("gt", column("total_entities"), literal(0)), expr("le", column("qualified_count"), column("total_entities"))))
    result = call("derive", mode="column", list_id=joined, output_name="qualified_pct", expression=expr("round", expr("mul", expr("div", column("qualified_count"), column("total_entities")), literal(100)), literal(2)))
    call("answer", type="table", result={"result_id": result}, status="answered")
    return ex.export()


def first_transition_windows():
    history = table({"entity_id": "string", "event_id": "string", "day": "date", "state": "string"}, [
        {"entity_id": "a", "event_id": "h1", "day": day("2025-12-29"), "state": "old"},
        {"entity_id": "a", "event_id": "h2", "day": day("2026-01-02"), "state": "new"},
        {"entity_id": "a", "event_id": "h3", "day": day("2026-01-04"), "state": "later"},
        {"entity_id": "b", "event_id": "h4", "day": day("2025-12-29"), "state": "same"},
        {"entity_id": "b", "event_id": "h5", "day": day("2026-01-03"), "state": "same"}])
    measures = table({"entity_id": "string", "day": "date", "value": "integer"}, [
        {"entity_id": "a", "day": day(d), "value": value} for d, value in [("2025-12-31", 3), ("2026-01-01", 5), ("2026-01-02", 6), ("2026-01-03", 10), ("2026-01-04", 100)]])
    sources = {"demo_history": source("Lịch sử trạng thái và số đo theo ngày, có lịch sử trước kỳ.",
        "Trạng thái khác record trước là chuyển; quan sát đầu tiên không phải chuyển. day,event_id là thứ tự sự kiện có căn cứ. Chỉ trả đối tượng có chuyển trong kỳ. Nguồn lịch sử đủ trước kỳ; số đo đủ mọi ngày cần cho cửa sổ minh họa. Chỉ số là tổng value, đơn vị điểm; không tự coi thiếu số đo là 0. Ngày chuyển D tính vào sau: trước [D-2,D-1], sau [D,D+1].", {"history": history, "measures": measures})}
    ex = Example("Ví dụ 2 — chuyển đầu tiên và hai cửa sổ", {"id": "demo_transition", "business_id": "demo_history", "question": "Với từng đối tượng có chuyển trạng thái trong 2026-01-01 đến hết 2026-01-05, tìm lần chuyển đầu tiên trong kỳ. So tổng điểm của 2 ngày ngay trước với 2 ngày kể từ ngày chuyển gồm ngày chuyển. Trả bảng entity_id, day, before_total, after_total, delta; xếp entity_id tăng.", "as_of_date": "2026-02-01"}, sources,
                 ["Lag trên lịch sử gồm trước kỳ; chọn chuyển đầu trong kỳ", "Tạo biên hai cửa sổ 2 ngày và tổng hợp số đo riêng", "Ghép hai tổng rồi tính delta"])
    call = ex.call
    call("inspect_source", source_id="demo_history")
    history = call("load_list", source_id="demo_history", table_name="history")
    previous = call("window", list_id=history, partition_by=["entity_id"], order_by=[sort_key("day"), sort_key("event_id")], operation="lag", value_column="state", config={"offset": 1}, output_column="previous_state")
    changes = call("get_list", list_id=previous, conditions=expr("and", expr("is_not_null", column("previous_state")), expr("ne", column("state"), column("previous_state")), expr("between", column("day"), literal("2026-01-01"), literal("2026-01-05"))), flag=0)
    ranked = call("window", list_id=changes, partition_by=["entity_id"], order_by=[sort_key("day"), sort_key("event_id")], operation="row_number", value_column=None, config={}, output_column="change_number")
    anchors = call("get_list", list_id=ranked, conditions=expr("eq", column("change_number"), literal(1)), flag=0)
    for name, offset in [("before_start", -2), ("before_end", -1), ("after_end", 1)]:
        anchors = call("derive", mode="column", list_id=anchors, output_name=name, expression={"op": "date_add", "args": [column("day"), literal(offset)], "unit": "day", "data_type": "date"})
    measures = call("load_list", source_id="demo_history", table_name="measures")
    totals = []
    for start, end, alias in [("before_start", "before_end", "before_total"), ("day", "after_end", "after_total")]:
        joined = call("match_records", left_id=anchors, right_id=measures, conditions=expr("and", expr("eq", side("left", "entity_id"), side("right", "entity_id")), expr("between", side("right", "day"), side("left", start), side("left", end))), mode="left", cardinality="one_to_many", projection=[project("left", "entity_id"), project("left", "day"), project("right", "value")])
        totals.append(call("group_by", list_id=joined, keys=["entity_id", "day"], aggregations=[agg("sum", "value", alias)]))
    joined = call("match_records", left_id=totals[0], right_id=totals[1], conditions=expr("and", expr("eq", side("left", "entity_id"), side("right", "entity_id")), expr("eq", side("left", "day"), side("right", "day"))), mode="inner", cardinality="one_to_one", projection=[project("left", "entity_id"), project("left", "day"), project("left", "before_total"), project("right", "after_total")])
    call("valid_list", list_id=joined, conditions=expr("and", expr("is_not_null", column("before_total")), expr("is_not_null", column("after_total"))))
    result = call("derive", mode="column", list_id=joined, output_name="delta", expression=expr("sub", column("after_total"), column("before_total")))
    result = call("sort_of_list", list_id=result, sort_keys=[sort_key("entity_id")])
    call("answer", type="table", result={"result_id": result}, status="answered")
    return ex.export()


def balance_buckets():
    opening = table({"entity_id": "string", "opening": "integer"}, [{"entity_id": who, "opening": amount} for who, amount in [("a", 100), ("b", 20), ("c", 0), ("d", 50)]])
    def flows(rows): return table({"entity_id": "string", "day": "date", "amount": "integer"}, [{"entity_id": who, "day": day(d), "amount": amount} for who, d, amount in rows])
    rule = "Đơn vị điểm. Opening là số dư ngay trước 2026-01-01. Số dư cutoff=opening+tổng tăng từ 2026-01-01 tới hết cutoff−tổng giảm cùng khoảng. Hai nguồn phát sinh đầy đủ, mỗi dòng là một phát sinh; đối tượng không có dòng trong một nguồn có tổng nguồn đó bằng 0. Danh mục opening đầy đủ, khóa entity_id duy nhất. Không có công thức tiền/đơn vị nào khác."
    sources = {
        "demo_increases": source("Số dư mở đầu và nhiều dòng tăng cho mỗi đối tượng.", rule, {"opening": opening, "increases": flows([("a", "2026-01-01", 10), ("a", "2026-01-03", 15), ("b", "2026-01-02", 5), ("c", "2026-01-03", 10), ("c", "2026-01-04", 100)])}),
        "demo_decreases": source("Nhiều dòng giảm; cùng khóa và đơn vị với nguồn tăng.", rule, {"decreases": flows([("a", "2026-01-01", 5), ("a", "2026-01-03", 7), ("b", "2026-01-02", 30), ("c", "2026-01-03", 10), ("a", "2026-01-04", 999)])})}
    ex = Example("Ví dụ 3 — hai nguồn nhiều dòng, số dư và phân nhóm", {"id": "demo_balance", "business_id": "demo_increases", "question": "Tính số dư điểm đến hết 2026-01-03 từ opening và hai nguồn tăng/giảm. Phân nhóm negative (<0), zero (=0), positive (>0). Trả bảng bucket, entity_count, balance_total, theo thứ tự negative, zero, positive; chỉ trả nhóm có đối tượng.", "as_of_date": "2026-02-15"}, sources,
                 ["Lọc hai nguồn tới cutoff lịch sử, tổng hợp riêng theo đối tượng", "Ghép về opening, dùng 0 cho nhánh vắng theo coverage rule", "Tính số dư, phân nhóm theo biên câu hỏi và tổng hợp"])
    call = ex.call
    for sid in sources: call("inspect_source", source_id=sid)
    opening = call("load_list", source_id="demo_increases", table_name="opening")
    totals = []
    for sid, name, alias in [("demo_increases", "increases", "increase_total"), ("demo_decreases", "decreases", "decrease_total")]:
        rows = call("load_list", source_id=sid, table_name=name)
        rows = call("get_list", list_id=rows, conditions=expr("between", column("day"), literal("2026-01-01"), literal("2026-01-03")), flag=0)
        totals.append(call("group_by", list_id=rows, keys=["entity_id"], aggregations=[agg("sum", "amount", alias)]))
    joined = call("match_records", left_id=opening, right_id=totals[0], conditions=expr("eq", side("left", "entity_id"), side("right", "entity_id")), mode="left", cardinality="one_to_one", projection=[project("left", "entity_id"), project("left", "opening"), project("right", "increase_total")])
    joined = call("match_records", left_id=joined, right_id=totals[1], conditions=expr("eq", side("left", "entity_id"), side("right", "entity_id")), mode="left", cardinality="one_to_one", projection=[project("left", c) for c in ("entity_id", "opening", "increase_total")] + [project("right", "decrease_total")])
    balances = call("derive", mode="column", list_id=joined, output_name="balance", expression=expr("sub", expr("add", column("opening"), expr("coalesce", column("increase_total"), literal(0))), expr("coalesce", column("decrease_total"), literal(0))))
    labeled = call("derive", mode="column", list_id=balances, output_name="bucket", expression=expr("if", expr("lt", column("balance"), literal(0)), literal("negative"), expr("if", expr("eq", column("balance"), literal(0)), literal("zero"), literal("positive"))))
    labeled = call("derive", mode="column", list_id=labeled, output_name="bucket_order", expression=expr("if", expr("lt", column("balance"), literal(0)), literal(0), expr("if", expr("eq", column("balance"), literal(0)), literal(1), literal(2))))
    grouped = call("group_by", list_id=labeled, keys=["bucket", "bucket_order"], aggregations=[agg("count", None, "entity_count"), agg("sum", "balance", "balance_total")])
    grouped = call("sort_of_list", list_id=grouped, sort_keys=[sort_key("bucket_order")])
    result = call("adjust_list", list_id=grouped, columns=["bucket", "entity_count", "balance_total"], flag=1)
    call("answer", type="table", result={"result_id": result}, status="answered")
    return ex.export()


def build_examples():
    return [counts_and_ratio(), first_transition_windows(), balance_buckets()]


@lru_cache(maxsize=1)
def cached_examples():
    return build_examples()


def example_reference_text(index):
    example = cached_examples()[index]
    document = {k: v for k, v in example.items() if k != "expected_actions"}
    document["expected_actions"] = [{k: v for k, v in step.items() if k != "observation"} for step in example["expected_actions"]]
    return "# VÍ DỤ GIẢ LẬP — không phải dữ liệu/đáp án thật\nID trace chỉ đúng trong registry fixture đã chạy; lần chạy khác phải đọc result_id mới theo input_bindings. Không sao chép expected_submission vào inference.\n" + json.dumps(document, ensure_ascii=False, separators=(",", ":"))
