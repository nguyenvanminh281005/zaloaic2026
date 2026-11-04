"""Small end-to-end fixtures exercise the public tool boundary, not implementation mirrors."""
from datetime import date
from decimal import Decimal
import io
import json
from pathlib import Path
import tempfile
import unittest

from src.data_schema import SchemaValidator

from src.data_contract import TOOL_SCHEMAS, DESCRIPTIONS, action_schema, tool_schema
from src.data_engine import DataEngine
from src.data_agent import run_data_agent, source_from_database, submission_intents, calendar_source


def lit(value): return {"literal": value}
def col(name): return {"column": name}
def op(name, *args): return {"op": name, "args": list(args)}
def key(name, direction="asc", nulls="last"): return {"column": name, "direction": direction, "nulls": nulls}
def projection(side, column, alias=None): return {"side": side, "column": column, "as": alias or column}
def aggregate(op, column, alias): return {"op": op, "column": column, "as": alias}


class DataToolsTest(unittest.TestCase):
    def setUp(self):
        self.engine = DataEngine({"source": {"readme": "fixture", "rulebook": "Use documented definitions.", "timezone": None, "tables": {}}}, {"id": "q"})

    def table(self, rows, types=None, name=None):
        types = types or {k: "integer" if isinstance(v, int) and not isinstance(v, bool) else "date" if isinstance(v, date) else "string" for k, v in rows[0].items()}
        name = name or f"t{len(self.engine.sources['source']['tables'])}"
        self.engine.sources["source"]["tables"][name] = {"schema": [{"name": k, "data_type": v} for k, v in types.items()], "rows": rows}
        return self.call("load_list", source_id="source", table_name=name)["result_id"]

    def call(self, name, **args):
        result = self.engine.call(name, args)
        self.assertTrue(result["ok"], result)
        return result

    def rows(self, rid): return list(self.engine._registry[rid].rows)
    def result_rows(self, name, **args): return self.rows(self.call(name, **args)["result_id"])
    def error(self, name, code=None, **args):
        result = self.engine.call(name, args)
        self.assertFalse(result["ok"], result)
        self.assertEqual(set(result["error"]), {"code", "message", "path", "details"})
        if code: self.assertEqual(result["error"]["code"], code, result)
        return result

    def window(self, rid, operation, config, value="v", order=None, partitions=None):
        return self.call("window", list_id=rid, partition_by=[] if partitions is None else partitions, order_by=order or [key("t")],
                         operation=operation, value_column=value, config=config, output_column="out")["result_id"]

    def test_exact_catalog_and_valid_json_schemas(self):
        self.assertEqual(len(TOOL_SCHEMAS), 15)
        self.assertEqual(set(TOOL_SCHEMAS), set(DESCRIPTIONS))
        self.assertEqual(len(action_schema()["oneOf"]), 15)
        for name in TOOL_SCHEMAS:
            self.assertIn("$defs", tool_schema(name))

    def test_draft_2020_schema_interoperability(self):
        try: from jsonschema import Draft202012Validator
        except ImportError: self.skipTest("Optional jsonschema dependency is unavailable")
        Draft202012Validator.check_schema(action_schema())
        for name in TOOL_SCHEMAS: Draft202012Validator.check_schema(tool_schema(name))

    def test_null_filter_and_three_valued_logic(self):
        rid = self.table([{"v": 1}, {"v": 0}, {"v": None}], {"v": "integer"})
        condition = op("gt", col("v"), lit(0))
        for flag, expected in [(0, 1), (1, 0)]:
            result = self.call("get_list", list_id=rid, conditions=condition, flag=flag)
            self.assertEqual(self.rows(result["result_id"]), [{"v": expected}]); self.assertEqual(result["unknown_count"], 1)
        kept = self.result_rows("get_list", list_id=rid, conditions=op("or", op("is_null", col("v")), condition), flag=0)
        self.assertEqual(kept, [{"v": 1}, {"v": None}])
        for condition, expected in [(op("and", lit(False), lit(None)), False), (op("or", lit(True), lit(None)), True),
                                    (op("not", lit(None)), None), (op("eq", lit(None), lit(None)), None),
                                    (op("in", lit(2), lit([1, None])), None), (op("between", lit(0), lit(1), lit(None)), False)]:
            self.assertIs(self.call("valid", conditions=condition)["value"], expected)

    def test_empty_validation_and_aggregates(self):
        rid = self.table([], {"v": "integer", "g": "string"})
        self.assertEqual(self.call("valid_list", list_id=rid, conditions=lit(True))["status"], "EMPTY")
        aggs = [aggregate(x, None if x == "count" else "v", x) for x in ("count", "count_distinct", "sum", "avg", "min", "max")]
        self.assertEqual(self.result_rows("group_by", list_id=rid, keys=[], aggregations=aggs), [{"count": 0, "count_distinct": 0, "sum": None, "avg": None, "min": None, "max": None}])
        self.assertEqual(self.result_rows("group_by", list_id=rid, keys=["g"], aggregations=aggs), [])

    def test_valid_list_counts_samples_and_precedence(self):
        rid = self.table([{"v": None}, {"v": -1}, {"v": 2}, {"v": None}], {"v": "integer"})
        result = self.call("valid_list", list_id=rid, conditions=op("gt", col("v"), lit(0)))
        self.assertEqual((result["status"], result["true_count"], result["false_count"], result["unknown_count"]), ("FALSE", 1, 1, 2))
        self.assertEqual(len(result["samples"]), 3)
        self.assertEqual(self.call("valid_list", list_id=rid, conditions=lit(None))["status"], "UNKNOWN")

    def test_distinct_full_rows_keys_and_nulls(self):
        rid = self.table([{"k": None, "v": 1}, {"k": None, "v": 2}, {"k": 3, "v": 3}, {"k": 3, "v": 3}], {"k": "integer", "v": "integer"})
        self.assertEqual(len(self.result_rows("distinct_list", list_id=rid, key_spec={"mode": "all"})), 3)
        rows = self.result_rows("distinct_list", list_id=rid, key_spec={"mode": "columns", "columns": ["k"]})
        self.assertEqual(rows, [{"k": None, "v": 1}, {"k": 3, "v": 3}])
        self.error("distinct_list", list_id=rid, key_spec={"mode": "columns", "columns": []})

    def test_stable_sort_nulls_take_and_projection(self):
        rid = self.table([{"k": 1, "v": 10}, {"k": None, "v": 20}, {"k": 1, "v": 30}], {"k": "integer", "v": "integer"})
        sorted_id = self.call("sort_of_list", list_id=rid, sort_keys=[key("k", "desc", "first")])["result_id"]
        self.assertEqual([r["v"] for r in self.rows(sorted_id)], [20, 10, 30])
        self.assertEqual(self.result_rows("take_records", list_id=sorted_id, k=0, flag=1), [])
        self.assertEqual([r["v"] for r in self.result_rows("take_records", list_id=sorted_id, k=2, flag=1)], [10, 30])
        self.assertEqual(list(self.result_rows("adjust_list", list_id=rid, columns=["v", "k"], flag=1)[0]), ["v", "k"])
        self.assertEqual(self.result_rows("adjust_list", list_id=rid, columns=[], flag=0), self.rows(rid))
        self.error("adjust_list", list_id=rid, columns=[], flag=1)
        self.error("adjust_list", "UNKNOWN_COLUMN", list_id=rid, columns=["absent"], flag=0)

    def test_growth_and_atomic_failure(self):
        good = self.table([{"current": 120, "previous": 100}])
        expression = op("mul", op("div", op("sub", col("current"), col("previous")), col("previous")), lit(100))
        self.assertEqual(self.result_rows("derive", mode="column", list_id=good, output_name="growth", expression=expression)[0]["growth"], 20)
        bad = self.table([{"current": 120, "previous": 100}, {"current": 1, "previous": 0}])
        count = len(self.engine._registry)
        self.error("derive", "DIVISION_BY_ZERO", mode="column", list_id=bad, output_name="growth", expression=expression)
        self.assertEqual(len(self.engine._registry), count)
        self.assertNotIn("growth", self.rows(bad)[0])
        self.error("derive", mode="column", list_id=good, output_name="current", expression=lit(5))

    def test_lazy_if_coalesce_static_validation_and_limits(self):
        for expression in [op("if", lit(True), lit(2), op("div", lit(1), lit(0))), op("coalesce", lit(2), op("div", lit(1), lit(0)))]:
            self.assertEqual(self.call("derive", mode="scalar", output_name="value", expression=expression)["value"], 2)
        self.error("derive", mode="scalar", output_name="x", expression=op("if", lit(True), lit(2), col("missing")))
        self.error("derive", mode="scalar", output_name="x", expression=op("if", lit(True), lit(2), op("add", lit("text"), lit(1))))
        expression = lit(1)
        for _ in range(12): expression = op("abs", expression)
        self.error("derive", "EXPRESSION_LIMIT", mode="scalar", output_name="x", expression=expression)
        self.error("derive", "EXPRESSION_LIMIT", mode="scalar", output_name="x", expression=op("coalesce", *[lit(1)]*200))

    def test_numeric_boolean_and_precision(self):
        self.error("derive", "TYPE_ERROR", mode="scalar", output_name="x", expression=op("add", lit(True), lit(1)))
        self.error("valid", "TYPE_ERROR", conditions=op("eq", lit(True), lit(1)))
        self.assertIsNone(self.call("derive", mode="scalar", output_name="x", expression=op("mul", lit(None), lit(2)))["value"])
        self.error("derive", "DIVISION_BY_ZERO", mode="scalar", output_name="x", expression=op("mod", lit(5), lit(0)))
        rid = self.call("derive", mode="scalar", output_name="x", expression=op("round", op("div", lit(1), lit(3)), lit(2)))["result_id"]
        self.assertEqual(self.call("answer", type="number", result={"result_id": rid}, status="answered")["submission"]["answer"], 0.33)

    def test_strings_and_condition_operators(self):
        self.assertEqual(self.call("derive", mode="scalar", output_name="s", expression=op("replace", op("upper", op("trim", lit(" abc "))), lit("A"), lit("X")))["value"], "XBC")
        for condition in [op("like", lit("abc"), lit("a_c")), op("contains", lit("abc"), lit("bc")), op("in", lit(2), lit([1, 2])), op("between", lit(2), lit(1), lit(2))]:
            self.assertTrue(self.call("valid", conditions=condition)["value"])
        self.error("valid", conditions=op("eq", lit(1)))
        self.error("valid", conditions={"op": "EQ", "args": [lit(1), lit(1)]})

    def test_calendar_inclusive_missing_periods_and_dates(self):
        calendar_id = self.call("derive", mode="date_range", start="2026-01-01", end="2026-01-03", step="day", output_name="d")["result_id"]
        self.assertEqual([r["d"] for r in self.rows(calendar_id)], [date(2026, 1, d) for d in (1, 2, 3)])
        filtered = self.result_rows("get_list", list_id=calendar_id, conditions=op("between", col("d"), lit("2026-01-02"), lit("2026-01-03")), flag=0)
        self.assertEqual(len(filtered), 2)
        months = self.result_rows("derive", mode="date_range", start="2026-01-01", end="2026-03-01", step="month", output_name="d")
        self.assertEqual(len(months), 3)
        self.error("derive", mode="date_range", start="2026-01-02", end="2026-02-01", step="month", output_name="d")
        events = self.table([{"d": date(2026, 1, 1), "v": 3}, {"d": date(2026, 1, 3), "v": 6}], {"d": "date", "v": "integer"})
        joined = self.call("match_records", left_id=calendar_id, right_id=events, conditions=op("eq", {"side": "left", "column": "d"}, {"side": "right", "column": "d"}), mode="left", cardinality="one_to_one", projection=[projection("left", "d"), projection("right", "v")])["result_id"]
        filled = self.call("derive", mode="column", list_id=joined, output_name="filled", expression=op("coalesce", col("v"), lit(0)))["result_id"]
        result = self.result_rows("group_by", list_id=filled, keys=[], aggregations=[aggregate("avg", "filled", "average")])
        self.assertEqual(result, [{"average": Decimal(3)}])

    def test_date_operations_and_explicit_timezone(self):
        expr = {"op": "date_add", "args": [lit("2026-01-31"), lit(1)], "unit": "month", "data_type": "date"}
        self.assertEqual(self.call("derive", mode="scalar", output_name="d", expression=expr)["value"], "2026-02-28")
        expr = {"op": "date_diff", "args": [lit("2026-01-31"), lit("2026-02-01")], "unit": "month", "data_type": "date"}
        self.assertEqual(self.call("derive", mode="scalar", output_name="d", expression=expr)["value"], 1)
        expr = {"op": "date_part", "args": [lit("2026-01-01T12:00:00")], "unit": "hour", "data_type": "timestamp"}
        self.error("derive", "TIMEZONE_REQUIRED", mode="scalar", output_name="d", expression=expr)
        self.engine.sources["source"]["timezone"] = "UTC"
        self.assertEqual(self.call("derive", mode="scalar", output_name="d", expression=expr)["value"], 12)

    def test_lag_partition_order_and_transition(self):
        rid = self.table([{"g": "a", "t": 2, "v": 8}, {"g": "b", "t": 1, "v": 4}, {"g": "a", "t": 1, "v": 3}, {"g": "b", "t": 2, "v": 4}])
        lag = self.window(rid, "lag", {"offset": 1}, partitions=["g"])
        self.assertEqual([r["out"] for r in self.rows(lag)], [3, None, None, 4])
        transitions = self.result_rows("get_list", list_id=lag, flag=0, conditions=op("and", op("is_not_null", col("out")), op("ne", col("v"), col("out"))))
        self.assertEqual([(r["g"], r["t"]) for r in transitions], [("a", 2)])
        lead = self.window(rid, "lead", {"offset": 1}, partitions=["g"])
        self.assertEqual([r["out"] for r in self.rows(lead)], [None, 4, 8, None])

    def test_ties_ranks_and_unique_order_enforcement(self):
        rid = self.table([{"t": 1, "id": 1, "v": 10}, {"t": 1, "id": 2, "v": 20}, {"t": 2, "id": 3, "v": 30}])
        for operation, expected in [("rank", [1, 1, 3]), ("dense_rank", [1, 1, 2])]:
            self.assertEqual([r["out"] for r in self.rows(self.window(rid, operation, {}, None))], expected)
        for operation, config, value in [("lag", {"offset": 1}, "v"), ("row_number", {}, None), ("rolling_sum", {"frame": "rows", "preceding": 1, "following": 0, "min_periods": 1}, "v")]:
            self.error("window", "NON_UNIQUE_ORDER", list_id=rid, partition_by=[], order_by=[key("t")], operation=operation, value_column=value, config=config, output_column="out")
        self.assertEqual([r["out"] for r in self.rows(self.window(rid, "row_number", {}, None, [key("t"), key("id")]))], [1, 2, 3])

    def test_running_rolling_rows_and_time_frames(self):
        rid = self.table([{"t": 1, "v": 1}, {"t": 2, "v": None}, {"t": 3, "v": 5}], {"t": "integer", "v": "integer"})
        self.assertEqual([r["out"] for r in self.rows(self.window(rid, "running_sum", {}))], [1, 1, 6])
        rows = self.rows(self.window(rid, "rolling_avg", {"frame": "rows", "preceding": 1, "following": 1, "min_periods": 2}))
        self.assertEqual([r["out"] for r in rows], [None, Decimal(3), None])
        rid = self.table([{"t": date(2026, 1, 1), "v": 1}, {"t": date(2026, 1, 3), "v": 3}, {"t": date(2026, 1, 10), "v": 100}], {"t": "date", "v": "integer"})
        rows = self.rows(self.window(rid, "rolling_sum", {"frame": "time", "time_column": "t", "preceding_days": 2, "following_days": 0, "min_periods": 1}))
        self.assertEqual([r["out"] for r in rows], [1, 4, 100])

    def test_joins_cardinality_duplicates_anti_and_null(self):
        left = self.table([{"id": 1}, {"id": 1}, {"id": None}], {"id": "integer"})
        right = self.table([{"id": 1}, {"id": None}], {"id": "integer"})
        args = dict(left_id=left, right_id=right, conditions=op("eq", {"side": "left", "column": "id"}, {"side": "right", "column": "id"}), projection=[projection("left", "id")])
        self.error("match_records", "CARDINALITY_VIOLATION", **args, mode="anti", cardinality="one_to_many")
        self.assertEqual(self.result_rows("match_records", **args, mode="semi", cardinality="many_to_one"), [{"id": 1}, {"id": 1}])
        self.assertEqual(self.result_rows("match_records", **args, mode="anti", cardinality="many_to_one"), [{"id": None}])
        result = self.call("match_records", **args, mode="inner", cardinality="many_to_many")
        self.assertTrue(result["warnings"])
        self.error("match_records", **{**args, "projection": [projection("right", "id")]}, mode="semi", cardinality="many_to_many")
        self.error("match_records", **{**args, "projection": [projection("left", "id"), projection("right", "id")]}, mode="inner", cardinality="many_to_many")

    def test_range_join_and_multiplication_warning(self):
        left = self.table([{"v": 2}, {"v": 3}]); right = self.table([{"lo": 1, "hi": 3}, {"lo": 2, "hi": 4}])
        result = self.call("match_records", left_id=left, right_id=right, conditions=op("between", {"side": "left", "column": "v"}, {"side": "right", "column": "lo"}, {"side": "right", "column": "hi"}), mode="inner", cardinality="many_to_many", projection=[projection("left", "v"), projection("right", "lo")])
        self.assertEqual(result["row_count"], 4)
        self.assertTrue(result["warnings"])

    def test_independent_branch_aggregates_do_not_double_count(self):
        first = self.table([{"id": 1, "amount": 10}, {"id": 1, "amount": 20}])
        second = self.table([{"id": 1, "amount": 2}, {"id": 1, "amount": 3}, {"id": 1, "amount": 4}])
        a = self.call("group_by", list_id=first, keys=["id"], aggregations=[aggregate("sum", "amount", "total_a")])["result_id"]
        b = self.call("group_by", list_id=second, keys=["id"], aggregations=[aggregate("sum", "amount", "total_b")])["result_id"]
        result = self.result_rows("match_records", left_id=a, right_id=b, conditions=op("eq", {"side": "left", "column": "id"}, {"side": "right", "column": "id"}), mode="inner", cardinality="one_to_one", projection=[projection("left", "total_a"), projection("right", "total_b")])
        self.assertEqual(result, [{"total_a": 30, "total_b": 9}])

    def test_group_null_count_distinct_and_group_count(self):
        rid = self.table([{"g": None, "id": 1}, {"g": None, "id": 1}, {"g": "b", "id": None}], {"g": "string", "id": "integer"})
        aggs = [aggregate("count", None, "rows"), aggregate("count", "id", "values"), aggregate("count_distinct", "id", "distinct")]
        self.assertEqual(self.result_rows("group_by", list_id=rid, keys=["g"], aggregations=aggs), [{"g": None, "rows": 2, "values": 2, "distinct": 1}, {"g": "b", "rows": 1, "values": 0, "distinct": 0}])
        grouped = self.call("group_by", list_id=rid, keys=["g"], aggregations=aggs)["result_id"]
        filtered = self.call("get_list", list_id=grouped, conditions=op("ge", col("rows"), lit(2)), flag=0)["result_id"]
        self.assertEqual(self.result_rows("group_by", list_id=filtered, keys=[], aggregations=[aggregate("count", None, "groups")]), [{"groups": 1}])

    def test_concat_schema_and_duplicate_retention(self):
        a = self.table([{"v": 1}]); b = self.table([{"v": 2}])
        self.assertEqual(self.result_rows("concat_lists", list_ids=[a, b, a]), [{"v": 1}, {"v": 2}, {"v": 1}])
        wrong = self.table([{"other": 1}]); self.error("concat_lists", list_ids=[a, wrong])
        text = self.table([{"v": "1"}]); self.error("concat_lists", list_ids=[a, text])
        self.error("concat_lists", list_ids=[])

    def test_ids_security_schema_and_lineage(self):
        self.error("take_records", "UNKNOWN_ID", list_id="L_missing", k=1, flag=0)
        self.error("load_list", "SOURCE_DENIED", source_id="other", table_name="x")
        self.error("execute_sql", "UNKNOWN_TOOL", sql="select 1")
        rid = self.table([{"v": 1}])
        self.error("take_records", list_id=rid, k=True, flag=0)
        self.error("take_records", list_id=rid, k=1, flag=0, conditions=lit(True))
        self.error("take_records", list_id=rid, k=-1, flag=0)
        self.error("derive", mode="scalar", output_name="x", expression={"literal": 1, "column": "v"})
        result = self.call("take_records", list_id=rid, k=1, flag=0)
        self.assertNotEqual(result["result_id"], rid)
        self.assertEqual(self.engine._registry[result["result_id"]].lineage["input_ids"], [rid])

    def test_scalar_references_validation_and_answer_contract(self):
        a = self.call("derive", mode="scalar", output_name="a", expression=lit(7))["result_id"]
        b = self.call("derive", mode="scalar", output_name="b", expression=lit(3))["result_id"]
        self.assertTrue(self.call("valid", conditions=op("gt", {"scalar": a}, {"scalar": b}))["value"])
        self.error("valid", "UNKNOWN_ID", conditions=op("gt", {"scalar": "S_missing"}, lit(1)))
        self.error("valid", conditions=op("eq", col("v"), lit(1)))
        self.error("answer", type="boolean", status="answered", result={"result_id": a})
        self.assertEqual(self.call("answer", type="number", status="answered", result={"result_id": a})["submission"], {"id": "q", "type": "number", "answer": 7})
        self.assertEqual(self.call("answer", type="number", status="ambiguous", result={"reason": "Definition unclear"})["submission"], {"id": "q", "type": "abstain"})
        self.assertEqual(self.call("answer", type="number", status="unanswerable", result={"reason": "Missing source"})["submission"]["type"], "unanswerable")

    def test_top_five_answer_reads_full_result_not_preview(self):
        rid = self.table([{"v": i} for i in range(8)])
        sorted_id = self.call("sort_of_list", list_id=rid, sort_keys=[key("v", "desc")])["result_id"]
        top = self.call("take_records", list_id=sorted_id, k=5, flag=0)
        self.assertEqual(len(top["preview"]), 3)
        self.assertEqual(self.call("answer", type="list", status="answered", result={"result_id": top["result_id"]})["submission"]["answer"], [7, 6, 5, 4, 3])

    def test_agent_loop_real_ids_errors_and_answer(self):
        self.table([{"v": 1}, {"v": 2}, {"v": 3}, {"v": 4}, {"v": 5}], name="events")
        engine = self.engine
        class Replay:
            step = 0
            def generate_structured_batch(self, batch, schema_cls, max_tokens):
                self.step += 1
                self_schema = schema_cls.model_json_schema()
                if self.step == 1: action = {"tool": "inspect_source", "arguments": {"source_id": "source"}}
                elif self.step == 2: action = {"tool": "load_list", "arguments": {"source_id": "source", "table_name": "events"}}
                elif self.step == 3:
                    observation = json.loads(batch[0][-1]["content"])
                    action = {"tool": "take_records", "arguments": {"list_id": observation["result_id"], "k": 5, "flag": 0}}
                else:
                    observation = json.loads(batch[0][-1]["content"])
                    action = {"tool": "answer", "arguments": {"type": "list", "result": {"result_id": observation["result_id"]}, "status": "answered"}}
                SchemaValidator(self_schema).validate(action)
                return [json.dumps(action)]
        result, log = run_data_agent(engine, Replay())
        self.assertEqual(result, {"id": "q", "type": "list", "answer": [1, 2, 3, 4, 5]})
        self.assertEqual(len(log), 4)

    def test_database_adapter_preserves_types_and_allowlist(self):
        try: import duckdb
        except ImportError: self.skipTest("DuckDB dependency is unavailable")
        from src.ingest import BusinessDatabase, TableMetadata
        conn = duckdb.connect()
        try:
            conn.execute("create table allowed (id integer, amount decimal(10,2), d date, active boolean)")
            conn.execute("insert into allowed values (1, 1.25, '2026-01-01', true)")
            conn.execute("create table private (secret varchar)")
            metadata = TableMetadata("allowed", [], 1, {"amount": "Original amount"}, {})
            db = BusinessDatabase("biz", conn, "README", {"allowed": metadata})
            source = source_from_database(db)
            self.assertEqual(set(source["tables"]), {"allowed"})
            self.assertEqual(source["tables"]["allowed"]["rows"][0]["amount"], Decimal("1.25"))
            self.assertEqual([s["data_type"] for s in source["tables"]["allowed"]["schema"]], ["integer", "number", "date", "boolean"])
        finally: conn.close()

    def test_adapter_without_native_database_and_date_submission(self):
        from types import SimpleNamespace
        class Cursor:
            description = [("id", "INTEGER"), ("amount", "DECIMAL(12,2)"), ("d", "DATE"), ("active", "BOOLEAN"), ("ratio", "DOUBLE")]
            def fetchall(self): return [(1, Decimal("1.25"), date(2026, 1, 1), True, 0.1)]
        class Connection:
            def execute(self, query):
                self.query = query
                return Cursor()
        db = SimpleNamespace(conn=Connection(), readme_text="README", tables={"allowed": SimpleNamespace(column_mapping={"amount": "Amount"})})
        source = source_from_database(db)
        self.assertEqual(db.conn.query, 'SELECT * FROM main."allowed"')
        self.assertEqual(source["tables"]["allowed"]["rows"][0]["ratio"], Decimal("0.1"))
        self.assertEqual(source["tables"]["allowed"]["schema"][1]["description"], "Amount")
        rid = self.call("derive", mode="date_range", start="2026-01-01", end="2026-01-01", step="day", output_name="d")["result_id"]
        self.assertEqual(self.call("answer", type="string", status="answered", result={"result_id": rid})["submission"], {"id": "q", "type": "date", "answer": "2026-01-01"})

    def test_window_aggregates_do_not_cross_partitions(self):
        rid = self.table([{"g": "a", "t": 1, "v": 2}, {"g": "b", "t": 1, "v": 100}, {"g": "a", "t": 2, "v": 3}])
        running = self.window(rid, "running_sum", {}, partitions=["g"])
        self.assertEqual([r["out"] for r in self.rows(running)], [2, 100, 5])
        rolling = self.window(rid, "rolling_sum", {"frame": "rows", "preceding": 1, "following": 1, "min_periods": 1}, partitions=["g"])
        self.assertEqual([r["out"] for r in self.rows(rolling)], [5, 100, 5])

    def test_window_rejects_inapplicable_config_and_bad_types(self):
        rid = self.table([{"t": 1, "v": "text"}])
        self.error("window", list_id=rid, partition_by=[], order_by=[], operation="lag", value_column="v", config={"offset": 1}, output_column="out")
        self.error("window", list_id=rid, partition_by=[], order_by=[key("t")], operation="lag", value_column="v", config={"offset": 0}, output_column="out")
        self.error("window", list_id=rid, partition_by=[], order_by=[key("t")], operation="rank", value_column=None, config={"offset": 1}, output_column="out")
        self.error("window", "TYPE_ERROR", list_id=rid, partition_by=[], order_by=[key("t")], operation="running_sum", value_column="v", config={}, output_column="out")

    def test_empty_derivation_still_validates_all_references(self):
        rid = self.table([], {"v": "integer"})
        self.error("derive", "UNKNOWN_COLUMN", mode="column", list_id=rid, output_name="new", expression=op("if", lit(True), lit(1), col("missing")))
        self.error("get_list", "UNKNOWN_COLUMN", list_id=rid, conditions=op("eq", col("missing"), lit(1)), flag=0)

    def test_schema_file_matches_export_and_error_paths(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(json.loads((root / "docs/data-agent-tools.schema.json").read_text(encoding="utf-8")), action_schema())
        error = self.error("derive", mode="column", list_id="anything", output_name="x", expression=op("add", lit(1)))
        self.assertIn("expression", error["error"]["path"])

    def test_agent_recovers_invalid_action_and_rejects_free_code(self):
        class Replay:
            step = 0
            def generate_structured_batch(self, batch, schema_cls, max_tokens):
                self.step += 1
                if self.step == 1: return ['{"tool":"execute_sql","arguments":{"sql":"select 1"}}']
                if self.step == 2:
                    assert json.loads(batch[0][-1]["content"])["ok"] is False
                    return ['{"tool":"derive","arguments":{"mode":"scalar","output_name":"x","expression":{"literal":3}}}']
                rid = json.loads(batch[0][-1]["content"])["result_id"]
                return [json.dumps({"tool": "answer", "arguments": {"type": "number", "status": "answered", "result": {"result_id": rid}}})]
        prediction, log = run_data_agent(self.engine, Replay())
        self.assertEqual(prediction["answer"], 3)
        self.assertFalse(log[0]["observation"]["ok"])

    def test_history_compaction_keeps_ids_source_rules_and_latest_observation(self):
        class Replay:
            step = 0
            def generate_structured_batch(self, batch, schema_cls, max_tokens):
                self.step += 1
                if self.step == 1: return ['{"tool":"inspect_source","arguments":{"source_id":"source"}}']
                if self.step < 9:
                    return [json.dumps({"tool": "derive", "arguments": {"mode": "scalar", "output_name": "x", "expression": lit(self.step)}})]
                manifest = json.loads(batch[0][2]["content"])["registry_manifest"]
                assert len(manifest) == 7
                assert any('Use documented definitions.' in m['content'] for m in batch[0])
                rid = json.loads(batch[0][-1]["content"])["result_id"]
                return [json.dumps({"tool": "answer", "arguments": {"type": "number", "status": "answered", "result": {"result_id": rid}}})]
        prediction, _ = run_data_agent(self.engine, Replay())
        self.assertEqual(prediction["answer"], 8)

    def test_submission_percent_and_date_mapping_without_question_heuristics(self):
        self.engine.submission_type = "percent"
        result = self.call("answer", type="number", status="answered", result={"literal": 12.5})
        self.assertEqual(result["submission"], {"id": "q", "type": "percent", "answer": 12.5})
        self.engine.submission_type = "date"
        self.assertEqual(self.call("answer", type="string", status="answered", result={"literal": "2026-01"})["submission"]["type"], "date")
        class Replay:
            def generate_structured_batch(self, messages, schema, max_tokens): return ['{"answer_type":"percent"}', '{"answer_type":"date"}', 'invalid']
        self.assertEqual(submission_intents([{"question": "a"}, {"question": "b"}, {"question": "c"}], Replay()), ["percent", "date", None])

    def test_supplied_calendar_is_data_without_time_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIsNone(calendar_source(root))
            (root / "calendar.csv").write_text("date,lunar_day,holiday\n2026-01-01,13,\n", encoding="utf-8")
            source = calendar_source(root)
            self.assertEqual(source["tables"]["calendar"]["rows"], [{"date": "2026-01-01", "lunar_day": "13", "holiday": None}])
            self.engine.sources["calendar"] = source
            inspected = self.call("inspect_source", source_id="calendar")
            self.assertEqual(inspected["tables"][0]["schema"][0]["data_type"], "string")
            self.engine.sources["source"]["timezone"] = "UTC"
            expression = {"op": "date_part", "args": [lit("2026-01-01T12:00:00")], "data_type": "timestamp", "unit": "hour"}
            self.assertEqual(self.call("derive", mode="scalar", output_name="hour", expression=expression)["value"], 12)

    def test_date_membership_and_scalar_array_type_safety(self):
        rid = self.call("derive", mode="date_range", start="2026-01-01", end="2026-01-02", step="day", output_name="d")["result_id"]
        self.assertEqual(self.result_rows("get_list", list_id=rid, conditions=op("in", col("d"), lit(["2026-01-02", None])), flag=0), [{"d": date(2026, 1, 2)}])
        array_id = self.call("derive", mode="scalar", output_name="values", expression=lit([1, True]))["result_id"]
        self.error("valid", "TYPE_ERROR", conditions=op("in", lit(1), {"scalar": array_id}))

    def test_structured_prompt_budget_never_deletes_rules_or_json(self):
        from src.prompt_budget import fit_messages
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs): return "\n".join(m["content"] for m in messages)
            def encode(self, text, **kwargs): return list(text)
        messages = [{"role": "system", "content": "DATA_AGENT_STRUCTURED_V1\ncontract"}, {"role": "user", "content": '{"rules":"' + "x"*2000 + '"}'}]
        with self.assertRaisesRegex(ValueError, "Structured data-agent context exceeds"):
            fit_messages(Tokenizer(), messages, 100)
        text, _ = fit_messages(Tokenizer(), messages, 5000)
        self.assertIn(messages[-1]["content"], text)


if __name__ == "__main__": unittest.main()
