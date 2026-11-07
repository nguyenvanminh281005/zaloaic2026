"""Immutable, typed in-process relational engine. No model supplied code is executed."""
from __future__ import annotations

import calendar
from bisect import bisect_left, bisect_right
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, localcontext, ROUND_HALF_UP
from functools import cmp_to_key
import math
import re
import uuid
from zoneinfo import ZoneInfo

from src.data_schema import SchemaValidator

from src.data_contract import tool_schema, CONDITION_OPS, TOOL_SCHEMAS
from src.result_contract import SubmissionFormatter


class DataError(Exception):
    def __init__(self, code, message, path="$", details=None):
        super().__init__(message)
        self.code, self.path, self.details = code, path, details or {}


def require(test, message, path="$", code="INVALID_ARGUMENT"):
    if not test:
        raise DataError(code, message, path)


def dtype(value):
    if value is None: return "null"
    if isinstance(value, bool): return "boolean"
    if isinstance(value, int): return "integer"
    if isinstance(value, (float, Decimal)): return "number"
    if isinstance(value, datetime): return "timestamp"
    if isinstance(value, date): return "date"
    if isinstance(value, str): return "string"
    if isinstance(value, (list, tuple)): return "array"
    raise DataError("TYPE_ERROR", f"Unsupported value type: {type(value).__name__}")


NUMERIC = {"integer", "number"}


def compatible(a, b):
    return a == b or "null" in (a, b) or {a, b} <= NUMERIC


def merged(types):
    result = "null"
    for typ in types:
        require(compatible(result, typ), f"Incompatible types: {result}, {typ}", code="TYPE_ERROR")
        if typ != "null": result = "number" if "number" in (result, typ) else typ
    return result


def wire(value):
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, (datetime, date)): return value.isoformat()
    if isinstance(value, dict): return {k: wire(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [wire(v) for v in value]
    return value


def frozen(value):
    if isinstance(value, list): return tuple(frozen(v) for v in value)
    return (dtype(value), value) if isinstance(value, bool) else value


def add_months(value, n):
    year, month = divmod(value.year * 12 + value.month - 1 + n, 12)
    month += 1
    return value.replace(year=year, month=month, day=min(value.day, calendar.monthrange(year, month)[1]))


@dataclass(frozen=True)
class ListResult:
    schema: tuple
    rows: tuple
    order: tuple
    lineage: dict


@dataclass(frozen=True)
class ScalarResult:
    data_type: str
    value: object
    lineage: dict


class DataEngine(SubmissionFormatter):
    def __init__(self, sources, question=None, submission_type=None):
        # Source objects are created by trusted backend adapters only.
        self.sources = sources
        self.question = question or {"id": ""}
        self.submission_type = submission_type
        self._registry = {}
        self.submission = None
        self._inputs = []
        self._operation = {}
        self._validators = {name: SchemaValidator(tool_schema(name)) for name in TOOL_SCHEMAS}

    def _get(self, rid, cls=ListResult):
        require(rid in self._registry, f"Unknown result ID: {rid}", code="UNKNOWN_ID")
        result = self._registry[rid]
        require(isinstance(result, cls), f"Wrong result kind: {rid}", code="TYPE_ERROR")
        self._inputs.append(rid)
        return result

    def _source(self, sid):
        require(sid in self.sources, f"Source not authorized: {sid}", "$.source_id", "SOURCE_DENIED")
        return self.sources[sid]

    def _timezone(self):
        zones = {s.get("timezone") for s in self.sources.values()
                 if s.get("timezone") is not None or any(c["data_type"] == "timestamp" for t in s.get("tables", {}).values() for c in t["schema"])}
        require(len(zones) == 1 and None not in zones, "Timestamp operations require explicit consistent source timezone", code="TIMEZONE_REQUIRED")
        return ZoneInfo(next(iter(zones)))

    def _new_id(self, prefix):
        rid = prefix + uuid.uuid4().hex
        while rid in self._registry: rid = prefix + uuid.uuid4().hex
        return rid

    def _list(self, schema, rows, order=(), warnings=None, **extra):
        names = [s["name"] for s in schema]
        require(len(set(names)) == len(names), "Duplicate schema columns")
        rows = [deepcopy(row) for row in rows]
        for row in rows:
            require(list(row) == names, "Row shape does not match schema")
            for col in schema:
                require(compatible(dtype(row[col["name"]]), col["data_type"]), f"Value type mismatch: {col['name']}", code="TYPE_ERROR")
                if isinstance(row[col["name"]], Decimal): require(row[col["name"]].is_finite(), "Non-finite result", code="TYPE_ERROR")
        rid = self._new_id("L_")
        self._registry[rid] = ListResult(tuple(deepcopy(schema)), tuple(rows), tuple(deepcopy(order)), self._lineage())
        return {"ok": True, "result_id": rid, "schema": deepcopy(list(schema)), "row_count": len(rows), "preview": wire(rows[:3]), "order_by": wire(order), "warnings": warnings or [], **extra}

    def _scalar(self, typ, value, **extra):
        require(compatible(typ, dtype(value)), "Scalar result type mismatch", code="TYPE_ERROR")
        if isinstance(value, Decimal): require(value.is_finite(), "Non-finite result", code="TYPE_ERROR")
        rid = self._new_id("S_")
        self._registry[rid] = ScalarResult(typ, value, self._lineage())
        return {"ok": True, "result_id": rid, "data_type": typ, "value": wire(value), "warnings": [], **extra}

    def _lineage(self):
        return {"input_ids": list(dict.fromkeys(self._inputs)), "operation": deepcopy(self._operation)}

    def call(self, tool, arguments):
        try:
            require(tool in self._validators, f"Unknown tool: {tool}", "$.tool", "UNKNOWN_TOOL")
            self._budget(arguments)
            errors = list(self._validators[tool].iter_errors(arguments))
            if errors:
                err = errors[0]
                path = "$" + "".join(f"[{x}]" if isinstance(x, int) else f".{x}" for x in err.absolute_path)
                raise DataError("SCHEMA_ERROR", err.message, path)
            self._inputs, self._operation = [], {"tool": tool, "arguments": deepcopy(arguments)}
            with localcontext() as ctx:
                ctx.prec = 38
                result = getattr(self, "_" + tool)(**arguments)
            return wire(result)
        except DataError as exc:
            return {"ok": False, "error": {"code": exc.code, "message": str(exc), "path": exc.path, "details": wire(exc.details)}}
        except (ValueError, TypeError, KeyError, ArithmeticError, OverflowError) as exc:
            return {"ok": False, "error": {"code": "EXECUTION_ERROR", "message": str(exc), "path": "$", "details": {}}}

    @staticmethod
    def _budget(arguments):
        # Check before recursive JSON Schema validation (including malformed/deep trees).
        stack = [(arguments, 0, False)]
        nodes = 0
        while stack:
            value, depth, inside = stack.pop()
            if isinstance(value, dict):
                expr = bool(set(value) & {"op", "literal", "scalar", "column"}) and not ("direction" in value or "as" in value)
                depth = depth + 1 if expr else depth
                if expr:
                    nodes += 1
                    require(depth <= 12 and nodes <= 200, "Expression exceeds 12 levels or 200 nodes", code="EXPRESSION_LIMIT")
                stack.extend((v, depth, inside or expr) for v in value.values())
            elif isinstance(value, list):
                stack.extend((v, depth, inside) for v in value)
            elif isinstance(value, float):
                require(math.isfinite(value), "Non-finite numbers forbidden", code="TYPE_ERROR")

    @staticmethod
    def _cols(result, columns):
        schema = {x["name"]: x["data_type"] for x in result.schema}
        require(len(columns) == len(set(columns)), "Duplicate column names")
        for col in columns:
            require(col in schema, f"Unknown column: {col}", f"$.columns.{col}", "UNKNOWN_COLUMN")
        return schema

    def _infer(self, expr, columns=None, sides=None, condition=False, path="$.expression"):
        if "literal" in expr:
            val = expr["literal"]
            return dtype(val)
        if "scalar" in expr: return self._get(expr["scalar"], ScalarResult).data_type
        if "column" in expr:
            schema = sides.get(expr.get("side")) if sides is not None else columns
            require(schema is not None and (sides is not None or "side" not in expr), "Column reference not allowed here", path, "TYPE_ERROR")
            require(expr["column"] in schema, f"Unknown column: {expr['column']}", path, "UNKNOWN_COLUMN")
            return schema[expr["column"]]
        op = expr["op"]
        require(not condition or op in CONDITION_OPS, "Only condition operators allowed", path)
        types = [self._infer(x, columns, sides, condition, f"{path}.args[{i}]") for i, x in enumerate(expr["args"])]
        def typed(indices, allowed):
            require(all(types[i] in allowed | {"null"} for i in indices), f"{op}: invalid operand types {types}", path, "TYPE_ERROR")
        if op in ("and", "or", "not"):
            typed(range(len(types)), {"boolean"}); return "boolean"
        if op in ("is_null", "is_not_null"): return "boolean"
        if op in ("eq", "ne", "lt", "le", "gt", "ge", "between"):
            if "date" in types or "timestamp" in types:
                temporal = "timestamp" if "timestamp" in types else "date"
                if temporal == "timestamp": self._timezone()
                require(all(t in (temporal, "string", "null") for t in types), "Incompatible temporal comparison", path, "TYPE_ERROR")
                for typ, arg in zip(types, expr["args"]):
                    if typ == "string" and "literal" in arg:
                        (date.fromisoformat if temporal == "date" else datetime.fromisoformat)(arg["literal"])
            else:
                merged(types)
            require(all(t != "array" for t in types), "Cannot compare arrays", path, "TYPE_ERROR")
            return "boolean"
        if op in ("like", "contains"):
            typed(range(2), {"string"}); return "boolean"
        if op == "in":
            typed([1], {"array"})
            rhs = expr["args"][1]
            values = rhs.get("literal") if "literal" in rhs else self._registry[rhs["scalar"]].value if "scalar" in rhs else None
            if isinstance(values, list):
                for value in values:
                    if types[0] in ("date", "timestamp") and isinstance(value, str):
                        (date.fromisoformat if types[0] == "date" else datetime.fromisoformat)(value)
                    else: merged([types[0], dtype(value)])
            if types[0] == "timestamp": self._timezone()
            return "boolean"
        if op in ("add", "sub", "mul", "div", "mod", "abs", "round"):
            typed(range(len(types)), NUMERIC)
            if op == "round": typed([1], {"integer"})
            return "number" if op == "div" else merged(types[:1] if op == "round" else types)
        if op == "if":
            typed([0], {"boolean"}); return merged(types[1:])
        if op == "coalesce": return merged(types)
        if op in ("lower", "upper", "trim", "concat", "replace"):
            typed(range(len(types)), {"string"}); return "string"
        if op.startswith("date_"):
            dt = expr["data_type"]
            typed([0], {dt, "string"})
            if op == "date_diff": typed([1], {dt, "string"})
            if op == "date_add": typed([1], {"integer"})
            require(dt == "timestamp" or expr["unit"] not in ("hour", "minute", "second"), "Sub-day units require timestamp", path)
            if dt == "timestamp":
                self._timezone()
            return dt if op == "date_add" else "integer"
        raise DataError("INVALID_OPERATOR", f"Unsupported operator {op}", path)

    def _eval(self, expr, row=None, sides=None):
        if "literal" in expr:
            value = expr["literal"]
            return Decimal(str(value)) if isinstance(value, float) else value
        if "scalar" in expr: return self._registry[expr["scalar"]].value
        if "column" in expr: return (sides[expr["side"]] if sides is not None else row)[expr["column"]]
        op, args = expr["op"], expr["args"]
        run = lambda x: self._eval(x, row, sides)
        if op == "if": return run(args[1] if run(args[0]) is True else args[2])
        if op == "coalesce":
            for arg in args:
                value = run(arg)
                if value is not None: return value
            return None
        vals = [run(x) for x in args]
        if op in ("eq", "ne", "lt", "le", "gt", "ge", "between", "in"):
            flattened = [v for v in vals if v is not None and not isinstance(v, list)]
            temporal = next((v for v in flattened if isinstance(v, (date, datetime))), None)
            if temporal is not None:
                parse = datetime.fromisoformat if isinstance(temporal, datetime) else date.fromisoformat
                def normalize(value):
                    if value is None: return None
                    if isinstance(value, str): value = parse(value)
                    if isinstance(temporal, datetime):
                        zone = self._timezone()
                        value = value.replace(tzinfo=zone) if value.tzinfo is None else value.astimezone(zone)
                    return value
                vals = [[normalize(x) for x in v] if isinstance(v, list) else normalize(v) for v in vals]
        if op == "is_null": return vals[0] is None
        if op == "is_not_null": return vals[0] is not None
        if op == "and": return False if False in vals else None if None in vals else True
        if op == "or": return True if True in vals else None if None in vals else False
        if op == "not": return None if vals[0] is None else not vals[0]
        if op == "in":
            if vals[0] is None or vals[1] is None: return None
            for value in vals[1]: require(compatible(dtype(vals[0]), dtype(value)), "IN array element type mismatch", code="TYPE_ERROR")
            return True if vals[0] in vals[1] else None if None in vals[1] else False
        if op == "between":
            a, lo, hi = vals
            lower = None if a is None or lo is None else a >= lo
            upper = None if a is None or hi is None else a <= hi
            return False if lower is False or upper is False else None if lower is None or upper is None else True
        if any(v is None for v in vals): return None
        a = vals[0]; b = vals[1] if len(vals) > 1 else None
        if op == "eq": return a == b
        if op == "ne": return a != b
        if op == "lt": return a < b
        if op == "le": return a <= b
        if op == "gt": return a > b
        if op == "ge": return a >= b
        if op == "contains": return b in a
        if op == "like": return re.fullmatch("".join(".*" if c == "%" else "." if c == "_" else re.escape(c) for c in b), a, re.S) is not None
        if op in ("div", "mod"): require(b != 0, "Division/modulo by zero", code="DIVISION_BY_ZERO")
        if op == "add": return a + b
        if op == "sub": return a - b
        if op == "mul": return a * b
        if op == "div": return Decimal(str(a)) / Decimal(str(b))
        if op == "mod": return a % b
        if op == "abs": return abs(a)
        if op == "round": return Decimal(str(a)).quantize(Decimal(1).scaleb(-b), rounding=ROUND_HALF_UP)
        if op == "lower": return a.lower()
        if op == "upper": return a.upper()
        if op == "trim": return a.strip()
        if op == "concat": return "".join(vals)
        if op == "replace": return a.replace(b, vals[2])
        if op.startswith("date_"):
            def parse(value):
                if expr["data_type"] == "date":
                    require(not isinstance(value, datetime), "date expression received timestamp", code="TYPE_ERROR")
                    return date.fromisoformat(value) if isinstance(value, str) else value
                dt = datetime.fromisoformat(value) if isinstance(value, str) else value
                zone = self._timezone()
                return dt.replace(tzinfo=zone) if dt.tzinfo is None else dt.astimezone(zone)
            a, unit = parse(a), expr["unit"]
            if op == "date_part": return a.isoweekday() if unit == "weekday" else getattr(a, unit)
            if op == "date_add":
                return add_months(a, b * (12 if unit == "year" else 1)) if unit in ("month", "year") else a + timedelta(**{unit + "s": b})
            b = parse(b)
            if unit == "year": return b.year - a.year
            if unit == "month": return (b.year - a.year) * 12 + b.month - a.month
            if unit == "day": return (b.date() - a.date()).days if isinstance(a, datetime) else (b-a).days
            return int((b-a).total_seconds() / {"hour": 3600, "minute": 60, "second": 1}[unit])
        raise DataError("INVALID_OPERATOR", op)

    def _condition(self, conditions, result=None, sides=None):
        typ = self._infer(conditions, self._cols(result, []) if result else None, sides, True, "$.conditions")
        require(typ in ("boolean", "null"), "Condition must be boolean", "$.conditions", "TYPE_ERROR")

    def _inspect_source(self, source_id):
        source = self._source(source_id)
        return {"ok": True, "source_id": source_id, "readme": source.get("readme", ""), "rulebook": source.get("rulebook", ""),
                "documents": source.get("documents", []), "timezone": source.get("timezone"), "tables": [{"table_name": n, "schema": deepcopy(t["schema"]), "preview": wire(t["rows"][:3])} for n, t in source["tables"].items()], "warnings": []}

    def _load_list(self, source_id, table_name):
        source = self._source(source_id)
        require(table_name in source["tables"], "Table not authorized", "$.table_name", "SOURCE_DENIED")
        table = source["tables"][table_name]
        self._inputs.append(source_id)
        return self._list(table["schema"], table["rows"], table.get("order", ()))

    def _get_list(self, list_id, conditions, flag):
        source = self._get(list_id); self._condition(conditions, source)
        values = [self._eval(conditions, row) for row in source.rows]
        rows = [row for row, value in zip(source.rows, values) if value is (False if flag else True)]
        return self._list(source.schema, rows, source.order, unknown_count=sum(v is None for v in values))

    def _distinct_list(self, list_id, key_spec):
        source = self._get(list_id)
        columns = key_spec.get("columns", [c["name"] for c in source.schema]); self._cols(source, columns)
        seen, rows = set(), []
        for row in source.rows:
            key = tuple(frozen(row[c]) for c in columns)
            if key not in seen: seen.add(key); rows.append(row)
        return self._list(source.schema, rows, source.order)

    def _take_records(self, list_id, k, flag):
        source = self._get(list_id)
        return self._list(source.schema, source.rows[:k] if not flag else source.rows[-k:] if k else [], source.order)

    def _sorted(self, result, keys, rows=None):
        schema = self._cols(result, [k["column"] for k in keys])
        require(all(schema[k["column"]] != "array" for k in keys), "Array sort is unsupported", code="TYPE_ERROR")
        def compare(a, b):
            for key in keys:
                x, y = a[key["column"]], b[key["column"]]
                if x is None or y is None:
                    cmp = 0 if x is y else (-1 if x is None else 1) * (1 if key["nulls"] == "first" else -1)
                else: cmp = ((x > y) - (x < y)) * (1 if key["direction"] == "asc" else -1)
                if cmp: return cmp
            return 0
        return sorted(result.rows if rows is None else rows, key=cmp_to_key(compare))

    def _sort_of_list(self, list_id, sort_keys):
        source = self._get(list_id)
        return self._list(source.schema, self._sorted(source, sort_keys), sort_keys)

    def _adjust_list(self, list_id, columns, flag):
        source = self._get(list_id); self._cols(source, columns)
        require(not flag or columns, "Keep mode requires nonempty columns")
        names = columns if flag else [s["name"] for s in source.schema if s["name"] not in columns]
        schema = {s["name"]: s for s in source.schema}
        order = []
        for sort_key in source.order:
            if sort_key["column"] not in names: break
            order.append(sort_key)
        return self._list([schema[n] for n in names], [{n: row[n] for n in names} for row in source.rows], order)

    def _derive(self, mode, output_name, **spec):
        if mode == "date_range":
            start, end = date.fromisoformat(spec["start"]), date.fromisoformat(spec["end"])
            require(start <= end, "start must be <= end")
            require(spec["step"] != "month" or start.day == end.day == 1, "Month endpoints must be first of month")
            rows = []; current = start
            while current <= end:
                rows.append({output_name: current})
                if current == end: break
                current = add_months(current, 1) if spec["step"] == "month" else current + timedelta(days=1)
            return self._list([{"name": output_name, "data_type": "date"}], rows, [{"column": output_name, "direction": "asc", "nulls": "last"}])
        source = self._get(spec["list_id"]) if mode == "column" else None
        schema = self._cols(source, []) if source else None
        require(schema is None or output_name not in schema, "Cannot overwrite existing column", "$.output_name")
        typ = self._infer(spec["expression"], schema)
        if mode == "scalar": return self._scalar(typ, self._eval(spec["expression"]))
        rows = []
        for i, row in enumerate(source.rows):
            try: rows.append({**row, output_name: self._eval(spec["expression"], row)})
            except DataError as exc:
                exc.path = f"$.rows[{i}].expression"; raise
        return self._list([*source.schema, {"name": output_name, "data_type": typ}], rows, source.order)

    def _group_by(self, list_id, keys, aggregations):
        source = self._get(list_id); schema = self._cols(source, keys)
        aliases = [a["as"] for a in aggregations]
        require(len(set(aliases)) == len(aliases) and not set(aliases) & set(keys), "Duplicate aggregate alias")
        out_schema = [s for k in keys for s in source.schema if s["name"] == k]
        for agg in aggregations:
            col, op = agg["column"], agg["op"]
            if col is not None: self._cols(source, [col])
            if op in ("sum", "avg"): require(schema[col] in NUMERIC | {"null"}, f"{op} requires numeric column", code="TYPE_ERROR")
            if op in ("min", "max"): require(schema[col] != "array", f"{op} cannot aggregate array", code="TYPE_ERROR")
            out_schema.append({"name": agg["as"], "data_type": "integer" if op.startswith("count") else "number" if op == "avg" else schema[col]})
        groups = {} if keys else {(): []}
        for row in source.rows: groups.setdefault(tuple(frozen(row[k]) for k in keys), []).append(row)
        rows = []
        for members in groups.values():
            row = {k: members[0][k] for k in keys}
            for agg in aggregations:
                col, op = agg["column"], agg["op"]
                vals = [r[col] for r in members if r[col] is not None] if col else []
                if op == "count": value = len(members) if col is None else len(vals)
                elif op == "count_distinct": value = len({frozen(v) for v in vals})
                elif not vals: value = None
                elif op == "sum": value = sum(vals)
                elif op == "avg": value = Decimal(str(sum(vals))) / len(vals)
                elif op == "min": value = min(vals)
                else: value = max(vals)
                row[agg["as"]] = value
            rows.append(row)
        return self._list(out_schema, rows)

    def _match_records(self, left_id, right_id, conditions, mode, cardinality, projection):
        left, right = self._get(left_id), self._get(right_id)
        schemas = {"left": self._cols(left, []), "right": self._cols(right, [])}
        self._condition(conditions, sides=schemas)
        aliases = [p["as"] for p in projection]
        require(len(aliases) == len(set(aliases)), "Duplicate projection aliases")
        out_schema = []
        for p in projection:
            require(mode not in ("semi", "anti") or p["side"] == "left", "semi/anti projection must be left only")
            require(p["column"] in schemas[p["side"]], f"Unknown projection column {p['column']}", code="UNKNOWN_COLUMN")
            out_schema.append({"name": p["as"], "data_type": schemas[p["side"]][p["column"]]})
        # Equality conjuncts provide candidate indexing; the complete condition is
        # still evaluated, so additional range/NULL/logic predicates retain semantics.
        def equality_keys(expr):
            if expr.get("op") == "and":
                return [pair for arg in expr["args"] for pair in equality_keys(arg)]
            if expr.get("op") == "eq":
                a, b = expr["args"]
                if a.get("side") == "right" and b.get("side") == "left": a, b = b, a
                if a.get("side") == "left" and b.get("side") == "right":
                    ta, tb = schemas["left"][a["column"]], schemas["right"][b["column"]]
                    if ta == tb or {ta, tb} <= NUMERIC: return [(a["column"], b["column"])]
            return []
        join_keys = equality_keys(conditions)
        index = {}
        if join_keys:
            for j, rrow in enumerate(right.rows):
                values = tuple(frozen(rrow[r]) for _, r in join_keys)
                if None not in values: index.setdefault(values, []).append(j)
        matches, right_counts = [], [0] * len(right.rows)
        for lrow in left.rows:
            matched = []
            candidates = index.get(tuple(frozen(lrow[l]) for l, _ in join_keys), []) if join_keys else range(len(right.rows))
            for j in candidates:
                rrow = right.rows[j]
                if self._eval(conditions, sides={"left": lrow, "right": rrow}) is True:
                    matched.append(j); right_counts[j] += 1
            matches.append(matched)
        if cardinality in ("one_to_one", "many_to_one"):
            require(all(len(m) <= 1 for m in matches), "Left record has multiple right partners", code="CARDINALITY_VIOLATION")
        if cardinality in ("one_to_one", "one_to_many"):
            require(all(n <= 1 for n in right_counts), "Right record has multiple left partners", code="CARDINALITY_VIOLATION")
        rows = []
        for lrow, matched in zip(left.rows, matches):
            if mode == "semi": partners = [None] if matched else []
            elif mode == "anti": partners = [] if matched else [None]
            else: partners = matched or ([None] if mode == "left" else [])
            for j in partners:
                rows.append({p["as"]: lrow[p["column"]] if p["side"] == "left" else None if j is None else right.rows[j][p["column"]] for p in projection})
        return self._list(out_schema, rows, warnings=["many_to_many may multiply records and aggregates"] if cardinality == "many_to_many" else [])

    def _concat_lists(self, list_ids):
        sources = [self._get(rid) for rid in list_ids]
        schema = [dict(c) for c in sources[0].schema]
        for source in sources[1:]:
            require([c["name"] for c in schema] == [c["name"] for c in source.schema], "Schema names/order mismatch", code="SCHEMA_MISMATCH")
            for a, b in zip(schema, source.schema):
                # Numeric widening is representational only; stored values are never coerced.
                a["data_type"] = merged([a["data_type"], b["data_type"]])
        return self._list(schema, [r for s in sources for r in s.rows])

    def _valid(self, conditions):
        self._condition(conditions)
        value = self._eval(conditions)
        return self._scalar("boolean", value, status="UNKNOWN" if value is None else "TRUE" if value else "FALSE")

    def _valid_list(self, list_id, conditions):
        source = self._get(list_id); self._condition(conditions, source)
        vals = [self._eval(conditions, r) for r in source.rows]
        true = sum(v is True for v in vals); false = sum(v is False for v in vals); unknown = sum(v is None for v in vals)
        return {"ok": True, "status": "EMPTY" if not vals else "FALSE" if false else "UNKNOWN" if unknown else "TRUE", "row_count": len(vals),
                "true_count": true, "false_count": false, "unknown_count": unknown,
                "samples": wire([{"record": r, "status": "UNKNOWN" if v is None else "FALSE"} for r, v in zip(source.rows, vals) if v is not True][:3]), "warnings": []}

    def _window(self, list_id, partition_by, order_by, operation, value_column, config, output_column):
        source = self._get(list_id); schema = self._cols(source, partition_by)
        require(output_column not in schema, "Cannot overwrite output column")
        self._sorted(source, order_by, [])
        if value_column is not None: self._cols(source, [value_column])
        if operation in ("running_sum", "rolling_sum", "rolling_avg"):
            require(schema[value_column] in NUMERIC | {"null"}, "Window aggregate requires numeric values", code="TYPE_ERROR")
        if config.get("frame") == "time":
            self._cols(source, [config["time_column"]])
            require(schema[config["time_column"]] == "date", "time_column must have date type", code="TYPE_ERROR")
            require(all(r[config["time_column"]] is not None for r in source.rows), "time frame requires non-NULL dates")
        groups = {}
        for i, row in enumerate(source.rows): groups.setdefault(tuple(frozen(row[k]) for k in partition_by), []).append((i, row))
        output = [None] * len(source.rows)
        for members in groups.values():
            ordered = self._sorted(source, order_by, [r for _, r in members])
            indices = {id(r): i for i, r in members}
            order_keys = [tuple(frozen(r[k["column"]]) for k in order_by) for r in ordered]
            if operation in ("lag", "lead", "row_number") or config.get("frame") == "rows":
                require(len(order_keys) == len(set(order_keys)), "Order is not unique in partition; supply additional tie-breaker key", code="NON_UNIQUE_ORDER")
            # Prefix sums/counts keep large row/time frames linear after sorting.
            numeric = operation in ("running_sum", "rolling_sum", "rolling_avg")
            prefix, counts = [0], [0]
            if numeric:
                frame_order = sorted(ordered, key=lambda r: r[config["time_column"]]) if config.get("frame") == "time" else ordered
                times = [r[config["time_column"]] for r in frame_order] if config.get("frame") == "time" else []
                for r in frame_order:
                    value = r[value_column]
                    prefix.append(prefix[-1] + (value if value is not None else 0))
                    counts.append(counts[-1] + (value is not None))
            dense, rank = 0, 0
            for pos, row in enumerate(ordered):
                if pos == 0 or order_keys[pos] != order_keys[pos-1]: dense += 1; rank = pos + 1
                if operation == "row_number": value = pos + 1
                elif operation == "rank": value = rank
                elif operation == "dense_rank": value = dense
                elif operation in ("lag", "lead"):
                    target = pos + config["offset"] * (-1 if operation == "lag" else 1)
                    value = ordered[target][value_column] if 0 <= target < len(ordered) else None
                else:
                    if operation == "running_sum":
                        lo_index, hi_index = 0, pos + 1
                    else:
                        if config["frame"] == "rows":
                            lo_index, hi_index = max(0, pos-config["preceding"]), min(len(ordered), pos+config["following"]+1)
                        else:
                            current = row[config["time_column"]]
                            lo = current - timedelta(days=config["preceding_days"]); hi = current + timedelta(days=config["following_days"])
                            lo_index, hi_index = bisect_left(times, lo), bisect_right(times, hi)
                    count = counts[hi_index] - counts[lo_index]
                    value = prefix[hi_index] - prefix[lo_index] if count and count >= config.get("min_periods", 0) else None
                    if value is not None and operation == "rolling_avg": value = Decimal(str(value)) / count
                output[indices[id(row)]] = value
        typ = "integer" if operation in ("rank", "dense_rank", "row_number") else "number" if operation == "rolling_avg" else schema[value_column]
        return self._list([*source.schema, {"name": output_column, "data_type": typ}], [{**r, output_column: v} for r, v in zip(source.rows, output)], source.order)

    def _answer(self, type, result, status):
        if status != "answered":
            record = {"kind": "value", "value": {"status": "unanswerable" if status == "unanswerable" else "abstain", "reason": result["reason"]}}
            submission = self._answer_from_result(record, "unanswerable" if status == "unanswerable" else "abstain")
        else:
            if "result_id" in result:
                rid = result["result_id"]
                require(rid in self._registry, f"Unknown result ID: {rid}", code="UNKNOWN_ID")
                value = self._registry[rid]; self._inputs.append(rid)
                if isinstance(value, ListResult):
                    columns = [c["name"] for c in value.schema]
                    record = {"kind": "table", "columns": columns, "rows": [[r[c] for c in columns] for r in value.rows]}
                else: record = {"kind": "value", "value": value.value}
            else:
                literal = result["literal"]
                # Formatter intentionally accepts tables/lists; reject arbitrary literal objects.
                require(type != "table" or isinstance(literal, dict) and set(literal) == {"columns", "rows"}, "Table literal requires columns/rows")
                if type == "table": require(len(set(literal["columns"])) == len(literal["columns"]), "Table columns must be unique")
                require(type != "list" or isinstance(literal, list), "List literal requires array")
                record = {"kind": "value", "value": literal}
            # The tool has one string type; the established submission contract
            # additionally has date. Map a typed date cell without guessing from
            # question wording or treating arbitrary text as a date.
            answer_type = type
            if type == "number" and self.submission_type == "percent": answer_type = "percent"
            if type == "string" and self.submission_type == "date": answer_type = "date"
            if type == "string":
                cell = record.get("value") if record["kind"] == "value" else record["rows"][0][0] if len(record["rows"]) == 1 and len(record["columns"]) == 1 else None
                if isinstance(cell, date) and not isinstance(cell, datetime): answer_type = "date"
            submission = self._answer_from_result(record, answer_type)
        self.submission = submission
        return {"ok": True, "status": status, "submission": submission, "warnings": []}
