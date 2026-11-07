"""Named relational tools. Full results stay in DuckDB; observations contain previews only."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, DecimalException, localcontext
import re
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from src.atomic_tools import AtomicError, AtomicRunner, _ORD, _q
from src.standard_tools import StandardTools, key
from src.tools import find_direct_joins


CATALOG = {
    "calculate_columns": "source_id, column_a, column_b, operator, output_column: tính hai cột cùng dòng với +,-,*,/; mode=auto/numeric/text, null_value thay NULL khi khai rõ, on_error=null/error; trả cột kết quả và diagnostics, giữ mọi dòng",
    "join_rows": "left_id, right_id, key_mapping, how: nối hai bảng/kết quả theo cặp khóa trái:phải; how=inner/left/right/full/semi/anti/cross (mặc định inner); right_columns chọn/đổi tên cột phải, suffix xử lý cột trùng; có thể dùng relation_id thay key_mapping",
    "select_columns": "source_id, columns: chọn/đổi tên cột để trình bày; columns=[tên cột hoặc {column,name}], giữ nguyên các dòng và thứ tự",
    "distinct_rows": "source_id, columns: tập giá trị/khóa khác nhau, chỉ giữ các cột đã chọn; bỏ columns để bỏ dòng trùng trên toàn bộ cột",
    "summarize_related": "source_id, related_result_id, key_mapping, measures: tổng hợp tập phải theo khóa rồi gắn kết quả vào từng dòng trái, không nhân dòng; measures như aggregate, thêm default nếu muốn giá trị khi không có dòng liên quan",
    "latest_rows": "source_id, partition_keys, sort_keys: giữ dòng mới nhất của mỗi nhóm theo sort_keys (thứ tự ưu tiên mới nhất trước); lọc cutoff trước tool này",
    "filter_rows": "source_id, predicate: lọc bằng cây AND/OR/NOT; lá {column, op, value}, op = eq/ne/gt/ge/lt/le/in/between/contains/is_null/not_null",
    "filter_related": "source_id, relation_id, related_result_id: giữ dòng có khóa liên quan trong kết quả đã chọn (EXISTS, không nhân dòng)",
    "aggregate": "source_id, group_keys, measures: group_keys=[tên cột hoặc {column,grain:day/month,name}]; measures=[{name,op:sum/count/count_distinct/min/max/avg/weighted_avg,column,distinct?:bool,weight?,default?}]. Với op=count, distinct=true đếm giá trị duy nhất của column; false/mặc định đếm mọi dòng/giá trị không NULL.",
    "derive_columns": "source_id, expressions: [{name, expression}]; {column}, {value}, {result_id,column} (1 dòng), hoặc {op,args}; op=add/sub/mul/div/pct/pct_change/floor/mod/age_days/date/month/year/hour/weekday/coalesce/greatest/least/case; case có when/then/else",
    "sort_rows": "source_id, sort_keys: [{column, desc:true/false}], NULL ở cuối",
    "take_rows": "source_id, offset, count: lấy một đoạn sau sort_rows",
    "difference_keys": "left_id, right_id, key_mapping: {cột_trái:cột_phải}, lấy A không có trong B",
    "lookup_fields": "source_id, relation_id, fields: [cột ở bảng liên quan hoặc {column,name}], gắn thuộc tính theo khóa; name đổi tên để phân biệt ngày mua/ngày trả",
    "inventory_at": "business_id, cutoff: tồn theo sản phẩm/lô tại ngày YYYY-MM-DD; chỉ dùng snapshot đúng ngày, không lấy tồn hiện tại thay lịch sử",
    "receivables_at": "business_id, cutoff: nợ từng đơn/khách đến hết ngày, trừ khoản trả đến ngày đó, chặn trả thừa bù đơn khác",
    "price_at": "product_id, effective_at, unit_id: giá hiệu lực gần nhất không sau ngày hỏi, đúng sản phẩm và đơn vị",
    "convert_quantity": "source_id, product_key, quantity_field, from_unit_field, target_unit_id: thêm converted_quantity và target_unit_id, hệ số riêng từng sản phẩm",
    "split_quantity": "source_id, quantity_field, units_per_pack: thêm whole_packs và remainder; units_per_pack là số dương hoặc {column}",
}


class ResultStep(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$", description="result_id của tool, duy nhất trong câu hỏi")
    tool: Literal[tuple(CATALOG)]
    source_id: str | None = None
    column_a: str | None = None
    column_b: str | None = None
    operator: Literal["+", "-", "*", "/"] | None = None
    output_column: str | None = None
    mode: Literal["auto", "numeric", "text"] = "auto"
    null_value: str | int | float | None = None
    on_error: Literal["null", "error"] = "null"
    predicate: dict[str, Any] | None = None
    relation_id: str | None = None
    related_result_id: str | None = None
    group_keys: list[Any] = Field(default_factory=list)
    measures: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Measures; count accepts distinct=true to count unique values in column instead of repeated rows.",
    )
    expressions: list[dict[str, Any]] = Field(default_factory=list)
    sort_keys: list[dict[str, Any]] = Field(default_factory=list)
    offset: int = Field(default=0, ge=0)
    count: int = Field(default=10, ge=0)
    left_id: str | None = None
    right_id: str | None = None
    key_mapping: dict[str, str] = Field(default_factory=dict)
    how: Literal["inner", "left", "right", "full", "outer", "semi", "anti", "cross"] = "inner"
    right_columns: list[Any] = Field(default_factory=list)
    suffix: str = "_right"
    fields: list[Any] = Field(default_factory=list)
    columns: list[Any] = Field(default_factory=list)
    partition_keys: list[str] = Field(default_factory=list)
    business_id: str | None = None
    cutoff: str | None = None
    product_id: str | None = None
    effective_at: str | None = None
    unit_id: str | None = None
    product_key: str | None = None
    quantity_field: str | None = None
    from_unit_field: str | None = None
    target_unit_id: str | None = None
    units_per_pack: Any = None

    @model_validator(mode="after")
    def validate_arguments(self):
        required = {
            "calculate_columns": ("source_id", "column_a", "column_b", "operator", "output_column"),
            "join_rows": ("left_id", "right_id"),
            "select_columns": ("source_id",),
            "distinct_rows": ("source_id",),
            "summarize_related": ("source_id", "related_result_id", "key_mapping", "measures"),
            "latest_rows": ("source_id", "partition_keys", "sort_keys"),
            "filter_rows": ("source_id", "predicate"),
            "filter_related": ("source_id", "relation_id", "related_result_id"),
            "aggregate": ("source_id", "measures"),
            "derive_columns": ("source_id", "expressions"),
            "sort_rows": ("source_id", "sort_keys"),
            "take_rows": ("source_id",),
            "difference_keys": ("left_id", "right_id", "key_mapping"),
            "lookup_fields": ("source_id", "relation_id", "fields"),
            "inventory_at": ("business_id", "cutoff"),
            "receivables_at": ("business_id", "cutoff"),
            "price_at": ("product_id", "effective_at", "unit_id"),
            "convert_quantity": ("source_id", "product_key", "quantity_field", "from_unit_field", "target_unit_id"),
            "split_quantity": ("source_id", "quantity_field", "units_per_pack"),
        }[self.tool]
        for name in required:
            if getattr(self,name) is None:
                raise ValueError(f"{self.tool} cần {name}")
        if self.tool in ("aggregate", "summarize_related"):
            for measure in self.measures:
                op = measure.get("op", measure.get("agg", "")).lower().replace(" ", "_")
                if "distinct" in measure and not isinstance(measure["distinct"], bool):
                    raise ValueError("distinct phải là true hoặc false.")
                if measure.get("distinct") and op != "count":
                    raise ValueError("distinct chỉ dùng với measure op='count'; dùng count_distinct hoặc distinct_rows khi cần.")
                if measure.get("distinct") and not measure.get("column"):
                    raise ValueError("count distinct cần column; không thể dùng COUNT(DISTINCT *).")
        return self


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    keys: dict[str, str]


def registered_relations(db) -> dict[str, Relation]:
    """Use the same data-backed links as schema exploration, including renamed keys and names.

    Filtering uses EXISTS, so both one-to-many and many-to-one directions are useful.
    Field lookups check target uniqueness only when they actually attach fields.
    """
    cached = getattr(db, "_result_tool_relations", None)
    if cached is not None:
        return cached
    out = {}
    joins = {}
    semantic = StandardTools(db)
    role_columns = {table:{role:semantic.column(table,role) for role in ('product','product_name','order','customer','customer_name')}
                    for table in db.tables}
    for source, sm in db.tables.items():
        for target, tm in db.tables.items():
            if source == target:
                continue
            for join in find_direct_joins(db, source, target, joins):
                left, right = join['left'], join['right']
                out[f"{source}.{left}->{target}.{right}"] = Relation(source,target,{left:right})
            # Export headers also use short names such as "hang" or "sku".
            # Link columns with the same semantic role when actual values overlap.
            for role,left in role_columns[source].items():
                right = role_columns[target][role]
                if not left or not right:
                    continue
                rid = f'{source}.{left}->{target}.{right}'
                if rid not in out and db.conn.execute(
                    f'SELECT 1 FROM {_q(source)} s JOIN {_q(target)} t '
                    f'ON CAST(s.{_q(left)} AS VARCHAR)=CAST(t.{_q(right)} AS VARCHAR) LIMIT 1'
                ).fetchone():
                    out[rid] = Relation(source,target,{left:right})
            # Small tables may contain fewer than the three overlapping keys used
            # by schema discovery. Shared identifier columns still describe a link.
            for col in sorted(set(sm.column_types) & set(tm.column_types)):
                if col.startswith("ma_") or col.endswith("_id"):
                    out[f"{source}.{col}->{target}.{col}"] = Relation(source,target,{col:col})
    db._result_tool_relations = out
    return out


class ResultRunner(AtomicRunner):
    def __init__(self, db, relations: dict[str, Relation] | None = None):
        super().__init__(db)
        self.relations = registered_relations(db) if relations is None else relations
        self.standard = StandardTools(db)
        self._calculation_functions = []

    def _materialize(self, sid, select_sql, params, base="", ordered=False):
        # Internal expression tables must never collide with a planner's result_id.
        return super()._materialize(uuid.uuid4().hex,select_sql,params,base,ordered)

    def col(self, frame, name, alias=""):
        function = re.fullmatch(r"(date|month|year|hour|weekday)\((.+)\)", name.strip())
        if function:
            op, column = function.groups()
            value = self.col(frame,column,alias)
            return self.date_part(op,value)
        if '.' in name:
            prefix, column = name.rsplit('.',1)
            if prefix == frame.base or self.results.get(prefix) is frame:
                name = column
        if name not in frame.visible():
            owners = [table for table,meta in self.db.tables.items() if name in meta.column_types]
            links = [rid for rid,rel in self.relations.items() if rel.source==frame.base and rel.target in owners]
            raise AtomicError(f"Cột không tồn tại: {name}; nguồn có {frame.visible()}; cột này ở {owners}; quan hệ từ nguồn: {links}")
        return (alias + "." if alias else "") + _q(name)

    @staticmethod
    def date_part(op, value):
        text = f"CAST({value} AS VARCHAR)"
        return {
            "date": f"CAST(SUBSTR({text},1,10) AS DATE)",
            "month": f"SUBSTR({text},1,7)",
            "year": f"SUBSTR({text},1,4)",
            "hour": f"TRY_CAST(REGEXP_EXTRACT({text}, '(\\d{{1,2}}):\\d{{2}}', 1) AS INTEGER)",
            "weekday": f"ISODOW(CAST(SUBSTR({text},1,10) AS DATE))",
        }[op]

    def expression(self, frame, expr, params):
        if not isinstance(expr, dict):
            raise AtomicError("Biểu thức phải là object có column/value/op/result_id")
        if set(expr) == {"column"}:
            return self.col(frame, expr["column"])
        if set(expr) == {"value"}:
            params.append(expr["value"])
            return "?"
        if set(expr) == {"result_id", "column"}:
            if expr["result_id"] not in self.results:
                raise AtomicError("result_id phải là kết quả tool đã chạy")
            other = self._frame(expr["result_id"])
            column = self.col(other, expr["column"])
            if self.conn.execute(f"SELECT COUNT(*) FROM {_q(other.name)}").fetchone()[0] != 1:
                raise AtomicError("Tham chiếu scalar cần kết quả đúng 1 dòng")
            return f"(SELECT {column} FROM {_q(other.name)})"
        op = expr.get("op")
        if op == "case":
            pred = self.predicate(frame, expr["when"], params)
            yes = self.expression(frame, expr["then"], params)
            no = self.expression(frame, expr["else"], params)
            return f"CASE WHEN {pred} THEN {yes} ELSE {no} END"
        args = [self.expression(frame, a, params) for a in expr.get("args", [])]
        if op in ("date", "month", "year", "hour", "weekday") and len(args)==1:
            return self.date_part(op,args[0])
        if op in ("coalesce", "greatest", "least") and args:
            return f"{op.upper()}({','.join(args)})"
        if op == "floor" and len(args) == 1:
            return f"FLOOR({args[0]})"
        if len(args) != 2:
            raise AtomicError(f"{op} cần 2 toán hạng")
        a, b = args
        if op in ("add", "sub", "mul"):
            return f"({a} {dict(add='+', sub='-', mul='*')[op]} {b})"
        # Each parameter appears once, including denominator and numerator.
        if op in ("div", "pct", "pct_change", "mod"):
            body = {"div": "x/y", "pct": "100*x/y", "pct_change": "100*(x-y)/y", "mod": "x-FLOOR(x/y)*y"}[op]
            return f"(SELECT CASE WHEN y=0 THEN error('division by zero') ELSE {body} END FROM (SELECT {a} AS x, {b} AS y))"
        if op == "age_days":
            return f"date_diff('day', CAST({a} AS DATE), CAST({b} AS DATE))"
        raise AtomicError(f"Phép tính không hợp lệ: {op}")

    def predicate(self, frame, pred, params):
        if isinstance(pred,list):
            pred = {"and": pred}
        if not isinstance(pred, dict):
            raise AtomicError("Thiếu predicate")
        pred = {k.lower():v for k,v in pred.items()}
        if str(pred.get('op','')).lower() in ('and','or','not'):
            pred = {pred['op'].lower():pred.get('args',pred.get('predicate'))}
        for op in ("and", "or", "not"):
            if op in pred:
                nodes = [pred[op]] if op == "not" else pred[op]
                if not nodes:
                    return 'TRUE' if op=='and' else 'FALSE'
                parts = [self.predicate(frame, p, params) for p in nodes]
                return f"NOT ({parts[0]})" if op == "not" else "(" + f" {op.upper()} ".join(parts) + ")"
        c = self.expression(frame,pred["expression"],params) if "expression" in pred else self.col(frame, pred["column"])
        op, value = pred["op"].lower(), pred.get("value",pred.get("values"))
        if op in ("is_null", "not_null"):
            return c + (" IS NULL" if op == "is_null" else " IS NOT NULL")
        if op in ("in", "not_in"):
            if not isinstance(value, list):
                raise AtomicError("in cần danh sách")
            params.extend(value)
            return f"{c} {'NOT IN' if op=='not_in' else 'IN'} ({','.join('?' for _ in value)})" if value else ('TRUE' if op=='not_in' else 'FALSE')
        if op == "between":
            if not isinstance(value, list) or len(value) != 2:
                raise AtomicError("between cần [start,end]")
            params.extend(value)
            return f"{c} BETWEEN ? AND ?"
        if op in ("contains", "not_contains", "contains_any", "not_contains_any"):
            values = value if isinstance(value,list) else [value]
            params.extend(values)
            expression = '('+' OR '.join(f"contains(lower(CAST({c} AS VARCHAR)), lower(?))" for _ in values)+')' if values else 'FALSE'
            return f'NOT ({expression})' if op.startswith('not_') else expression
        cmp = {"eq": "=", "ne": "!=", "gt": ">", "ge": ">=", "lt": "<", "le": "<=", "=": "=", "!=": "!=", ">": ">", ">=": ">=", "<": "<", "<=": "<="}.get(op)
        if cmp is None:
            raise AtomicError(f"Predicate op không hợp lệ: {op}")
        if pred.get("column2"):
            rhs = self.col(frame,pred['column2'])
        elif isinstance(value,dict):
            rhs = self.expression(frame,value,params)
        else:
            params.append(value)
            rhs = "?"
        return f"{c} {cmp} {rhs}"

    def relation(self, frame, rid):
        rel = self.relations.get(rid)
        if rel is None:
            raise AtomicError(f"Quan hệ chưa đăng ký: {rid}")
        if frame.base == rel.target or not frame.base and not all(k in frame.columns for k in rel.keys) and all(v in frame.columns for v in rel.keys.values()):
            rel = Relation(rel.target,rel.source,{v:k for k,v in rel.keys.items()})
        if frame.base and frame.base != rel.source:
            raise AtomicError("Quan hệ không thuộc bảng nguồn")
        for c in rel.keys:
            self.col(frame, c)
        return rel

    def run_step(self, st):
        t = st.tool
        if t == "calculate_columns":
            return self.calculate_columns(st)
        if t == "join_rows":
            return self.join(st)
        if t in ("inventory_at", "receivables_at", "price_at"):
            return self.domain(st)
        params = []
        if t == "difference_keys":
            left, right = self._frame(st.left_id), self._frame(st.right_id)
            if not st.key_mapping:
                raise AtomicError("key_mapping không được rỗng")
            join = " AND ".join(f"{self.col(left,k,'l')} IS NOT DISTINCT FROM {self.col(right,v,'r')}" for k,v in st.key_mapping.items())
            return self._materialize(st.id, f"SELECT l.* FROM {_q(left.name)} l WHERE NOT EXISTS (SELECT 1 FROM {_q(right.name)} r WHERE {join})", [], base=left.base, ordered=left.ordered)
        fr = self._frame(st.source_id)
        src = _q(fr.name)
        base, ordered = fr.base, fr.ordered
        if t == "filter_rows":
            sql = f"SELECT * FROM {src} WHERE {self.predicate(fr, st.predicate, params)}"
        elif t in ("select_columns", "distinct_rows"):
            requested = st.columns or st.fields or fr.visible()
            selections, names = [], []
            for item in requested:
                column, name = (item,item) if isinstance(item,str) else (item['column'],item.get('name',item['column']))
                selections.append(f"{self.col(fr,column)} AS {_q(name)}")
                names.append(name)
            if t == "select_columns" and fr.ordered:
                selections.append(_q(_ORD))
            if t == "distinct_rows":
                ordered = False
            sql = f"SELECT {'DISTINCT ' if t=='distinct_rows' else ''}{','.join(selections)} FROM {src}"
        elif t == "summarize_related":
            right = self._frame(st.related_result_id)
            keys = st.key_mapping
            if not keys:
                rel = self.relation(fr,st.relation_id)
                keys = rel.keys
            grouped = self.run_step(ResultStep(id=st.id+'_summary',tool='aggregate',source_id=st.related_result_id,
                                               group_keys=list(dict.fromkeys(keys.values())),measures=st.measures))
            condition = ' AND '.join(f"{self.col(fr,left,'l')} = {self.col(grouped,rightcol,'r')}" for left,rightcol in keys.items())
            selections = []
            for measure in st.measures:
                name = measure['name']
                expression = self.col(grouped,name,'r')
                if 'default' in measure:
                    expression = f"COALESCE({expression},?)"
                    params.append(measure['default'])
                elif measure.get('op',measure.get('agg','')).lower() in ('count','count_distinct'):
                    expression = f"COALESCE({expression},0)"
                selections.append(f"{expression} AS {_q(name)}")
            sql = f"SELECT l.*,{','.join(selections)} FROM {src} l LEFT JOIN {_q(grouped.name)} r ON {condition}"
        elif t == "latest_rows":
            groups = ','.join(self.col(fr,c) for c in (st.partition_keys or st.group_keys))
            keys = ','.join(self.col(fr,k.get('column',k.get('key'))) + (' DESC' if k.get('desc',True) else ' ASC') + ' NULLS LAST' for k in st.sort_keys)
            sql = f"SELECT * FROM {src} QUALIFY ROW_NUMBER() OVER (PARTITION BY {groups} ORDER BY {keys})=1"
            ordered = False
        elif t in ("filter_related", "lookup_fields"):
            rel = self.relation(fr, st.relation_id)
            if t == "filter_related" and st.related_result_id not in self.results:
                raise AtomicError("related_result_id phải là kết quả tool đã chạy")
            other = self._frame(st.related_result_id if t == "filter_related" else rel.target)
            if other.base not in ("", rel.target):
                raise AtomicError("Kết quả liên quan phải thuộc bảng đích hoặc tập khóa đã tổng hợp")
            join = " AND ".join(f"{self.col(fr,k,'l')} = {self.col(other,v,'r')}" for k,v in rel.keys.items())
            if t == "filter_related":
                sql = f"SELECT l.* FROM {src} l WHERE EXISTS (SELECT 1 FROM {_q(other.name)} r WHERE {join})"
            else:
                keys = ','.join(self.col(other,v) for v in rel.keys.values())
                if self.conn.execute(f"SELECT 1 FROM {_q(other.name)} GROUP BY {keys} HAVING COUNT(*)>1 LIMIT 1").fetchone():
                    raise AtomicError("Lookup cần khóa đích duy nhất")
                fields = []
                for item in (st.fields or st.columns):
                    column, name = (item,item) if isinstance(item,str) else (item['column'],item.get('name',item['column']))
                    if name in fr.columns:
                        raise AtomicError(f"Nguồn đã có cột {name}; đặt name khác cho thuộc tính {rel.target}.{column}")
                    fields.append(f"{self.col(other,column,'r')} AS {_q(name)}")
                fields = ','.join(fields)
                sql = f"SELECT l.*, {fields} FROM {src} l LEFT JOIN {_q(other.name)} r ON {join}"
        elif t == "aggregate":
            groups, selects, names = [], [], []
            for g in st.group_keys:
                if isinstance(g, str):
                    expr, name = self.col(fr,g), g
                else:
                    grain = g["grain"]
                    if grain not in ("day", "month"):
                        raise AtomicError("grain chỉ day/month")
                    expr = f"date_trunc('{grain}', CAST({self.col(fr,g['column'])} AS DATE))"
                    name = g.get("name", grain)
                selects.append(f"{expr} AS {_q(name)}")
                groups.append(str(len(selects)))
                names.append(name)
            for m in st.measures:
                op = m.get("op",m.get("agg","")).lower().replace(" ", "_")
                if op not in ("sum", "count", "count_distinct", "min", "max", "avg", "weighted_avg"):
                    raise AtomicError(f"Aggregate không hỗ trợ {op}")
                c = self.col(fr,m["column"]) if m.get("column") else "*"
                if c == "*" and op != "count":
                    raise AtomicError("Measure cần column")
                if op == "weighted_avg":
                    weight = self.col(fr,m.get('weight',m.get('column2','')))
                    pair = f'{c} IS NOT NULL AND {weight} IS NOT NULL'
                    expr = f'SUM(CASE WHEN {pair} THEN {c}*{weight} END)/NULLIF(SUM(CASE WHEN {pair} THEN {weight} END),0)'
                else:
                    if op == "count_distinct" or (op == "count" and m.get("distinct", False)):
                        if c == "*":
                            raise AtomicError("count distinct cần column; không thể dùng COUNT(DISTINCT *)")
                        expr = f"COUNT(DISTINCT {c})"
                    else:
                        expr = f"{op.upper()}({c})"
                if 'default' in m:
                    expr = f'COALESCE({expr},?)'
                    params.append(m['default'])
                selects.append(f"{expr} AS {_q(m['name'])}")
                names.append(m["name"])
            if not selects or len(names) != len(set(names)) or _ORD in names:
                raise AtomicError("aggregate cần cột nhóm hoặc measure với tên cột duy nhất")
            sql = f"SELECT {','.join(selects)} FROM {src}" + (" GROUP BY " + ','.join(groups) if groups else "")
            base, ordered = "", False
        elif t == "derive_columns":
            if not st.expressions:
                raise AtomicError("expressions không được rỗng")
            # Sequential expressions may refer to a column derived earlier in this call.
            for i, e in enumerate(st.expressions):
                name = e["name"]
                if name in fr.columns or name == _ORD:
                    raise AtomicError(f"Tên cột trùng: {name}")
                params = []
                expr = self.expression(fr,e["expression"],params)
                fr = self._materialize(f"{st.id}_expr_{i}",f"SELECT *, {expr} AS {_q(name)} FROM {_q(fr.name)}",params,base=base,ordered=ordered)
            return fr
        elif t == "sort_rows":
            if not st.sort_keys:
                raise AtomicError("sort_keys không được rỗng")
            keys = ','.join(self.col(fr,k.get('column',k.get('key'))) + (' DESC' if k.get('desc',False) else ' ASC') + ' NULLS LAST' for k in st.sort_keys)
            columns = ','.join(self.col(fr,c) for c in fr.visible())
            sql = f"SELECT {columns}, ROW_NUMBER() OVER (ORDER BY {keys}) AS {_q(_ORD)} FROM {src}"
            ordered = True
        elif t == "take_rows":
            order = f" ORDER BY {_q(_ORD)}" if ordered else ""
            sql = f"SELECT * FROM {src}{order} LIMIT {st.count} OFFSET {st.offset}"
        elif t == "split_quantity":
            qty = self.col(fr, st.quantity_field)
            pack = self.expression(fr, st.units_per_pack if isinstance(st.units_per_pack,dict) else {"value": st.units_per_pack},params)
            if any(c in fr.columns for c in ("whole_packs", "remainder")):
                raise AtomicError("Cột split đã tồn tại")
            sql = f"SELECT * EXCLUDE (_pack_size), CASE WHEN _pack_size<=0 OR _pack_size IS NULL THEN error('invalid pack size') ELSE FLOOR({qty}/_pack_size) END AS whole_packs, {qty}-FLOOR({qty}/_pack_size)*_pack_size AS remainder FROM (SELECT *, {pack} AS _pack_size FROM {src})"
        elif t == "convert_quantity":
            return self.convert(st,fr)
        else:
            raise AtomicError(f"Tool không hỗ trợ: {t}")
        return self._materialize(st.id,sql,params,base=base,ordered=ordered)

    def calculate_columns(self, st):
        """Typed row arithmetic with explicit null/string semantics, evaluated inside the backend.

        A VARCHAR-returning UDF avoids mixed numeric/text return types and performs
        exact Decimal arithmetic before casting to a stable DuckDB output type.
        It also works with the project's DuckDB >=1.1 rather than requiring TRY().
        """
        frame = self._frame(st.source_id)
        a, b = self.col(frame,st.column_a), self.col(frame,st.column_b)
        if st.output_column == _ORD:
            raise AtomicError('output_column cần khác cột thứ tự nội bộ _ord')
        description = self.conn.execute(f'DESCRIBE SELECT {a} AS operand_a, {b} AS operand_b FROM {_q(frame.name)}').fetchall()
        types = [item[1].upper() for item in description]
        numeric_types = {'TINYINT','SMALLINT','INTEGER','BIGINT','HUGEINT','UTINYINT','USMALLINT',
                         'UINTEGER','UBIGINT','UHUGEINT','FLOAT','DOUBLE','REAL'}
        numeric = lambda value: value in numeric_types or value.startswith('DECIMAL(')
        text_mode = st.mode=='text' or st.mode=='auto' and st.operator=='+' and not all(map(numeric,types))
        if text_mode and st.operator!='+':
            raise AtomicError('mode=text ghép chuỗi bằng +; dùng mode=numeric cho -, * hoặc /')
        if text_mode:
            output_type = 'VARCHAR'
        elif st.operator=='/' or any(not numeric(t) or any(f in t for f in ('DOUBLE','FLOAT','REAL')) for t in types):
            output_type = 'DOUBLE'
        else:
            replacement_scale = 0
            if st.null_value is not None:
                try:
                    replacement = Decimal(str(st.null_value))
                    if replacement.is_finite():
                        replacement_scale = max(0,-replacement.as_tuple().exponent)
                except DecimalException:
                    pass
            scales = [max(replacement_scale,int(m[1]) if (m:=re.search(r'DECIMAL\(\d+,\s*(\d+)\)',t)) else 0) for t in types]
            scale = sum(scales) if st.operator=='*' else max(scales)
            output_type = f'DECIMAL(38,{scale})' if (scale or any('DECIMAL' in t for t in types)) and scale<=38 else 'HUGEINT'
            if scale>38:
                output_type = 'DOUBLE'
        diagnostics = {name:0 for name in ('null_input_rows','null_filled_rows','invalid_number_rows',
                                           'non_finite_input_rows','division_by_zero_rows','arithmetic_error_rows')}
        numeric_text = re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$')

        def calculate(value_a,value_b):
            if value_a is None or value_b is None:
                diagnostics['null_input_rows'] += 1
                if st.null_value is None:
                    return None
                diagnostics['null_filled_rows'] += 1
                replacement = str(st.null_value)
                value_a = replacement if value_a is None else value_a
                value_b = replacement if value_b is None else value_b
            if text_mode:
                return value_a+value_b
            try:
                # Decimal accepts NaN/Infinity so they can be diagnosed separately.
                x, y = Decimal(value_a.strip()), Decimal(value_b.strip())
                if not x.is_finite() or not y.is_finite():
                    diagnostics['non_finite_input_rows'] += 1
                    return None
                if not numeric_text.fullmatch(value_a.strip()) or not numeric_text.fullmatch(value_b.strip()):
                    diagnostics['invalid_number_rows'] += 1
                    return None
            except (DecimalException,ValueError):
                diagnostics['invalid_number_rows'] += 1
                return None
            if st.operator=='/' and y==0:
                diagnostics['division_by_zero_rows'] += 1
                return None
            try:
                with localcontext() as context:
                    context.prec = max(80,len(x.as_tuple().digits)+len(y.as_tuple().digits)+2)
                    value = {'+':lambda:x+y,'-':lambda:x-y,'*':lambda:x*y,'/':lambda:x/y}[st.operator]()
                    if not value.is_finite():
                        diagnostics['arithmetic_error_rows'] += 1
                        return None
                    return format(value,'f') if output_type!='DOUBLE' and -38<=value.adjusted()<=38 else str(value)
            except (DecimalException,ArithmeticError):
                diagnostics['arithmetic_error_rows'] += 1
                return None

        function = self.prefix+'calculate_'+uuid.uuid4().hex
        self.conn.create_function(function,calculate,['VARCHAR','VARCHAR'],'VARCHAR',null_handling='special',side_effects=True)
        self._calculation_functions.append(function)
        raw_column = '_calc_'+uuid.uuid4().hex
        raw = self._materialize(st.id+'_raw',
            f'SELECT *, {_q(function)}(CAST({a} AS VARCHAR),CAST({b} AS VARCHAR)) AS {_q(raw_column)} FROM {_q(frame.name)}',
            [],base=frame.base,ordered=frame.ordered)
        value = _q(raw_column)
        cast = f'TRY_CAST({value} AS {output_type})'
        if text_mode:
            output, invalid = value, 'FALSE'
        else:
            invalid = f'{value} IS NOT NULL AND ({cast} IS NULL OR NOT isfinite({cast}))'
            output = f'CASE WHEN {invalid} THEN NULL ELSE {cast} END'
        diagnostics['out_of_range_rows'] = self.conn.execute(f'SELECT COUNT(*) FROM {_q(raw.name)} WHERE {invalid}').fetchone()[0]
        error_count = sum(count for name,count in diagnostics.items() if name not in ('null_input_rows','null_filled_rows'))
        if st.on_error=='error' and error_count:
            raise AtomicError(f'calculate_columns: {error_count} dòng không tính được; {diagnostics}')
        columns = [self.col(frame,column) for column in frame.visible() if column!=st.output_column]
        if frame.ordered:
            columns.append(_q(_ORD))
        result = self._materialize(st.id,
            f"SELECT {','.join(columns+[output+' AS '+_q(st.output_column)])} FROM {_q(raw.name)}",
            [],base=frame.base,ordered=frame.ordered)
        result.provenance = {'operation':'calculate_columns','column_a':st.column_a,'column_b':st.column_b,
                             'operator':st.operator,'output_column':st.output_column,
                             'mode':'text' if text_mode else 'numeric','output_type':output_type,
                             'null_value':st.null_value,'on_error':st.on_error,'diagnostics':diagnostics}
        return result

    def close(self):
        try:
            super().close()
        finally:
            for function in self._calculation_functions:
                self.conn.remove_function(function)
            self._calculation_functions.clear()

    def join(self, st):
        """A single relational operation: no hidden filtering, grouping or row limits."""
        left, right = self._frame(st.left_id), self._frame(st.right_id)
        how = 'full' if st.how == 'outer' else st.how
        keys = st.key_mapping
        if not keys and st.relation_id:
            keys = self.relation(left,st.relation_id).keys
        if not keys and how != 'cross':
            raise AtomicError('join_rows cần key_mapping hoặc relation_id; how=cross dùng cho tích hai tập')
        condition = ' AND '.join(f"{self.col(left,a,'l')} = {self.col(right,b,'r')}" for a,b in keys.items())
        preserve_order = left.ordered and how in ('inner','left','semi','anti')
        if how in ('semi','anti'):
            sql = f"SELECT l.* FROM {_q(left.name)} l WHERE {'NOT ' if how=='anti' else ''}EXISTS (SELECT 1 FROM {_q(right.name)} r WHERE {condition})"
            result = self._materialize(st.id,sql,[],base=left.base,ordered=preserve_order)
        else:
            selections = []
            for column in left.visible():
                value = self.col(left,column,'l')
                if how in ('full','right') and keys.get(column)==column:
                    value = f"COALESCE({value},{self.col(right,column,'r')})"
                selections.append(f"{value} AS {_q(column)}")
            used = set(left.visible())
            for item in st.right_columns or right.visible():
                column, name = (item,item) if isinstance(item,str) else (item['column'],item.get('name',item['column']))
                if not st.right_columns and keys.get(column)==column:
                    continue  # Shared join key is already in the left columns.
                if name in used:
                    candidate = name+(st.suffix or '_right')
                    name, index = candidate, 2
                    while name in used:
                        name, index = f'{candidate}_{index}', index+1
                used.add(name)
                selections.append(f"{self.col(right,column,'r')} AS {_q(name)}")
            if preserve_order:
                order = f'l.{_q(_ORD)}' + (f',r.{_q(_ORD)}' if right.ordered else '')
                selections.append(f'ROW_NUMBER() OVER (ORDER BY {order}) AS {_q(_ORD)}')
            clause = 'CROSS JOIN' if how=='cross' else f'{how.upper()} JOIN'
            sql = f"SELECT {','.join(selections)} FROM {_q(left.name)} l {clause} {_q(right.name)} r"
            if how!='cross':
                sql += f' ON {condition}'
            result = self._materialize(st.id,sql,[],ordered=preserve_order)
        result.provenance = {
            'operation':'join_rows','how':how,'key_mapping':keys,
            'left_id':st.left_id,'right_id':st.right_id,
            'left_rows':self.conn.execute(f'SELECT COUNT(*) FROM {_q(left.name)}').fetchone()[0],
            'right_rows':self.conn.execute(f'SELECT COUNT(*) FROM {_q(right.name)}').fetchone()[0],
        }
        return result

    def one(self, *roles):
        candidates = self.standard.candidates(*roles)
        if len(candidates) != 1:
            raise AtomicError(f"Không xác định duy nhất nguồn cho {roles}: {[t for t,_ in candidates]}")
        return candidates[0]

    def named_source(self, role_aliases):
        """Match explicit semantic headers, never confuse transaction dates with price validity."""
        candidates = []
        for table, meta in self.db.tables.items():
            mapping = {}
            for role, aliases in role_aliases.items():
                matches = [c for c in meta.column_types if key(c) in aliases or key(meta.column_mapping.get(c,c)) in aliases]
                if len(matches) == 1:
                    mapping[role] = matches[0]
            if len(mapping) == len(role_aliases):
                candidates.append((table,mapping))
        if len(candidates) != 1:
            raise AtomicError(f"Không xác định duy nhất nguồn nghiệp vụ: {[t for t,_ in candidates]}")
        return candidates[0]

    def convert(self, st, fr):
        registries = []
        for source in self.db.tables:
            mapping = {role:self.standard.column(source,role) for role in ("large_unit","conversion_factor")}
            mapping['product'] = self.standard.column(source,'product') or self.standard.column(source,'product_name')
            if all(mapping.values()):
                registries.append((source,mapping))
        if len(registries)!=1:
            raise AtomicError(f"Các nguồn quy đổi sản phẩm/đơn vị/hệ số: {[t for t,_ in registries]}")
        table, cols = registries[0]
        candidates = []
        for candidate in self.db.tables:
            mapping = {'product':self.standard.column(candidate,'product') or self.standard.column(candidate,'product_name'),
                       'base_unit':self.standard.column(candidate,'base_unit')}
            if not all(mapping.values()):
                continue
            pk = _q(mapping['product'])
            n, unique = self.conn.execute(f"SELECT COUNT(*), COUNT(DISTINCT {pk}) FROM {_q(candidate)}").fetchone()
            if n and n == unique and candidate != table:
                candidates.append((candidate,mapping))
        if not candidates:
            raise AtomicError("Chưa có dữ liệu đơn vị cơ bản theo sản phẩm")
        # Build a product/unit registry including the explicitly recorded base unit.
        base_units = ' UNION ALL '.join(f"SELECT {_q(mapping['product'])}, {_q(mapping['base_unit'])}, 1 FROM {_q(source)}" for source,mapping in candidates)
        registry = f"SELECT {_q(cols['product'])} AS product, {_q(cols['large_unit'])} AS unit, CAST({_q(cols['conversion_factor'])} AS DOUBLE) AS factor FROM {_q(table)} UNION ALL {base_units}"
        if self.conn.execute(f"SELECT 1 FROM ({registry}) GROUP BY product,unit HAVING COUNT(DISTINCT factor)!=1 OR COUNT(factor)!=COUNT(*) OR MIN(factor)<=0 LIMIT 1").fetchone():
            raise AtomicError("Hệ số quy đổi thiếu, không dương hoặc mâu thuẫn")
        registry = f"SELECT DISTINCT * FROM ({registry})"
        p = self.col(fr,st.product_key,'s')
        u = self.col(fr,st.from_unit_field,'s')
        qty = self.col(fr,st.quantity_field,'s')
        if any(c in fr.columns for c in ("converted_quantity", "target_unit_id")):
            raise AtomicError("Cột quy đổi đã tồn tại")
        sql = f"WITH units AS ({registry}) SELECT s.*, CASE WHEN a.factor IS NULL OR b.factor IS NULL THEN error('missing product unit conversion') ELSE {qty}*a.factor/b.factor END AS converted_quantity, ? AS target_unit_id FROM {_q(fr.name)} s LEFT JOIN units a ON {p}=a.product AND {u}=a.unit LEFT JOIN units b ON {p}=b.product AND b.unit=?"
        return self._materialize(st.id,sql,[st.target_unit_id,st.target_unit_id],base=fr.base,ordered=fr.ordered)

    def domain(self, st):
        if st.tool != "price_at" and st.business_id != self.db.business_id:
            raise AtomicError("business_id không khớp business hiện tại")
        cutoff = date.fromisoformat(st.effective_at if st.tool == "price_at" else st.cutoff).isoformat()
        if st.tool == "inventory_at":
            candidates = []
            for candidate in self.db.tables:
                product = self.standard.column(candidate,"product") or self.standard.column(candidate,"product_name")
                stock = self.standard.column(candidate,"stock")
                if product and stock:
                    candidates.append((candidate,{"product":product,"stock":stock}))
            if st.source_id:
                candidates = [(t,c) for t,c in candidates if t==st.source_id]
            if len(candidates)!=1:
                raise AtomicError(f"Nguồn tồn kho cần cột sản phẩm và lượng tồn; các nguồn: {[t for t,_ in candidates]}")
            table, cols = candidates[0]
            fr = self._frame(table)
            date_column = self.standard.column(table,"placed")
            if date_column:
                day = _q(date_column)
                sql = f"SELECT * FROM {_q(table)} WHERE CAST({day} AS DATE)=CAST(? AS DATE)"
                params = [cutoff]
                if not self.conn.execute(sql+' LIMIT 1',params).fetchone():
                    raise AtomicError("Không có snapshot tồn đúng ngày; cần sổ biến động/đầu kỳ để tính tồn lịch sử")
            else:
                from src.schema import strip_accents
                readme = strip_accents(self.db.readme_text)
                end = re.search(r'du lieu (?:co )?den (?:het )?(\d{1,2})[/-](\d{1,2})[/-](\d{4})',readme)
                snapshot_date = date(int(end[3]),int(end[2]),int(end[1])).isoformat() if end else None
                if not re.search(r'ton[^\n]*cuoi ngay cuoi co du lieu',readme) or cutoff!=snapshot_date:
                    raise AtomicError(f"Báo cáo {table} không có ngày từng dòng; README ghi ngày cuối {snapshot_date}. Cần snapshot đúng cutoff hoặc sổ biến động.")
                sql, params = f"SELECT * FROM {_q(table)}", []
            keys = [cols['product']]
            lot = self.standard.column(table,'lot_id')
            if lot:
                keys.append(lot)
            result = self._materialize(st.id,sql,params,base=fr.base)
            if self.conn.execute(f"SELECT 1 FROM {_q(result.name)} GROUP BY {','.join(_q(k) for k in keys)} HAVING COUNT(*)>1 LIMIT 1").fetchone():
                raise AtomicError("Snapshot tồn trùng sản phẩm/lô")
            cost = self.standard.column(table,"cost")
            if cost:
                result = self._materialize(st.id + '_cost',f"SELECT *, {_q(cols['stock'])}*{_q(cost)} AS inventory_value FROM {_q(result.name)}",[],base=fr.base)
            result.provenance = {"cutoff":cutoff,"source":table,"date_source":date_column or "README: tồn cuối ngày cuối có dữ liệu"}
            return result
        if st.tool == "price_at":
            from src.standard_tools import ROLES
            table, cols = self.named_source({
                "product": ROLES['product'],
                "effective": ("ngayhieuluc","hieuluctu","effectiveat","effectivefrom","validfrom","ngayapdung"),
                "unit": ROLES['sales_unit'] + ("unitid",),
                "price": ("giaban","giabanhieuluc","dongia","price","saleprice"),
            })
            p,d,u = (_q(cols[k]) for k in ("product","effective","unit"))
            sql = f"SELECT * FROM {_q(table)} WHERE {p}=? AND {u}=? AND CAST({d} AS DATE)<=CAST(? AS DATE) QUALIFY DENSE_RANK() OVER (ORDER BY {d} DESC)=1"
            result = self._materialize(st.id,sql,[st.product_id,st.unit_id,cutoff],base=table)
            n = self.conn.execute(f"SELECT COUNT(*) FROM {_q(result.name)}").fetchone()[0]
            if n != 1:
                raise AtomicError("Không có giá hiệu lực duy nhất cho sản phẩm/đơn vị/ngày")
            return result
        # Receivables need order and dated payment ledgers; current balance is insufficient.
        table, cols = self.one("order", "placed", "customer", "total", "status")
        payments = [(t,c) for t,c in self.standard.candidates("order", "paid_at", "amount") if t!=table and not self.standard.column(t,"product") and not self.standard.column(t,"status")]
        if len(payments) != 1:
            raise AtomicError("Không xác định duy nhất sổ thanh toán")
        payments, pc = payments[0]
        if table == payments:
            raise AtomicError("Cần sổ thanh toán riêng có ngày để tái dựng công nợ")
        order,datecol,customer,total,status = (_q(cols[k]) for k in ("order","placed","customer","total","status"))
        if self.conn.execute(f"SELECT 1 FROM {_q(table)} GROUP BY {order} HAVING COUNT(*)>1 LIMIT 1").fetchone():
            raise AtomicError("Sổ đơn cần duy nhất mã đơn")
        method = self.standard.column(table,"method")
        channel = self.standard.column(table,"sales_channel")
        if not method:
            raise AtomicError("Thiếu phương thức để xác nhận loại trừ COD/sàn khỏi công nợ")
        for source, fields in ((table,[cols['order'],cols['placed'],cols['total'],cols['status'],method]),(payments,[pc['order'],pc['paid_at'],pc['amount']])):
            missing = ' OR '.join(f"{_q(c)} IS NULL" for c in fields)
            if self.conn.execute(f"SELECT 1 FROM {_q(source)} WHERE {missing} LIMIT 1").fetchone():
                raise AtomicError("Sổ công nợ thiếu ngày, số tiền, khóa hoặc thông tin loại trừ")
        platform = f" AND NOT regexp_matches(lower(COALESCE(o.{_q(channel)},'')), 'sàn|shopee|lazada|tiki|tiktok|marketplace')" if channel else ""
        order_cols = ','.join(f'o.{_q(c)}' for c in self.db.tables[table].column_types if c != 'balance')
        sql = f"WITH paid AS (SELECT {_q(pc['order'])} AS order_id, SUM({_q(pc['amount'])}) AS paid FROM {_q(payments)} WHERE CAST({_q(pc['paid_at'])} AS DATE)<=CAST(? AS DATE) GROUP BY 1) SELECT {order_cols}, GREATEST(o.{total}-COALESCE(p.paid,0),0) AS balance FROM {_q(table)} o LEFT JOIN paid p ON o.{order}=p.order_id WHERE CAST(o.{datecol} AS DATE)<=CAST(? AS DATE) AND NOT regexp_matches(lower(o.{status}), 'hủy|huỷ|cancel') AND NOT regexp_matches(lower(o.{_q(method)}), 'cod|thu hộ|thu ho|shopee|lazada|tiktok|sàn|san tmdt|marketplace')" + platform
        return self._materialize(st.id,sql,[cutoff,cutoff],base=table)


def run_result_steps(db, steps, answer_source, *, relations=None, rulebook_text=""):
    runner = ResultRunner(db, relations)
    runner.rulebook_text = rulebook_text
    logs, errors, columns, rows = [], [], [], []
    try:
        for step in steps:
            try:
                if step.id in runner.results or step.id in db.tables:
                    raise AtomicError(f"result_id bị trùng: {step.id}")
                result = runner.run_step(step)
                runner.results[step.id] = result
                log = runner.preview(step.id,result)
                log.update(result_id=step.id,tool=step.tool,
                           column_types={c:result.columns[c] for c in result.visible()},
                           input_ids=[ref for ref in (step.source_id,step.left_id,step.right_id,step.related_result_id) if ref])
                if getattr(result,'provenance',None):
                    log['provenance'] = result.provenance
                logs.append(log)
            except Exception as exc:
                errors.append(f"{step.id} ({step.tool}): {exc}")
                logs.append({"result_id":step.id,"tool":step.tool,"error":str(exc)})
                break
        if not errors:
            refs = answer_source or [steps[-1].id]
            outputs = []
            for ref in refs:
                rid, _, column = ref.partition('.')
                if rid not in runner.results:
                    raise AtomicError(f"answer_source phải là kết quả tool đã chạy: {rid}")
                result = runner._frame(rid)
                cols = [column] if column else result.visible()
                for c in cols:
                    runner.col(result,c)
                order = f" ORDER BY {_q(_ORD)}" if result.ordered else ""
                values = runner.conn.execute(f"SELECT {','.join(_q(c) for c in cols)} FROM {_q(result.name)}{order}").fetchall()
                outputs.append((cols,values))
            if len(outputs)==1:
                columns,rows = outputs[0]
            else:
                if any(len(c)!=1 or len(r)!=1 for c,r in outputs):
                    raise AtomicError("Nhiều answer_source phải đều là 1 dòng 1 cột")
                columns,rows = refs,[[r[0][0] for _,r in outputs]]
    except Exception as exc:
        errors.append(str(exc))
    finally:
        runner.close()
    from src.atomic_tools import AtomicOutcome
    return AtomicOutcome(results=runner.results,logs=logs,errors=errors,columns=columns,rows=rows)


def result_tool_prompt(db=None):
    relations = registered_relations(db) if db is not None else {}
    return """\nIII. TOOL TÍNH TOÁN QUA RESULT_ID
Một step có id, tool và các tham số có tên. id trở thành result_id; source_id nhận tên bảng gốc
hoặc một result_id trước đó. Mỗi tool trả một bảng được lưu đầy đủ trong backend, cùng schema và preview.
Các phép xử lý dùng công cụ dưới đây; backend thực hiện SQL, bạn mô tả thao tác bằng JSON.

DANH SÁCH TOOL:
""" + '\n'.join(f"- `{name}`({args}) -> result_id" for name,args in CATALOG.items()) + """

CÁCH VIẾT THAM SỐ:
- calculate_columns: {"source_id":"r1","column_a":"doanh_thu","column_b":"gia_von",
  "operator":"-","output_column":"lai"}. Tool tính từng dòng, giữ nguyên dòng và thứ tự.
  Hai cột từ hai nguồn thì join_rows trước. mode=auto: + giữa hai cột số là cộng số,
  + có cột không phải số là nối chuỗi; -, *, / tính số, chuỗi số có thể chuyển sang số.
  Với "12" + "3", auto cho "123"; mode=numeric cho 15. mode=text chỉ dùng +.
  Mặc định NULL truyền vào kết quả; null_value=0 thay bằng 0, null_value="" thay bằng chuỗi rỗng.
  Chia 0, chuỗi không phải số, NaN/Infinity và kết quả vượt kiểu dữ liệu trả NULL,
  thống kê trong provenance.diagnostics. on_error=error dừng bước khi gặp lỗi số học/chuyển số;
  NULL đầu vào vẫn là thiếu dữ liệu thông thường. output_column đã có sẽ được thay trong kết quả mới.
- predicate: {"and":[điều_kiện,...]}, {"or":[...]}, {"not":điều_kiện}.
  Ví dụ {"column":"date(ngay)","op":"between","value":["2025-01-01","2025-01-31"]}.
  eq/ne/gt/ge/lt/le cũng có thể viết =/!=/>/>=/</<=. in/not_in nhận danh sách;
  contains nhận chuỗi; contains_any nhận nhiều lựa chọn. value có thể là {"column":"ngay_mua"}
  hoặc {"result_id":"r2","column":"moc"} để so sánh dữ liệu thay vì chuỗi ký tự.
- measures=[{"name":"tong","op":"sum","column":"thanh_tien"}]. Với đếm, chọn rõ grain:
  {"name":"so_dong","op":"count"} đếm mọi dòng; {"name":"so_don","op":"count","column":"ma_hoa_don","distinct":true}
  hoặc {"op":"count_distinct","column":"ma_hoa_don"} đếm đơn khác nhau. distinct áp dụng lên giá trị column,
  không phải tự loại dòng trùng cho sum/avg; nếu cần bỏ bản ghi lặp trước phép tính, dùng distinct_rows với khóa đúng.
  group_keys=[] cho kết quả một dòng;
  group_keys=[{"column":"ngay","grain":"month","name":"thang"}] cho từng tháng.
  Chỉ cần tập khóa thì dùng distinct_rows hoặc aggregate với group_keys và measures=[].
  Bình quân giá theo lượng: {"name":"gia_bq","op":"weighted_avg","column":"don_gia","weight":"so_luong"}.
  default là giá trị dùng khi phép tổng hợp không có giá trị, ví dụ default=0 cho tổng của tập rỗng.
- expressions=[{"name":"cot_moi","expression":biểu_thức}]. Biểu thức là {"column":"amount"},
  {"value":100}, {"result_id":"r2","column":"total"} (r2 có một dòng), hoặc {"op":"sub","args":[...]}.
  pct(a,b)=100*a/b; pct_change(sau,trước)=100*(sau-trước)/trước.
  date/month/year/hour/weekday/floor nhận một toán hạng; age_days=[ngày_gốc,ngày_mốc].
  coalesce chọn giá trị đầu tiên không null; greatest/least chọn lớn/nhỏ nhất.
  case có when (predicate), then và else (biểu thức). Cột tạo trước dùng được ở biểu thức sau.
- columns và fields nhận tên cột hoặc {"column":"thoi_gian","name":"ngay_mua"} để đổi tên.
  key_mapping={"ma_don":"so_hd"} nghĩa là khóa trái ma_don tương ứng khóa phải so_hd.
  summarize_related: measures=[{"name":"da_tra","op":"sum","column":"tien","default":0}]
  gắn số đã trả vào từng đơn; đơn chưa có lần trả nhận 0 do default đã khai báo.
- sort_keys=[{"column":"doanh_thu","desc":true},{"column":"ma_hang","desc":false}].
  latest_rows chọn dòng đầu mỗi partition_keys theo thứ tự này; take_rows lấy offset/count,
  vì vậy sort_rows trước khi muốn lấy top theo một tiêu chí.
- relation_id mô tả liên hệ giữa hai nguồn. filter_related giữ dòng, lookup_fields thêm thuộc tính.
  Quan hệ có thể đảo chiều theo nguồn đang dùng; gắn thuộc tính cần mỗi khóa đích có một dòng.
- join_rows chỉ nối: left_id/right_id là bảng gốc hoặc result_id, key_mapping ghép khóa trái:phải.
  Ví dụ key_mapping={"ma_don":"so_hd"}, how="left" giữ mọi dòng trái, kể cả đơn chưa có thanh toán.
  right_columns=[{"column":"ngay","name":"ngay_tra"},"tien"] chọn/đổi tên cột phải; bỏ trống lấy tất cả.
  Cột trùng được thêm suffix mặc định _right; khóa trùng tên dùng chung một cột. how=full/right vẫn
  giữ mã của các dòng chỉ có bên phải. how=semi/anti chỉ trả các cột trái; how=cross không cần khóa.
  Có thể dùng relation_id gợi ý hoặc key_mapping tự chọn từ schema; tool không tự lọc/tổng hợp thêm.
  Một đơn nối ba lần trả thành ba dòng. Để tính dư theo từng đơn, aggregate các lần trả theo mã đơn
  rồi join_rows, hoặc dùng summarize_related. Observation cho biết số dòng hai đầu và kết quả.
- convert_quantity thêm converted_quantity/target_unit_id; split_quantity thêm whole_packs/remainder.
  units_per_pack là số hoặc {"column":"he_so"}. Hệ số lấy từ dữ liệu của sản phẩm.
- inventory_at dùng ngày trong báo cáo hoặc ngày snapshot ghi rõ trong README; provenance cho biết
  nguồn ngày đã dùng. receivables_at trả từng đơn kèm balance, giữ khóa để tổng hợp/tra tên khách.
  Các nguồn nghiệp vụ cần đủ ngày, khóa và số tiền/số lượng để thực hiện phép tính được hỏi.

JSON KẾT QUẢ:
answer_type = number/percent/string/date/boolean/list/table/unanswerable/abstain.
time_periods=[{"mention":"tháng 1/2025","start":"2025-01-01","end":"2025-01-31"}] hoặc [].
lookups=[{"tool":"describe_table","arg":"sales"}] hoặc []. month_only_date=true cho tháng YYYY-MM.
answer_source=["r3.total"] lấy một cột; ["r3"] lấy bảng; [] dùng toàn bộ kết quả cuối.
Một số/tên/ngày cần một dòng một cột; list có thể là một cột nhiều dòng hoặc nhiều nguồn một dòng.
table dùng select_columns chuẩn bị cột tên và các số đo theo thứ tự người dùng yêu cầu.
Backend dựng answer; nhiệm vụ của bạn là chọn nguồn kết quả cần trả.

CÔNG THỨC LẬP CHUỖI:
Đây là một vài cách ghép thao tác; chọn theo dữ liệu và yêu cầu thực tế.
- Hàng ế: tập sản phẩm từng bán trước kỳ trừ tập bán trong kỳ. difference_keys so các khóa đã chọn.
- Tách các việc khi nối: filter_rows từng nguồn -> join_rows -> filter_rows điều kiện giữa hai cột
  nếu cần -> aggregate số đo -> sort_rows/take_rows -> select_columns để trình bày.
- Theo tháng: aggregate theo tháng, sort_rows tháng tăng dần, chọn cột số đo để có list theo thời gian.
- Trả nợ/thu nợ trong kỳ: phân biệt ngày mua với ngày trả; lookup_fields ngày mua thành ngay_mua,
  lọc ngày trả trong kỳ và sau ngay_mua. Số dư receivables_at tại một ngày là một đại lượng khác.
- Lãi: calculate_columns trừ doanh thu và giá vốn từng dòng trước khi tổng hợp; derive_columns
  dùng cho công thức nhiều toán hạng. Bình quân giá nhập có trọng số là tổng
  (giá*lượng) chia tổng lượng cùng đơn vị. Giá trị âm và tập rỗng cũng có ý nghĩa nghiệp vụ.

VÍ DỤ ResultTurn (tên bảng/cột minh họa; thay bằng schema thật):
{"answer_type":"percent","time_periods":[],"lookups":[],"steps":[
 {"id":"r1","tool":"aggregate","source_id":"sales","measures":[{"name":"total","op":"sum","column":"amount"}]},
 {"id":"r2","tool":"filter_rows","source_id":"sales","predicate":{"column":"nhom","op":"eq","value":"Si"}},
 {"id":"r3","tool":"aggregate","source_id":"r2","measures":[{"name":"segment","op":"sum","column":"amount"}]},
 {"id":"r4","tool":"derive_columns","source_id":"r3","expressions":[{"name":"share","expression":{"op":"pct","args":[{"column":"segment"},{"result_id":"r1","column":"total"}]}}]}
],"answer_source":["r4.share"]}
Nếu cần tra cứu, trả lookups và steps=[]; đọc OBSERVATIONS ở lượt sau rồi lập plan đầy đủ.
Kết quả trung gian có phạm vi một lần chạy. Khi sửa plan, gửi lại chuỗi steps cần để tạo các nguồn đó.

QUAN HỆ ĐÃ ĐĂNG KÝ (khóa được đối chiếu từ dữ liệu):
""" + ('\n'.join(relations) or "(chưa tìm thấy quan hệ; đọc schema để chọn key_mapping cho join_rows/summarize_related/difference_keys)")
