"""Offline, authored SQL plans. This module never reads reference answers.

Unsupported/ambiguous requests return no plan rather than substitute a label.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
from src.standard_tools import StandardTools, fold, key, ROLES
from src.time_resolver import question_periods, normalize_time_text


def ident(value):
    if not re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_]*', value):
        raise ValueError('Invalid identifier')
    return '"'+value+'"'


def literal(value):
    return "'"+str(value).replace("'", "''")+"'"


@dataclass
class Plan:
    intent: str
    answer_type: str
    query: str
    objective: str
    unanswerable_if_empty: bool = False
    unanswerable_if_null: bool = False


class TrainSQLPlanner:
    def __init__(self, db, calendar):
        self.db, self.calendar = db, calendar
        self.tools = StandardTools(db)
        self.catalog = {}
        self.sales_sql = None
        self.build_sales()

    def col(self, table, role):
        aliases = {
            'product_name': ('noi_dung', 'mat_hang', 'ten_mon', 'ten_thuoc', 'ten_vat_tu', 'hang', 'hang_hoa'),
            'product_group': ('nhom_hang_3_cap', 'nhom_san_pham'),
            'placed': ('ngay_chung_tu', 'ngay_lap_phieu', 'ngay_gio', 'ngay_tao'),
            'base_quantity': ('quy_ra_dv_le', 'sl_quy_ra_le'),
            'order': ('ma_hoa_don', 'so_don', 'ma_phieu_ban', 'id_hoa_don','ma_gd'),
            'ingredient': ('hoat_chat_chinh',),
            'amount': ('tri_gia','tong','tong_tien','tong_tien_ban'),
            'customer_name': ('khach','doi_tac','doi_tuong'),
            'product': ('sku',),
            'base_unit': ('don_vi_goc','unit'),
            'sales_quantity': ('sluong',),
            'purchase_price': ('gia_san_pham','gia_don_vi','gia_le','gia_ban_le'),
        }
        found = self.tools.column(table, role)
        if found:
            return found
        for col in aliases.get(role, ()):
            if col in self.db.tables[table].column_types:
                return col
        return None

    def mapping(self, table):
        return {r: self.col(table, r) for r in ROLES}

    def build_sales(self):
        candidates = []
        for table in self.db.tables:
            if table.endswith('_dong_tra_hang'):
                continue
            m = self.mapping(table)
            if m['order'] and m['placed'] and m['status']:
                score = 4*bool(m['product_name']) + 3*bool(m['amount']) + bool(m['revenue_total'])
                candidates.append((score, table, m))
        if not candidates:
            return
        _, header, hm = max(candidates)
        detail, dm = header, hm
        if not hm['amount'] or (not hm['product_name'] and not hm['product']):
            details = []
            for table in self.db.tables:
                m = self.mapping(table)
                if table != header and m['order'] and m['amount'] and (m['product_name'] or m['product']) and not m['status'] and not (m['purchase_order'] and m['purchase_date']):
                    details.append((table, m))
            if len(details) == 1:
                detail, dm = details[0]
        from_sql = f'{ident(header)} AS h'
        if detail != header:
            from_sql += f' JOIN {ident(detail)} AS d ON h.{ident(hm["order"])}=d.{ident(dm["order"])}'
        da = 'h' if detail == header else 'd'
        expressions = {}
        def add(name, role, default='NULL'):
            if dm.get(role):
                expressions[name] = da+'.'+ident(dm[role])
            elif hm.get(role):
                expressions[name] = 'h.'+ident(hm[role])
            else:
                expressions[name] = default
        fields = {'order_id':'order', 'date':'placed','status':'status', 'amount':'amount',
                  'item_id':'product', 'item_name':'product_name','item_group':'product_group',
                  'qty':'base_quantity','raw_qty':'sales_quantity', 'unit':'base_unit',
                  'price':'purchase_price','customer_id':'customer','customer_name':'customer_name',
                  'customer_group':'customer_group', 'payment':'method','channel':'sales_channel',
                  'employee':'employee', 'created_at':'created_at','cost':'cost',
                  'prescription':'prescription','ingredient':'ingredient'}
        for name, role in fields.items():
            add(name, role)
        # Prefer line values. A documented header total is valid only if there are no line amounts.
        if expressions['amount'] == 'NULL' and hm['revenue_total']:
            expressions['amount'] = 'h.'+ident(hm['revenue_total'])
        if expressions['qty'] == 'NULL':
            expressions['qty'] = expressions['raw_qty']
        # Explicit joins to unique dimension keys only; never guess many-to-many relationships.
        for dimension, roles in [('product', ['product_name','product_group','base_unit','prescription','ingredient']),
                                 ('customer', ['customer_name','customer_group'])]:
            source_key = dm.get(dimension) or hm.get(dimension)
            if not source_key:
                continue
            source_alias = da if dm.get(dimension) else 'h'
            choices = []
            for table in self.db.tables:
                if table in (header, detail):
                    continue
                m = self.mapping(table)
                if not m[dimension] or m['order']:
                    continue
                relevant = sum(bool(m[r]) for r in roles)
                if relevant:
                    n, nd = self.db.conn.execute(f'SELECT COUNT(*),COUNT(DISTINCT {ident(m[dimension])}) FROM {ident(table)}').fetchone()
                    if n == nd:
                        choices.append((relevant,table,m))
            if not choices:
                continue
            _, table, m = max(choices)
            alias = 'p' if dimension == 'product' else 'c'
            from_sql += f' LEFT JOIN {ident(table)} AS {alias} ON {source_alias}.{ident(source_key)}={alias}.{ident(m[dimension])}'
            for name, role in fields.items():
                if role in roles and m.get(role) and expressions[name] == 'NULL':
                    expressions[name] = alias+'.'+ident(m[role])
        if expressions['price'] == 'NULL':
            for pc in ('gia_ban','don_gia','gia','gia_ban_le'):
                if pc in self.db.tables[detail].column_types:
                    expressions['price'] = da+'.'+ident(pc)
                    break
        columns = ', '.join(expr+' AS '+ident(name) for name,expr in expressions.items())
        self.sales_sql = f'SELECT {columns} FROM {from_sql}'
        self.expressions = expressions
        self.header, self.detail = header, detail
        # Data-derived catalog is for explicit entity linking, never for answer construction.
        for field in ('item_name','item_group','customer_name','customer_group','channel','payment','ingredient','employee','unit'):
            if expressions[field] != 'NULL':
                self.catalog[field] = [r[0] for r in self.db.conn.execute(
                    f'WITH s AS ({self.sales_sql}) SELECT DISTINCT {ident(field)} FROM s WHERE {ident(field)} IS NOT NULL').fetchall()]

    @staticmethod
    def valid():
        s = "LOWER(COALESCE(CAST(status AS VARCHAR),''))"
        return ' AND '.join(f'{s} NOT LIKE {literal("%"+word+"%")}' for word in ['hủy','huỷ','trả','cancel','return','refund'])

    def named(self, question, field):
        q = ' '+re.sub(r'[^a-z0-9]+',' ',fold(question)).strip()+' '
        hits = [v for v in self.catalog.get(field,[]) if re.sub(r'[^a-z0-9]+',' ',fold(v)).strip() and ' '+re.sub(r'[^a-z0-9]+',' ',fold(v)).strip()+' ' in q]
        if not hits:
            return None
        return max(hits, key=lambda v: len(str(v)))

    def query(self, intent, typ, select, filters, tail='', valid=True):
        conditions = list(filters)
        if valid:
            conditions.append(self.valid())
        body = f'WITH s AS ({self.sales_sql}) SELECT {select} FROM s WHERE '+ ' AND '.join(f'({f})' for f in conditions)
        return Plan(intent,typ,body+' '+tail,'Áp dụng đúng kỳ, trạng thái và mức dữ liệu của yêu cầu; tính trực tiếp từ nguồn bằng DuckDB.',unanswerable_if_null=typ=='percent')

    def time_filter(self, period):
        return f"SUBSTR(CAST(date AS VARCHAR),1,10)>={literal(period['start'])} AND SUBSTR(CAST(date AS VARCHAR),1,10)<={literal(period['end'])}"

    def period_plan(self, q, periods):
        if not re.search(r'doanh thu|dthu',q) or re.search(r'nhom|san pham|mat hang|ca sang|ca chieu',q):
            return None
        sums=[f"COALESCE(SUM(CASE WHEN {self.time_filter(p)} THEN amount ELSE 0 END),0)" for p in periods]
        if len(sums)==2 and re.search(r'%|phan tram|hon hay kem|tang|giam|thay doi',q):
            expression=f'ROUND(100.0*({sums[0]}-{sums[1]})/NULLIF({sums[1]},0),2)'
            typ,intent='percent','revenue_period_change'
        elif len(sums)==3 and re.search(r'tang lien tuc|tang lien tiep',q):
            expression=f'({sums[0]}<{sums[1]} AND {sums[1]}<{sums[2]})'
            typ,intent='boolean','revenue_continuous_increase'
        elif re.search(r'lan luot|thu tu|moi thang|thang lien nhau',q):
            expression=', '.join(sums)
            typ,intent='list','revenue_period_list'
        else:
            return None
        return self.query(intent,typ,expression,[])

    def purchase_plan(self,q,period):
        headers=[]
        for table in self.db.tables:
            m=self.mapping(table)
            if m['purchase_order'] and m['purchase_date']:
                headers.append((table,m))
        if len(headers)!=1:
            return None
        table,m=headers[0]
        dt='h.'+ident(m['purchase_date'])
        conditions=[f'SUBSTR(CAST({dt} AS VARCHAR),1,10)>={literal(period["start"])}',f'SUBSTR(CAST({dt} AS VARCHAR),1,10)<={literal(period["end"])}']
        if m['status']:
            status='LOWER(COALESCE(CAST(h.'+ident(m['status'])+" AS VARCHAR),''))"
            conditions += [f'{status} NOT LIKE {literal("%"+w+"%")}' for w in ['hủy','huỷ','cancel']]
        total=m['purchase_total']
        if not total:
            total=next((c for c in ('tong_tien_hang','tien_hang','can_tra_ncc','tong_cong','tong_tien','thanh_tien') if c in self.db.tables[table].column_types),None)
        source=ident(table)+' AS h'
        typ='number'
        tail=''
        if re.search(r'binh quan|trung binh',q):
            return None
        if re.search(r'nha cung cap|\bncc\b',q) and re.search(r'nhat|nao',q) and total and m['supplier']:
            catalogs=[(t,self.mapping(t)) for t in self.db.tables if t!=table and self.col(t,'supplier') and self.col(t,'supplier_name') and not self.col(t,'purchase_date')]
            if len(catalogs)!=1:
                return None
            ct,cm=catalogs[0]
            source+=f' JOIN {ident(ct)} AS c ON h.{ident(m["supplier"])}=c.{ident(cm["supplier"])}'
            select='c.'+ident(cm['supplier_name'])
            tail=f' GROUP BY c.{ident(cm["supplier_name"])},h.{ident(m["supplier"])} ORDER BY SUM(h.{ident(total)}) DESC, h.{ident(m["supplier"])} ASC LIMIT 1'
            typ='string'
        elif total and not re.search(r'nhom|mat hang|san pham|\bkg\b|\bchai\b|\bthuoc\b|tru ban|chenh',q):
            select=f'COALESCE(SUM(h.{ident(total)}),0)'
        else:
            return None
        return Plan('purchase_total' if typ=='number' else 'top_purchase_supplier',typ,
            f'SELECT {select} FROM {source} WHERE '+ ' AND '.join(conditions)+tail,
            'Lọc phiếu nhập theo ngày phiếu và bỏ phiếu hủy; tính giá trị nhập ở mức phiếu, không nhân bản qua chi tiết.')

    def plan(self, question):
        q = fold(question['question'])
        # Normalize established shorthand using the existing temporal parser.
        q = normalize_time_text(q)
        q = re.sub(r'\b(?:dthu|revenue)\b','doanh thu',q)
        q = re.sub(r'\b(?:dc|dduwowcj)\b','duoc',q)
        periods = [p for p in question_periods(question['question'], question['as_of_date'],self.calendar) if p.get('ok')]
        if len(periods)==1 and re.search(r'\bnhap\b',q):
            purchase=self.purchase_plan(q,periods[0])
            if purchase:
                return purchase,None
        if self.sales_sql and len(periods)>1:
            multi=self.period_plan(q,periods)
            if multi:
                return multi,None
        if not self.sales_sql or len(periods) != 1:
            return None, 'No unambiguous sales source or single resolved period'
        p = periods[0]
        if re.search(r'3 thang lien nhau|ba thang lien nhau',q):
            three=self.tools.three_calendar_month_periods(p['start'],p['end'])
            if three:
                candidate=self.period_plan(q,three)
                if candidate:
                    return candidate,None
        filters = [f"SUBSTR(CAST(date AS VARCHAR),1,10)>={literal(p['start'])}",f"SUBSTR(CAST(date AS VARCHAR),1,10)<={literal(p['end'])}"]
        product = self.named(q, 'item_name')
        if product is not None:
            filters.append('item_name='+literal(product))
        shift=re.search(r'ca (sang|chieu)',q)
        if shift:
            if self.expressions['created_at']=='NULL':
                return None,'Missing order timestamp for shift'
            hour='HOUR(TRY_CAST(created_at AS TIMESTAMP))'
            morning=f'{hour} BETWEEN 6 AND 13'
            afternoon=f'{hour} BETWEEN 14 AND 21'
            if re.search(r'ca sang.*ca chieu|ca chieu.*ca sang',q):
                a=f'SUM(CASE WHEN {afternoon} THEN amount ELSE 0 END)'
                b=f'SUM(CASE WHEN {morning} THEN amount ELSE 0 END)'
                return self.query('shift_revenue_change','percent',f'ROUND(100.0*({a}-{b})/NULLIF({b},0),2)',filters),None
            filters.append(morning if shift.group(1)=='sang' else afternoon)
        # Cancellation denominator is all orders, never pre-filtered by validity.
        if re.search(r'\bhuy\b',q) and re.search(r'%|ti le|ty le|tir le|phan tram',q):
            cancelled = "(LOWER(CAST(status AS VARCHAR)) LIKE '%hủy%' OR LOWER(CAST(status AS VARCHAR)) LIKE '%huỷ%' OR LOWER(CAST(status AS VARCHAR)) LIKE '%cancel%')"
            return self.query('cancellation_rate','percent',f'ROUND(100.0*COUNT(DISTINCT CASE WHEN {cancelled} THEN order_id END)/NULLIF(COUNT(DISTINCT order_id),0),2)',filters,valid=False), None
        if re.search(r'\bhuy\b',q) and re.search(r'don|bill',q) and not re.search(r'no|tien|thu',q):
            filters.append("(LOWER(CAST(status AS VARCHAR)) LIKE '%hủy%' OR LOWER(CAST(status AS VARCHAR)) LIKE '%huỷ%' OR LOWER(CAST(status AS VARCHAR)) LIKE '%cancel%')")
            return self.query('cancelled_order_count','number','COUNT(DISTINCT order_id)',filters,valid=False),None
        # Narrow unsupported notions before broad revenue/order heuristics.
        if re.search(r'\bno\b|ton kho|ton cuoi|loi|lai|gop|nhap|ncc|nha cung cap|han dung|het han|dot giao|lan giao|giao hang',q):
            return None,'Requires a dedicated debt/stock/cost/purchase/delivery plan'
        percent = bool(re.search(r'(?<![\d.,])%|phan tram|ti trong|ti le|ty le|chiem bao nhieu',q))
        count_q = bool(re.search(r'(so|may|nhieu|nhiu|tong cong|dem).*?(don|bill)|don hang.*?(la|bao)|\bso don\b',q))
        money = bool(re.search(r'doanh thu|tien|gia tri|money',q))
        if re.search(r'gia ban|ban.*gia bao nhieu|ban.*gia nao',q) and product is not None:
            return self.query('unit_sale_price','number','MAX(price)',filters,'HAVING COUNT(DISTINCT price)=1'),None
        if count_q and not percent:
            threshold = re.search(r'(?:tu|tren|qua|hon|≥|>=)\s*([\d., ]+)\s*(?:dong|d\b)',q)
            if money and threshold:
                amount = int(re.sub(r'\D','',threshold.group(1)))
                comp = '>=' if re.search(r'tu.*tro len|≥|>=',q) else '>'
                base = self.query('orders_above_value','number','order_id,SUM(amount) AS total',filters,'GROUP BY order_id')
                base.query = 'SELECT COUNT(*) FROM ('+base.query+f') AS eligible WHERE total {comp} {amount}'
                return base,None
            if not money and not re.search(r'khach|nhan vien|trung binh|tung|moi',q):
                return self.query('valid_order_count','number','COUNT(DISTINCT order_id)',filters),None
        if re.search(r'trung binh|binh quan',q) and re.search(r'don',q) and not percent:
            return self.query('average_order_revenue','number','ROUND(SUM(amount)/NULLIF(COUNT(DISTINCT order_id),0),0)',filters),None
        if re.search(r'bao nhieu ngay|may ngay|bn ngay',q) and money:
            threshold=re.search(r'(?:tu|tren|≥|>=)\s*([\d., ]+)\s*(?:dong|d\b)',q)
            if threshold:
                amount=int(re.sub(r'\D','',threshold.group(1)))
                comp='>=' if re.search(r'tro len|≥|>=',q) else '>'
                candidate=self.query('days_above_revenue','number','SUBSTR(CAST(date AS VARCHAR),1,10) AS day,SUM(amount) AS revenue',filters,'GROUP BY day')
                candidate.query='SELECT COUNT(*) FROM ('+candidate.query+f') AS days WHERE revenue {comp} {amount}'
                return candidate,None
        if re.search(r'khach.*(?:nhat|nhieu tien)|ai mua.*nhat',q) and not re.search(r'top|tung|moi',q):
            if self.expressions['customer_name']=='NULL':
                return None,'Missing customer identity'
            filters.append("LOWER(COALESCE(customer_name,'')) NOT IN ('khách lẻ','khach le','khách vãng lai','khach vang lai','')")
            if self.expressions['customer_id']!='NULL':
                filters.append("customer_id IS NOT NULL AND CAST(customer_id AS VARCHAR)<>''")
            return self.query('top_customer_revenue','string','customer_name',filters,
                'GROUP BY customer_id,customer_name ORDER BY SUM(amount) DESC,COALESCE(CAST(customer_id AS VARCHAR),customer_name) ASC LIMIT 1'),None
        if re.search(r'ngay nao|doanh thu ngay nao',q) and money:
            return self.query('peak_revenue_day','date','SUBSTR(CAST(date AS VARCHAR),1,10) AS day',filters,'GROUP BY day ORDER BY SUM(amount) DESC, day ASC LIMIT 1'),None
        if re.search(r'ban chay|hang nao chay|hang chay|ban nhieu nhat|ban duoc nhieu nhat|hot nhat',q):
            if self.expressions['qty']=='NULL' or self.expressions['item_name']=='NULL':
                return None,'Missing base quantity or item identity'
            filters.append("item_name NOT LIKE '%Phí phục vụ%'")
            top = re.search(r'\btop\s*(\d+)',q)
            n = int(top.group(1)) if top else 1
            typ = 'list' if top else 'string'
            return self.query('top_selling_products',typ,'item_name',filters,f'GROUP BY item_id,item_name ORDER BY SUM(qty) DESC, COALESCE(CAST(item_id AS VARCHAR),item_name) ASC LIMIT {n}'),None
        if money:
            scope=q.replace(fold(product),' ') if product is not None else q
            if re.search(r'tang|giam|so voi|hon hay kem|trung binh|binh quan|nhan vien|gioi tinh|duong|dia chi|tung|moi|khach nao',scope):
                return None,'Revenue request needs additional grouping or comparison'
            group = self.named(q,'item_group') if re.search(r'nhom',q) else None
            customer_group = self.named(q,'customer_group') if re.search(r'nhom khach|khach nhom',q) else None
            channel = self.named(q,'channel') if re.search(r'kenh|qua|tai quay',q) else None
            payment = self.named(q,'payment') if re.search(r'cod|tien mat|chuyen khoan|vi dien tu|thanh toan',q) else None
            if re.search(r'hoat chat|ke don|khach',q):
                return None,'Requires explicit ingredient/prescription/customer plan'
            subset = []
            for field,value in [('item_group',group),('customer_group',customer_group),('channel',channel),('payment',payment)]:
                if value is not None:
                    subset.append(ident(field)+'='+literal(value))
            if percent:
                if not subset:
                    return None,'Unknown numerator subset'
                expr = 'ROUND(100.0*SUM(CASE WHEN '+' AND '.join(subset)+' THEN amount ELSE 0 END)/NULLIF(SUM(amount),0),2)'
                return self.query('revenue_share','percent',expr,filters),None
            # Do not mistake a requested subset for the whole shop.
            if re.search(r'nhom|kenh|qua dien thoai|qua zalo|tai quay|cod|tien mat|chuyen khoan|vi dien tu',q) and not subset:
                return None,'Subset value not resolved'
            filters += subset
            return self.query('revenue_total' if product is None else 'product_revenue','number','COALESCE(SUM(amount),0)',filters),None
        if product is not None and re.search(r'ban|soos|so ',q) and re.search(r'kg|chai|lon|goi|vien|hop|cai|ly|dia|to|bao|thung',q):
            return self.query('product_base_quantity','number','COALESCE(SUM(qty),0)',filters),None
        return None,'No authored plan for this question yet'
