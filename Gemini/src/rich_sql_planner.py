"""Additional question-driven SQL capabilities; no question IDs or gold labels."""
import re
from src.train_repair_planner import RepairSQLPlanner
from src.train_sql_planner import Plan,ident,literal
from src.analysis_periods import analysis_periods
from src.question_normalizer import normalize_question,name_words
from src.time_resolver import normalize_time_text
from src.standard_tools import ingredient_key


def norm(field):
    return f"LOWER(STRIP_ACCENTS(REPLACE(LOWER(CAST({field} AS VARCHAR)),'đ','d')))"


class RichSQLPlanner(RepairSQLPlanner):
    def col(self,table,role):
        extra={
            'product_name':('ten_mat_hang','tenhang'),
            'product_group':('phan_loai','loai_san_pham'),
            'product':('ma_sku','id_sp'),
            'customer_name':('ben_mua',),
            'sales_quantity':('sl_ban','so_luong_hang','soluong'),
            'purchase_price':('gia','giadonvi'),
            'conversion_factor':('he_so',),
        }
        return super().col(table,role) or next((c for c in extra.get(role,()) if c in self.db.tables[table].column_types),None)

    def build_sales(self):
        super().build_sales()
        if not self.sales_sql:
            return
        source=self.sales_sql.split(' FROM ',1)[1]
        expressions=dict(self.expressions)
        raw_unit=expressions['unit']
        if self.header==self.detail and expressions['item_name']=='NULL':
            revenue=self.col(self.header,'revenue_total')
            if revenue:
                expressions['amount']='h.'+ident(revenue)
        expressions.update(employee_name='NULL',customer_gender='NULL',customer_address='NULL')
        dimensions=[]
        for table in self.db.tables:
            if table in (self.header,self.detail) or table.endswith('_dong_tra_hang'):
                continue
            m=self.mapping(table)
            if m['order'] or m['purchase_order']:
                continue
            if m['product'] and any(m[r] for r in ('product_name','product_group','base_unit','ingredient','prescription')):
                dimensions.append((0 if m['product_name'] else 1,table,m,'product'))
            if m['customer'] and m['customer_name']:
                dimensions.append((2,table,m,'customer'))
            if m['employee'] and not m['customer'] and not m['product']:
                dimensions.append((3,table,m,'employee'))
        for index,(_,table,m,kind) in enumerate(sorted(dimensions,key=lambda x:(x[0],x[1]))):
            alias=f'dim_{index}'
            field={'product':'item_id','customer':'customer_id','employee':'employee'}[kind]
            left=expressions[field]
            right=m[kind]
            if left=='NULL' and kind=='product' and expressions['item_name']!='NULL' and m['product_name']:
                left=expressions['item_name']
                right=m['product_name']
            if left=='NULL':
                continue
            count,distinct=self.db.conn.execute(f'SELECT COUNT(*),COUNT(DISTINCT {ident(right)}) FROM {ident(table)}').fetchone()
            if count!=distinct:
                continue
            source+=f' LEFT JOIN {ident(table)} AS {alias} ON {left}={alias}.{ident(right)}'
            if kind=='product':
                for out,role in [('item_id','product'),('item_name','product_name'),('item_group','product_group'),
                                 ('ingredient','ingredient'),('prescription','prescription')]:
                    if expressions[out]=='NULL' and m[role]:
                        expressions[out]=alias+'.'+ident(m[role])
                if m['product_name'] and not m['stock'] and not m['conversion_factor']:
                    expressions['item_name']='COALESCE('+alias+'.'+ident(m['product_name'])+','+expressions['item_name']+')'
                if m['base_unit']:
                    expressions['unit']='COALESCE('+alias+'.'+ident(m['base_unit'])+','+expressions['unit']+')'
            elif kind=='customer':
                if m['customer_group']:
                    expressions['customer_group']=alias+'.'+ident(m['customer_group'])
                for out,options in [('customer_gender',('gioi_tinh','namnu','gender')),
                                    ('customer_address',('dia_chi','diachilienhe','addr','address'))]:
                    col=next((c for c in options if c in self.db.tables[table].column_types),None)
                    if col:
                        expressions[out]=alias+'.'+ident(col)
            else:
                col=next((c for c in ('ten_nhan_vien','ten_nv','tengoi','ho_ten') if c in self.db.tables[table].column_types),None)
                if col:
                    expressions['employee_name']=alias+'.'+ident(col)
        # Flat ledgers may supply raw sale quantities only. Join the documented
        # conversion by product name and sale unit before comparing quantities.
        if not self.col(self.detail,'base_quantity') and expressions['raw_qty']!='NULL' and expressions['item_name']!='NULL':
            conversions=[]
            for t in self.db.tables:
                m=self.mapping(t)
                if all(m[r] for r in ('product_name','large_unit','base_unit','conversion_factor')) and t not in (self.header,self.detail):
                    conversions.append((t,m))
            if len(conversions)==1 and raw_unit!='NULL':
                t,m=conversions[0]
                name,large,base,factor=[ident(m[r]) for r in ('product_name','large_unit','base_unit','conversion_factor')]
                count,distinct=self.db.conn.execute(f'SELECT COUNT(*),COUNT(DISTINCT ({name},{large})) FROM {ident(t)}').fetchone()
                if count==distinct:
                    source+=f' LEFT JOIN {ident(t)} AS quantity_conversion ON '+norm(expressions['item_name'])+'='+norm('quantity_conversion.'+name)+' AND '+norm(raw_unit)+'='+norm('quantity_conversion.'+large)
                    expressions['qty']=expressions['raw_qty']+'*COALESCE(quantity_conversion.'+factor+',1)'
                    source+=f' LEFT JOIN (SELECT {name} AS product_name,MIN({base}) AS base_unit FROM {ident(t)} GROUP BY {name} HAVING COUNT(DISTINCT {base})=1) AS base_units ON '+norm(expressions['item_name'])+'='+norm('base_units.product_name')
                    expressions['unit']='COALESCE(base_units.base_unit,'+raw_unit+')'
        self.expressions=expressions
        self.sales_sql='SELECT '+','.join(v+' AS '+ident(k) for k,v in expressions.items())+' FROM '+source
        self.catalog={f:[r[0] for r in self.db.conn.execute('WITH s AS ('+self.sales_sql+') SELECT DISTINCT '+ident(f)+' FROM s WHERE '+ident(f)+' IS NOT NULL').fetchall()]
                      for f in expressions if f in ('item_name','item_group','customer_name','customer_group',
                          'payment','channel','ingredient','unit','employee','employee_name','customer_address') and expressions[f]!='NULL'}

    def plan(self,question):
        normalized=normalize_question(question['question'],name_words(v for values in self.catalog.values() for v in values))
        q=normalize_time_text(normalized)
        q=re.sub(r'\bdthu\b|\brevenue\b','doanh thu',q)
        q=re.sub(r'\border\b|\bbill\b','don',q)
        periods=[p for p in analysis_periods(normalized,question['as_of_date'],self.calendar) if p.get('ok')]
        if not self.sales_sql:
            return super().plan(question)
        product=self.named(q,'item_name')
        # Unit sales around an explicit price change are two event-anchored windows.
        if len(periods)==2 and product is not None and re.search(r'tang gia|doi gia|len gia|gia.*(?:tang|len)|tang.*gia',q):
            a=f"SUM(CASE WHEN {self.time_filter(periods[0])} THEN qty ELSE 0 END)"
            b=f"SUM(CASE WHEN {self.time_filter(periods[1])} THEN qty ELSE 0 END)"
            return self.query('price_effect_quantity','percent',f'ROUND(100.0*({a}-{b})/NULLIF({b},0),2)',
                              ['item_name='+literal(product)]),None
        if len(periods)>1:
            multi=self.period_plan(q,periods)
            if multi:
                return multi,None
            if len(periods)>=2 and re.search(r'thang nao.*(?:nhat|lon)|thang.*cao nhat',q):
                pieces=[f"SELECT {literal(p['start'][:7])} AS month,SUM(amount) AS revenue FROM s WHERE {self.time_filter(p)} AND {self.valid()}" for p in periods]
                return Plan('highest_revenue_month','date','WITH s AS ('+self.sales_sql+') SELECT month FROM ('+' UNION ALL '.join(pieces)+') AS months ORDER BY revenue DESC,month ASC LIMIT 1',
                            'Tính cùng một định nghĩa doanh thu cho từng tháng được nêu, chọn tháng cao nhất và xử lý đồng hạng.'),None
        if len(periods)!=1:
            return super().plan(question)
        period=periods[0]
        conditions=[self.time_filter(period)]
        percent=bool(re.search(r'(?<![\d.,])%|phan tram|ti le|ty le|ti trong',q))
        money=bool(re.search(r'doanh thu|tien|thu ve|gia tri',q))
        # Count customers by their distinct qualifying orders, not by line count.
        frequency=re.search(r'(?:tu|it nhat|≥|>=)\s*(\d+)\s*don',q)
        if frequency and 'khach' in q and self.expressions['order_id']!='NULL':
            field='customer_id' if self.expressions['customer_id']!='NULL' else 'customer_name'
            identity=field if field=='customer_id' else "REGEXP_REPLACE("+norm('customer_name')+",'[^a-z0-9]','','g')"
            if self.expressions[field]!='NULL':
                where=conditions+[f"{identity} IS NOT NULL",f"LOWER(TRIM(CAST({identity} AS VARCHAR))) NOT IN ('','khachle','khachvanglai','kl','le')"]
                base=self.query('customer_frequency','number',f'{identity},COUNT(DISTINCT order_id) AS orders',where,f'GROUP BY {identity}')
                n=int(frequency[1])
                expr=f'ROUND(100.0*SUM(CASE WHEN orders>={n} THEN 1 ELSE 0 END)/NULLIF(COUNT(*),0),2)' if percent else f'COUNT(*) FILTER (WHERE orders>={n})'
                base.query='SELECT '+expr+' FROM ('+base.query+') AS customers'
                base.answer_type='percent' if percent else 'number'
                return base,None
        # Ranking frequency and ranking revenue are different metrics.
        if 'khach' in q and re.search(r'nhat',q) and re.search(r'nhieu don|so don|nhieu lan',q) and not re.search(r'\bno\b',q):
            plan,why=super().plan(question)
            if plan and plan.intent=='top_customer_revenue':
                plan.query=plan.query.replace('ORDER BY SUM(amount)','ORDER BY COUNT(DISTINCT order_id)')
                plan.intent='top_customer_order_count'
                return plan,None
        # Employee names are display labels; group by the recorded employee ID.
        if money and re.search(r'nhan vien|nguoi ban',q) and self.expressions['employee']!='NULL':
            name=self.named(q,'employee_name') or self.named(q,'employee')
            if name is not None:
                field='employee_name' if name in self.catalog.get('employee_name',[]) else 'employee'
                return self.query('employee_revenue','number','COALESCE(SUM(amount),0)',conditions+[ident(field)+'='+literal(name)]),None
            if 'nhat' in q:
                return self.query('best_employee','string','MIN(COALESCE(employee_name,CAST(employee AS VARCHAR)))',
                    conditions+['employee IS NOT NULL'],'GROUP BY employee ORDER BY SUM(amount) DESC,CAST(employee AS VARCHAR) ASC LIMIT 1'),None
        if money and re.search(r'khach (?:hang )?nu|gioi tinh nu',q) and self.expressions['customer_gender']!='NULL':
            female=norm('customer_gender')+" IN ('nu','female','f')"
            expr=f'ROUND(100.0*SUM(CASE WHEN {female} THEN amount ELSE 0 END)/NULLIF(SUM(amount),0),2)' if percent else f'COALESCE(SUM(CASE WHEN {female} THEN amount ELSE 0 END),0)'
            return self.query('female_customer_revenue','percent' if percent else 'number',expr,conditions),None
        if money and re.search(r'hoat chat|ke don',q):
            subset=None
            if 'hoat chat' in q and self.expressions['ingredient']!='NULL':
                mention=re.search(r'hoat chat\s+(.+?)(?=\s+(?:thang|trong|nam|ban|thu|co|la|tong|chiem)\b|[?.!]|$)',q)
                if mention:
                    mentions=[mention[1],re.sub(r'\s+(?:a|ha|nhi|nhe|vay|ta)\s*$','',mention[1])]
                    requested=[{ingredient_key(p) for p in re.split(r'[+,;]',text) if ingredient_key(p)} for text in mentions]
                    values=[v for v in self.catalog.get('ingredient',[]) if {ingredient_key(p) for p in re.split(r'[+,;]',str(v)) if ingredient_key(p)} in requested]
                    if values:
                        subset='ingredient IN ('+','.join(literal(v) for v in values)+')'
            elif self.expressions['prescription']!='NULL':
                negatives=bool(re.search(r'khong ke don|khong can don|hong ke don|\bk ke don|(?:tru|bo) thuoc ke don',q))
                terms="('1','true','co','yes','y','ke don')"
                subset=("COALESCE("+norm('prescription')+",'false') NOT IN " if negatives else norm('prescription')+' IN ')+terms
            if subset:
                expr=f'ROUND(100.0*SUM(CASE WHEN {subset} THEN amount ELSE 0 END)/NULLIF(SUM(amount),0),2)' if percent else f'COALESCE(SUM(CASE WHEN {subset} THEN amount ELSE 0 END),0)'
                return self.query('medicine_revenue','percent' if percent else 'number',expr,conditions),None
        if re.search(r'lai gop|loi gop|loi nhuan gop|lai rong|loi nhuan rong|loi nhat|lai nhat',q) and self.expressions['cost']!='NULL' and self.expressions['raw_qty']!='NULL':
            margin='SUM(amount-raw_qty*cost)'
            if re.search(r'loi nhat|lai nhat|(?:lai|loi).*gop.*(?:cao|lon).*nhat',q):
                return self.query('best_product_profit','string','MIN(item_name)',conditions,
                    'GROUP BY item_id ORDER BY '+margin+' DESC,CAST(item_id AS VARCHAR) ASC LIMIT 1'),None
            plan=self.query('gross_profit','number',margin,conditions)
            if re.search(r'rong',q):
                expenses=[]
                for table,meta in self.db.tables.items():
                    date=next((c for c in ('ngay_chi','ngaychi') if c in meta.column_types),None)
                    amount=next((c for c in ('so_tien','sotien') if c in meta.column_types),None)
                    if date and amount:
                        expenses.append((table,date,amount))
                if len(expenses)!=1:
                    return None,'No unambiguous expense ledger'
                t,d,a=expenses[0]
                expense=f'SELECT COALESCE(SUM({ident(a)}),0) FROM {ident(t)} WHERE SUBSTR(CAST({ident(d)} AS VARCHAR),1,10)>={literal(period["start"])} AND SUBSTR(CAST({ident(d)} AS VARCHAR),1,10)<={literal(period["end"])}'
                plan.query='SELECT ('+plan.query+')-('+expense+')'
                plan.intent='net_profit'
            return plan,None
        # Unit price is before line discounts and includes canceled/returned orders.
        if product is not None and re.search(r'gia ban|ban.*gia bao nhieu|ban.*gia nao',q):
            if self.expressions['raw_qty']!='NULL' and self.expressions['qty']!='NULL':
                price='price*raw_qty/NULLIF(qty,0)'
                plan=self.query('base_unit_price','number',f'ROUND(MAX({price}),0)',conditions+['item_name='+literal(product)],
                    f'HAVING COUNT(DISTINCT ROUND({price},6))=1',valid=False)
                plan.unanswerable_if_empty=True
                plan.unanswerable_if_null=True
                return plan,None
        plan,reason=super().plan(question)
        if plan:
            plan.query=plan.query.replace('HOUR(TRY_CAST(created_at AS TIMESTAMP))',
                "COALESCE(HOUR(TRY_CAST(created_at AS TIMESTAMP)),TRY_CAST(REGEXP_EXTRACT(CAST(created_at AS VARCHAR),'(\\d{1,2}):\\d{2}',1) AS INTEGER))")
        return plan,reason
