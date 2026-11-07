"""Question-driven coverage extensions. Never reads training reference answers."""
import re
from src.rich_sql_planner import RichSQLPlanner,norm
from src.train_sql_planner import Plan,ident,literal
from src.question_normalizer import normalize_question,name_words
from src.analysis_periods import analysis_periods
from src.time_resolver import normalize_time_text


class CoverageSQLPlanner(RichSQLPlanner):
    def plan(self,question):
        q=normalize_time_text(normalize_question(question['question'],name_words(v for values in self.catalog.values() for v in values)))
        q=re.sub(r'\b(?:best seller|best sellers)\b','ban chay',q)
        q=re.sub(r'\b(\d+)\s+ban chay',r'top \1 ban chay',q)
        if re.search(r'ban chay|hot nhat|ban.*nhat|chay nhat',q) and not re.search(r'\btop\s*\d+',q):
            q=re.sub(r'(?<![\d/])(\d{1,2})\s+(mon|hang|sp|san pham|mat hang)\b',r'top \1 \2',q)
        if 'ban chay' not in q:
            q=q.replace('chay nhat','ban chay nhat')
        q=q.replace('tien tuoi','tien mat')
        q=re.sub(r'\border\b|\bbill\b','don',q)
        q=re.sub(r'tu\s+(?:ngay\s+)?0?1/0?1\s+(?:cua\s+)?nam nay','tu dau nam',q)
        periods=[p for p in analysis_periods(q,question['as_of_date'],self.calendar) if p.get('ok')]
        from src.coverage_debt_planner import debt_plan
        debt=debt_plan(self,question,q,periods)
        if debt:
            return debt,None
        if self.sales_sql and re.search(r'luon cao hon|cao hon.*cao hon|xu huong|tang lien tuc|tang lien tiep',q):
            compare=list({(p['start'],p['end']):p for p in periods}.values())
            if len(compare)==1:
                compare=self.tools.three_calendar_month_periods(compare[0]['start'],compare[0]['end']) or []
            if len(compare)==3:
                compare=sorted(compare,key=lambda p:p['start'])
                sums=[f'COALESCE(SUM(CASE WHEN {self.time_filter(p)} THEN amount ELSE 0 END),0)' for p in compare]
                return self.query('three_month_revenue_trend','boolean',f'({sums[0]}<{sums[1]} AND {sums[1]}<{sums[2]})',[]),None
        if len(periods)==1 and re.search(r'thang nao|moi thang|3 so|theo thu tu|theo thu tu thoi gian',q):
            three=self.tools.three_calendar_month_periods(periods[0]['start'],periods[0]['end'])
            if three and self.sales_sql:
                if re.search(r'thang nao|cao nhat|lon nhat',q):
                    pieces=[f"SELECT {literal(p['start'][:7])} AS month,SUM(amount) AS revenue FROM s WHERE {self.time_filter(p)} AND {self.valid()}" for p in three]
                    return Plan('highest_revenue_month','date','WITH s AS ('+self.sales_sql+') SELECT month FROM ('+' UNION ALL '.join(pieces)+') AS months ORDER BY revenue DESC,month ASC LIMIT 1','So doanh thu các tháng được nêu theo cùng luật.'),None
                plan=self.period_plan(q+' theo thu tu',three)
                if plan:
                    return plan,None
        if len(periods)==1:
            p=periods[0]
            # A delivery is identified by order AND delivery sequence, regardless
            # of how many product lines it contains and of later order returns.
            if re.search(r'dot (?:hang|giao)|luot giao|lan giao|cho giao',q):
                sources=[]
                for t,meta in self.db.tables.items():
                    cols=meta.column_types
                    d=next((c for c in ('ngay_giao_hang','ngay_cho') if c in cols),None)
                    seq=next((c for c in ('lan_giao','luot_giao') if c in cols),None)
                    order=self.col(t,'order')
                    if d and seq and order:
                        sources.append((t,d,seq,order))
                if len(sources)==1:
                    t,d,seq,order=sources[0]
                    sql=f'SELECT COUNT(*) FROM (SELECT DISTINCT {ident(order)},{ident(seq)} FROM {ident(t)} WHERE SUBSTR(CAST({ident(d)} AS VARCHAR),1,10) BETWEEN {literal(p["start"])} AND {literal(p["end"])}) AS deliveries'
                    return Plan('delivery_count','number',sql,'Đếm từng cặp mã đơn và đợt giao theo ngày giao thực tế.'),None
        if not self.sales_sql:
            return super().plan({**question,'question':q})
        product=self.named(q,'item_name')
        if len(periods)==1:
            from src.coverage_purchase_planner import purchase_plan
            purchase=purchase_plan(self,q,periods[0],product)
            if purchase:
                return purchase,None
        from src.coverage_inventory_planner import inventory_plan
        inventory=inventory_plan(self,question,q,periods,product)
        if inventory:
            return inventory,None
        if product is not None and re.search(r'\bton\b|trong kho|con lai|con may|con bao nhieu',q) and not re.search(r'gia tri|gia von|tien von|het han|han dung',q):
            cutoff=periods[0]['end'] if len(periods)==1 else question['as_of_date']
            snapshot=re.search(r'(\d{1,2})/(\d{1,2})/(20\d\d)',self.db.readme_text)
            snapshot_date=f'{snapshot[3]}-{int(snapshot[2]):02d}-{int(snapshot[1]):02d}' if snapshot else None
            stocks=[(t,self.mapping(t)) for t in self.db.tables if self.col(t,'stock') and self.col(t,'product_name')]
            if cutoff==snapshot_date and len(stocks)==1:
                t,m=stocks[0]
                stock=f'SELECT {ident(m["stock"])} FROM {ident(t)} WHERE '+norm(ident(m['product_name']))+'='+literal(normalize_time_text(product))
                split=re.search(r'(?:may|nhieu|duoc)\s+(thung|hop|vi|xe|cuon|cay|loc)\b',q) if re.search(r'\bchan\b|\bnguyen\b',q) and re.search(r'\ble\b',q) else None
                if split:
                    conversions=[]
                    for ct in self.db.tables:
                        factor=self.col(ct,'conversion_factor')
                        unit=self.col(ct,'large_unit')
                        name=self.col(ct,'product_name')
                        pid=self.col(ct,'product')
                        if not factor or not unit:
                            continue
                        if name:
                            entity=norm(ident(name))+'='+literal(normalize_time_text(product))
                        elif pid:
                            ids=self.db.conn.execute('WITH s AS ('+self.sales_sql+') SELECT DISTINCT item_id FROM s WHERE item_name=?',[product]).fetchall()
                            values=[v[0] for v in ids if v[0] is not None]
                            entity=ident(pid)+' IN ('+','.join(literal(v) for v in values)+')' if values else None
                        else:
                            entity=None
                        if entity:
                            conversions.append(f'SELECT {ident(factor)} AS factor FROM {ident(ct)} WHERE {entity} AND '+norm(ident(unit))+'='+literal(split[1]))
                    if conversions:
                        sql=f'WITH stock AS ({stock}), factors AS ('+' UNION ALL '.join(conversions)+') SELECT FLOOR(MAX(stock.'+ident(m['stock'])+')/MAX(factor)),MAX(stock.'+ident(m['stock'])+')%MAX(factor) FROM stock CROSS JOIN factors HAVING COUNT(DISTINCT factor)=1 AND MAX(factor)>0'
                        return Plan('snapshot_stock_split','list',sql,'Dùng tồn chốt đúng ngày và hệ số quy đổi của mặt hàng; phần lẻ theo đơn vị cơ bản.'),None
                elif not re.search(r'chan|\ble\b',q):
                    return Plan('snapshot_stock_quantity','number',stock,'Đọc tồn cuối ngày đúng ngày chốt được README xác nhận.'),None
        # Recover an implicit price-change date only from the published price
        # history. The anchor remains a subquery in the executed SQL evidence.
        if product is not None and re.search(r'len gia|doi gia|tang gia',q) and not re.search(r'\d{1,2}/\d{1,2}/20\d\d',q):
            n=re.search(r'\b(\d+)\s+ngay\b',q)
            value=re.search(r'(?:len(?: gia)?|gia)\s+([\d.,]+)\s*(?:dong|d\b|đ)',q)
            if n and value:
                amount=int(re.sub(r'\D','',value[1]))
                histories=[]
                for t,meta in self.db.tables.items():
                    cols=meta.column_types
                    d=next((c for c in ('ngay_ap_dung','ngayapdung') if c in cols),None)
                    price=next((c for c in ('gia_moi','giabanle') if c in cols),None)
                    name=self.col(t,'product_name')
                    pid=self.col(t,'product')
                    if d and price and (name or pid):
                        histories.append((t,d,price,name,pid))
                if len(histories)==1:
                    t,d,price,name,pid=histories[0]
                    if name:
                        select_product=norm(ident(name))+'='+literal(normalize_time_text(product))
                    else:
                        ids=self.db.conn.execute('WITH s AS ('+self.sales_sql+') SELECT DISTINCT item_id FROM s WHERE item_name=?',[product]).fetchall()
                        select_product=ident(pid)+' IN ('+','.join(literal(v[0]) for v in ids if v[0] is not None)+')' if ids else None
                    if select_product:
                        days=int(n[1])
                        events=f'SELECT CAST({ident(d)} AS DATE) AS day,{ident(price)} AS price,LAG({ident(price)}) OVER (ORDER BY {ident(d)}) AS previous FROM {ident(t)} WHERE {select_product}'
                        anchor=f'SELECT MIN(day) AS d FROM ({events}) AS events WHERE price={amount} AND price>previous'
                        after=f"SUM(CASE WHEN CAST(date AS DATE) BETWEEN d AND d+INTERVAL '{days-1} days' THEN qty ELSE 0 END)"
                        before=f"SUM(CASE WHEN CAST(date AS DATE) BETWEEN d-INTERVAL '{days} days' AND d-INTERVAL '1 day' THEN qty ELSE 0 END)"
                        sql=f'WITH s AS ({self.sales_sql}), anchor AS ({anchor}) SELECT ROUND(100.0*({after}-{before})/NULLIF({before},0),2) FROM s CROSS JOIN anchor WHERE item_name={literal(product)} AND {self.valid()} HAVING MIN(d) IS NOT NULL'
                        return Plan('implicit_price_effect','percent',sql,'Tra lần tăng đầu tiên lên đúng giá trong lịch sử giá rồi so hai cửa sổ N ngày.',unanswerable_if_empty=True,unanswerable_if_null=True),None
        if len(periods)!=1:
            return super().plan({**question,'question':q})
        p=periods[0]
        filters=[self.time_filter(p)]
        percent=bool(re.search(r'(?<![\d.,])%|phan tram|ti trong|ty trong|ti le|ty le',q))
        money=bool(re.search(r'doanh thu|tien|thu ve|gia tri',q))
        if money and re.search(r'khach.*nhom|nhom khach',q) and self.expressions['customer_group']!='NULL':
            group=self.named(q,'customer_group')
            if group is not None:
                subset='customer_group='+literal(group)
                if re.search(r'trung binh|binh quan',q) and re.search(r'don',q):
                    return self.query('customer_group_average','number','ROUND(SUM(amount)/NULLIF(COUNT(DISTINCT order_id),0),0)',filters+[subset]),None
                total=f'COALESCE(SUM(CASE WHEN {subset} THEN amount ELSE 0 END),0)'
                expr=f'ROUND(100.0*{total}/NULLIF(SUM(amount),0),2)' if percent else total
                return self.query('customer_group_amount','percent' if percent else 'number',expr,filters),None
        if money and self.expressions['payment']!='NULL':
            methods=[]
            for pattern,terms in [(r'tien mat|\bcash\b|\btm\b',"('tien mat','tienmat','cash','tm')"),
                                  (r'chuyen khoan|\btransfer\b|\bck\b',"('chuyen khoan','chuyenkhoan','transfer','ck')"),
                                  (r'vi dien tu|\bewallet\b',"('vi dien tu','vidientu','ewallet')"),
                                  (r'\bcod\b',"('cod')")]:
                match=re.search(pattern,q)
                if match:
                    methods.append((match.start(),norm('payment')+" LIKE '%cod%'" if 'cod' in pattern else norm('payment')+' IN '+terms))
            if methods and re.search(r'tra bang|thanh toan|cac don|don tra',q):
                expressions=[]
                for _,subset in sorted(methods):
                    total=f'COALESCE(SUM(CASE WHEN {subset} THEN amount ELSE 0 END),0)'
                    expressions.append(f'ROUND(100.0*{total}/NULLIF(SUM(amount),0),2)' if percent else total)
                return self.query('canonical_payment_revenue','list' if len(expressions)>1 else 'percent' if percent else 'number',','.join(expressions),filters),None
        minimum=re.search(r'(?:tu|it nhat|≥|>=)\s*(\d+)\s+don',q)
        if minimum and re.search(r'mat hang|san pham',q) and self.expressions['order_id']!='NULL':
            identity='item_id' if self.expressions['item_id']!='NULL' else 'item_name'
            plan=self.query('product_distinct_order_threshold','number',identity,filters+[norm('item_name')+" NOT LIKE '%phi phuc vu%'"],f'GROUP BY {identity} HAVING COUNT(DISTINCT order_id)>={int(minimum[1])}')
            plan.query='SELECT COUNT(*) FROM ('+plan.query+') AS products'
            return plan,None
        if re.search(r'mat hang|san pham|\bmon\b',q) and re.search(r'\be\b|khong ban|khong .*ban|ban khong|ban .*cai nao',q) and not money:
            identity='item_id' if self.expressions['item_id']!='NULL' else 'item_name'
            prior=f'SELECT DISTINCT {identity} AS item FROM s WHERE SUBSTR(CAST(date AS VARCHAR),1,10)<{literal(p["start"])} AND {self.valid()} AND '+norm('item_name')+" NOT LIKE '%phi phuc vu%'"
            during=f'SELECT DISTINCT {identity} AS item FROM s WHERE {self.time_filter(p)} AND {self.valid()}'
            sql='WITH s AS ('+self.sales_sql+'), prior AS ('+prior+'), during AS ('+during+') SELECT COUNT(*) FROM prior WHERE item NOT IN (SELECT item FROM during WHERE item IS NOT NULL)'
            return Plan('previously_sold_but_unsold','number',sql,'Đếm mặt hàng từng bán trước kỳ nhưng không có đơn hợp lệ mua trong kỳ; bỏ phí phục vụ.'),None
        # Catalogs with no product code on the sales ledger are linked by the
        # documented name, including conversion lists for flat exports.
        size=re.search(r'\bsize\s*([ml])\b',q)
        if size and re.search(r'ban|so ly',q) and self.expressions['qty']!='NULL':
            suffix=f"REGEXP_MATCHES(LOWER(item_name),'\\({size[1]}\\)$')"
            return self.query('size_quantity','number','COALESCE(SUM(qty),0)',filters+[suffix]),None
        if re.search(r'khach|ai mua',q) and re.search(r'nhat',q) and not re.search(r'\bno\b|it nhat|(?:tu|≥|>=)\s*\d+\s*don',q):
            top=re.search(r'(?<![\d/])(?:top\s*)?(\d{1,2})\s+khach',q)
            if self.expressions['customer_name']!='NULL' and self.expressions['order_id']!='NULL':
                identity='customer_id' if self.expressions['customer_id']!='NULL' else "REGEXP_REPLACE("+norm('customer_name')+",'[^a-z0-9]','','g')"
                n=int(top[1]) if top else 1
                metric='COUNT(DISTINCT order_id)' if re.search(r'nhieu don|so don|nhieu lan',q) else 'SUM(amount)'
                valid_customer=[f'{identity} IS NOT NULL',"TRIM(CAST("+identity+" AS VARCHAR))<>''",norm('customer_name')+" NOT IN ('khach le','khach vang lai','kl','le','')"]
                return self.query('customer_ranking','list' if top else 'string','MIN(customer_name)',filters+valid_customer,
                    f'GROUP BY {identity} ORDER BY {metric} DESC,CAST({identity} AS VARCHAR) ASC LIMIT {n}'),None
        threshold=re.search(r'(?:tu|dat|≥|>=|tren|hon|qua)\s*([\d.,]+)\s*(?:dong|d\b|đ)',q)
        if threshold and not percent:
            amount=int(re.sub(r'\D','',threshold[1]))
            comp='>' if re.search(r'(?:tren|hon|qua)\s*'+re.escape(threshold[1]),q) else '>='
            if re.search(r'\bngay\b',q) and not re.search(r'\bdon\b',q):
                plan=self.query('days_above_revenue','number','SUBSTR(CAST(date AS VARCHAR),1,10) AS day,SUM(amount) AS revenue',filters,'GROUP BY day')
                plan.query=f'SELECT COUNT(*) FROM ({plan.query}) AS grouped WHERE revenue{comp}{amount}'
                return plan,None
            if re.search(r'\bdon\b',q) and self.expressions['order_id']!='NULL':
                plan=self.query('orders_above_value','number','order_id,SUM(amount) AS revenue',filters,'GROUP BY order_id')
                plan.query=f'SELECT COUNT(*) FROM ({plan.query}) AS grouped WHERE revenue{comp}{amount}'
                return plan,None
        if re.search(r'ca chieu.*ca sang|ca sang.*ca chieu',q) and self.expressions['created_at']!='NULL' and re.search(r'so don|don chenh',q):
            hour="COALESCE(HOUR(TRY_CAST(created_at AS TIMESTAMP)),TRY_CAST(REGEXP_EXTRACT(CAST(created_at AS VARCHAR),'(\\d{1,2}):\\d{2}',1) AS INTEGER))"
            a=f'COUNT(DISTINCT CASE WHEN {hour} BETWEEN 14 AND 21 THEN order_id END)'
            b=f'COUNT(DISTINCT CASE WHEN {hour} BETWEEN 6 AND 13 THEN order_id END)'
            expression=f'ROUND(100.0*({a}-{b})/NULLIF({b},0),2)' if percent else f'({a}-{b})'
            return self.query('shift_order_change','percent' if percent else 'number',expression,filters),None
        # A requested named group is resolved against the full catalog, not an
        # arbitrary substring or one observed sample value.
        if money and 'nhom' in q and not re.search(r'khach|nhan vien',q):
            group=self.named(q,'item_group')
            if group is not None:
                subset='item_group='+literal(group)
                expr=f'ROUND(100.0*SUM(CASE WHEN {subset} THEN amount ELSE 0 END)/NULLIF(SUM(amount),0),2)' if percent else f'COALESCE(SUM(CASE WHEN {subset} THEN amount ELSE 0 END),0)'
                return self.query('catalog_group_revenue','percent' if percent else 'number',expr,filters),None
        unit=re.search(r'(?:bao nhieu|may|tong cong|so)\s+(kg|m3|m³|m2|m|binh|ly|lon|chai|goi|vien|cai|cuon|phan|to|dia|noi|cuc|ong|lo|tuyp|cay|bo|bao)\b',q)
        if unit and re.search(r'ban',q) and not money and not percent and self.expressions['qty']!='NULL':
            conditions=list(filters)
            if product is not None:
                conditions.append('item_name='+literal(product))
            else:
                conditions.append(norm('unit')+'='+literal(unit[1]))
            return self.query('requested_unit_quantity','number','COALESCE(SUM(qty),0)',conditions),None
        return super().plan({**question,'question':q})
