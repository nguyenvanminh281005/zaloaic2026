"""General repairs to schema resolution and question intent, without reference labels."""
import re
from src.train_sql_planner import TrainSQLPlanner,Plan,ident,literal
from src.business_schema import ALIASES
from src.question_normalizer import normalize_question,name_words
from src.time_resolver import normalize_time_text,question_periods


class RepairSQLPlanner(TrainSQLPlanner):
    def col(self,table,role):
        found=super().col(table,role)
        if found:
            return found
        return next((c for c in ALIASES.get(role,()) if c in self.db.tables[table].column_types),None)

    def build_sales(self):
        super().build_sales()
        if self.sales_sql:
            return
        # A sales ledger without order IDs still supports revenue/quantity; never
        # invent an order ID for order counts or average order value.
        choices=[]
        for t in self.db.tables:
            m=self.mapping(t)
            if not t.endswith('_dong_tra_hang') and m['placed'] and m['status'] and m['amount'] and m['product_name']:
                choices.append((t,m))
        if len(choices)!=1:
            return
        t,m=choices[0]
        fields={'order_id':'order','date':'placed','status':'status','amount':'amount','item_id':'product',
                'item_name':'product_name','item_group':'product_group','qty':'base_quantity','raw_qty':'sales_quantity',
                'unit':'base_unit','price':'purchase_price','customer_id':'customer','customer_name':'customer_name',
                'customer_group':'customer_group','payment':'method','channel':'sales_channel',
                'employee':'employee','created_at':'created_at','cost':'cost','prescription':'prescription','ingredient':'ingredient'}
        self.expressions={f:'h.'+ident(m[r]) if m[r] else 'NULL' for f,r in fields.items()}
        self.header=self.detail=t
        self.sales_sql='SELECT '+','.join(v+' AS '+ident(k) for k,v in self.expressions.items())+' FROM '+ident(t)+' AS h'
        self.catalog={f:[r[0] for r in self.db.conn.execute('WITH s AS ('+self.sales_sql+') SELECT DISTINCT '+ident(f)+' FROM s WHERE '+ident(f)+' IS NOT NULL').fetchall()]
                      for f in ('item_name','item_group','customer_name','customer_group','channel','payment','ingredient','employee','unit') if self.expressions[f]!='NULL'}

    def plan(self,question):
        normalized=normalize_question(question['question'],name_words(v for values in self.catalog.values() for v in values))
        q=normalize_time_text(normalized)
        q=re.sub(r'\border\b|\bbill\b','don',q)
        q=re.sub(r'ban (?:nhiu|nhieu) nhat','ban chay nhat',q)
        q=re.sub(r'\bdthu\b|\brevenue\b','doanh thu',q)
        rewritten={**question,'question':q}
        if self.sales_sql and self.expressions.get('order_id')=='NULL' and re.search(r'so don|may don|nhieu don|moi don|binh quan.*don',q):
            return None,'Source has no documented order ID; order counts cannot be inferred from line count'
        # Ranking a customer is an aggregate by ID; names are display labels, not
        # another grouping key that can split a single customer identity.
        periods=[p for p in question_periods(q,question['as_of_date'],self.calendar) if p.get('ok')]
        if self.sales_sql and len(periods)==1 and re.search(r'khach|ai mua',q) and re.search(r'nhat',q) and not re.search(r'\bno\b',q):
            if self.expressions['customer_name']!='NULL':
                by_id=self.expressions['customer_id']!='NULL'
                identity='customer_id' if by_id else 'customer_name'
                clauses=[self.time_filter(periods[0]),"LOWER(COALESCE(customer_name,'')) NOT IN ('khách lẻ','khach le','khách vãng lai','khach vang lai','')"]
                if by_id:
                    clauses.append("customer_id IS NOT NULL AND CAST(customer_id AS VARCHAR)<>''")
                top=re.search(r'(?<![\d/])(?:top\s*)?(\d{1,2})\s+khach',q)
                n=int(top[1]) if top else 1
                plan=self.query('top_customer_revenue','list' if top else 'string','MIN(customer_name)',clauses,
                    f'GROUP BY {identity} ORDER BY SUM(amount) DESC,CAST({identity} AS VARCHAR) ASC LIMIT {n}')
                return plan,None
        plan,reason=super().plan(rewritten)
        if plan and plan.intent=='top_selling_products':
            top=re.search(r'\btop\s*(\d+)|(?<![\d/])(\d{1,2})\s+(?:mat hang|san pham)',q)
            if top:
                n=int(top[1] or top[2])
                plan.answer_type='list'
                plan.query=re.sub(r'LIMIT\s+\d+\s*$',f'LIMIT {n}',plan.query)
        return plan,reason
