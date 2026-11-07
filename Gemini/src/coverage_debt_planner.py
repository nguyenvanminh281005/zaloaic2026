"""Auditable debt snapshots from invoice totals and dated receipts."""
import re
from src.train_sql_planner import Plan,ident,literal
from src.rich_sql_planner import norm


def debt_plan(planner,question,q,periods):
    if not re.search(r'\bno\b|con thieu',q) or not planner.sales_sql:
        return None
    if re.search(r'no them|tra no|thu no|phat sinh',q):
        return None
    t=planner.header
    m=planner.mapping(t)
    if not all(m[r] for r in ('order','placed','status','total')):
        return None
    if planner.header==planner.detail and m['product_name']:
        return None
    cutoff=periods[0]['end'] if len(periods)==1 else question['as_of_date']
    payments=[]
    for pt in planner.db.tables:
        pm=planner.mapping(pt)
        if pt!=t and all(pm[r] for r in ('order','paid_at','amount')) and not pm['status'] and not pm['product']:
            payments.append((pt,pm))
    if len(payments)!=1:
        return None
    pt,pm=payments[0]
    paid=f'SELECT {ident(pm["order"])} AS order_id,SUM({ident(pm["amount"])}) AS paid FROM {ident(pt)} WHERE SUBSTR(CAST({ident(pm["paid_at"])} AS VARCHAR),1,10)<={literal(cutoff)} GROUP BY {ident(pm["order"])}'
    name='h.'+ident(m['customer_name']) if m['customer_name'] else 'n.customer_name'
    customer='h.'+ident(m['customer']) if m['customer'] else name
    conditions=[f'SUBSTR(CAST(h.{ident(m["placed"])} AS VARCHAR),1,10)<={literal(cutoff)}',norm('h.'+ident(m['status']))+" NOT LIKE '%huy%'",norm('h.'+ident(m['status']))+" NOT LIKE '%cancel%'"]
    if m['method']:
        conditions.append(norm('h.'+ident(m['method']))+" NOT LIKE '%cod%'")
        conditions.append(norm('h.'+ident(m['method']))+" NOT IN ('thu ho')")
    if m['sales_channel']:
        conditions.append(norm('h.'+ident(m['sales_channel']))+" NOT IN ('shopee','lazada','tiki','tmdt','san tmdt','san thuong mai dien tu','marketplace','ecommerce','e-commerce')")
    labels='SELECT order_id,MIN(customer_name) AS customer_name FROM s GROUP BY order_id'
    debt=f'SELECT h.{ident(m["order"])} AS order_id,{customer} AS customer_id,{name} AS customer_name,DATE_DIFF(\'day\',CAST(h.{ident(m["placed"])} AS DATE),CAST({literal(cutoff)} AS DATE)) AS age,GREATEST(h.{ident(m["total"])}-COALESCE(p.paid,0),0) AS owing FROM {ident(t)} AS h LEFT JOIN paid AS p ON h.{ident(m["order"])}=p.order_id LEFT JOIN labels AS n ON h.{ident(m["order"])}=n.order_id WHERE '+' AND '.join(conditions)
    prefix=f'WITH s AS ({planner.sales_sql}), paid AS ({paid}), labels AS ({labels}), debt AS ({debt}) '
    objective='Tái lập số còn nợ từ tổng phải trả của đơn và phiếu thu tới ngày chốt; bỏ đơn huỷ, COD và sàn TMĐT.'
    if re.search(r'tuoi no|0\s*[-–]\s*7|8\s*[-–]\s*15',q):
        sql=prefix+'SELECT COALESCE(SUM(CASE WHEN age BETWEEN 0 AND 7 THEN owing ELSE 0 END),0),COALESCE(SUM(CASE WHEN age BETWEEN 8 AND 15 THEN owing ELSE 0 END),0),COALESCE(SUM(CASE WHEN age>15 THEN owing ELSE 0 END),0) FROM debt'
        return Plan('debt_age_buckets','list',sql,objective)
    top=re.search(r'(\d+)\s+khach',q)
    if re.search(r'khach',q) and re.search(r'nhat|bang|tung|moi',q):
        limit=f' LIMIT {int(top[1])}' if top else ''
        where="owing>0 AND customer_id IS NOT NULL AND "+norm('customer_name')+" NOT IN ('khach le','khach vang lai','kl','le','')"
        sql=prefix+'SELECT MIN(customer_name) AS khach_hang,SUM(owing) AS so_tien_no FROM debt WHERE '+where+' GROUP BY customer_id ORDER BY SUM(owing) DESC,CAST(customer_id AS VARCHAR) ASC'+limit
        return Plan('debt_customer_table','table',sql,objective)
    age=re.search(r'(?:hon|qua|tren)\s+(\d+)\s+ngay',q)
    conditions=['owing>0']
    if age:
        conditions.append('age>'+age[1])
    named=planner.named(q,'customer_name')
    if named is not None:
        conditions.append('customer_name='+literal(named))
    sql=prefix+'SELECT COALESCE(SUM(owing),0) FROM debt WHERE '+' AND '.join(conditions)
    return Plan('debt_snapshot_total','number',sql,objective)
