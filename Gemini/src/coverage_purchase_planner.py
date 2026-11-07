"""Purchase totals and quantity-weighted prices from published receipt ledgers."""
import re
from src.train_sql_planner import Plan,ident,literal
from src.rich_sql_planner import norm
from src.standard_tools import fold


def purchase_plan(planner,q,period,product):
    if not re.search(r'\bnhap\b',q):
        return None
    average=bool(re.search(r'binh quan|trung binh',q))
    flat=[]
    headers=[]
    details=[]
    for t in planner.db.tables:
        m=planner.mapping(t)
        if m['purchase_date'] and m['purchase_order']:
            headers.append((t,m))
            if all(m[r] for r in ('purchase_price','purchase_quantity','product_name')):
                flat.append((t,m))
        if m['purchase_order'] and not m['purchase_date'] and m['product'] and m['purchase_price'] and m['purchase_quantity']:
            details.append((t,m))
    if len(flat)==1:
        t,m=flat[0]
        source=ident(t)+' AS h'
        dm=m
        alias='h'
    elif len(headers)==1 and len(details)==1:
        t,m=headers[0]
        dt,dm=details[0]
        alias='d'
        source=ident(t)+' AS h JOIN '+ident(dt)+' AS d ON h.'+ident(m['purchase_order'])+'=d.'+ident(dm['purchase_order'])
    else:
        return None
    conditions=[f'SUBSTR(CAST(h.{ident(m["purchase_date"])} AS VARCHAR),1,10) BETWEEN {literal(period["start"])} AND {literal(period["end"])}']
    if m['status']:
        conditions.append(norm('h.'+ident(m['status']))+" NOT LIKE '%huy%'")
    if product is not None and re.search(r'nhap.*tru.*ban',q) and dm['product']:
        conversions=[]
        for ct in planner.db.tables:
            cm=planner.mapping(ct)
            if all(cm[r] for r in ('product','conversion_factor','large_unit')) and not cm['purchase_order']:
                conversions.append((ct,cm))
        if len(conversions)!=1 or not dm['purchase_unit']:
            return None
        ct,cm=conversions[0]
        entity=alias+'.'+ident(dm['product'])
        source+=f' LEFT JOIN {ident(ct)} AS conversion ON {entity}=conversion.{ident(cm["product"])} AND '+norm(alias+'.'+ident(dm['purchase_unit']))+'='+norm('conversion.'+ident(cm['large_unit']))
        ids='SELECT DISTINCT item_id FROM s WHERE item_name='+literal(product)
        conditions.append(entity+' IN ('+ids+')')
        imported=f'SELECT COALESCE(SUM({alias}.{ident(dm["purchase_quantity"])}*COALESCE(conversion.{ident(cm["conversion_factor"])},1)),0) FROM {source} WHERE '+' AND '.join(conditions)
        sold=f'SELECT COALESCE(SUM(qty),0) FROM s WHERE item_id IN ({ids}) AND {planner.time_filter(period)} AND {planner.valid()}'
        target=re.search(r'(?:bao nhieu|duoc|bnhiu)\s+(vien|goi|cai|chai|tuyp|hop|thung|kg|bao|cuon)\b',q)
        if not target:
            return None
        factor=f'SELECT MAX({ident(cm["conversion_factor"])}) FROM {ident(ct)} WHERE {ident(cm["product"])} IN ({ids}) AND '+norm(ident(cm['large_unit']))+'='+literal(target[1])
        sql=f'WITH s AS ({planner.sales_sql}) SELECT ROUND((({imported})-({sold}))/COALESCE(({factor}),1),0)'
        return Plan('purchase_minus_sold_quantity','number',sql,'Quy đổi lượng nhập và lượng bán hợp lệ về cơ bản rồi lấy nhập trừ bán, đổi về đơn vị câu hỏi.' )
    if average:
        if product is None:
            return None
        if alias=='h':
            conditions.append(norm('h.'+ident(m['product_name']))+'='+literal(fold(product)))
        else:
            conditions.append('d.'+ident(dm['product'])+' IN (SELECT DISTINCT item_id FROM s WHERE item_name='+literal(product)+')')
        requested=re.search(r'\bmot\s+(thung|hop|tuyp|vi|cay|binh|kg|ly|chai|goi|bao|cuon|vien)\b',q)
        if requested and dm['purchase_unit']:
            conditions.append(norm(alias+'.'+ident(dm['purchase_unit']))+'='+literal(requested[1]))
        qty=alias+'.'+ident(dm['purchase_quantity'])
        price=alias+'.'+ident(dm['purchase_price'])
        select=f'ROUND(SUM({qty}*{price})/NULLIF(SUM({qty}),0),0)'
        typ,intent,tail='number','weighted_purchase_price',''
    elif re.search(r'nha cung cap|\bncc\b',q) and re.search(r'nhat|nao',q) and alias=='h' and m['supplier_name']:
        amount=m['purchase_total'] or m['amount']
        if not amount:
            return None
        select='h.'+ident(m['supplier_name'])
        tail=f' GROUP BY {select} ORDER BY SUM(h.{ident(amount)}) DESC,{select} ASC LIMIT 1'
        typ,intent='string','purchase_supplier_ranking'
    elif not average and alias=='h' and not re.search(r'tru ban|chenh|binh quan|mat hang|san pham|\bnhom\b',q):
        amount=m['purchase_total'] or m['amount']
        if not amount:
            return None
        select='COALESCE(SUM(h.'+ident(amount)+'),0)'
        typ,intent,tail='number','flat_purchase_total',''
    else:
        return None
    prefix='WITH s AS ('+planner.sales_sql+') ' if planner.sales_sql else ''
    return Plan(intent,typ,prefix+f'SELECT {select} FROM {source} WHERE '+' AND '.join(conditions)+tail,
                'Lọc ngày phiếu nhập và trạng thái; giá bình quân dùng số lượng nhập làm trọng số, theo đúng đơn vị hỏi.')
