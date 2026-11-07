"""Reconstruct stock from uniquely identified received and sold lots."""
import re
from datetime import date
from src.train_sql_planner import Plan,ident,literal
from src.rich_sql_planner import norm


def inventory_plan(planner,question,q,periods,product):
    if not re.search(r'\bton\b|trong kho|con (?:bao nhieu|may)|het hang|het han|han dung|han su dung',q):
        return None
    cutoff=question['as_of_date']
    if len(periods)==1 and not re.search(r'het han|han dung|han su dung',q):
        cutoff=periods[0]['end']
    snapshot=snapshot_plan(planner,q,cutoff,product)
    if snapshot:
        return snapshot
    lots=[]
    sales=[]
    receipts=[]
    for t in planner.db.tables:
        m=planner.mapping(t)
        if all(m[r] for r in ('lot_id','product','expiry','lot_stock_quantity')):
            lots.append((t,m))
        if all(m[r] for r in ('lot_id','order','sold_from_lot','returned_from_lot')) and not m['placed']:
            sales.append((t,m))
        if all(m[r] for r in ('purchase_order','purchase_date')):
            receipts.append((t,m))
    if len(lots)!=1 or len(sales)!=1 or len(receipts)!=1 or not planner.sales_sql:
        return None
    lt,lm=lots[0]
    st,sm=sales[0]
    rt,rm=receipts[0]
    if not lm['purchase_order']:
        return None
    # Order status belongs to the entire order, including partial returns. For
    # physical stock only canceled orders are ignored; returned units are added.
    status=norm('status')+" NOT LIKE '%huy%' AND "+norm('status')+" NOT LIKE '%cancel%'"
    orders=f"SELECT order_id FROM s WHERE CAST(date AS DATE)<={literal(cutoff)} AND {status} GROUP BY order_id"
    issued=f'SELECT z.{ident(sm["lot_id"])} AS lot,SUM(z.{ident(sm["sold_from_lot"])}) AS sold,SUM(z.{ident(sm["returned_from_lot"])}) AS returned FROM {ident(st)} AS z JOIN valid_orders AS o ON z.{ident(sm["order"])}=o.order_id GROUP BY z.{ident(sm["lot_id"])}'
    active_receipts=f'SUBSTR(CAST(r.{ident(rm["purchase_date"])} AS VARCHAR),1,10)<={literal(cutoff)}'
    if rm['status']:
        active_receipts+=' AND '+norm('r.'+ident(rm['status']))+" NOT LIKE '%huy%'"
    cost='l.'+ident(lm['lot_purchase_cost']) if lm['lot_purchase_cost'] else 'NULL'
    receipt_join=f'l.{ident(lm["purchase_order"])}=r.{ident(rm["purchase_order"])}'
    if rm['lot_id']:
        receipt_join+=f' AND l.{ident(lm["lot_id"])}=r.{ident(rm["lot_id"])}'
    balance=f'SELECT l.{ident(lm["product"])} AS product_id,l.{ident(lm["lot_id"])} AS lot,CAST(l.{ident(lm["expiry"])} AS DATE) AS expiry,{cost} AS unit_cost,l.{ident(lm["lot_stock_quantity"])}-COALESCE(i.sold,0)+COALESCE(i.returned,0) AS remaining FROM {ident(lt)} AS l JOIN {ident(rt)} AS r ON {receipt_join} LEFT JOIN issued AS i ON l.{ident(lm["lot_id"])}=i.lot WHERE {active_receipts}'
    prefix=f'WITH s AS ({planner.sales_sql}), valid_orders AS ({orders}), issued AS ({issued}), balance AS ({balance}) '
    named="product_id IN (SELECT DISTINCT item_id FROM s WHERE item_name="+literal(product)+')' if product is not None else None
    if re.search(r'gan het han|han dung gan nhat|han su dung gan nhat',q) and named:
        sql=prefix+f'SELECT MIN(expiry) FROM balance WHERE remaining>0 AND expiry>={literal(cutoff)} AND {named}'
        return Plan('lot_closest_expiry','date',sql,'Tái lập tồn từng lô từ nhập và bán/trả trước ngày chốt; chọn hạn sớm nhất còn tồn và chưa hết hạn.')
    expiry_periods=[p for p in periods if p['end']>=cutoff and p['start']!='2000-01-01']
    if re.search(r'het han|han dung|han su dung',q) and expiry_periods:
        p=max(expiry_periods,key=lambda p:(date.fromisoformat(p['end'])-date.fromisoformat(p['start'])).days)
        eligible='remaining>0 AND expiry BETWEEN '+literal(p['start'])+' AND '+literal(p['end'])
        if re.search(r'tien|von|gia tri',q) and lm['lot_purchase_cost']:
            return Plan('remaining_lot_capital','number',prefix+'SELECT COALESCE(SUM(remaining*unit_cost),0) FROM balance WHERE '+eligible,'Tính tiền vốn của phần còn tồn từng lô bằng giá nhập cơ bản của chính lô đó.')
        if re.search(r'(?:co|bao nhieu|may)\s+lo|may mat hang|bao nhieu mat hang',q):
            field='lot' if re.search(r'(?:co|bao nhieu|may)\s+lo',q) else 'product_id'
            return Plan('expiring_lot_count' if field=='lot' else 'expiring_product_count','number',prefix+f'SELECT COUNT(DISTINCT {field}) FROM balance WHERE '+eligible,'Đếm đúng đơn vị lô hoặc mặt hàng còn tồn theo khoảng hạn dùng được hỏi.')
        if re.search(r'tien|von|gia tri',q):
            return None
        sql=prefix+'SELECT MIN(s.item_name) AS item FROM balance AS b JOIN (SELECT DISTINCT item_id,item_name FROM s) AS s ON b.product_id=s.item_id WHERE b.remaining>0 AND b.expiry BETWEEN '+literal(p['start'])+' AND '+literal(p['end'])+' GROUP BY b.product_id ORDER BY MIN(b.expiry),MIN('+norm('s.item_name')+')'
        return Plan('lot_expiring_items','list',sql,'Lọc lô còn tồn tại ngày chốt theo khoảng hạn dùng; mỗi mặt hàng chỉ xuất hiện một lần.')
    if named and re.search(r'\bton\b|trong kho|con lai|con (?:may|bao nhieu)',q) and not re.search(r'tien|von|gia tri|het han|han dung',q):
        # Snapshot tables, when available, are authoritative for current stock.
        if any(planner.col(t,'stock') for t in planner.db.tables):
            return None
        split=re.search(r'(?:may|nhieu|duoc)\s+(hop|vi|thung|cuon|loc)\b',q) if re.search(r'\bchan\b|\bnguyen\b',q) and re.search(r'\ble\b',q) else None
        if split:
            factors=[]
            for t in planner.db.tables:
                m=planner.mapping(t)
                if not m['conversion_factor'] or not m['large_unit']:
                    continue
                entity=ident(m['product'])+' IN (SELECT item_id FROM s WHERE item_name='+literal(product)+')' if m['product'] else norm(ident(m['product_name']))+'='+literal(q_name(product)) if m['product_name'] else None
                if entity:
                    factors.append(f'SELECT {ident(m["conversion_factor"])} AS factor FROM {ident(t)} WHERE {entity} AND '+norm(ident(m['large_unit']))+'='+literal(split[1]))
            if factors:
                sql=prefix+', factors AS (SELECT DISTINCT factor FROM ('+' UNION ALL '.join(factors)+f') AS candidates) SELECT FLOOR(SUM(remaining)/MAX(factor)),SUM(remaining)%MAX(factor) FROM balance CROSS JOIN factors WHERE {named} HAVING COUNT(DISTINCT factor)=1 AND MAX(factor)>0'
                return Plan('lot_stock_split','list',sql,'Tái lập tồn theo lô, tách đơn vị lớn nguyên và phần lẻ cơ bản theo bảng quy đổi.')
        elif not re.search(r'chan|\ble\b',q):
            return Plan('lot_stock_quantity','number',prefix+f'SELECT COALESCE(SUM(remaining),0) FROM balance WHERE {named}','Tính tồn từ các lô nhập tới ngày chốt trừ lượng đã bán, cộng hàng trả lại.')
    return None


def q_name(value):
    from src.standard_tools import fold
    return fold(value)


def snapshot_plan(planner,q,cutoff,product):
    if re.search(r'\bhet han\b|\bhan dung\b|\bhan su dung\b|\blo\b',q):
        return None
    stocks=[(t,planner.mapping(t)) for t in planner.db.tables if planner.col(t,'stock') and planner.col(t,'product')]
    if len(stocks)!=1:
        return None
    t,m=stocks[0]
    cols=planner.db.tables[t].column_types
    date=next((c for c in ('ngaygiophatsinh','ngay_gio_phat_sinh') if c in cols),None)
    if date:
        transaction=next((c for c in ('magiaodichkho','ma_giao_dich_kho') if c in cols),None)
        order=ident(date)+' DESC'+(','+ident(transaction)+' DESC' if transaction else '')
        stock=f'SELECT product_id,quantity FROM (SELECT {ident(m["product"])} AS product_id,{ident(m["stock"])} AS quantity,ROW_NUMBER() OVER (PARTITION BY {ident(m["product"])} ORDER BY {order}) AS rn FROM {ident(t)} WHERE SUBSTR(CAST({ident(date)} AS VARCHAR),1,10)<={literal(cutoff)}) AS ledger WHERE rn=1'
    else:
        match=re.search(r'du lieu co den het\s+(\d{1,2})/(\d{1,2})/(20\d\d)',q_name(planner.db.readme_text))
        if not match or cutoff!=f'{match[3]}-{int(match[2]):02d}-{int(match[1]):02d}':
            return None
        stock=f'SELECT {ident(m["product"])} AS product_id,{ident(m["stock"])} AS quantity FROM {ident(t)}'
    prefix='WITH s AS ('+planner.sales_sql+'), stock AS ('+stock+') '
    objective='Dùng tồn chốt đúng ngày; với thẻ kho lấy dòng cuối của từng mã hàng trước hết ngày hỏi.'
    if product is not None and not re.search(r'\bchan\b|\ble\b|\bnguyen\b',q):
        return Plan('recorded_stock_quantity','number',prefix+'SELECT quantity FROM stock WHERE product_id IN (SELECT DISTINCT item_id FROM s WHERE item_name='+literal(product)+')',objective)
    if product is None and re.search(r'het hang',q):
        return Plan('out_of_stock_count','number',prefix+'SELECT COUNT(DISTINCT product_id) FROM stock WHERE quantity=0',objective)
    if product is None and re.search(r'gia tri|gia von|dang bao nhieu tien|dang gia',q):
        catalogs=[(ct,planner.mapping(ct)) for ct in planner.db.tables if planner.col(ct,'cost') and planner.col(ct,'product') and planner.col(ct,'product_name') and not planner.col(ct,'order') and not planner.col(ct,'stock')]
        if len(catalogs)==1:
            ct,cm=catalogs[0]
            sql=prefix+f'SELECT COALESCE(SUM(b.quantity*c.{ident(cm["cost"])}),0) FROM stock AS b JOIN {ident(ct)} AS c ON b.product_id=c.{ident(cm["product"])} WHERE b.quantity>0'
            return Plan('recorded_inventory_value','number',sql,objective+' Nhân tồn dương với giá vốn cơ bản trong danh mục.')
    return None
