"""Prove missing coverage/attributes from full source metadata and actual dates."""
import re
from src.standard_tools import StandardResult,fold


def check_answerability(engine,question,periods):
    q=fold(question)
    evidence={'tool':'check_answerability','basis':[]}
    def missing(reason):
        evidence['basis'].append(reason)
        return StandardResult({'type':'unanswerable','reason':reason},evidence)
    capability=engine.capability(question)
    if capability['unsupported']:
        evidence['capability_check']=capability
        return missing('Dữ liệu không ghi thông tin cần thiết: '+', '.join(capability['missing']))
    sales=[(t,m) for t,m in engine.candidates('placed','status')
           if engine.column(t,'order') or engine.column(t,'product_name')]
    if re.search(r'\bnhap\b',q) and not engine.candidates('purchase_order','purchase_date'):
        return missing('Không có sổ nhập theo ngày phiếu để tính yêu cầu nhập hàng.')
    if re.search(r'\bnhap\b',q) and re.search(r'binh quan|trung binh|gia nhap',q):
        priced=(engine.candidates('purchase_order','purchase_quantity','purchase_price') + engine.candidates('purchase_date','purchase_quantity','purchase_price')
                + engine.candidates('purchase_order','purchase_quantity','amount') + engine.candidates('purchase_date','purchase_quantity','amount'))
        if not priced:
            return missing('Nguồn nhập chỉ ghi lượng nhập, không ghi đơn giá hoặc thành tiền nhập theo mặt hàng để tính giá nhập bình quân.')
    if re.search(r'nhom\s',q) and not re.search(r'khach|\bno\b|hoat chat|ke don',q):
        groups=[(t,m) for t,m in engine.candidates('product_group') if engine.column(t,'product') or engine.column(t,'product_name')]
        if not groups:
            return missing('Không có nhóm hàng gắn với mặt hàng trong nguồn phát hành; không suy nhóm từ tên sản phẩm.')
    if re.search(r'het han|han dung|han su dung',q) and not engine.candidates('expiry'):
        return missing('Nguồn không ghi hạn sử dụng/lô hàng, không suy ra từ tồn tổng.')
    if re.search(r'\bno\b|con thieu',q) and not engine.candidates('balance'):
        headers=[(t,m) for t,m in engine.candidates('order','total') if not engine.column(t,'product_name') and not engine.column(t,'product')]
        payments=[(t,m) for t,m in engine.candidates('order','paid_at','amount') if not engine.column(t,'status') and not engine.column(t,'product')]
        if not headers or not payments:
            return missing('Thiếu tổng phải trả theo đơn hoặc sổ thanh toán gắn với đơn để tái lập công nợ.')
    if re.search(r'khach',q) and re.search(r'(?:it nhat|tro len|so don|nhieu don|may don)',q):
        linked=[t for t,m in sales if engine.column(t,'customer') or engine.column(t,'customer_name')]
        if not linked:
            return missing('Không có định danh/tên khách liên kết với các đơn bán để đếm tần suất mua.')
    # Sales coverage is measured by every real date in the complete ledger, not
    # inferred from samples. Do not apply this to future expiry or stock snapshots.
    if sales and not re.search(r'\bno\b|\bton\b|trong kho|\bnhap\b|het han|han dung|han su dung|gia.*doi|doi gia|tang gia',q):
        spans=[]
        for table,m in sales:
            date=m['placed'].replace('"','""')
            table=table.replace('"','""')
            rows=engine.db.conn.execute(f'SELECT MIN(SUBSTR(CAST("{date}" AS VARCHAR),1,10)),MAX(SUBSTR(CAST("{date}" AS VARCHAR),1,10)) FROM "{table}"').fetchall()
            if rows and rows[0][0] and rows[0][1]:
                spans.append(rows[0])
        if spans:
            lo=min(s[0] for s in spans)
            hi=max(s[1] for s in spans)
            evidence['actual_sales_date_range']=[lo,hi]
            for p in periods:
                if p.get('ok') and (p['end']<lo or p['start']>hi):
                    evidence['outside_period']=p
                    return missing('Kỳ cần tính nằm hoàn toàn ngoài khoảng ngày của toàn bộ dữ liệu bán hàng phát hành.')
    return None
