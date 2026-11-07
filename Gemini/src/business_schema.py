"""Explicit aliases for labels actually documented in shop exports."""
from src.standard_tools import StandardTools


ALIASES={
 'product_name':('hang_ban','hang','hang_hoa','noi_dung','chi_tiet_hang','tenkhongdau','ten_mat_hang','tenhang'),
 'product_group':('phan_loai','loai_san_pham'),
 'order':('ma_gd','ma_giao_dich','ma_chung_tu','so_ct','so_hd','ma_bill'),
 'amount':('tri_gia','trigia','tong','tong_tien','thanh_tien_d'),
 'status':('trang_thai_xu_ly','trang_thai_don','tinh_trang_don'),
 'placed':('ngayban','ngay_thang','ngay_giao_dich','ngay_mua'),
 'base_quantity':('quy_ra_dv_le','sl_le','sl_co_ban','so_luong_le'),
 'sales_quantity':('sluong','s_l','slg','so_luong_ban','sl_ban','so_luong_hang','soluong'),
 'sales_unit':('unit','d_vi','dv_tinh','donvi'),
 'base_unit':('don_vi_goc','dv_nho','donvicoso'),
 'product':('sku','ma_hang_ban','ma_mat_hang','ma_mon','ma_hh','ma_sku','id_sp'),
 'customer':('ma_kh_mua','ma_khach_mua','ma_khach_le_si'),
 'customer_name':('tenkh','ten_kh','khach','khach_hang_ten','doi_tac','kh','ben_mua','khach_le_si'),
 'customer_group':('nhom_khach_hang','hang'),
 'created_at':('gio_tao_don','gio','thoigianlap'),
 'revenue_total':('tien_hang_truoc_giam','tongtienhang'),
 'total':('phai_thu','tong_tien','tong_don'),
 'purchase_order':('ma_don_nhap','so_phieu'),
 'purchase_price':('gia_nhap','dongianhap','gia_san_pham','gia_1_dv','gia_don_vi','gia_le','gia_ban_le','don_gia_d','gia_niem_yet','don_gia_ban','price'),
 'purchase_date':('ngay_nhap','ngaynhapkho'),
 'purchase_total':('can_tra_ncc',),
 'purchase_unit':('dvt_nhap','dv_nhap'),
 'cost':('gia_von_luc_ban','giavonlucban','gia_von_hien_tai'),
 'expiry':('han_su_dung','hsd'),
 'lot_stock_quantity':('so_luong_dvt_co_ban','sl_nhap_dvt_co_ban'),
 'returned_from_lot':('so_luong_tra_dvt_co_ban','sl_tra_dvt_co_ban'),
 'sales_channel':('ban_qua','nguon_don','loai_ban'),
 'employee':('ma_nv_ban',),
 'conversion_factor':('he_so',),
 'large_unit':('dv_nhap',),
}


class ExtendedStandardTools(StandardTools):
    def column(self,table,role):
        found=super().column(table,role)
        if found:
            return found
        columns=self.db.tables[table].column_types
        return next((c for c in ALIASES.get(role,()) if c in columns),None)

    def candidates(self,*roles):
        # Ingestion extracts negative return lines into their own source table.
        # Do not mistake that table for another independent sales ledger.
        return [(t,m) for t,m in super().candidates(*roles) if not t.endswith('_dong_tra_hang')]
