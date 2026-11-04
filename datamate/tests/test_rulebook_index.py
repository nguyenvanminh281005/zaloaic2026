from src.rulebook_index import RulebookIndex

RULEBOOK = """# DataMate — Rulebook

**Hôm nay** của mỗi câu là trường `as_of_date`.

## 1. Đơn hàng và doanh thu
| Luật | Mặc định |
|---|---|
| Đơn tính vào doanh thu | đơn **không huỷ** và **không trả hàng** |
| Bán được bao nhiêu tiền, thu về bao nhiêu tiền | là **doanh thu** theo mục này |
| Tỉ lệ đơn huỷ trong kỳ | phần trăm đơn huỷ trong **mọi đơn đặt trong kỳ** |

## 3. Xếp hạng
| Luật | Mặc định |
|---|---|
| Bán chạy | theo **số lượng quy về đơn vị cơ bản**. **Bán nhiều nhất**, **hot nhất** cùng nghĩa |
| Bán được bao nhiêu <đơn vị> | cộng số lượng của các mặt hàng có đơn vị cơ bản là <đơn vị> |
| Khách sộp nhất | khách có **giá trị trung bình một đơn** cao nhất, chỉ xét khách có **từ 3 đơn trở lên** |

## 6. Theo ngành

### Nhà thuốc
| Luật | Mặc định |
|---|---|
| Thuốc kê đơn | sản phẩm ghi kê đơn trong danh mục thuốc |

### Sửa xe
| Luật | Mặc định |
|---|---|
| Lượt xe, phiếu | mỗi dòng sổ sửa xe là **một lượt xe** |

## 9. Đáp án và chấm điểm
| type | Format |
|---|---|
| number | JSON number |

- **Làm tròn:** tiền làm tròn về đồng.
- **Danh sách:** đúng cả tập và thứ tự. Top k giảm dần.
- **Bằng nhau:** xếp theo mã tăng dần.
"""


def _keys(units):
    return [u.key.replace("*", "") for u in units]


def test_parse_rows_sections_and_bullets():
    idx = RulebookIndex(RULEBOOK)
    keys = _keys(idx.units)
    assert "Khách sộp nhất" in keys and "Thuốc kê đơn" in keys and "Danh sách:" in keys
    kd = next(u for u in idx.units if u.key == "Thuốc kê đơn")
    assert kd.subsection == "### Nhà thuốc" and kd.header.startswith("| Luật")


def test_key_phrase_and_shorthand_retrieval():
    idx = RulebookIndex(RULEBOOK)
    assert _keys(idx.retrieve("08/2025 khach nao sop nhat?"))[0] == "Khách sộp nhất"
    assert _keys(idx.retrieve("Ti le don huy th6/2026 la bnhiu %?"))[0] == "Tỉ lệ đơn huỷ trong kỳ"
    # placeholder <đơn vị> matches a unit word, never the money word
    assert "Bán được bao nhiêu <đơn vị>" in _keys(idx.retrieve("hom qua ban duoc bao nhieu lon"))
    money = _keys(idx.retrieve("hom qua ban duoc bao nhieu tien"))
    assert money[0] == "Bán được bao nhiêu tiền, thu về bao nhiêu tiền"


def test_format_table_not_retrieved_and_output_rules_by_shape():
    idx = RulebookIndex(RULEBOOK)
    assert all(u.key != "number" for u in idx.retrieve("bao nhieu number json"))
    out = _keys(idx.units[i] for i in idx.output_rule_ids("top 3 mặt hàng bán chạy nhất tháng 5"))
    assert set(out) == {"Danh sách:", "Bằng nhau:"}
    assert _keys(idx.units[i] for i in idx.output_rule_ids("doanh thu trung bình một đơn")) == ["Làm tròn:"]


def test_core_and_industry_selection():
    idx = RulebookIndex(RULEBOOK)
    core = _keys(idx.units[i] for i in idx.core_ids())
    assert "Đơn tính vào doanh thu" in core and "Bằng nhau:" in core and "Khách sộp nhất" not in core
    shop = "Nhà thuốc Lan. Hoạt chất, Kê đơn, Hạn dùng. Paracetamol 500mg"
    ind = _keys(idx.units[i] for i in idx.industry_ids(shop))
    assert ind == ["Thuốc kê đơn"]
    assert idx.industry_ids("Tạp hoá: Coca Cola 330ml, Pepsi 330ml") == set()
    text = idx.render(idx.core_ids() | idx.industry_ids(shop))
    assert "### Nhà thuốc" in text and "### Sửa xe" not in text and "## 9." in text
