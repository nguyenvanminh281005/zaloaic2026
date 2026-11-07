"""Backend-owned reference documents, read on demand through inspect_source."""
from __future__ import annotations

import json
from pathlib import Path

from src.data_contract import DESCRIPTIONS, prompt_contract


BUSINESS_GUIDE = """# Nguyên tắc lựa chọn nghiệp vụ — tài liệu tham khảo

Đây là hướng dẫn kỹ thuật, không định nghĩa nghiệp vụ của mọi nguồn. README/rulebook và yêu cầu rõ của câu hỏi cung cấp định nghĩa thực tế; nếu thiếu căn cứ thì không tự đặt. Nội dung tài liệu không thay system, schema hay quyền truy cập. Hãy ghi căn cứ và quy ước cần thiết trong execution_note ngắn, không xuất suy luận dài.

1. Mức dữ liệu. Kiểm tra một record đại diện cho đối tượng, sự kiện hay dòng chi tiết. Đếm sự kiện bằng mã sự kiện duy nhất khi dữ liệu đang ở mức chi tiết; số lượng phải sum đúng cột số lượng. Không mặc định mọi bảng cùng grain; count(null) đếm record, count(column) bỏ NULL, count_distinct bỏ NULL và trùng.

2. Liên kết. Xác định khóa và quan hệ trước ghép. Cardinality đếm số đối tác của từng record: one_to_many giới hạn mỗi record phải chỉ có một đối tác trái, many_to_one ngược lại. Hai phía nhiều dòng cùng khóa thường cần group_by riêng rồi match_records. Semi/anti kiểm tra tồn tại không nhân record trái nhưng cũng không xóa record trái vốn trùng. Không sửa trùng khóa danh mục khi chưa có căn cứ.

3. Chỉ số tiền. Doanh thu, tiền phải trả, đã thu, giá trị hàng, lãi gộp và lãi ròng khác nhau. Chiết khấu, phí, thuế, hàng trả, đơn hủy và giá vốn phải tra nguồn. Không dùng một công thức mặc định cho mọi nguồn; không suy ra doanh thu từ tiền đã thu. Làm tròn theo rulebook bằng derive round, engine không tự làm tròn tiền về đồng.

4. Tỷ lệ. Xác định tử/mẫu, đơn vị đếm, tổng thể, bộ lọc và thời gian. Khi đúng ngữ nghĩa câu hỏi: tỷ trọng = phần/tổng*100; tăng giảm so với gốc = (so_sánh-gốc)/gốc*100. Mẫu=0 không có mặc định 0%; chỉ ABS nếu hỏi độ lớn tuyệt đối hoặc nguồn yêu cầu. Tính hai nhánh bằng tool, nối hai list 1 dòng one_to_one rồi derive; không chép số preview thành literal/scalar.

5. Trung bình. Phân biệt trung bình record, đối tượng, ngày, đơn vị. Bình quân mỗi đối tượng thường cần tổng chỉ số hợp lệ/số đối tượng hợp lệ; kiểm tra định nghĩa thay vì avg các mức trung bình nhóm không có trọng số. Giá bình quân có thể cần trọng số số lượng nếu nguồn quy định. Theo lịch: tạo đủ kỳ bằng date_range, chỉ coalesce 0 khi đã biết dữ liệu đủ và kỳ thực sự không phát sinh; dữ liệu thiếu không là số 0.

6. Ý nghĩa thời gian. Phân biệt tạo, phát sinh, thanh toán, giao, đến hạn, đổi trạng thái. Chọn cột đúng câu hỏi. Tuần, quý, ca, dịp lễ/Tết, cùng kỳ theo nguồn; khi không có quy tắc, chỉ dùng lịch phổ thông nếu không mơ hồ và ghi rõ conventions. Không tự bịa khoảng sự kiện đặc thù; dùng calendar nếu được cấp. Không dùng ngày hệ thống thay as_of_date. as_of_date=null với câu hỏi tương đối không đủ căn cứ thì ambiguous.

7. Biên khoảng. BETWEEN là inclusive. N ngày kể từ D gồm D: [D,D+N-1]; N ngày ngay trước: [D-N,D-1]. Timestamp để bao trọn ngày cuối thường dùng ge đầu_ngày và lt đầu_ngày_kế_tiếp với timezone nguồn, không le ngày cuối lúc 00:00. Giữ khoảng lịch sử đã nêu, kiểm tra giới hạn/độ đầy đủ dữ liệu, không mặc định cắt theo as_of_date. Date_add/date_diff yêu cầu unit và data_type; so sánh với mốc đã tính cần nối list mốc vì conditions không chứa toán tử date_add.

8. So sánh kỳ. Tháng trọn vẹn khác từ đầu tháng tới ngày chốt. Cùng kỳ cần hai phạm vi tương ứng, cách xử lý tháng ngắn và kỳ chưa đủ. Date_add month có clamp về ngày cuối tháng nhưng đó là cơ chế kỹ thuật, không tự quyết định định nghĩa cùng kỳ. Thiếu record phải kiểm tra độ đầy đủ trước khi coi là không phát sinh.

9. Thứ tự. Lag lấy record trước, không là kỳ trước. Partition đúng đối tượng và order duy nhất cho lag/lead/row_number/rows frame; bổ sung khóa phụ từ dữ liệu có căn cứ, không tạo thứ tự giả. Tìm chuyển trạng thái trong kỳ: window trên lịch sử đủ trước kỳ rồi mới lọc khoảng chuyển; quan sát đầu tiên không tự là chuyển. Xử lý trạng thái NULL phải theo định nghĩa nguồn. Xu hướng theo lịch cần kiểm tra đủ kỳ, không chỉ so các record còn lại.

10. Trạng thái tại cutoff. Không dùng trạng thái hiện tại thay quá khứ. Cần snapshot đúng hoặc lịch sử đầy đủ để tái dựng. Số dư gồm số dư đầu và mọi tăng/giảm đến cutoff nếu công thức nguồn yêu cầu; chênh lệch trong kỳ không tự là số dư cuối. Chọn snapshot gần nhất <=cutoff chỉ khi nghiệp vụ/độ phủ cho phép. Tổng hợp các nhánh riêng tránh cộng trùng.

11. Tuổi/quá hạn. Tuổi từ ngày tạo khác quá hạn từ ngày đến hạn. Chưa đến hạn, đúng ngày đến hạn và đã quá hạn phải phân định theo câu hỏi/rulebook, không tự coi age>0 là overdue. Nhóm khoảng không chồng lấn, không bỏ sót tập cần tính; dùng derive if hoặc bảng khoảng với many_to_one, kiểm tra ranh giới bằng valid_list khi hữu ích.

12. Không phát sinh. Bắt đầu từ danh mục/tập đối tượng hợp lệ đầy đủ, lọc sự kiện đúng phạm vi rồi anti join. Bảng sự kiện không cho biết toàn bộ đối tượng không hoạt động. Định nghĩa tổng thể có thể là đã từng có sự kiện trước kỳ, không nhất thiết toàn danh mục; phải tra nguồn.

13. Đơn vị. Chỉ cộng/so các đại lượng cùng đơn vị. Quy đổi bằng hệ số trong dữ liệu/tài liệu, nối đúng đối tượng và hiệu lực thời gian trước derive. Không đoán hệ số, không gộp trọng lượng với số lượng, tiền với số sự kiện. Thiếu hệ số cần thiết là thiếu dữ liệu.

14. Xếp hạng. Chỉ số cao nhất/nhiều nhất/bán chạy nhất phải từ câu hỏi/rulebook. Đồng hạng theo quy tắc nguồn; không có quy tắc và không giới hạn số lượng thì giữ mọi đối tượng đồng hạng (rank theo chỉ số rồi lọc rank=1, không thêm khóa phụ vào rank nếu muốn giữ tie). Đúng K cần thứ tự phụ có căn cứ hoặc ambiguous; sort ổn định chỉ là hành vi kỹ thuật, không là quy tắc nghiệp vụ chọn tie.

15. Định tính. Thân thiện, uy tín, ngon, chất lượng tốt, chăm chỉ, trung thành không mặc định tương đương doanh thu/số hoạt động. Cần định nghĩa và dữ liệu đo lường; thiếu thuộc tính dùng unanswerable, định nghĩa chưa phân định dùng ambiguous. Kiểm tra valid/valid_list có mục tiêu; EMPTY/UNKNOWN không chứng minh đúng. 0, list rỗng, NULL, thiếu dữ liệu và không suy ra là những tình huống khác nhau.
"""


WORKFLOW_GUIDE = """# Luồng tổng quát — điều chỉnh theo nguồn/câu hỏi

Các chuỗi dưới đây là gợi ý, không là kế hoạch bắt buộc. Tool nhận argument theo schema, không nhận mô tả chuỗi hay biểu thức tự do. Giữ ID thật từ observation. Group_by luôn trả list, không tự có scalar extraction. Nếu cần so hai tổng: match_records hai list 1 dòng với literal true và one_to_one, projection alias riêng → derive column. Valid_list kiểm tra đầy đủ list, answer xuất đủ result_id.

## 1. Đếm nhóm sau tổng hợp
Cần: khóa đối tượng/nhóm, mã sự kiện, chỉ số, phạm vi. Nhánh: count_distinct mã sự kiện khi có chi tiết lặp; count(null) chỉ khi một dòng là một sự kiện; sum khi hỏi đại lượng. Chuỗi: load_list → get_list → group_by keys=[khóa] → get_list trên aggregate → group_by keys=[] count(null) → answer. Kiểm tra grain, NULL khóa, ngưỡng từ câu hỏi và global empty count=0.

## 2. Tỷ lệ nhóm đạt điều kiện
Cần: tổng thể hợp lệ đầy đủ, tiêu chí, khóa. Nhánh: lấy từ danh mục nếu tổng thể gồm cả không hoạt động; từ sự kiện nếu định nghĩa chỉ đối tượng có hoạt động. Chuỗi: tạo tổng thể → nhánh group_by count mẫu; nhánh group_by theo đối tượng/get_list tiêu chí/group_by count tử → match_records hai list một dòng → valid_list mẫu>0 nếu cần → derive round(tử/mẫu*100,precision) → adjust_list → answer. Kiểm tra tử<=mẫu, không đổi mẫu số giữa nhánh; mẫu=0 theo quy tắc hoặc không trả số.

## 3. Đối tượng không xuất hiện
Cần: danh mục/tập hợp lệ và sự kiện có khóa liên kết. Nhánh: tổng thể có thể là danh mục hoặc đã từng xuất hiện trước kỳ; không suy ra tổng thể từ riêng sự kiện trong kỳ. Chuỗi: lọc tổng thể → lọc sự kiện kỳ → match_records anti, projection trái → group_by count hoặc sort/adjust → answer. Kiểm tra tính đầy đủ, cardinality; không tự distinct danh mục để che vi phạm.

## 4. Lần chuyển trạng thái đầu tiên
Cần: lịch sử trạng thái, thời gian, khóa phân xử cùng thời điểm, đối tượng; đủ quan sát trước kỳ. Nhánh: NULL chuyển trạng thái theo nguồn; không có trước kỳ cần kiểm tra thiếu lịch sử. Chuỗi: load lịch sử đầy đủ → window lag theo đối tượng → get_list có previous và khác trạng thái, đồng thời trong kỳ → window row_number trên tập chuyển → get_list row_number=1. Có thể sort/take khi chỉ một đối tượng và thứ tự có căn cứ. Kiểm tra order duy nhất, không coi record đầu là chuyển, mốc tìm là lần đầu trong kỳ hay toàn lịch sử.

## 5. So sánh trước/sau sự kiện
Cần: mốc D mỗi đối tượng, dữ liệu đo có thời gian, N và định nghĩa chỉ số. Nhánh: mốc từ lịch sử/giá/sự kiện; nếu mốc cố định có thể lọc trực tiếp; nhiều mốc cần tránh đếm sự kiện đo nhiều lần. Chuỗi: tập mốc → derive date_add tạo start/end từng cửa sổ → load dữ liệu đo → match_records khóa + BETWEEN khoảng với cardinality khai báo → group_by mỗi cửa sổ → nối về tập mốc → derive chênh/tỷ lệ → adjust/answer. Kiểm tra inclusive N ngày, độ phủ, đơn vị, mẫu gốc=0; thiếu sự kiện chỉ coalesce 0 khi đã chứng minh đủ dữ liệu.

## 6. Xu hướng liên tục
Cần: grain kỳ, danh sách kỳ cần có, chỉ số và quy tắc kỳ vắng. Nhánh: đủ kỳ sẵn thì không tạo lịch; nếu cần date_range day/month, month endpoints phải là đầu tháng. Chuỗi: derive cột kỳ (date_part/date_add có cấu trúc khi cần) → group_by kỳ → date_range → left match → kiểm tra đủ và coalesce có căn cứ → window lag với kỳ duy nhất → derive chỉ báo → valid_list hoặc group_by → answer. Kiểm tra thiếu kỳ, UNKNOWN/EMPTY, khoảng kỳ và điều kiện tăng nghiêm ngặt/không giảm theo câu hỏi.

## 7. Tái dựng số dư tại thời điểm
Cần: tập đối tượng, số dư đầu hoặc snapshot có thời điểm, nguồn tăng và giảm đầy đủ, cutoff. Nhánh: snapshot phù hợp thì lấy theo quy tắc hiệu lực; tái dựng thì cộng đủ phát sinh từ mốc mở đầu, không chỉ trong kỳ hỏi. Chuỗi: get_list mỗi nhánh tới cutoff → group_by tăng/giảm độc lập → match_records về tổng thể bằng one_to_one sau tổng hợp → derive công thức nguồn → kiểm tra coverage/công thức → answer. Kiểm tra không dùng hiện trạng cho quá khứ, không nhân chỉ số, không tự bù trừ ngoài định nghĩa.

## 8. Phân nhóm đại lượng tính
Cần: công thức, đầu vào, đơn vị và ngưỡng/biên có căn cứ. Nhánh: ít khoảng dùng derive if lồng; bảng quy tắc thì match_records điều kiện khoảng với many_to_one. Chuỗi: derive đại lượng → derive nhãn hoặc match bảng khoảng → group_by nhãn/count/sum → sort nếu cần → answer. Kiểm tra biên không trùng/thiếu, NULL, tuổi khác quá hạn; không tự bịa ngưỡng.

## 9. Chọn tập bằng A rồi đo bằng B
Cần: khóa chung, phạm vi A và B riêng, định nghĩa đối tượng hợp lệ. Nhánh: tồn tại A dùng semi; điều kiện aggregate A thì group_by/get_list trước. Chuỗi: lọc A → distinct khóa nếu cần tập khóa → lọc B → match_records semi (trái B) → group_by đại lượng B → answer. Kiểm tra sự kiện A lặp không nhân B, không dùng chỉ số A thay B, cardinality phù hợp từng record.

## 10. Trung bình theo lịch có ngày vắng
Cần: lịch đầy đủ, dữ liệu phủ đủ khoảng và chính sách không phát sinh. Nhánh: nếu trung bình ngày hoạt động thì chỉ tổng hợp ngày thực có; nếu theo lịch thì mẫu gồm mọi ngày. Chuỗi: date_range inclusive → group_by dữ liệu ngày → left match calendar với aggregate → valid_list độ phủ nếu có chỉ báo → coalesce 0 chỉ có căn cứ → group_by avg → derive round đúng đơn vị → answer. Kiểm tra phân biệt thiếu dữ liệu với không phát sinh, all-NULL sum/avg không tự bằng 0.

## 11. So sánh hai nguồn phát sinh
Cần: cùng đối tượng/grain, đơn vị, khoảng mỗi nguồn, công thức so sánh. Nhánh: cùng schema và muốn nối đuôi thì concat_lists; cần chênh/tỷ lệ thì tổng hợp riêng. Chuỗi: load/lọc/quy đổi từng nguồn → group_by riêng → match_records theo khóa với cardinality đúng → derive chỉ số → valid_list quan hệ có ý nghĩa → answer. Kiểm tra hai nhánh nhiều dòng không được ghép chi tiết rồi cộng, NULL nhánh vắng theo coverage, cùng đơn vị và thời gian tương ứng.

## Giới hạn thật của engine
Conditions chỉ có toán tử logic/so sánh, không date_add/arithmetic: tạo cột mốc bằng derive trước rồi match/get. Không có extract_scalar, pivot, floor, timezone conversion tool hay full outer join. Có thể dùng left/anti/concat khi schema phù hợp nhưng không giả tên tool. Date_diff year/month đếm ranh giới lịch, không phải tuổi đủ năm; muốn tuổi cần công thức explicit đủ thông tin. Không có bất kỳ cơ chế tự điền 0, tự nhận mã đơn, tự quy đổi đơn vị hoặc tự tái dựng số dư. Không tạo lời gọi giả nếu chưa biểu diễn được.
"""


REFERENCE_IDS = {
    "tool_contract": "__agent_tool_contract__",
    "business_guide": "__agent_business_guide__",
    "workflows": "__agent_workflows__",
    "examples": "__agent_examples__",
    "example_1": "__agent_example_1__",
    "example_2": "__agent_example_2__",
    "example_3": "__agent_example_3__",
}


def with_reference_sources(sources):
    # Read packaged, already verified examples; do not execute fixture programs
    # while answering a real question. Paths are backend constants, not inputs.
    def example_text(index):
        path = Path(__file__).resolve().parents[1] / "docs" / f"data-agent-example-{index}.reference.txt"
        if not path.is_file():
            return "Ví dụ giả lập chưa được đóng gói. Chạy python -m scripts.export_data_contract khi build. Đây không phải dữ liệu hay định nghĩa của nguồn đang hỏi."
        return path.read_text(encoding="utf-8")
    contents = {
        "tool_contract": ("Hợp đồng 15 tool: argument, output và giới hạn", prompt_contract() + "\n" + json.dumps(DESCRIPTIONS, ensure_ascii=False) + "\nOutputs: list={ok:true,result_id,schema,row_count,preview<=3,order_by,warnings}; scalar={ok:true,result_id,data_type,value,warnings}. get_list also reports unknown_count. inspect_source={ok:true,source_id,readme,rulebook,documents,timezone,tables:[{table_name,schema,preview<=3}],warnings}. valid is a scalar result with status TRUE/FALSE/UNKNOWN. valid_list={ok:true,status:TRUE|FALSE|UNKNOWN|EMPTY,row_count,true_count,false_count,unknown_count,samples<=3,warnings}; it has no result_id. answer={ok:true,status,submission,warnings}. Errors={ok:false,error:{code,message,path,details}}. Full data stay in registry; preview is never a calculation input."),
        "business_guide": ("15 nguyên tắc lựa chọn nghiệp vụ; định nghĩa phải tra nguồn", BUSINESS_GUIDE),
        "workflows": ("11 luồng xử lý trung tính, nhánh lựa chọn và kiểm tra", WORKFLOW_GUIDE),
        "examples": ("Mục lục ba ví dụ giả lập", "Ví dụ là fixture trung tính, không phải dữ liệu thật. Dùng inspect_source với source_id trong reference_sources: example_1 = đếm đối tượng đạt N sự kiện và tỷ lệ; example_2 = chuyển trạng thái đầu tiên rồi so cửa sổ; example_3 = số dư từ hai nguồn nhiều dòng và phân nhóm. Chỉ đọc ví dụ cần dùng để tiết kiệm context."),
        **{f"example_{i}": (f"Ví dụ giả lập {i}; không phải đáp án của nguồn đang hỏi", example_text(i)) for i in range(1, 4)},
    }
    result = dict(sources)
    for key, sid in REFERENCE_IDS.items():
        if sid in result: raise ValueError(f"Reserved agent reference source ID: {sid}")
        title, text = contents[key]
        result[sid] = {"kind": "agent_reference", "reference_key": key, "description": title,
                       "readme": text, "rulebook": "", "documents": [], "timezone": None, "tables": {}}
    return result
