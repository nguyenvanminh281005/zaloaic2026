# Luồng tổng quát — điều chỉnh theo nguồn/câu hỏi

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

