# Nguyên tắc lựa chọn nghiệp vụ — tài liệu tham khảo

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

