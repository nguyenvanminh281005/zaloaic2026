6. Data. You may use the provided training data, data you synthesize yourself, and publicly available datasets and models
Chỗ datamate, t đang có idea là mình sẽ build agent theo kiến trúc React, systemprompt thì vứt cái mô tả bảng cho nó, sau đó mình sẽ vứt toàn bộ cú pháp mẫu sql trừ mấy câu lệnh join kèm giải thích cho nó. Bắt nó lập plan là câu đó m cần đến những bảng nào lấy giá trị gì rồi mới thực hiện theo cái plan. Lúc follow theo plan thì 1 câu prompt thì bắt nó chọn 1 câu lệnh sql, rồi điền agurnent, các tool lụm agurnent kèm mã cus phap rồi execute, nhả output
Baseline thui, t chưa cài nx, có thể thiết kế thêm fallback
Training thì khá mới chưa train Agent in action bao giờ search thấy SFT gì đó

Xong ae mình check coi chất lượng lập plan, tool các thứ như nào sau
Nói chung chỗ tool m đừng cho nó đẻ cái gì lạ nha, bám y chang thiết kế cú pháp của sql đi
Tại mấy câu lệnh của sql là tối ưu cho việc search tổng hợp thông tin r ko cần thêm bớt gì đâu

Chỗ plan t có idea nữa là mình cho API deepseek đi gen ra rồi cho làm tập train luôn mô hình qwen của mình sẽ học cách lập plan (distill)

Khả năng phải thiết kế system prompt để hướng dẫn nó viết plan nx..