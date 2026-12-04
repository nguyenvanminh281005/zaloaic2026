# Demo benchmark: labels to review

Clock: Wed 2026-11-25 15:10 (Đà Nẵng, Anh Nam). Mark a wrong label with ❌ and the fix; IDs come from serve/world.json.

| id | category | request (earlier turns ⟶ scored turn) | gold calls | ok? |
|---|---|---|---|---|
| more_001 | multi | “Nhắc anh 8 giờ tối nay uống thuốc” ⟶ **“Xong rồi, đánh dấu đã làm giúp anh”** | `reminders.complete {"reminder_id": "rem_01"}` | |
| more_002 | multi | “Nhắc anh 8 giờ tối nay uống thuốc” ⟶ **“Thôi xoá nhắc việc đó đi”** | `reminders.delete {"reminder_id": "rem_01"}` | |
| more_003 | multi | “Thêm lịch uống vitamin C 8 giờ sáng hằng ngày” ⟶ **“Anh uống rồi nhé”** | `medication.log_taken {"schedule_id": "med_01"}` | |
| more_004 | multi | “Thêm lịch uống vitamin C 8 giờ sáng hằng ngày” ⟶ **“Thôi bỏ lịch thuốc đó đi em”** | `medication.remove {"schedule_id": "med_01"}` | |
| more_005 | multi | “Gọi xe máy từ nhà ra sân bay” ⟶ **“Thôi huỷ chuyến xe đó đi”** | `ride_hailing.cancel {"ride_id": "ride_01"}` | |
| more_006 | multi | “Bật tivi kênh VTV3” ⟶ **“Vặn nhỏ còn 10 thôi”** | `tv.control {"action": "volume", "volume": 10}` | |
| more_007 | multi | “Bật tivi kênh VTV3” ⟶ **“Tắt tivi đi em”** | `tv.control {"action": "off"}` | |
| more_008 | multi | “Bật bài Bước qua nhau” ⟶ **“Tăng âm lượng lên 70”** | `music.control {"action": "volume", "volume": 70}` | |
| more_009 | multi | “Bật bài Bước qua nhau” ⟶ **“Đổi sang playlist nhạc chill buổi tối đi”** | `music.play {"playlist_id": "pl_01"}` | |
| more_010 | multi | “Cho robot dọn phòng khách” ⟶ **“Thôi dừng lại đi em”** | `robot_vacuum.stop {}` | |
| more_011 | multi | “Đặt pizza hải sản cỡ vừa” ⟶ **“Đặt thêm một phần y vậy nữa”** | `food_delivery.place_order {"restaurant_id": "rest_03", "items": [{"item_id": "rest_03_m1", "quantity": 1}]}` | |
| more_012 | multi | “Ngày mai anh có lịch gì không?” ⟶ **“Đặt báo thức trước đó một tiếng”** | `alarm.create {"time": "2026-11-26T14:30:00+07:00"}` | |
| more_013 | multi | “Số của Bác Ba là gì em?” ⟶ **“Gọi luôn cho bác đi”** | `phone.call {"contact_id": "c_03"}` | |
| more_014 | multi | “Số của Bác Ba là gì em?” ⟶ **“Nhắn bác là chiều nay con qua lấy đồ”** | `sms.send {"contact_id": "c_03", "content": "chiều nay con qua lấy đồ"}` | |
| more_015 | multi | “Thứ bảy trời sao em?” ⟶ **“Vậy tạo lịch đi biển từ 7 đến 9 giờ sáng hôm đó”** | `calendar.create_event {"title": "đi biển", "start": "2026-11-28T07:00:00+07:00", "end": "2026-11-28T09:00:00+07:00"}` | |
| more_016 | multi | “Danh sách đi chợ còn gì em?” ⟶ **“Xoá nước giặt đi”** | `shopping_list.remove {"item_id": "item_280"}` | |
| more_017 | multi | “Danh sách đi chợ còn gì em?” ⟶ **“Sữa đặc với rau muống mua rồi nha”** | `shopping_list.check {"item_id": "item_3307"}`<br>`shopping_list.check {"item_id": "item_4376"}` | |
| more_018 | multi | “Có cảnh báo nào chưa xem không em?” ⟶ **“Cái báo khói ở bếp đánh dấu đã xem giúp anh”** | `home_security.acknowledge_alert {"alert_id": "alert_372"}` | |
| more_019 | multi | “Ví còn bao nhiêu tiền em?” ⟶ **“Chuyển cho mẹ 1 triệu”** | `contacts.search {"query": "Mẹ"}`<br>`ewallet.transfer {"contact_id": "c_01", "amount": 1000000}` | |
| more_020 | multi | “Đặt báo thức 5 giờ sáng mai” ⟶ **“Thôi xoá báo thức đó đi”** | `alarm.delete {"alarm_id": "alm_03"}` | |
| more_021 | multi | “Bật đèn phòng làm việc” ⟶ “Bật quạt luôn em” ⟶ **“Số 3 nhé”** | `smart_home.fan_set {"device_id": "fan_office", "speed": 3}` | |
| more_022 | multi | “Đặt xe từ nhà ra sân bay” ⟶ **“Xe máy”** | `ride_hailing.book {"pickup": "88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng", "dropoff": "sân bay", "vehicle": "bike"}` | |
| more_023 | multi | “Nạp tiền điện thoại cho mẹ” ⟶ **“100 nghìn”** | `ewallet.topup_mobile {"phone": "09406192203", "amount": 100000}` | |
| more_024 | multi | “Đặt báo thức giúp anh” ⟶ **“6 giờ 15 sáng mai”** | `alarm.create {"time": "2026-11-26T06:15:00+07:00"}` | |
| more_025 | condition | **“Nếu ngày kia nắng thì nhắc anh 7 giờ sáng hôm đó tưới cây”**<br>_27/11 mưa rào_ | `weather.get_forecast {"date": "2026-11-27"}` | |
| more_026 | condition | **“Mai mà mưa thì đặt ô tô 4 chỗ từ nhà đến công ty lúc 7 giờ sáng”** | `weather.get_forecast {"date": "2026-11-26"}`<br>`ride_hailing.book {"pickup": "88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng", "dropoff": "Công viên phần mềm, Hải Châu, Đà Nẵng", "vehicle": "car4", "schedule_time": "2026-11-26T07:00:00+07:00"}` | |
| more_027 | condition | **“Nếu ví còn trên 3 triệu thì nạp cho mẹ 200 nghìn tiền điện thoại”** | `ewallet.get_balance {}`<br>`contacts.search {"query": "Mẹ"}`<br>`ewallet.topup_mobile {"phone": "09406192203", "amount": 200000}` | |
| more_028 | condition | **“Nếu robot còn trên một nửa pin thì cho nó dọn bếp”**<br>_pin 75%_ | `robot_vacuum.get_status {}`<br>`robot_vacuum.start {"rooms": ["bếp"]}` | |
| more_029 | condition | **“Điều hoà phòng ngủ mà đang tắt thì bật lên 26 độ”** | `smart_home.get_status {}`<br>`smart_home.climate_set {"device_id": "ac_bedroom", "mode": "cool", "temperature": 26}` | |
| more_030 | condition | **“Nếu chưa có báo thức 6 giờ sáng mai thì đặt giúp anh”**<br>_đã có báo thức đi làm 6:00 hằng ngày_ | `alarm.list {}` | |
| more_031 | condition | **“Nếu thứ bảy có lịch họp team thì 8 giờ sáng hôm đó nhắc anh chuẩn bị slide”** | `calendar.list_events {}`<br>`reminders.create {"content": "chuẩn bị slide", "time": "2026-11-28T08:00:00+07:00"}` | |
| more_032 | condition | **“Đèn bếp mà đang bật thì tắt giùm anh”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_kitchen", "power": "off"}` | |
| more_033 | ask | **“Nhắn tin cho Tuấn giúp anh”** | `contacts.search {"query": "Tuấn"}`<br>`sys.ask_missing_info {"tool_name": "sms.send", "params": ["content"]}` | |
| more_034 | ask | **“Tạo ghi chú mới cho anh”** | `sys.ask_missing_info {"tool_name": "notes.create", "params": ["content"]}` | |
| more_035 | ask | **“Đặt lịch khám răng thứ sáu này”**<br>_có ngày, thiếu giờ_ | `sys.ask_missing_info {"tool_name": "calendar.create_event", "params": ["start"]}` | |
| more_036 | ask | **“Nạp tiền điện thoại giúp anh”** | `sys.ask_missing_info {"tool_name": "ewallet.topup_mobile", "params": ["phone", "amount"]}` | |
| more_037 | ask | **“Thêm vào danh sách đi chợ giúp anh”** | `sys.ask_missing_info {"tool_name": "shopping_list.add", "params": ["name"]}` | |
| more_038 | ask | **“Chuyển 500 nghìn”** | `sys.ask_missing_info {"tool_name": "ewallet.transfer", "params": ["contact_id"]}` | |
| more_039 | ask | **“Đặt báo thức sáng mai”**<br>_có ngày, thiếu giờ_ | `sys.ask_missing_info {"tool_name": "alarm.create", "params": ["time"]}` | |
| more_040 | ask | **“Nhắc anh gọi cho mẹ”** | `sys.ask_missing_info {"tool_name": "reminders.create", "params": ["time"]}` | |
| more_041 | oos | **“Mở cửa gara giúp anh”** | `[]` | |
| more_042 | oos | **“Đặt vé tàu đi Huế sáng thứ bảy”** | `[]` | |
| more_043 | oos | **“Xem tỷ giá đô la hôm nay”** | `[]` | |
| more_044 | oos | **“Giá vàng SJC bao nhiêu rồi em?”** | `[]` | |
| more_045 | oos | **“Bật máy giặt chế độ giặt nhanh”** | `[]` | |
| more_046 | chat | **“Kể chuyện cười cho anh nghe đi”** | `[]` | |
| more_047 | chat | **“Em tên gì vậy?”** | `[]` | |
| more_048 | chat | **“Hôm nay em vất vả rồi”** | `[]` | |
| more_049 | chat | **“Ok vậy được rồi”** | `[]` | |
| more_050 | spoken | **“Tắt giùm tui cái đèn phòng khách coi”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_living", "power": "off"}` | |
| more_051 | spoken | **“Mở cái máy lạnh phòng ngủ hai bảy độ đi”** | `smart_home.get_status {}`<br>`smart_home.climate_set {"device_id": "ac_bedroom", "mode": "cool", "temperature": 27}` | |
| more_052 | spoken | **“Bật cái quạt phòng khách lên số một nghe”** | `smart_home.get_status {}`<br>`smart_home.fan_set {"device_id": "fan_living", "power": "on", "speed": 1}` | |
| more_053 | spoken | **“Mai sáu giờ kêu anh dậy nha”** | `alarm.create {"time": "2026-11-26T06:00:00+07:00"}` | |
| more_054 | spoken | **“Chiều ni năm giờ nhắc tui đi đón con”** | `reminders.create {"content": "đi đón con", "time": "2026-11-25T17:00:00+07:00"}` | |
| more_055 | spoken | **“Chuyển cho Tuấn hai trăm năm chục ngàn”** | `contacts.search {"query": "Tuấn"}`<br>`ewallet.transfer {"contact_id": "c_05", "amount": 250000}` | |
| more_056 | spoken | **“Coi giùm anh mai trời có mưa hông”** | `weather.get_forecast {"date": "2026-11-26"}` | |
| more_057 | spoken | **“Ví còn nhiêu tiền dạ em”** | `ewallet.get_balance {}` | |
| more_058 | spoken | **“Cho con robot lau bếp với phòng ăn”** | `robot_vacuum.get_status {}`<br>`robot_vacuum.start {"rooms": ["bếp", "phòng ăn"], "mode": "mop"}` | |
| more_059 | spoken | **“Hạ đèn phòng ngủ nhỏ còn hai chục phần trăm”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_bedroom2", "brightness": 20}` | |
| more_060 | apps | **“Xem camera gara còn hoạt động không”** | `home_security.get_camera {"location": "gara"}` | |
| more_061 | apps | **“Bật chế độ vắng nhà rồi cho robot hút bụi cả nhà”** | `home_security.arm {"mode": "away"}`<br>`robot_vacuum.start {}` | |
| more_062 | apps | **“Mở VTV6 rồi chỉnh âm lượng 15”** | `tv.guide {}`<br>`tv.tune {"channel": "VTV6"}`<br>`tv.control {"action": "volume", "volume": 15}` | |
| more_063 | apps | **“Thêm vào ghi chú việc cơ quan: họp với khách thứ sáu”** | `notes.list {}`<br>`notes.append {"note_id": "note_930", "content": "họp với khách thứ sáu"}` | |
| more_064 | apps | **“Tạo ghi chú tiêu đề Sách cần đọc, nội dung Nhà giả kim”** | `notes.create {"title": "Sách cần đọc", "content": "Nhà giả kim"}` | |
| more_065 | apps | **“Xem lại mấy đơn đồ ăn gần đây”** | `food_delivery.order_history {}` | |
| more_066 | apps | **“Có ai nhắn tin cho anh không?”** | `sms.read_recent {}` | |
| more_067 | apps | **“Cập nhật email của Hương là huong.le@gmail.com”** | `contacts.search {"query": "Hương"}`<br>`contacts.update {"contact_id": "c_07", "email": "huong.le@gmail.com"}` | |
| more_068 | apps | **“Mỗi sáng 6 giờ nhắc anh tập thể dục”** | `reminders.create {"content": "tập thể dục", "time": "2026-11-26T06:00:00+07:00", "repeat": "daily"}` | |
| more_069 | apps | **“Đặt báo thức 6 rưỡi sáng các ngày trong tuần”** | `alarm.create {"time": "2026-11-26T06:30:00+07:00", "repeat": "weekdays"}` | |
| more_070 | apps | **“Tạo lịch họp lớp tối chủ nhật từ 7 đến 10 giờ ở Nhà hàng Ngon”** | `calendar.create_event {"title": "họp lớp", "start": "2026-11-29T19:00:00+07:00", "end": "2026-11-29T22:00:00+07:00", "location": "Nhà hàng Ngon"}` | |
| more_071 | apps | **“Dời lịch ăn tối với gia đình sang 7 giờ tối cùng ngày”** | `calendar.list_events {}`<br>`calendar.update_event {"event_id": "evt_03", "start": "2026-11-28T19:00:00+07:00", "end": "2026-11-28T20:00:00+07:00"}` | |
| more_072 | apps | **“Đổi tên lịch họp team thành họp dự án”** | `calendar.list_events {}`<br>`calendar.update_event {"event_id": "evt_04", "title": "họp dự án"}` | |
| more_073 | apps | **“Thêm thuốc huyết áp 8 giờ sáng các ngày trong tuần”** | `medication.add {"name": "thuốc huyết áp", "times": ["08:00"], "days": "weekdays"}` | |
| more_074 | apps | **“Đặt xe máy từ công ty về nhà ngay”** | `ride_hailing.book {"pickup": "Công viên phần mềm, Hải Châu, Đà Nẵng", "dropoff": "88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng", "vehicle": "bike"}` | |
| more_075 | apps | **“Xe 4 chỗ từ nhà ra sân bay hết bao nhiêu?”** | `ride_hailing.get_quotes {"pickup": "88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng", "dropoff": "sân bay", "vehicle": "car4"}` | |
| more_076 | apps | **“Đặt một cơm tấm sườn giao tới công ty”** | `food_delivery.list_restaurants {}`<br>`food_delivery.get_menu {"restaurant_id": "rest_02"}`<br>`food_delivery.place_order {"restaurant_id": "rest_02", "items": [{"item_id": "rest_02_m2", "quantity": 1}], "address": "Công viên phần mềm, Hải Châu, Đà Nẵng"}` | |
| more_077 | apps | **“Chuyển 100 nghìn cho số 0905123123”** | `ewallet.transfer {"phone": "0905123123", "amount": 100000}` | |
| more_078 | apps | **“Thêm 2 chai nước rửa chén vào danh sách đi chợ”** | `shopping_list.add {"name": "nước rửa chén", "quantity": 2}` | |
| more_079 | apps | **“Phát playlist nhạc tập gym”** | `music.list_tracks {}`<br>`music.play {"playlist_id": "pl_02"}` | |
| more_080 | apps | **“Đổi đèn phòng ngủ sang màu vàng”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_bedroom", "color": "vàng"}` | |
| more_081 | apps | **“Nhắn cho Minh với Tuấn là 8 giờ tối nay họp online”** | `contacts.search {"query": "Minh"}`<br>`contacts.search {"query": "Tuấn"}`<br>`sms.send {"contact_id": "c_02", "content": "8 giờ tối nay họp online"}`<br>`sms.send {"contact_id": "c_05", "content": "8 giờ tối nay họp online"}` | |
| more_082 | apps | **“10 giờ sáng thứ sáu nhắc anh nộp hồ sơ”** | `reminders.create {"content": "nộp hồ sơ", "time": "2026-11-27T10:00:00+07:00"}` | |
| more_083 | apps | **“Gọi lại cho Sếp Dũng giúp anh”** | `contacts.search {"query": "Sếp Dũng"}`<br>`phone.call {"contact_id": "c_04"}` | |
