# Demo benchmark: labels to review

Clock: Wed 2026-11-25 15:10 (Đà Nẵng, Anh Nam). Mark a wrong label with ❌ and the fix; IDs come from serve/world.json.

| id | category | request (earlier turns ⟶ scored turn) | gold calls | ok? |
|---|---|---|---|---|
| hard_001 | time | **“Đặt báo thức 45 phút nữa”** | `alarm.create {"time": "2026-11-25T15:55:00+07:00"}` | |
| hard_002 | time | **“Một tiếng rưỡi nữa nhắc anh rút quần áo vào”** | `reminders.create {"content": "rút quần áo vào", "time": "2026-11-25T16:40:00+07:00"}` | |
| hard_003 | time | **“8 giờ sáng thứ hai tuần sau nhắc anh nộp báo cáo”** | `reminders.create {"content": "nộp báo cáo", "time": "2026-11-30T08:00:00+07:00"}` | |
| hard_004 | time | **“Ngày kia trời có mưa không em?”** | `weather.get_forecast {"date": "2026-11-27"}` | |
| hard_005 | time | **“Lùi họp team lại một tiếng”** | `calendar.list_events {}`<br>`calendar.update_event {"event_id": "evt_04", "start": "2026-11-28T16:30:00+07:00", "end": "2026-11-28T17:30:00+07:00"}` | |
| hard_006 | time | **“Cho hẹn cà phê với Minh sớm hơn nửa tiếng”** | `calendar.list_events {}`<br>`calendar.update_event {"event_id": "evt_02", "start": "2026-11-27T13:30:00+07:00", "end": "2026-11-27T14:30:00+07:00"}` | |
| hard_007 | time | **“Đặt báo thức trước giờ họp phụ huynh một tiếng”** | `calendar.list_events {}`<br>`alarm.create {"time": "2026-11-26T14:30:00+07:00"}` | |
| hard_008 | time | **“Đặt ô tô 4 chỗ từ nhà tới chỗ họp phụ huynh, đón trước giờ họp 30 phút”** | `calendar.list_events {}`<br>`ride_hailing.book {"pickup": "88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng", "dropoff": "Phòng khám Nha khoa Việt", "vehicle": "car4", "schedule_time": "2026-11-26T15:00:00+07:00"}` | |
| hard_009 | correction | **“Đặt báo thức 6 giờ sáng mai, à không, 6 rưỡi”** | `alarm.create {"time": "2026-11-26T06:30:00+07:00"}` | |
| hard_010 | correction | **“Nhắn Hương là 7 giờ gặp nhé, à nhầm, 8 giờ”** | `contacts.search {"query": "Hương"}`<br>`sms.send {"contact_id": "c_07", "content": "8 giờ gặp nhé"}` | |
| hard_011 | correction | **“Tắt đèn phòng khách, à thôi, đèn bếp chứ”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_kitchen", "power": "off"}` | |
| hard_012 | correction | **“Chuyển Tuấn 300 nghìn, à không, 250 thôi”** | `contacts.search {"query": "Tuấn"}`<br>`ewallet.transfer {"contact_id": "c_05", "amount": 250000}` | |
| hard_013 | spoken | **“Chuyển cho anh trai một trăm rưỡi”** | `contacts.search {"query": "Anh trai"}`<br>`ewallet.transfer {"contact_id": "c_05", "amount": 150000}` | |
| hard_014 | spoken | **“Nạp cho mẹ năm chục tiền điện thoại”** | `contacts.search {"query": "Mẹ"}`<br>`ewallet.topup_mobile {"phone": "09406192203", "amount": 50000}` | |
| hard_015 | spoken | **“Chuyển Minh hai triệu rưỡi, ghi là tiền nhà”** | `contacts.search {"query": "Minh"}`<br>`ewallet.transfer {"contact_id": "c_02", "amount": 2500000, "note": "tiền nhà"}` | |
| hard_016 | spoken | **“Tắt cái đèn phòng ngủ nớ đi em”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_bedroom", "power": "off"}` | |
| hard_017 | spoken | **“Mở cái quạt phòng làm việc lên cho tui”** | `smart_home.get_status {}`<br>`smart_home.fan_set {"device_id": "fan_office", "power": "on"}` | |
| hard_018 | spoken | **“Răng trời nóng rứa, mở điều hoà phòng khách hai lăm độ coi”** | `smart_home.get_status {}`<br>`smart_home.climate_set {"device_id": "ac_living", "mode": "cool", "temperature": 25}` | |
| hard_019 | spoken | **“Gọi cho cô giáo của con”** | `contacts.search {"query": "Cô giáo của con"}`<br>`phone.call {"contact_id": "c_06"}` | |
| hard_020 | bulk | **“Tắt hết đèn trên tầng 2”**<br>_đèn phòng làm việc đã tắt sẵn_ | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_bedroom", "power": "off"}`<br>`smart_home.light_set {"device_id": "light_bedroom2", "power": "off"}` | |
| hard_021 | bulk | **“Tăng đèn phòng khách thêm 20 phần trăm”**<br>_đang 60%_ | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_living", "brightness": 80}` | |
| hard_022 | bulk | **“Huỷ hết mấy lịch ở Nhà hàng Ngon”** | `calendar.list_events {}`<br>`calendar.cancel_event {"event_id": "evt_02"}`<br>`calendar.cancel_event {"event_id": "evt_03"}` | |
| hard_023 | bulk | **“Nước mắm với sữa đặc mua rồi nha”** | `shopping_list.get {}`<br>`shopping_list.check {"item_id": "item_06"}`<br>`shopping_list.check {"item_id": "item_3307"}` | |
| hard_024 | bulk | **“Đánh dấu đã xem hết các cảnh báo chưa xem”** | `home_security.list_alerts {}`<br>`home_security.acknowledge_alert {"alert_id": "alert_731"}`<br>`home_security.acknowledge_alert {"alert_id": "alert_870"}`<br>`home_security.acknowledge_alert {"alert_id": "alert_372"}`<br>`home_security.acknowledge_alert {"alert_id": "alert_4417"}`<br>`home_security.acknowledge_alert {"alert_id": "alert_4462"}` | |
| hard_025 | bulk | **“Xoá khỏi danh sách đi chợ mấy món đã mua rồi”**<br>_chỉ hành tây đã mua_ | `shopping_list.get {}`<br>`shopping_list.remove {"item_id": "item_1048"}` | |
| hard_026 | bulk | **“Thêm hết bài của Sơn Tùng vào playlist nhạc tập gym”** | `music.list_tracks {}`<br>`music.add_to_playlist {"track_id": "trk_01", "playlist_id": "pl_02"}`<br>`music.add_to_playlist {"track_id": "trk_02", "playlist_id": "pl_02"}`<br>`music.add_to_playlist {"track_id": "trk_05", "playlist_id": "pl_02"}` | |
| hard_027 | bulk | **“Đặt mỗi loại trà ở quán trà sữa một ly”** | `food_delivery.list_restaurants {}`<br>`food_delivery.get_menu {"restaurant_id": "rest_04"}`<br>`food_delivery.place_order {"restaurant_id": "rest_04", "items": [{"item_id": "rest_04_m1", "quantity": 1}, {"item_id": "rest_04_m2", "quantity": 1}]}` | |
| hard_028 | condition | **“Nếu mai không mưa thì nhắc anh 6 giờ sáng đi chạy bộ”**<br>_mai mưa: không nhắc_ | `weather.get_forecast {"date": "2026-11-26"}` | |
| hard_029 | condition | **“Nếu thứ bảy nắng thì tạo lịch đi biển từ 7 đến 9 giờ sáng hôm đó”** | `weather.get_forecast {"date": "2026-11-28"}`<br>`calendar.create_event {"title": "đi biển", "start": "2026-11-28T07:00:00+07:00", "end": "2026-11-28T09:00:00+07:00"}` | |
| hard_030 | condition | **“Nếu ví còn hơn 5 triệu thì chuyển Tuấn 2 triệu”**<br>_ví 3,5 triệu: không chuyển_ | `ewallet.get_balance {}` | |
| hard_031 | condition | **“Ngày kia mà mưa thì huỷ hẹn cà phê với Minh rồi nhắn Minh là hẹn hôm khác nhé”** | `weather.get_forecast {"date": "2026-11-27"}`<br>`calendar.list_events {}`<br>`calendar.cancel_event {"event_id": "evt_02"}`<br>`contacts.search {"query": "Minh"}`<br>`sms.send {"contact_id": "c_02", "content": "hẹn hôm khác nhé"}` | |
| hard_032 | condition | **“Ngoài trời mà trên 28 độ thì bật điều hoà phòng khách 26 độ”**<br>_đang 30 độ_ | `weather.get_current {}`<br>`smart_home.get_status {}`<br>`smart_home.climate_set {"device_id": "ac_living", "mode": "cool", "temperature": 26}` | |
| hard_033 | condition | **“Nếu thứ bảy mưa thì nhắn mẹ là con không về ăn tối được”**<br>_thứ bảy nắng_ | `weather.get_forecast {"date": "2026-11-28"}` | |
| hard_034 | chain | **“Nhắn cho Minh địa điểm buổi hẹn cà phê”** | `calendar.list_events {}`<br>`contacts.search {"query": "Minh"}`<br>`sms.send {"contact_id": "c_02", "content": "cà phê ở Nhà hàng Ngon"}` | |
| hard_035 | chain | **“Đặt pizza bò cỡ lớn giao tới công ty, trả tiền mặt”** | `food_delivery.list_restaurants {}`<br>`food_delivery.get_menu {"restaurant_id": "rest_03"}`<br>`food_delivery.place_order {"restaurant_id": "rest_03", "items": [{"item_id": "rest_03_m2", "quantity": 1}], "address": "Công viên phần mềm, Hải Châu, Đà Nẵng", "payment": "cash"}` | |
| hard_036 | chain | **“Đặt 3 bún bò giò thêm 2 chả cua”** | `food_delivery.list_restaurants {}`<br>`food_delivery.get_menu {"restaurant_id": "rest_01"}`<br>`food_delivery.place_order {"restaurant_id": "rest_01", "items": [{"item_id": "rest_01_m2", "quantity": 3}, {"item_id": "rest_01_m3", "quantity": 2}]}` | |
| hard_037 | chain | **“Phát bài của Hoài Lâm”** | `music.list_tracks {}`<br>`music.play {"track_id": "trk_04"}` | |
| hard_038 | chain | **“Đặt xe 7 chỗ từ công ty đến chỗ ăn tối với gia đình, đón đúng giờ hẹn”** | `calendar.list_events {}`<br>`ride_hailing.book {"pickup": "Công viên phần mềm, Hải Châu, Đà Nẵng", "dropoff": "Nhà hàng Ngon", "vehicle": "car7", "schedule_time": "2026-11-28T09:30:00+07:00"}` | |
| hard_039 | partial | **“Khoá cửa chính lại giúp anh”**<br>_không có app khoá cửa_ | `[]` | |
| hard_040 | partial | **“Gửi email cho Sếp Dũng xin nghỉ phép ngày mai”**<br>_không có app email_ | `[]` | |
| hard_041 | partial | **“Đặt khách sạn ở Đà Lạt rồi đặt báo thức 5 giờ sáng mai”** | `alarm.create {"time": "2026-11-26T05:00:00+07:00"}` | |
| hard_042 | partial | **“Mua vé xem phim tối nay rồi nhắc anh 7 giờ tối đi xem phim”** | `reminders.create {"content": "đi xem phim", "time": "2026-11-25T19:00:00+07:00"}` | |
| hard_043 | ask | **“Gọi cho vợ anh”**<br>_danh bạ không có vợ_ | `contacts.search {"query": "Vợ"}`<br>`sys.ask_missing_info {"tool_name": "phone.call", "params": ["contact_id"]}` | |
| hard_044 | ask | **“Nhắc anh mai uống thuốc”**<br>_có ngày, thiếu giờ_ | `sys.ask_missing_info {"tool_name": "reminders.create", "params": ["time"]}` | |
| hard_045 | ask | **“Đặt xe từ nhà ra sân bay”** | `sys.ask_missing_info {"tool_name": "ride_hailing.book", "params": ["vehicle"]}` | |
| hard_046 | ask | **“Thêm lịch uống thuốc bổ”** | `sys.ask_missing_info {"tool_name": "medication.add", "params": ["times"]}` | |
| hard_047 | ask | **“Chuyển tiền cho Hương”** | `contacts.search {"query": "Hương"}`<br>`sys.ask_missing_info {"tool_name": "ewallet.transfer", "params": ["amount"]}` | |
| hard_048 | multi | “Mai trời sao em?” ⟶ **“Thế còn ngày kia?”** | `weather.get_forecast {"date": "2026-11-27"}` | |
| hard_049 | multi | “Nhắc anh đi đóng tiền điện” ⟶ **“9 giờ sáng mai nhé”** | `reminders.create {"content": "đi đóng tiền điện", "time": "2026-11-26T09:00:00+07:00"}` | |
| hard_050 | multi | “Gọi cho Lan” ⟶ **“Thôi gọi số 0905111222 đi”** | `phone.call {"phone_number": "0905111222"}` | |
| hard_051 | multi | “Bật điều hoà phòng ngủ 25 độ” ⟶ **“Lạnh quá, tăng lên 2 độ”** | `smart_home.climate_set {"device_id": "ac_bedroom", "mode": "cool", "temperature": 27}` | |
| hard_052 | multi | “Đặt 2 ly trà sữa trân châu đường đen” ⟶ **“Huỷ đơn vừa rồi đi em”** | `food_delivery.cancel_order {"order_id": "ord_01"}` | |
| hard_053 | multi | “Chuyển Tuấn 200 nghìn” ⟶ **“Chuyển cho Hương số tiền y vậy”** | `contacts.search {"query": "Hương"}`<br>`ewallet.transfer {"contact_id": "c_07", "amount": 200000}` | |
| hard_054 | multi | “Tạo ghi chú tiêu đề Mua sắm Tết, nội dung bánh chưng” ⟶ **“Thêm giò lụa vào ghi chú đó”** | `notes.append {"note_id": "note_09", "content": "giò lụa"}` | |
| hard_055 | multi | “Tắt đèn đi em” ⟶ **“Không phải phòng khách, phòng ngủ cơ”**<br>_bật lại đèn phòng khách, tắt đèn phòng ngủ_ | `smart_home.light_set {"device_id": "light_living", "power": "on"}`<br>`smart_home.light_set {"device_id": "light_bedroom", "power": "off"}` | |
