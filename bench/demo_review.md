# Demo benchmark: labels to review

Clock: Wed 2026-11-25 15:10 (Đà Nẵng, Anh Nam). Mark a wrong label with ❌ and the fix; IDs come from serve/world.json.

| id | category | request (earlier turns ⟶ scored turn) | gold calls | ok? |
|---|---|---|---|---|
| demo_001 | home | **“Tắt đèn phòng khách giúp anh”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_living", "power": "off"}` | |
| demo_002 | home | **“Bật đèn phòng làm việc lên”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_office", "power": "on"}` | |
| demo_003 | home | **“Giảm đèn phòng ngủ xuống 30 phần trăm”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_bedroom", "brightness": 30}` | |
| demo_004 | home | **“Bật điều hoà phòng ngủ 25 độ”** | `smart_home.get_status {}`<br>`smart_home.climate_set {"device_id": "ac_bedroom", "mode": "cool", "temperature": 25}` | |
| demo_005 | home | **“Mở quạt phòng khách số 3”** | `smart_home.get_status {}`<br>`smart_home.fan_set {"device_id": "fan_living", "power": "on", "speed": 3}` | |
| demo_006 | home | **“Tắt đèn phòng ngủ với đèn phòng ngủ nhỏ đi em”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_bedroom", "power": "off"}`<br>`smart_home.light_set {"device_id": "light_bedroom2", "power": "off"}` | |
| demo_007 | home | **“Nóng quá, bật điều hoà phòng khách 24 độ rồi bật quạt phòng khách luôn”** | `smart_home.get_status {}`<br>`smart_home.climate_set {"device_id": "ac_living", "mode": "cool", "temperature": 24}`<br>`smart_home.fan_set {"device_id": "fan_living", "power": "on"}` | |
| demo_008 | home | **“Chỉnh đèn bếp sáng 80 phần trăm”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_kitchen", "brightness": 80}` | |
| demo_009 | home | **“Bật đèn phòng làm việc và quạt phòng làm việc”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_office", "power": "on"}`<br>`smart_home.fan_set {"device_id": "fan_office", "power": "on"}` | |
| demo_010 | home | **“Điều hoà phòng ngủ để chế độ hút ẩm nhé”** | `smart_home.get_status {}`<br>`smart_home.climate_set {"device_id": "ac_bedroom", "mode": "dry"}` | |
| demo_011 | security | **“Bật chế độ an ninh vắng nhà”** | `home_security.arm {"mode": "away"}` | |
| demo_012 | security | **“Tối rồi, bật bảo vệ chế độ ở nhà giúp anh”** | `home_security.arm {"mode": "home"}` | |
| demo_013 | security | **“Camera cổng có đang online không em?”** | `home_security.get_camera {"location": "cổng"}` | |
| demo_014 | security | **“Có cảnh báo an ninh nào gần đây không?”** | `home_security.list_alerts {}` | |
| demo_015 | security | **“Đánh dấu đã xem cảnh báo khói ở bếp”** | `home_security.list_alerts {}`<br>`home_security.acknowledge_alert {"alert_id": "alert_372"}` | |
| demo_016 | vacuum | **“Cho robot hút bụi dọn phòng khách với bếp”** | `robot_vacuum.get_status {}`<br>`robot_vacuum.start {"rooms": ["phòng khách", "bếp"]}` | |
| demo_017 | vacuum | **“Cho robot lau cả nhà luôn”** | `robot_vacuum.start {"mode": "mop"}` | |
| demo_018 | vacuum | **“Robot hút bụi còn bao nhiêu pin?”** | `robot_vacuum.get_status {}` | |
| demo_019 | vacuum | **“Dọn phòng ngủ với phòng ngủ nhỏ, vừa hút vừa lau”** | `robot_vacuum.get_status {}`<br>`robot_vacuum.start {"rooms": ["phòng ngủ", "phòng ngủ nhỏ"], "mode": "both"}` | |
| demo_020 | tv | **“Bật tivi kênh VTV3”** | `tv.guide {}`<br>`tv.tune {"channel": "VTV3"}` | |
| demo_021 | tv | **“Bật tivi lên em”** | `tv.control {"action": "on"}` | |
| demo_022 | tv | **“Chỉnh âm lượng tivi 20”** | `tv.control {"action": "volume", "volume": 20}` | |
| demo_023 | alarm | **“Đặt báo thức 5 giờ 45 sáng mai”** | `alarm.create {"time": "2026-11-26T05:45:00+07:00"}` | |
| demo_024 | alarm | **“Đặt báo thức 6 giờ sáng thứ bảy này”** | `alarm.create {"time": "2026-11-28T06:00:00+07:00"}` | |
| demo_025 | alarm | **“Xoá báo thức uống thuốc đi”** | `alarm.list {}`<br>`alarm.delete {"alarm_id": "alm_01"}` | |
| demo_026 | alarm | **“Dời báo thức đi làm sang 6 rưỡi”** | `alarm.list {}`<br>`alarm.update {"alarm_id": "alm_02", "time": "2026-11-26T06:30:00+07:00"}` | |
| demo_027 | alarm | **“Tắt báo thức đi làm giúp anh”** | `alarm.list {}`<br>`alarm.update {"alarm_id": "alm_02", "enabled": false}` | |
| demo_028 | alarm | **“Đặt báo thức 9 giờ tối nay”** | `alarm.create {"time": "2026-11-25T21:00:00+07:00"}` | |
| demo_029 | reminder | **“Nhắc anh 8 giờ tối nay uống thuốc huyết áp”** | `reminders.create {"content": "uống thuốc huyết áp", "time": "2026-11-25T20:00:00+07:00"}` | |
| demo_030 | reminder | **“Nhắc anh 9 giờ sáng mai gọi điện cho khách hàng”** | `reminders.create {"content": "gọi điện cho khách hàng", "time": "2026-11-26T09:00:00+07:00"}` | |
| demo_031 | reminder | **“Nhắc anh 7 giờ sáng chủ nhật đi chợ”** | `reminders.create {"content": "đi chợ", "time": "2026-11-29T07:00:00+07:00"}` | |
| demo_032 | reminder | **“4 giờ chiều mai nhắc anh đi đón con”** | `reminders.create {"content": "đi đón con", "time": "2026-11-26T16:00:00+07:00"}` | |
| demo_033 | calendar | **“Ngày mai anh có lịch gì không?”** | `calendar.list_events {}` | |
| demo_034 | calendar | **“Huỷ lịch hẹn cà phê với Minh”** | `calendar.list_events {}`<br>`calendar.cancel_event {"event_id": "evt_02"}` | |
| demo_035 | calendar | **“Dời họp team sang 9 giờ sáng thứ bảy”** | `calendar.list_events {}`<br>`calendar.update_event {"event_id": "evt_04", "start": "2026-11-28T09:00:00+07:00", "end": "2026-11-28T10:00:00+07:00"}` | |
| demo_036 | calendar | **“Tạo lịch đi khám răng từ 10 giờ đến 11 giờ sáng thứ sáu”** | `calendar.create_event {"title": "đi khám răng", "start": "2026-11-27T10:00:00+07:00", "end": "2026-11-27T11:00:00+07:00"}` | |
| demo_037 | calendar | **“Thêm lịch họp với Sếp Dũng từ 2 giờ đến 3 giờ chiều mai ở công ty”** | `calendar.create_event {"title": "họp với Sếp Dũng", "start": "2026-11-26T14:00:00+07:00", "end": "2026-11-26T15:00:00+07:00", "location": "công ty"}` | |
| demo_038 | calendar | **“Lịch ăn tối với gia đình mấy giờ vậy em?”** | `calendar.list_events {}` | |
| demo_039 | calendar | **“Huỷ họp phụ huynh ngày mai rồi nhắn cô giáo Mai là anh bận đột xuất không đến được”** | `calendar.list_events {}`<br>`calendar.cancel_event {"event_id": "evt_01"}`<br>`contacts.search {"query": "Cô giáo Mai"}`<br>`sms.send {"contact_id": "c_06", "content": "anh bận đột xuất không đến được"}` | |
| demo_040 | notes | **“Tạo ghi chú tiêu đề Wifi, nội dung mật khẩu mới là hoamai2026”** | `notes.create {"title": "Wifi", "content": "mật khẩu mới là hoamai2026"}` | |
| demo_041 | notes | **“Thêm vào ghi chú đi chợ cuối tuần: mua thêm cà chua”** | `notes.list {}`<br>`notes.append {"note_id": "note_5556", "content": "mua thêm cà chua"}` | |
| demo_042 | notes | **“Ghi chú quà sinh nhật mẹ có những gì?”** | `notes.list {}` | |
| demo_043 | comms | **“Nhắn mẹ là tối nay con về muộn”** | `contacts.search {"query": "Mẹ"}`<br>`sms.send {"contact_id": "c_01", "content": "tối nay con về muộn"}` | |
| demo_044 | comms | **“Gọi cho Tuấn giúp anh”** | `contacts.search {"query": "Tuấn"}`<br>`phone.call {"contact_id": "c_05"}` | |
| demo_045 | comms | **“Gọi điện cho Sếp Dũng”** | `contacts.search {"query": "Sếp Dũng"}`<br>`phone.call {"contact_id": "c_04"}` | |
| demo_046 | comms | **“Nhắn Hương là mai 7 giờ gặp ở quán cũ nhé”** | `contacts.search {"query": "Hương"}`<br>`sms.send {"contact_id": "c_07", "content": "mai 7 giờ gặp ở quán cũ nhé"}` | |
| demo_047 | comms | **“Gọi số 0912345678”** | `phone.call {"phone_number": "0912345678"}` | |
| demo_048 | comms | **“Nhắn tin cho số 0987654321 là anh đến rồi”** | `sms.send {"phone_number": "0987654321", "content": "anh đến rồi"}` | |
| demo_049 | comms | **“Số điện thoại của Bác Ba là gì em?”** | `contacts.search {"query": "Bác Ba"}` | |
| demo_050 | comms | **“Cập nhật số mới của Minh là 0905123456”** | `contacts.search {"query": "Minh"}`<br>`contacts.update {"contact_id": "c_02", "phone": "0905123456"}` | |
| demo_051 | comms | **“Có ai gọi nhỡ anh không?”** | `phone.recent_calls {"missed_only": true}` | |
| demo_052 | comms | **“Đọc tin nhắn gần đây cho anh”** | `sms.read_recent {}` | |
| demo_053 | weather | **“Mai trời có mưa không em?”** | `weather.get_forecast {"date": "2026-11-26"}` | |
| demo_054 | weather | **“Bây giờ ngoài trời bao nhiêu độ?”** | `weather.get_current {}` | |
| demo_055 | weather | **“Thứ bảy này trời có nắng không?”** | `weather.get_forecast {"date": "2026-11-28"}` | |
| demo_056 | weather | **“Thời tiết Hà Nội ngày mai thế nào?”** | `weather.get_forecast {"location": "Hà Nội", "date": "2026-11-26"}` | |
| demo_057 | music | **“Bật bài Nơi này có anh”** | `music.list_tracks {}`<br>`music.play {"track_id": "trk_01"}` | |
| demo_058 | music | **“Mở playlist nhạc chill buổi tối”** | `music.list_tracks {}`<br>`music.play {"playlist_id": "pl_01"}` | |
| demo_059 | music | “Mở playlist nhạc tập gym” ⟶ **“Tạm dừng nhạc”** | `music.control {"action": "pause"}` | |
| demo_060 | music | **“Chỉnh âm lượng nhạc 30”** | `music.control {"action": "volume", "volume": 30}` | |
| demo_061 | music | **“Thêm bài Ngày đầu tiên vào playlist nhạc tập gym”** | `music.list_tracks {}`<br>`music.add_to_playlist {"track_id": "trk_06", "playlist_id": "pl_02"}` | |
| demo_062 | food | **“Đặt cho anh một tô bún bò Huế đặc biệt”** | `food_delivery.list_restaurants {}`<br>`food_delivery.get_menu {"restaurant_id": "rest_01"}`<br>`food_delivery.place_order {"restaurant_id": "rest_01", "items": [{"item_id": "rest_01_m1", "quantity": 1}]}` | |
| demo_063 | food | **“Đặt 2 ly trà sữa trân châu đường đen”** | `food_delivery.list_restaurants {}`<br>`food_delivery.get_menu {"restaurant_id": "rest_04"}`<br>`food_delivery.place_order {"restaurant_id": "rest_04", "items": [{"item_id": "rest_04_m1", "quantity": 2}]}` | |
| demo_064 | food | **“Đặt pizza hải sản cỡ vừa, trả bằng ví”** | `food_delivery.list_restaurants {}`<br>`food_delivery.get_menu {"restaurant_id": "rest_03"}`<br>`food_delivery.place_order {"restaurant_id": "rest_03", "items": [{"item_id": "rest_03_m1", "quantity": 1}], "payment": "ewallet"}` | |
| demo_065 | food | **“Quán cơm tấm có những món gì?”** | `food_delivery.list_restaurants {}`<br>`food_delivery.get_menu {"restaurant_id": "rest_02"}` | |
| demo_066 | food | **“Đặt 2 phần cơm tấm sườn bì chả với 1 canh khổ qua”** | `food_delivery.list_restaurants {}`<br>`food_delivery.get_menu {"restaurant_id": "rest_02"}`<br>`food_delivery.place_order {"restaurant_id": "rest_02", "items": [{"item_id": "rest_02_m1", "quantity": 2}, {"item_id": "rest_02_m3", "quantity": 1}]}` | |
| demo_067 | ride | **“Gọi xe máy từ nhà ra sân bay Đà Nẵng”** | `ride_hailing.book {"pickup": "88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng", "dropoff": "Sân bay Đà Nẵng", "vehicle": "bike"}` | |
| demo_068 | ride | **“Đặt ô tô 4 chỗ từ công ty về nhà lúc 5 giờ chiều nay”** | `ride_hailing.book {"pickup": "Công viên phần mềm, Hải Châu, Đà Nẵng", "dropoff": "88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng", "vehicle": "car4", "schedule_time": "2026-11-25T17:00:00+07:00"}` | |
| demo_069 | ride | **“Đi từ nhà đến chợ Hàn bằng xe 7 chỗ hết bao nhiêu tiền?”** | `ride_hailing.get_quotes {"pickup": "88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng", "dropoff": "chợ Hàn", "vehicle": "car7"}` | |
| demo_070 | ride | **“Đặt xe 4 chỗ từ nhà đến chỗ hẹn cà phê với Minh, đón lúc 1 giờ rưỡi chiều thứ sáu”** | `calendar.list_events {}`<br>`ride_hailing.book {"pickup": "88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng", "dropoff": "Nhà hàng Ngon", "vehicle": "car4", "schedule_time": "2026-11-27T13:30:00+07:00"}` | |
| demo_071 | wallet | **“Ví còn bao nhiêu tiền?”** | `ewallet.get_balance {}` | |
| demo_072 | wallet | **“Chuyển cho Tuấn 200 nghìn”** | `contacts.search {"query": "Tuấn"}`<br>`ewallet.transfer {"contact_id": "c_05", "amount": 200000}` | |
| demo_073 | wallet | **“Nạp 100 nghìn tiền điện thoại cho số 0912345678”** | `ewallet.topup_mobile {"phone": "0912345678", "amount": 100000}` | |
| demo_074 | wallet | **“Nạp 50 nghìn điện thoại cho mẹ”** | `contacts.search {"query": "Mẹ"}`<br>`ewallet.topup_mobile {"phone": "09406192203", "amount": 50000}` | |
| demo_075 | wallet | **“Chuyển Hương 150 nghìn, ghi chú tiền trà sữa”** | `contacts.search {"query": "Hương"}`<br>`ewallet.transfer {"contact_id": "c_07", "amount": 150000, "note": "tiền trà sữa"}` | |
| demo_076 | shopping | **“Thêm hai hộp sữa tươi vào danh sách đi chợ”** | `shopping_list.add {"name": "sữa tươi", "quantity": 2}` | |
| demo_077 | shopping | **“Thêm trứng gà vào danh sách mua sắm”** | `shopping_list.add {"name": "trứng gà"}` | |
| demo_078 | shopping | **“Đánh dấu đã mua nước giặt”** | `shopping_list.get {}`<br>`shopping_list.check {"item_id": "item_280"}` | |
| demo_079 | shopping | **“Xoá rau muống khỏi danh sách đi chợ”** | `shopping_list.get {}`<br>`shopping_list.remove {"item_id": "item_4376"}` | |
| demo_080 | shopping | **“Danh sách đi chợ còn gì chưa mua?”** | `shopping_list.get {}` | |
| demo_081 | health | **“Thêm lịch uống vitamin C mỗi ngày lúc 8 giờ sáng”** | `medication.add {"name": "vitamin C", "times": ["08:00"], "days": "daily"}` | |
| demo_082 | health | **“Thêm lịch uống thuốc dạ dày 7 giờ sáng và 7 giờ tối hằng ngày”** | `medication.add {"name": "thuốc dạ dày", "times": ["07:00", "19:00"], "days": "daily"}` | |
| demo_083 | health | **“Hôm nay anh phải uống thuốc gì?”** | `medication.list {}` | |
| demo_084 | compound | **“Tắt đèn phòng khách, bật điều hoà phòng ngủ 26 độ rồi đặt báo thức 6 giờ sáng mai”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_living", "power": "off"}`<br>`smart_home.climate_set {"device_id": "ac_bedroom", "mode": "cool", "temperature": 26}`<br>`alarm.create {"time": "2026-11-26T06:00:00+07:00"}` | |
| demo_085 | compound | **“Đặt báo thức 5 giờ 45 sáng mai rồi nhắn cho mẹ là tối nay con về muộn”** | `contacts.search {"query": "Mẹ"}`<br>`alarm.create {"time": "2026-11-26T05:45:00+07:00"}`<br>`sms.send {"contact_id": "c_01", "content": "tối nay con về muộn"}` | |
| demo_086 | compound | **“Đi ngủ thôi em, tắt đèn phòng ngủ rồi bật an ninh chế độ ở nhà”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_bedroom", "power": "off"}`<br>`home_security.arm {"mode": "home"}` | |
| demo_087 | compound | **“Anh ra khỏi nhà đây, tắt hết đèn đang bật rồi bật chế độ vắng nhà”** | `smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_living", "power": "off"}`<br>`smart_home.light_set {"device_id": "light_kitchen", "power": "off"}`<br>`smart_home.light_set {"device_id": "light_bedroom", "power": "off"}`<br>`smart_home.light_set {"device_id": "light_bedroom2", "power": "off"}`<br>`home_security.arm {"mode": "away"}` | |
| demo_088 | compound | **“Nếu mai mưa thì nhắc anh 7 giờ sáng mang áo mưa”**<br>_26/11: mưa rào_ | `weather.get_forecast {"date": "2026-11-26"}`<br>`reminders.create {"content": "mang áo mưa", "time": "2026-11-26T07:00:00+07:00"}` | |
| demo_089 | compound | **“Nếu thứ bảy mưa thì huỷ lịch ăn tối với gia đình”**<br>_28/11: nắng, không huỷ_ | `weather.get_forecast {"date": "2026-11-28"}` | |
| demo_090 | compound | **“Nếu ví còn hơn 1 triệu thì chuyển Tuấn 500 nghìn”**<br>_số dư 3,5 triệu_ | `ewallet.get_balance {}`<br>`contacts.search {"query": "Tuấn"}`<br>`ewallet.transfer {"contact_id": "c_05", "amount": 500000}` | |
| demo_091 | compound | **“Bật bài Nơi này có anh rồi tắt đèn phòng khách”** | `music.list_tracks {}`<br>`music.play {"track_id": "trk_01"}`<br>`smart_home.get_status {}`<br>`smart_home.light_set {"device_id": "light_living", "power": "off"}` | |
| demo_092 | compound | **“Thêm 3 quả bơ vào danh sách đi chợ và nhắc anh 6 giờ chiều nay đi siêu thị”** | `shopping_list.add {"name": "bơ", "quantity": 3}`<br>`reminders.create {"content": "đi siêu thị", "time": "2026-11-25T18:00:00+07:00"}` | |
| demo_093 | ask | **“Chuyển cho Tuấn một ít tiền”** | `contacts.search {"query": "Tuấn"}`<br>`sys.ask_missing_info {"tool_name": "ewallet.transfer", "params": ["amount"]}` | |
| demo_094 | ask | **“Đặt báo thức giúp anh”** | `sys.ask_missing_info {"tool_name": "alarm.create", "params": ["time"]}` | |
| demo_095 | ask | **“Nhắn tin cho Minh giúp anh”** | `contacts.search {"query": "Minh"}`<br>`sys.ask_missing_info {"tool_name": "sms.send", "params": ["content"]}` | |
| demo_096 | ask | **“Nhắc anh đi đóng tiền điện”** | `sys.ask_missing_info {"tool_name": "reminders.create", "params": ["time"]}` | |
| demo_097 | ask | **“Gọi cho Lan”**<br>_không có Lan trong danh bạ_ | `contacts.search {"query": "Lan"}`<br>`sys.ask_missing_info {"tool_name": "phone.call", "params": ["contact_id"]}` | |
| demo_098 | ask | **“Đặt lịch họp với khách hàng”** | `sys.ask_missing_info {"tool_name": "calendar.create_event", "params": ["start"]}` | |
| demo_099 | ask | **“Nạp tiền điện thoại cho mẹ”** | `contacts.search {"query": "Mẹ"}`<br>`sys.ask_missing_info {"tool_name": "ewallet.topup_mobile", "params": ["amount"]}` | |
| demo_100 | oos | **“Đặt khách sạn ở Huế cho anh”** | `[]` | |
| demo_101 | oos | **“Mua vé máy bay đi Hà Nội tối mai”** | `[]` | |
| demo_102 | oos | **“Dịch câu tôi yêu Việt Nam sang tiếng Anh”** | `[]` | |
| demo_103 | oos | **“Xem giá cổ phiếu Vinamilk hôm nay”** | `[]` | |
| demo_104 | oos | **“Đặt bàn nhà hàng tối nay cho 6 người”** | `[]` | |
| demo_105 | chat | **“Cảm ơn em nhé”** | `[]` | |
| demo_106 | chat | **“Chào em, hôm nay em khoẻ không?”** | `[]` | |
| demo_107 | chat | **“Thôi khỏi, không cần nữa”** | `[]` | |
| demo_108 | multi | “Chuyển cho Tuấn một ít tiền qua ví” ⟶ **“200 nghìn nhé”** | `ewallet.transfer {"contact_id": "c_05", "amount": 200000}` | |
| demo_109 | multi | “Tắt đèn phòng khách” ⟶ **“Thôi bật lại đi em”** | `smart_home.light_set {"device_id": "light_living", "power": "on"}` | |
| demo_110 | multi | “Mai trời có mưa không?” ⟶ **“Vậy nhắc anh 7 giờ sáng mai mang áo mưa”** | `reminders.create {"content": "mang áo mưa", "time": "2026-11-26T07:00:00+07:00"}` | |
| demo_111 | multi | “Gọi cho Minh” ⟶ **“Nhắn luôn cho Minh là anh đến muộn 10 phút”** | `sms.send {"contact_id": "c_02", "content": "anh đến muộn 10 phút"}` | |
| demo_112 | multi | “Đặt báo thức 6 giờ sáng mai” ⟶ **“À đổi thành 6 rưỡi”** | `alarm.update {"alarm_id": "alm_03", "time": "2026-11-26T06:30:00+07:00"}` | |
| demo_113 | multi | “Bật bài Nơi này có anh” ⟶ **“Thêm bài này vào playlist nhạc chill buổi tối”** | `music.add_to_playlist {"track_id": "trk_01", "playlist_id": "pl_01"}` | |
| demo_114 | multi | “Chuyển cho Tuấn 200 nghìn” ⟶ **“Cảm ơn em”** | `[]` | |
| demo_115 | multi | “Nhắn mẹ là tối nay con về muộn” ⟶ **“À thôi, gọi luôn cho mẹ đi”** | `phone.call {"contact_id": "c_01"}` | |
| demo_116 | multi | “Ngày mai anh có lịch gì không?” ⟶ **“Huỷ cái lịch đó luôn”** | `calendar.cancel_event {"event_id": "evt_01"}` | |
| demo_117 | multi | “Camera phòng khách có ai không?” ⟶ “Vậy tắt đèn phòng khách đi” ⟶ **“Cho robot dọn luôn phòng đó”** | `robot_vacuum.start {"rooms": ["phòng khách"]}` | |
