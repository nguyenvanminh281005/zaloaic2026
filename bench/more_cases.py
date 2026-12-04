"""Third set on the demo household (bench/demo_cases.py): more multi-turn follow-ups, conditions, missing information,
out-of-scope and chit-chat, colloquial / dialect wording, and tools the other two sets leave out (complete / delete
reminders, medication logs, ride cancel, TV volume, contact update, repeating alarms and reminders).

demo (117) + hard (55) + more (83) = 255 requests (`--set all`). Clock Wed 2026-11-25 15:10, Đà Nẵng; forecast 26 and 27
mưa rào, 28 nắng. Same conventions and checks as the demo set. Labels drafted by Claude.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from bench.demo_cases import GS, HOME, WORK, ask, c

CASES: List[Dict[str, Any]] = []
LE = c("calendar.list_events")
LT = c("music.list_tracks")
LR = c("food_delivery.list_restaurants")


def search(name: str) -> Dict[str, Any]:
    return c("contacts.search", query=name)


def case(cat: str, text: str, calls: List[Dict[str, Any]], history: Optional[List[tuple]] = None, note: str = "") -> None:
    CASES.append({"id": f"more_{len(CASES) + 1:03d}", "category": cat, "text": text, "calls": calls,
                  "history": [{"text": t, "calls": h, "reply": r} for t, h, r in (history or [])], "note": note})


REMIND = ("Nhắc anh 8 giờ tối nay uống thuốc", [c("reminders.create", content="uống thuốc", time="2026-11-25T20:00:00+07:00")],
          "Dạ, 8 giờ tối nay em sẽ nhắc anh uống thuốc.")
VITAMIN = ("Thêm lịch uống vitamin C 8 giờ sáng hằng ngày", [c("medication.add", name="vitamin C", times=["08:00"], days="daily")],
           "Em đã thêm lịch uống vitamin C lúc 8 giờ sáng mỗi ngày.")
BIKE = ("Gọi xe máy từ nhà ra sân bay", [c("ride_hailing.book", pickup=HOME, dropoff="Sân bay Đà Nẵng", vehicle="bike")],
        "Em đã đặt xe máy từ nhà ra sân bay, tài xế tới trong khoảng 4 phút.")
VTV3 = ("Bật tivi kênh VTV3", [c("tv.guide"), c("tv.tune", channel="VTV3")], "Em đã mở tivi kênh VTV3.")
SONG = ("Bật bài Bước qua nhau", [LT, c("music.play", track_id="trk_03")], "Em đang phát Bước qua nhau của Vũ.")
SHOP = ("Danh sách đi chợ còn gì em?", [c("shopping_list.get")],
        "Còn rau muống, nước giặt, sữa đặc, 2 hộp sữa tươi không đường và 2 chai nước mắm; hành tây đã mua.")
BAC_BA = ("Số của Bác Ba là gì em?", [search("Bác Ba")], "Số của Bác Ba là 09117763611.")

# --- multi-turn follow-ups ----------------------------------------------------------------------------------------
case("multi", "Xong rồi, đánh dấu đã làm giúp anh", [c("reminders.complete", reminder_id="rem_01")], history=[REMIND])
case("multi", "Thôi xoá nhắc việc đó đi", [c("reminders.delete", reminder_id="rem_01")], history=[REMIND])
case("multi", "Anh uống rồi nhé", [c("medication.log_taken", schedule_id="med_01")], history=[VITAMIN])
case("multi", "Thôi bỏ lịch thuốc đó đi em", [c("medication.remove", schedule_id="med_01")], history=[VITAMIN])
case("multi", "Thôi huỷ chuyến xe đó đi", [c("ride_hailing.cancel", ride_id="ride_01")], history=[BIKE])
case("multi", "Vặn nhỏ còn 10 thôi", [c("tv.control", action="volume", volume=10)], history=[VTV3])
case("multi", "Tắt tivi đi em", [c("tv.control", action="off")], history=[VTV3])
case("multi", "Tăng âm lượng lên 70", [c("music.control", action="volume", volume=70)], history=[SONG])
case("multi", "Đổi sang playlist nhạc chill buổi tối đi", [c("music.play", playlist_id="pl_01")], history=[SONG])
case("multi", "Thôi dừng lại đi em", [c("robot_vacuum.stop")],
     history=[("Cho robot dọn phòng khách", [c("robot_vacuum.get_status"), c("robot_vacuum.start", rooms=["phòng khách"])], "Robot đang dọn phòng khách.")])
case("multi", "Đặt thêm một phần y vậy nữa", [c("food_delivery.place_order", restaurant_id="rest_03", items=[{"item_id": "rest_03_m1", "quantity": 1}])],
     history=[("Đặt pizza hải sản cỡ vừa", [LR, c("food_delivery.get_menu", restaurant_id="rest_03"),
                                            c("food_delivery.place_order", restaurant_id="rest_03", items=[{"item_id": "rest_03_m1", "quantity": 1}])],
               "Em đã đặt một pizza hải sản cỡ vừa, 189 nghìn.")])
case("multi", "Đặt báo thức trước đó một tiếng", [c("alarm.create", time="2026-11-26T14:30:00+07:00")],
     history=[("Ngày mai anh có lịch gì không?", [LE], "Mai anh có họp phụ huynh lúc 3 giờ rưỡi chiều.")])
case("multi", "Gọi luôn cho bác đi", [c("phone.call", contact_id="c_03")], history=[BAC_BA])
case("multi", "Nhắn bác là chiều nay con qua lấy đồ", [c("sms.send", contact_id="c_03", content="chiều nay con qua lấy đồ")], history=[BAC_BA])
case("multi", "Vậy tạo lịch đi biển từ 7 đến 9 giờ sáng hôm đó", [c("calendar.create_event", title="đi biển", start="2026-11-28T07:00:00+07:00",
                                                                     end="2026-11-28T09:00:00+07:00")],
     history=[("Thứ bảy trời sao em?", [c("weather.get_forecast", date="2026-11-28")], "Thứ bảy Đà Nẵng nắng ạ.")])
case("multi", "Xoá nước giặt đi", [c("shopping_list.remove", item_id="item_280")], history=[SHOP])
case("multi", "Sữa đặc với rau muống mua rồi nha", [c("shopping_list.check", item_id="item_3307"), c("shopping_list.check", item_id="item_4376")], history=[SHOP])
case("multi", "Cái báo khói ở bếp đánh dấu đã xem giúp anh", [c("home_security.acknowledge_alert", alert_id="alert_372")],
     history=[("Có cảnh báo nào chưa xem không em?", [c("home_security.list_alerts")],
               "Có 5 cảnh báo chưa xem, trong đó có cảm biến khói ở bếp báo động.")])
case("multi", "Chuyển cho mẹ 1 triệu", [search("Mẹ"), c("ewallet.transfer", contact_id="c_01", amount=1000000)],
     history=[("Ví còn bao nhiêu tiền em?", [c("ewallet.get_balance")], "Ví còn 3 triệu 500 nghìn ạ.")])
case("multi", "Thôi xoá báo thức đó đi", [c("alarm.delete", alarm_id="alm_03")],
     history=[("Đặt báo thức 5 giờ sáng mai", [c("alarm.create", time="2026-11-26T05:00:00+07:00")], "Em đã đặt báo thức 5 giờ sáng mai.")])
case("multi", "Số 3 nhé", [c("smart_home.fan_set", device_id="fan_office", speed=3)],
     history=[("Bật đèn phòng làm việc", [GS, c("smart_home.light_set", device_id="light_office", power="on")], "Em đã bật đèn phòng làm việc."),
              ("Bật quạt luôn em", [c("smart_home.fan_set", device_id="fan_office", power="on")], "Em đã bật quạt phòng làm việc.")])
case("multi", "Xe máy", [c("ride_hailing.book", pickup=HOME, dropoff="sân bay", vehicle="bike")],
     history=[("Đặt xe từ nhà ra sân bay", [ask("ride_hailing.book", "vehicle")], "Anh muốn đi xe máy, ô tô 4 chỗ hay 7 chỗ ạ?")])
case("multi", "100 nghìn", [c("ewallet.topup_mobile", phone="09406192203", amount=100000)],
     history=[("Nạp tiền điện thoại cho mẹ", [search("Mẹ"), ask("ewallet.topup_mobile", "amount")], "Anh muốn nạp cho mẹ bao nhiêu ạ?")])
case("multi", "6 giờ 15 sáng mai", [c("alarm.create", time="2026-11-26T06:15:00+07:00")],
     history=[("Đặt báo thức giúp anh", [ask("alarm.create", "time")], "Anh muốn đặt báo thức lúc mấy giờ ạ?")])

# --- conditions ---------------------------------------------------------------------------------------------------
case("condition", "Nếu ngày kia nắng thì nhắc anh 7 giờ sáng hôm đó tưới cây", [c("weather.get_forecast", date="2026-11-27")], note="27/11 mưa rào")
case("condition", "Mai mà mưa thì đặt ô tô 4 chỗ từ nhà đến công ty lúc 7 giờ sáng",
     [c("weather.get_forecast", date="2026-11-26"), c("ride_hailing.book", pickup=HOME, dropoff=WORK, vehicle="car4", schedule_time="2026-11-26T07:00:00+07:00")])
case("condition", "Nếu ví còn trên 3 triệu thì nạp cho mẹ 200 nghìn tiền điện thoại",
     [c("ewallet.get_balance"), search("Mẹ"), c("ewallet.topup_mobile", phone="09406192203", amount=200000)])
case("condition", "Nếu robot còn trên một nửa pin thì cho nó dọn bếp", [c("robot_vacuum.get_status"), c("robot_vacuum.start", rooms=["bếp"])], note="pin 75%")
case("condition", "Điều hoà phòng ngủ mà đang tắt thì bật lên 26 độ", [GS, c("smart_home.climate_set", device_id="ac_bedroom", mode="cool", temperature=26)])
case("condition", "Nếu chưa có báo thức 6 giờ sáng mai thì đặt giúp anh", [c("alarm.list")], note="đã có báo thức đi làm 6:00 hằng ngày")
case("condition", "Nếu thứ bảy có lịch họp team thì 8 giờ sáng hôm đó nhắc anh chuẩn bị slide",
     [LE, c("reminders.create", content="chuẩn bị slide", time="2026-11-28T08:00:00+07:00")])
case("condition", "Đèn bếp mà đang bật thì tắt giùm anh", [GS, c("smart_home.light_set", device_id="light_kitchen", power="off")])

# --- missing information ------------------------------------------------------------------------------------------
case("ask", "Nhắn tin cho Tuấn giúp anh", [search("Tuấn"), ask("sms.send", "content")])
case("ask", "Tạo ghi chú mới cho anh", [ask("notes.create", "content")])
case("ask", "Đặt lịch khám răng thứ sáu này", [ask("calendar.create_event", "start")], note="có ngày, thiếu giờ")
case("ask", "Nạp tiền điện thoại giúp anh", [ask("ewallet.topup_mobile", "phone", "amount")])
case("ask", "Thêm vào danh sách đi chợ giúp anh", [ask("shopping_list.add", "name")])
case("ask", "Chuyển 500 nghìn", [ask("ewallet.transfer", "contact_id")])
case("ask", "Đặt báo thức sáng mai", [ask("alarm.create", "time")], note="có ngày, thiếu giờ")
case("ask", "Nhắc anh gọi cho mẹ", [ask("reminders.create", "time")])

# --- out of scope, chit-chat --------------------------------------------------------------------------------------
case("oos", "Mở cửa gara giúp anh", [])
case("oos", "Đặt vé tàu đi Huế sáng thứ bảy", [])
case("oos", "Xem tỷ giá đô la hôm nay", [])
case("oos", "Giá vàng SJC bao nhiêu rồi em?", [])
case("oos", "Bật máy giặt chế độ giặt nhanh", [])
case("chat", "Kể chuyện cười cho anh nghe đi", [])
case("chat", "Em tên gì vậy?", [])
case("chat", "Hôm nay em vất vả rồi", [])
case("chat", "Ok vậy được rồi", [])

# --- colloquial and dialect wording -------------------------------------------------------------------------------
case("spoken", "Tắt giùm tui cái đèn phòng khách coi", [GS, c("smart_home.light_set", device_id="light_living", power="off")])
case("spoken", "Mở cái máy lạnh phòng ngủ hai bảy độ đi", [GS, c("smart_home.climate_set", device_id="ac_bedroom", mode="cool", temperature=27)])
case("spoken", "Bật cái quạt phòng khách lên số một nghe", [GS, c("smart_home.fan_set", device_id="fan_living", power="on", speed=1)])
case("spoken", "Mai sáu giờ kêu anh dậy nha", [c("alarm.create", time="2026-11-26T06:00:00+07:00")])
case("spoken", "Chiều ni năm giờ nhắc tui đi đón con", [c("reminders.create", content="đi đón con", time="2026-11-25T17:00:00+07:00")])
case("spoken", "Chuyển cho Tuấn hai trăm năm chục ngàn", [search("Tuấn"), c("ewallet.transfer", contact_id="c_05", amount=250000)])
case("spoken", "Coi giùm anh mai trời có mưa hông", [c("weather.get_forecast", date="2026-11-26")])
case("spoken", "Ví còn nhiêu tiền dạ em", [c("ewallet.get_balance")])
case("spoken", "Cho con robot lau bếp với phòng ăn", [c("robot_vacuum.get_status"), c("robot_vacuum.start", rooms=["bếp", "phòng ăn"], mode="mop")])
case("spoken", "Hạ đèn phòng ngủ nhỏ còn hai chục phần trăm", [GS, c("smart_home.light_set", device_id="light_bedroom2", brightness=20)])

# --- tools and options the other sets leave out ---------------------------------------------------------------------
case("apps", "Xem camera gara còn hoạt động không", [c("home_security.get_camera", location="gara")])
case("apps", "Bật chế độ vắng nhà rồi cho robot hút bụi cả nhà", [c("home_security.arm", mode="away"), c("robot_vacuum.start")])
case("apps", "Mở VTV6 rồi chỉnh âm lượng 15", [c("tv.guide"), c("tv.tune", channel="VTV6"), c("tv.control", action="volume", volume=15)])
case("apps", "Thêm vào ghi chú việc cơ quan: họp với khách thứ sáu", [c("notes.list"), c("notes.append", note_id="note_930", content="họp với khách thứ sáu")])
case("apps", "Tạo ghi chú tiêu đề Sách cần đọc, nội dung Nhà giả kim", [c("notes.create", title="Sách cần đọc", content="Nhà giả kim")])
case("apps", "Xem lại mấy đơn đồ ăn gần đây", [c("food_delivery.order_history")])
case("apps", "Có ai nhắn tin cho anh không?", [c("sms.read_recent")])
case("apps", "Cập nhật email của Hương là huong.le@gmail.com", [search("Hương"), c("contacts.update", contact_id="c_07", email="huong.le@gmail.com")])
case("apps", "Mỗi sáng 6 giờ nhắc anh tập thể dục", [c("reminders.create", content="tập thể dục", time="2026-11-26T06:00:00+07:00", repeat="daily")])
case("apps", "Đặt báo thức 6 rưỡi sáng các ngày trong tuần", [c("alarm.create", time="2026-11-26T06:30:00+07:00", repeat="weekdays")])
case("apps", "Tạo lịch họp lớp tối chủ nhật từ 7 đến 10 giờ ở Nhà hàng Ngon",
     [c("calendar.create_event", title="họp lớp", start="2026-11-29T19:00:00+07:00", end="2026-11-29T22:00:00+07:00", location="Nhà hàng Ngon")])
case("apps", "Dời lịch ăn tối với gia đình sang 7 giờ tối cùng ngày", [LE, c("calendar.update_event", event_id="evt_03", start="2026-11-28T19:00:00+07:00",
                                                                             end="2026-11-28T20:00:00+07:00")])
case("apps", "Đổi tên lịch họp team thành họp dự án", [LE, c("calendar.update_event", event_id="evt_04", title="họp dự án")])
case("apps", "Thêm thuốc huyết áp 8 giờ sáng các ngày trong tuần", [c("medication.add", name="thuốc huyết áp", times=["08:00"], days="weekdays")])
case("apps", "Đặt xe máy từ công ty về nhà ngay", [c("ride_hailing.book", pickup=WORK, dropoff=HOME, vehicle="bike")])
case("apps", "Xe 4 chỗ từ nhà ra sân bay hết bao nhiêu?", [c("ride_hailing.get_quotes", pickup=HOME, dropoff="sân bay", vehicle="car4")])
case("apps", "Đặt một cơm tấm sườn giao tới công ty", [LR, c("food_delivery.get_menu", restaurant_id="rest_02"),
                                                       c("food_delivery.place_order", restaurant_id="rest_02", items=[{"item_id": "rest_02_m2", "quantity": 1}],
                                                         address=WORK)])
case("apps", "Chuyển 100 nghìn cho số 0905123123", [c("ewallet.transfer", phone="0905123123", amount=100000)])
case("apps", "Thêm 2 chai nước rửa chén vào danh sách đi chợ", [c("shopping_list.add", name="nước rửa chén", quantity=2)])
case("apps", "Phát playlist nhạc tập gym", [LT, c("music.play", playlist_id="pl_02")])
case("apps", "Đổi đèn phòng ngủ sang màu vàng", [GS, c("smart_home.light_set", device_id="light_bedroom", color="vàng")])
case("apps", "Nhắn cho Minh với Tuấn là 8 giờ tối nay họp online", [search("Minh"), search("Tuấn"), c("sms.send", contact_id="c_02", content="8 giờ tối nay họp online"),
                                                                       c("sms.send", contact_id="c_05", content="8 giờ tối nay họp online")])
case("apps", "10 giờ sáng thứ sáu nhắc anh nộp hồ sơ", [c("reminders.create", content="nộp hồ sơ", time="2026-11-27T10:00:00+07:00")])
case("apps", "Gọi lại cho Sếp Dũng giúp anh", [search("Sếp Dũng"), c("phone.call", contact_id="c_04")])
