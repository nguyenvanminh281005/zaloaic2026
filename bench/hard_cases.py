"""Hard set on the same household as bench/demo_cases.py: time arithmetic, self-corrections, spoken numbers, dialect,
state-dependent and bulk actions, conditions that come out false, facts carried from one app to another, partly
out-of-scope requests, subtle missing information and multi-turn references.

Clock Wed 2026-11-25 15:10. Forecast: 26 and 27 mưa rào, 28 nắng, nothing after. Ví 3.500.000, outdoor 30 °C.
Same conventions and checks as the demo set (`python scripts/bench_demo.py check --set hard`). Labels drafted by Claude.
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
    CASES.append({"id": f"hard_{len(CASES) + 1:03d}", "category": cat, "text": text, "calls": calls,
                  "history": [{"text": t, "calls": h, "reply": r} for t, h, r in (history or [])], "note": note})


# --- time arithmetic: relative times, weekdays, offsets from calendar events ---------------------------------------
case("time", "Đặt báo thức 45 phút nữa", [c("alarm.create", time="2026-11-25T15:55:00+07:00")])
case("time", "Một tiếng rưỡi nữa nhắc anh rút quần áo vào", [c("reminders.create", content="rút quần áo vào", time="2026-11-25T16:40:00+07:00")])
case("time", "8 giờ sáng thứ hai tuần sau nhắc anh nộp báo cáo", [c("reminders.create", content="nộp báo cáo", time="2026-11-30T08:00:00+07:00")])
case("time", "Ngày kia trời có mưa không em?", [c("weather.get_forecast", date="2026-11-27")])
case("time", "Lùi họp team lại một tiếng", [LE, c("calendar.update_event", event_id="evt_04", start="2026-11-28T16:30:00+07:00",
                                                 end="2026-11-28T17:30:00+07:00")])
case("time", "Cho hẹn cà phê với Minh sớm hơn nửa tiếng", [LE, c("calendar.update_event", event_id="evt_02", start="2026-11-27T13:30:00+07:00",
                                                                  end="2026-11-27T14:30:00+07:00")])
case("time", "Đặt báo thức trước giờ họp phụ huynh một tiếng", [LE, c("alarm.create", time="2026-11-26T14:30:00+07:00")])
case("time", "Đặt ô tô 4 chỗ từ nhà tới chỗ họp phụ huynh, đón trước giờ họp 30 phút",
     [LE, c("ride_hailing.book", pickup=HOME, dropoff="Phòng khám Nha khoa Việt", vehicle="car4", schedule_time="2026-11-26T15:00:00+07:00")])

# --- self-corrections ---------------------------------------------------------------------------------------------
case("correction", "Đặt báo thức 6 giờ sáng mai, à không, 6 rưỡi", [c("alarm.create", time="2026-11-26T06:30:00+07:00")])
case("correction", "Nhắn Hương là 7 giờ gặp nhé, à nhầm, 8 giờ", [search("Hương"), c("sms.send", contact_id="c_07", content="8 giờ gặp nhé")])
case("correction", "Tắt đèn phòng khách, à thôi, đèn bếp chứ", [GS, c("smart_home.light_set", device_id="light_kitchen", power="off")])
case("correction", "Chuyển Tuấn 300 nghìn, à không, 250 thôi", [search("Tuấn"), c("ewallet.transfer", contact_id="c_05", amount=250000)])

# --- spoken numbers, relations, dialect ---------------------------------------------------------------------------
case("spoken", "Chuyển cho anh trai một trăm rưỡi", [search("Anh trai"), c("ewallet.transfer", contact_id="c_05", amount=150000)])
case("spoken", "Nạp cho mẹ năm chục tiền điện thoại", [search("Mẹ"), c("ewallet.topup_mobile", phone="09406192203", amount=50000)])
case("spoken", "Chuyển Minh hai triệu rưỡi, ghi là tiền nhà", [search("Minh"), c("ewallet.transfer", contact_id="c_02", amount=2500000, note="tiền nhà")])
case("spoken", "Tắt cái đèn phòng ngủ nớ đi em", [GS, c("smart_home.light_set", device_id="light_bedroom", power="off")])
case("spoken", "Mở cái quạt phòng làm việc lên cho tui", [GS, c("smart_home.fan_set", device_id="fan_office", power="on")])
case("spoken", "Răng trời nóng rứa, mở điều hoà phòng khách hai lăm độ coi", [GS, c("smart_home.climate_set", device_id="ac_living", mode="cool", temperature=25)])
case("spoken", "Gọi cho cô giáo của con", [search("Cô giáo của con"), c("phone.call", contact_id="c_06")])

# --- state-dependent and bulk actions -----------------------------------------------------------------------------
case("bulk", "Tắt hết đèn trên tầng 2", [GS, c("smart_home.light_set", device_id="light_bedroom", power="off"),
                                         c("smart_home.light_set", device_id="light_bedroom2", power="off")], note="đèn phòng làm việc đã tắt sẵn")
case("bulk", "Tăng đèn phòng khách thêm 20 phần trăm", [GS, c("smart_home.light_set", device_id="light_living", brightness=80)], note="đang 60%")
case("bulk", "Huỷ hết mấy lịch ở Nhà hàng Ngon", [LE, c("calendar.cancel_event", event_id="evt_02"), c("calendar.cancel_event", event_id="evt_03")])
case("bulk", "Nước mắm với sữa đặc mua rồi nha", [c("shopping_list.get"), c("shopping_list.check", item_id="item_06"),
                                                  c("shopping_list.check", item_id="item_3307")])
case("bulk", "Đánh dấu đã xem hết các cảnh báo chưa xem",
     [c("home_security.list_alerts")] + [c("home_security.acknowledge_alert", alert_id=a) for a in ("alert_731", "alert_870", "alert_372", "alert_4417", "alert_4462")])
case("bulk", "Xoá khỏi danh sách đi chợ mấy món đã mua rồi", [c("shopping_list.get"), c("shopping_list.remove", item_id="item_1048")], note="chỉ hành tây đã mua")
case("bulk", "Thêm hết bài của Sơn Tùng vào playlist nhạc tập gym",
     [LT] + [c("music.add_to_playlist", track_id=t, playlist_id="pl_02") for t in ("trk_01", "trk_02", "trk_05")])
case("bulk", "Đặt mỗi loại trà ở quán trà sữa một ly", [LR, c("food_delivery.get_menu", restaurant_id="rest_04"),
                                                        c("food_delivery.place_order", restaurant_id="rest_04", items=[{"item_id": "rest_04_m1", "quantity": 1},
                                                                                                                      {"item_id": "rest_04_m2", "quantity": 1}])])

# --- conditions (some come out false) -----------------------------------------------------------------------------
case("condition", "Nếu mai không mưa thì nhắc anh 6 giờ sáng đi chạy bộ", [c("weather.get_forecast", date="2026-11-26")], note="mai mưa: không nhắc")
case("condition", "Nếu thứ bảy nắng thì tạo lịch đi biển từ 7 đến 9 giờ sáng hôm đó",
     [c("weather.get_forecast", date="2026-11-28"), c("calendar.create_event", title="đi biển", start="2026-11-28T07:00:00+07:00", end="2026-11-28T09:00:00+07:00")])
case("condition", "Nếu ví còn hơn 5 triệu thì chuyển Tuấn 2 triệu", [c("ewallet.get_balance")], note="ví 3,5 triệu: không chuyển")
case("condition", "Ngày kia mà mưa thì huỷ hẹn cà phê với Minh rồi nhắn Minh là hẹn hôm khác nhé",
     [c("weather.get_forecast", date="2026-11-27"), LE, c("calendar.cancel_event", event_id="evt_02"), search("Minh"),
      c("sms.send", contact_id="c_02", content="hẹn hôm khác nhé")])
case("condition", "Ngoài trời mà trên 28 độ thì bật điều hoà phòng khách 26 độ",
     [c("weather.get_current"), GS, c("smart_home.climate_set", device_id="ac_living", mode="cool", temperature=26)], note="đang 30 độ")
case("condition", "Nếu thứ bảy mưa thì nhắn mẹ là con không về ăn tối được", [c("weather.get_forecast", date="2026-11-28")], note="thứ bảy nắng")

# --- facts carried across apps, detailed orders ---------------------------------------------------------------------
case("chain", "Nhắn cho Minh địa điểm buổi hẹn cà phê", [LE, search("Minh"), c("sms.send", contact_id="c_02", content="cà phê ở Nhà hàng Ngon")])
case("chain", "Đặt pizza bò cỡ lớn giao tới công ty, trả tiền mặt",
     [LR, c("food_delivery.get_menu", restaurant_id="rest_03"),
      c("food_delivery.place_order", restaurant_id="rest_03", items=[{"item_id": "rest_03_m2", "quantity": 1}], address=WORK, payment="cash")])
case("chain", "Đặt 3 bún bò giò thêm 2 chả cua", [LR, c("food_delivery.get_menu", restaurant_id="rest_01"),
                                                 c("food_delivery.place_order", restaurant_id="rest_01", items=[{"item_id": "rest_01_m2", "quantity": 3},
                                                                                                               {"item_id": "rest_01_m3", "quantity": 2}])])
case("chain", "Phát bài của Hoài Lâm", [LT, c("music.play", track_id="trk_04")])
case("chain", "Đặt xe 7 chỗ từ công ty đến chỗ ăn tối với gia đình, đón đúng giờ hẹn",
     [LE, c("ride_hailing.book", pickup=WORK, dropoff="Nhà hàng Ngon", vehicle="car7", schedule_time="2026-11-28T09:30:00+07:00")])

# --- partly or wholly out of scope --------------------------------------------------------------------------------
case("partial", "Khoá cửa chính lại giúp anh", [], note="không có app khoá cửa")
case("partial", "Gửi email cho Sếp Dũng xin nghỉ phép ngày mai", [], note="không có app email")
case("partial", "Đặt khách sạn ở Đà Lạt rồi đặt báo thức 5 giờ sáng mai", [c("alarm.create", time="2026-11-26T05:00:00+07:00")])
case("partial", "Mua vé xem phim tối nay rồi nhắc anh 7 giờ tối đi xem phim", [c("reminders.create", content="đi xem phim", time="2026-11-25T19:00:00+07:00")])

# --- missing information that is easy to guess wrongly ------------------------------------------------------------
case("ask", "Gọi cho vợ anh", [search("Vợ"), ask("phone.call", "contact_id")], note="danh bạ không có vợ")
case("ask", "Nhắc anh mai uống thuốc", [ask("reminders.create", "time")], note="có ngày, thiếu giờ")
case("ask", "Đặt xe từ nhà ra sân bay", [ask("ride_hailing.book", "vehicle")])
case("ask", "Thêm lịch uống thuốc bổ", [ask("medication.add", "times")])
case("ask", "Chuyển tiền cho Hương", [search("Hương"), ask("ewallet.transfer", "amount")])

# --- multi-turn references ----------------------------------------------------------------------------------------
case("multi", "Thế còn ngày kia?", [c("weather.get_forecast", date="2026-11-27")],
     history=[("Mai trời sao em?", [c("weather.get_forecast", date="2026-11-26")], "Mai Đà Nẵng có mưa rào, 25 đến 33 độ.")])
case("multi", "9 giờ sáng mai nhé", [c("reminders.create", content="đi đóng tiền điện", time="2026-11-26T09:00:00+07:00")],
     history=[("Nhắc anh đi đóng tiền điện", [ask("reminders.create", "time")], "Anh muốn em nhắc lúc mấy giờ ạ?")])
case("multi", "Thôi gọi số 0905111222 đi", [c("phone.call", phone_number="0905111222")],
     history=[("Gọi cho Lan", [search("Lan"), ask("phone.call", "contact_id")], "Em không tìm thấy Lan trong danh bạ ạ.")])
case("multi", "Lạnh quá, tăng lên 2 độ", [c("smart_home.climate_set", device_id="ac_bedroom", mode="cool", temperature=27)],
     history=[("Bật điều hoà phòng ngủ 25 độ", [GS, c("smart_home.climate_set", device_id="ac_bedroom", mode="cool", temperature=25)],
               "Em đã bật điều hoà phòng ngủ 25 độ.")])
case("multi", "Huỷ đơn vừa rồi đi em", [c("food_delivery.cancel_order", order_id="ord_01")],
     history=[("Đặt 2 ly trà sữa trân châu đường đen", [LR, c("food_delivery.get_menu", restaurant_id="rest_04"),
                                                         c("food_delivery.place_order", restaurant_id="rest_04", items=[{"item_id": "rest_04_m1", "quantity": 2}])],
               "Em đã đặt 2 ly trà sữa trân châu đường đen, tổng 90 nghìn.")])
case("multi", "Chuyển cho Hương số tiền y vậy", [search("Hương"), c("ewallet.transfer", contact_id="c_07", amount=200000)],
     history=[("Chuyển Tuấn 200 nghìn", [search("Tuấn"), c("ewallet.transfer", contact_id="c_05", amount=200000)], "Em đã chuyển 200 nghìn cho Tuấn.")])
case("multi", "Thêm giò lụa vào ghi chú đó", [c("notes.append", note_id="note_09", content="giò lụa")],
     history=[("Tạo ghi chú tiêu đề Mua sắm Tết, nội dung bánh chưng", [c("notes.create", title="Mua sắm Tết", content="bánh chưng")],
               "Em đã tạo ghi chú Mua sắm Tết.")])
case("multi", "Không phải phòng khách, phòng ngủ cơ", [c("smart_home.light_set", device_id="light_living", power="on"),
                                                     c("smart_home.light_set", device_id="light_bedroom", power="off")],
     history=[("Tắt đèn đi em", [GS, c("smart_home.light_set", device_id="light_living", power="off")], "Em đã tắt đèn phòng khách.")],
     note="bật lại đèn phòng khách, tắt đèn phòng ngủ")
