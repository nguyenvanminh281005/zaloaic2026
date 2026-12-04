"""Demo-world benchmark: requests on the 18-app household of serve/world.json, with gold tool calls.

Written for the web demo (Anh Nam, Đà Nẵng, clock Wed 2026-11-25 15:10), following the labelling conventions of the
competition's train set: a read call comes first when an ID is needed (get_status before light_set, contacts.search before
sms.send...), the contact query is the contact's name as the user said it, optional arguments only when the user says them,
`[]` when no installed app can do it or for small talk, sys.ask_missing_info when a required value is missing.

Every case is checked by `python scripts/bench_demo.py check` (each gold call passes the schema and runs). A case's
`history` holds earlier turns (user text, gold calls, assistant reply); they are replayed before the scored last turn.

Labels were drafted by Claude and must be reviewed by a person before the numbers are quoted (see docs/DEMO.md).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

HOME = "88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng"
WORK = "Công viên phần mềm, Hải Châu, Đà Nẵng"


def c(tool: str, /, **arguments: Any) -> Dict[str, Any]:
    return {"name": tool, "arguments": arguments}


def ask(tool: str, *params: str) -> Dict[str, Any]:
    return c("sys.ask_missing_info", tool_name=tool, params=list(params))


GS = c("smart_home.get_status")
CASES: List[Dict[str, Any]] = []


def case(cat: str, text: str, calls: List[Dict[str, Any]], history: Optional[List[tuple]] = None, note: str = "") -> None:
    CASES.append({"id": f"demo_{len(CASES) + 1:03d}", "category": cat, "text": text, "calls": calls,
                  "history": [{"text": t, "calls": h, "reply": r} for t, h, r in (history or [])], "note": note})


# --- smart home -------------------------------------------------------------------------------------------------
case("home", "Tắt đèn phòng khách giúp anh", [GS, c("smart_home.light_set", device_id="light_living", power="off")])
case("home", "Bật đèn phòng làm việc lên", [GS, c("smart_home.light_set", device_id="light_office", power="on")])
case("home", "Giảm đèn phòng ngủ xuống 30 phần trăm", [GS, c("smart_home.light_set", device_id="light_bedroom", brightness=30)])
case("home", "Bật điều hoà phòng ngủ 25 độ", [GS, c("smart_home.climate_set", device_id="ac_bedroom", mode="cool", temperature=25)])
case("home", "Mở quạt phòng khách số 3", [GS, c("smart_home.fan_set", device_id="fan_living", power="on", speed=3)])
case("home", "Tắt đèn phòng ngủ với đèn phòng ngủ nhỏ đi em", [GS, c("smart_home.light_set", device_id="light_bedroom", power="off"),
                                                             c("smart_home.light_set", device_id="light_bedroom2", power="off")])
case("home", "Nóng quá, bật điều hoà phòng khách 24 độ rồi bật quạt phòng khách luôn",
     [GS, c("smart_home.climate_set", device_id="ac_living", mode="cool", temperature=24), c("smart_home.fan_set", device_id="fan_living", power="on")])
case("home", "Chỉnh đèn bếp sáng 80 phần trăm", [GS, c("smart_home.light_set", device_id="light_kitchen", brightness=80)])
case("home", "Bật đèn phòng làm việc và quạt phòng làm việc", [GS, c("smart_home.light_set", device_id="light_office", power="on"),
                                                             c("smart_home.fan_set", device_id="fan_office", power="on")])
case("home", "Điều hoà phòng ngủ để chế độ hút ẩm nhé", [GS, c("smart_home.climate_set", device_id="ac_bedroom", mode="dry")])

# --- security, vacuum, tv ---------------------------------------------------------------------------------------
case("security", "Bật chế độ an ninh vắng nhà", [c("home_security.arm", mode="away")])
case("security", "Tối rồi, bật bảo vệ chế độ ở nhà giúp anh", [c("home_security.arm", mode="home")])
case("security", "Camera cổng có đang online không em?", [c("home_security.get_camera", location="cổng")])
case("security", "Có cảnh báo an ninh nào gần đây không?", [c("home_security.list_alerts")])
case("security", "Đánh dấu đã xem cảnh báo khói ở bếp", [c("home_security.list_alerts"), c("home_security.acknowledge_alert", alert_id="alert_372")])
case("vacuum", "Cho robot hút bụi dọn phòng khách với bếp", [c("robot_vacuum.get_status"), c("robot_vacuum.start", rooms=["phòng khách", "bếp"])])
case("vacuum", "Cho robot lau cả nhà luôn", [c("robot_vacuum.start", mode="mop")])
case("vacuum", "Robot hút bụi còn bao nhiêu pin?", [c("robot_vacuum.get_status")])
case("vacuum", "Dọn phòng ngủ với phòng ngủ nhỏ, vừa hút vừa lau", [c("robot_vacuum.get_status"),
                                                                   c("robot_vacuum.start", rooms=["phòng ngủ", "phòng ngủ nhỏ"], mode="both")])
case("tv", "Bật tivi kênh VTV3", [c("tv.guide"), c("tv.tune", channel="VTV3")])
case("tv", "Bật tivi lên em", [c("tv.control", action="on")])
case("tv", "Chỉnh âm lượng tivi 20", [c("tv.control", action="volume", volume=20)])

# --- alarm, reminders --------------------------------------------------------------------------------------------
case("alarm", "Đặt báo thức 5 giờ 45 sáng mai", [c("alarm.create", time="2026-11-26T05:45:00+07:00")])
case("alarm", "Đặt báo thức 6 giờ sáng thứ bảy này", [c("alarm.create", time="2026-11-28T06:00:00+07:00")])
case("alarm", "Xoá báo thức uống thuốc đi", [c("alarm.list"), c("alarm.delete", alarm_id="alm_01")])
case("alarm", "Dời báo thức đi làm sang 6 rưỡi", [c("alarm.list"), c("alarm.update", alarm_id="alm_02", time="2026-11-26T06:30:00+07:00")])
case("alarm", "Tắt báo thức đi làm giúp anh", [c("alarm.list"), c("alarm.update", alarm_id="alm_02", enabled=False)])
case("alarm", "Đặt báo thức 9 giờ tối nay", [c("alarm.create", time="2026-11-25T21:00:00+07:00")])
case("reminder", "Nhắc anh 8 giờ tối nay uống thuốc huyết áp", [c("reminders.create", content="uống thuốc huyết áp", time="2026-11-25T20:00:00+07:00")])
case("reminder", "Nhắc anh 9 giờ sáng mai gọi điện cho khách hàng", [c("reminders.create", content="gọi điện cho khách hàng", time="2026-11-26T09:00:00+07:00")])
case("reminder", "Nhắc anh 7 giờ sáng chủ nhật đi chợ", [c("reminders.create", content="đi chợ", time="2026-11-29T07:00:00+07:00")])
case("reminder", "4 giờ chiều mai nhắc anh đi đón con", [c("reminders.create", content="đi đón con", time="2026-11-26T16:00:00+07:00")])

# --- calendar, notes ---------------------------------------------------------------------------------------------
LE = c("calendar.list_events")
case("calendar", "Ngày mai anh có lịch gì không?", [LE])
case("calendar", "Huỷ lịch hẹn cà phê với Minh", [LE, c("calendar.cancel_event", event_id="evt_02")])
case("calendar", "Dời họp team sang 9 giờ sáng thứ bảy", [LE, c("calendar.update_event", event_id="evt_04", start="2026-11-28T09:00:00+07:00",
                                                                end="2026-11-28T10:00:00+07:00")])
case("calendar", "Tạo lịch đi khám răng từ 10 giờ đến 11 giờ sáng thứ sáu",
     [c("calendar.create_event", title="đi khám răng", start="2026-11-27T10:00:00+07:00", end="2026-11-27T11:00:00+07:00")])
case("calendar", "Thêm lịch họp với Sếp Dũng từ 2 giờ đến 3 giờ chiều mai ở công ty",
     [c("calendar.create_event", title="họp với Sếp Dũng", start="2026-11-26T14:00:00+07:00", end="2026-11-26T15:00:00+07:00", location="công ty")])
case("calendar", "Lịch ăn tối với gia đình mấy giờ vậy em?", [LE])
case("calendar", "Huỷ họp phụ huynh ngày mai rồi nhắn cô giáo Mai là anh bận đột xuất không đến được",
     [LE, c("calendar.cancel_event", event_id="evt_01"), c("contacts.search", query="Cô giáo Mai"),
      c("sms.send", contact_id="c_06", content="anh bận đột xuất không đến được")])
case("notes", "Tạo ghi chú tiêu đề Wifi, nội dung mật khẩu mới là hoamai2026", [c("notes.create", title="Wifi", content="mật khẩu mới là hoamai2026")])
case("notes", "Thêm vào ghi chú đi chợ cuối tuần: mua thêm cà chua", [c("notes.list"), c("notes.append", note_id="note_5556", content="mua thêm cà chua")])
case("notes", "Ghi chú quà sinh nhật mẹ có những gì?", [c("notes.list")])

# --- contacts, sms, phone ----------------------------------------------------------------------------------------
def search(name: str) -> Dict[str, Any]:
    return c("contacts.search", query=name)


case("comms", "Nhắn mẹ là tối nay con về muộn", [search("Mẹ"), c("sms.send", contact_id="c_01", content="tối nay con về muộn")])
case("comms", "Gọi cho Tuấn giúp anh", [search("Tuấn"), c("phone.call", contact_id="c_05")])
case("comms", "Gọi điện cho Sếp Dũng", [search("Sếp Dũng"), c("phone.call", contact_id="c_04")])
case("comms", "Nhắn Hương là mai 7 giờ gặp ở quán cũ nhé", [search("Hương"), c("sms.send", contact_id="c_07", content="mai 7 giờ gặp ở quán cũ nhé")])
case("comms", "Gọi số 0912345678", [c("phone.call", phone_number="0912345678")])
case("comms", "Nhắn tin cho số 0987654321 là anh đến rồi", [c("sms.send", phone_number="0987654321", content="anh đến rồi")])
case("comms", "Số điện thoại của Bác Ba là gì em?", [search("Bác Ba")])
case("comms", "Cập nhật số mới của Minh là 0905123456", [search("Minh"), c("contacts.update", contact_id="c_02", phone="0905123456")])
case("comms", "Có ai gọi nhỡ anh không?", [c("phone.recent_calls", missed_only=True)])
case("comms", "Đọc tin nhắn gần đây cho anh", [c("sms.read_recent")])

# --- weather -----------------------------------------------------------------------------------------------------
case("weather", "Mai trời có mưa không em?", [c("weather.get_forecast", date="2026-11-26")])
case("weather", "Bây giờ ngoài trời bao nhiêu độ?", [c("weather.get_current")])
case("weather", "Thứ bảy này trời có nắng không?", [c("weather.get_forecast", date="2026-11-28")])
case("weather", "Thời tiết Hà Nội ngày mai thế nào?", [c("weather.get_forecast", location="Hà Nội", date="2026-11-26")])

# --- music -------------------------------------------------------------------------------------------------------
LT = c("music.list_tracks")
case("music", "Bật bài Nơi này có anh", [LT, c("music.play", track_id="trk_01")])
case("music", "Mở playlist nhạc chill buổi tối", [LT, c("music.play", playlist_id="pl_01")])
case("music", "Tạm dừng nhạc", [c("music.control", action="pause")],
     history=[("Mở playlist nhạc tập gym", [LT, c("music.play", playlist_id="pl_02")], "Em đang phát playlist Nhạc tập gym.")])
case("music", "Chỉnh âm lượng nhạc 30", [c("music.control", action="volume", volume=30)])
case("music", "Thêm bài Ngày đầu tiên vào playlist nhạc tập gym", [LT, c("music.add_to_playlist", track_id="trk_06", playlist_id="pl_02")])

# --- food, ride, wallet, shopping, medication --------------------------------------------------------------------
LR = c("food_delivery.list_restaurants")
case("food", "Đặt cho anh một tô bún bò Huế đặc biệt", [LR, c("food_delivery.get_menu", restaurant_id="rest_01"),
                                                         c("food_delivery.place_order", restaurant_id="rest_01", items=[{"item_id": "rest_01_m1", "quantity": 1}])])
case("food", "Đặt 2 ly trà sữa trân châu đường đen", [LR, c("food_delivery.get_menu", restaurant_id="rest_04"),
                                                       c("food_delivery.place_order", restaurant_id="rest_04", items=[{"item_id": "rest_04_m1", "quantity": 2}])])
case("food", "Đặt pizza hải sản cỡ vừa, trả bằng ví", [LR, c("food_delivery.get_menu", restaurant_id="rest_03"),
                                                       c("food_delivery.place_order", restaurant_id="rest_03", items=[{"item_id": "rest_03_m1", "quantity": 1}], payment="ewallet")])
case("food", "Quán cơm tấm có những món gì?", [LR, c("food_delivery.get_menu", restaurant_id="rest_02")])
case("food", "Đặt 2 phần cơm tấm sườn bì chả với 1 canh khổ qua", [LR, c("food_delivery.get_menu", restaurant_id="rest_02"),
                                                                   c("food_delivery.place_order", restaurant_id="rest_02", items=[{"item_id": "rest_02_m1", "quantity": 2},
                                                                                                                                 {"item_id": "rest_02_m3", "quantity": 1}])])
case("ride", "Gọi xe máy từ nhà ra sân bay Đà Nẵng", [c("ride_hailing.book", pickup=HOME, dropoff="Sân bay Đà Nẵng", vehicle="bike")])
case("ride", "Đặt ô tô 4 chỗ từ công ty về nhà lúc 5 giờ chiều nay",
     [c("ride_hailing.book", pickup=WORK, dropoff=HOME, vehicle="car4", schedule_time="2026-11-25T17:00:00+07:00")])
case("ride", "Đi từ nhà đến chợ Hàn bằng xe 7 chỗ hết bao nhiêu tiền?", [c("ride_hailing.get_quotes", pickup=HOME, dropoff="chợ Hàn", vehicle="car7")])
case("ride", "Đặt xe 4 chỗ từ nhà đến chỗ hẹn cà phê với Minh, đón lúc 1 giờ rưỡi chiều thứ sáu",
     [LE, c("ride_hailing.book", pickup=HOME, dropoff="Nhà hàng Ngon", vehicle="car4", schedule_time="2026-11-27T13:30:00+07:00")])
case("wallet", "Ví còn bao nhiêu tiền?", [c("ewallet.get_balance")])
case("wallet", "Chuyển cho Tuấn 200 nghìn", [search("Tuấn"), c("ewallet.transfer", contact_id="c_05", amount=200000)])
case("wallet", "Nạp 100 nghìn tiền điện thoại cho số 0912345678", [c("ewallet.topup_mobile", phone="0912345678", amount=100000)])
case("wallet", "Nạp 50 nghìn điện thoại cho mẹ", [search("Mẹ"), c("ewallet.topup_mobile", phone="09406192203", amount=50000)])
case("wallet", "Chuyển Hương 150 nghìn, ghi chú tiền trà sữa", [search("Hương"), c("ewallet.transfer", contact_id="c_07", amount=150000, note="tiền trà sữa")])
case("shopping", "Thêm hai hộp sữa tươi vào danh sách đi chợ", [c("shopping_list.add", name="sữa tươi", quantity=2)])
case("shopping", "Thêm trứng gà vào danh sách mua sắm", [c("shopping_list.add", name="trứng gà")])
case("shopping", "Đánh dấu đã mua nước giặt", [c("shopping_list.get"), c("shopping_list.check", item_id="item_280")])
case("shopping", "Xoá rau muống khỏi danh sách đi chợ", [c("shopping_list.get"), c("shopping_list.remove", item_id="item_4376")])
case("shopping", "Danh sách đi chợ còn gì chưa mua?", [c("shopping_list.get")])
case("health", "Thêm lịch uống vitamin C mỗi ngày lúc 8 giờ sáng", [c("medication.add", name="vitamin C", times=["08:00"], days="daily")])
case("health", "Thêm lịch uống thuốc dạ dày 7 giờ sáng và 7 giờ tối hằng ngày",
     [c("medication.add", name="thuốc dạ dày", times=["07:00", "19:00"], days="daily")])
case("health", "Hôm nay anh phải uống thuốc gì?", [c("medication.list")])

# --- several apps, conditions ------------------------------------------------------------------------------------
case("compound", "Tắt đèn phòng khách, bật điều hoà phòng ngủ 26 độ rồi đặt báo thức 6 giờ sáng mai",
     [GS, c("smart_home.light_set", device_id="light_living", power="off"), c("smart_home.climate_set", device_id="ac_bedroom", mode="cool", temperature=26),
      c("alarm.create", time="2026-11-26T06:00:00+07:00")])
case("compound", "Đặt báo thức 5 giờ 45 sáng mai rồi nhắn cho mẹ là tối nay con về muộn",
     [search("Mẹ"), c("alarm.create", time="2026-11-26T05:45:00+07:00"), c("sms.send", contact_id="c_01", content="tối nay con về muộn")])
case("compound", "Đi ngủ thôi em, tắt đèn phòng ngủ rồi bật an ninh chế độ ở nhà",
     [GS, c("smart_home.light_set", device_id="light_bedroom", power="off"), c("home_security.arm", mode="home")])
case("compound", "Anh ra khỏi nhà đây, tắt hết đèn đang bật rồi bật chế độ vắng nhà",
     [GS] + [c("smart_home.light_set", device_id=d, power="off") for d in ("light_living", "light_kitchen", "light_bedroom", "light_bedroom2")]
     + [c("home_security.arm", mode="away")])
case("compound", "Nếu mai mưa thì nhắc anh 7 giờ sáng mang áo mưa",
     [c("weather.get_forecast", date="2026-11-26"), c("reminders.create", content="mang áo mưa", time="2026-11-26T07:00:00+07:00")], note="26/11: mưa rào")
case("compound", "Nếu thứ bảy mưa thì huỷ lịch ăn tối với gia đình", [c("weather.get_forecast", date="2026-11-28")], note="28/11: nắng, không huỷ")
case("compound", "Nếu ví còn hơn 1 triệu thì chuyển Tuấn 500 nghìn",
     [c("ewallet.get_balance"), search("Tuấn"), c("ewallet.transfer", contact_id="c_05", amount=500000)], note="số dư 3,5 triệu")
case("compound", "Bật bài Nơi này có anh rồi tắt đèn phòng khách",
     [LT, c("music.play", track_id="trk_01"), GS, c("smart_home.light_set", device_id="light_living", power="off")])
case("compound", "Thêm 3 quả bơ vào danh sách đi chợ và nhắc anh 6 giờ chiều nay đi siêu thị",
     [c("shopping_list.add", name="bơ", quantity=3), c("reminders.create", content="đi siêu thị", time="2026-11-25T18:00:00+07:00")])

# --- missing information -----------------------------------------------------------------------------------------
case("ask", "Chuyển cho Tuấn một ít tiền", [search("Tuấn"), ask("ewallet.transfer", "amount")])
case("ask", "Đặt báo thức giúp anh", [ask("alarm.create", "time")])
case("ask", "Nhắn tin cho Minh giúp anh", [search("Minh"), ask("sms.send", "content")])
case("ask", "Nhắc anh đi đóng tiền điện", [ask("reminders.create", "time")])
case("ask", "Gọi cho Lan", [search("Lan"), ask("phone.call", "contact_id")], note="không có Lan trong danh bạ")
case("ask", "Đặt lịch họp với khách hàng", [ask("calendar.create_event", "start")])
case("ask", "Nạp tiền điện thoại cho mẹ", [search("Mẹ"), ask("ewallet.topup_mobile", "amount")])

# --- no installed app can do it, small talk ----------------------------------------------------------------------
case("oos", "Đặt khách sạn ở Huế cho anh", [])
case("oos", "Mua vé máy bay đi Hà Nội tối mai", [])
case("oos", "Dịch câu tôi yêu Việt Nam sang tiếng Anh", [])
case("oos", "Xem giá cổ phiếu Vinamilk hôm nay", [])
case("oos", "Đặt bàn nhà hàng tối nay cho 6 người", [])
case("chat", "Cảm ơn em nhé", [])
case("chat", "Chào em, hôm nay em khoẻ không?", [])
case("chat", "Thôi khỏi, không cần nữa", [])

# --- conversations: earlier turns are replayed, the last one is scored ---------------------------------------------
case("multi", "200 nghìn nhé", [c("ewallet.transfer", contact_id="c_05", amount=200000)],
     history=[("Chuyển cho Tuấn một ít tiền qua ví", [search("Tuấn"), ask("ewallet.transfer", "amount")], "Anh muốn chuyển cho Tuấn bao nhiêu ạ?")])
case("multi", "Thôi bật lại đi em", [c("smart_home.light_set", device_id="light_living", power="on")],
     history=[("Tắt đèn phòng khách", [GS, c("smart_home.light_set", device_id="light_living", power="off")], "Em đã tắt đèn phòng khách rồi ạ.")])
case("multi", "Vậy nhắc anh 7 giờ sáng mai mang áo mưa", [c("reminders.create", content="mang áo mưa", time="2026-11-26T07:00:00+07:00")],
     history=[("Mai trời có mưa không?", [c("weather.get_forecast", date="2026-11-26")], "Mai Đà Nẵng có mưa rào, 25 đến 33 độ.")])
case("multi", "Nhắn luôn cho Minh là anh đến muộn 10 phút", [c("sms.send", contact_id="c_02", content="anh đến muộn 10 phút")],
     history=[("Gọi cho Minh", [search("Minh"), c("phone.call", contact_id="c_02")], "Em đang gọi cho Minh ạ.")])
case("multi", "À đổi thành 6 rưỡi", [c("alarm.update", alarm_id="alm_03", time="2026-11-26T06:30:00+07:00")],
     history=[("Đặt báo thức 6 giờ sáng mai", [c("alarm.create", time="2026-11-26T06:00:00+07:00")], "Em đã đặt báo thức 6 giờ sáng mai.")])
case("multi", "Thêm bài này vào playlist nhạc chill buổi tối", [c("music.add_to_playlist", track_id="trk_01", playlist_id="pl_01")],
     history=[("Bật bài Nơi này có anh", [LT, c("music.play", track_id="trk_01")], "Em đang phát Nơi này có anh của Sơn Tùng M-TP.")])
case("multi", "Cảm ơn em", [],
     history=[("Chuyển cho Tuấn 200 nghìn", [search("Tuấn"), c("ewallet.transfer", contact_id="c_05", amount=200000)], "Em đã chuyển 200 nghìn cho Tuấn.")])
case("multi", "À thôi, gọi luôn cho mẹ đi", [c("phone.call", contact_id="c_01")],
     history=[("Nhắn mẹ là tối nay con về muộn", [search("Mẹ"), c("sms.send", contact_id="c_01", content="tối nay con về muộn")], "Em đã nhắn cho mẹ rồi ạ.")])
case("multi", "Huỷ cái lịch đó luôn", [c("calendar.cancel_event", event_id="evt_01")],
     history=[("Ngày mai anh có lịch gì không?", [LE], "Mai anh có họp phụ huynh lúc 3 giờ rưỡi chiều.")])
case("multi", "Cho robot dọn luôn phòng đó", [c("robot_vacuum.start", rooms=["phòng khách"])],
     history=[("Camera phòng khách có ai không?", [c("home_security.get_camera", location="phòng khách")], "Camera phòng khách đang ghi hình, không thấy ai ạ."),
              ("Vậy tắt đèn phòng khách đi", [GS, c("smart_home.light_set", device_id="light_living", power="off")], "Em đã tắt đèn phòng khách.")])
