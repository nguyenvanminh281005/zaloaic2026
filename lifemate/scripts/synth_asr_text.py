"""Synthetic ASR sentences in the style of the train transcripts (spoken numbers, spelled emails), aimed at what the ASR gets wrong.

Slot values that appear in dev transcripts but nowhere in the train transcripts are dropped, so the synthetic set cannot teach dev's names.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Dict, List

from src.data import DEFAULT_ROOT, gold_transcripts, load_samples, read_ids

GIVEN = "Tuấn Minh Lan Hương Hoa Dũng Hùng Nam Linh Trang Phúc Bảo Khoa Quân Thảo Ngọc Vy Hạnh Duy Long Sơn Thư Nhung Oanh Tâm Hiếu Khánh Phương Yến Thắng Đạt Trung Giang Hà Nga Thủy Lộc Toàn Kiên Nhật Tân Huyền Mai Châu Quỳnh Thịnh Vinh Hải Tú Loan Diệp Uyên Phát Khải Hậu Tùng Lợi Hằng Như Ánh".split()
FULL = ["Nguyễn Văn An", "Trần Thị Bích", "Lê Hoàng Long", "Phạm Minh Châu", "Hoàng Gia Huy", "Võ Thanh Tùng", "Đặng Thu Hà", "Bùi Quốc Bảo", "Đỗ Ngọc Ánh", "Huỳnh Tấn Phát", "Phan Thị Mỹ", "Ngô Đức Thịnh", "Dương Khánh Linh", "Lý Thành Đạt", "Trịnh Hải Yến", "Mai Xuân Trường", "Lâm Bảo Ngọc", "Tạ Quang Vinh", "Hồ Thị Thu", "Cao Minh Khôi"]
TITLES = "anh chị em cô chú bác ông bà sếp thầy".split()
RELATIONS = ["mẹ", "bố", "ba", "má", "vợ", "chồng", "con gái", "con trai", "ông nội", "bà ngoại", "chị Hai", "anh Ba", "dì Út", "cậu Tư"]
FOREIGN = ["David Miller", "Sarah Johnson", "Kenji Tanaka", "Emma Wilson", "Michael Brown", "Anna Schmidt", "Carlos Garcia", "Olivia Martin", "Raj Patel", "Sophie Laurent", "Daniel Kim", "Lucas Moreau", "Yuki Sato", "James Taylor", "Isabella Rossi", "Thomas Müller", "Chloe Nguyen", "Kevin Park", "Laura Chen", "Peter Wong"]
MAIL_USERS = ["ketoan", "nhansu", "support", "sales", "booking", "info", "admin", "hr", "marketing", "team chấm sales", "team chấm design", "phong chấm ke toan", "lan chấm tran", "minh chấm nguyen", "hoa chấm le", "tuan chấm pham", "khach chấm hang", "giao chấm vien", "lop chấm mot", "nha chấm cung cap"]
MAIL_DOMAINS = ["example chấm test"] * 6 + ["gmail chấm com", "congty chấm vn"]
PLACES = ["Hồ Gươm", "chợ Bến Thành", "phố cổ", "Vincom Bà Triệu", "sân bay Tân Sơn Nhất", "ga Hà Nội", "Lotte Mart Quận 7", "Aeon Mall Long Biên", "cà phê Cộng", "Highlands Nhà Thờ", "Phúc Long Lê Lợi", "Katinat Đồng Khởi", "bệnh viện Bạch Mai", "chợ Hàn", "cầu Rồng", "bến xe Mỹ Đình", "công viên Thống Nhất", "hồ Tây", "Landmark 81", "chợ Đông Ba", "Đại học Bách Khoa", "nhà văn hoá phường"]
APPS = ["Zalo", "Messenger", "SMS", "Telegram"]
SHOPS = ["Shopee", "Lazada", "Tiki", "Bách Hoá Xanh", "Co.op Mart", "WinMart", "GrabFood", "ShopeeFood", "Baemin"]
WALLETS = ["MoMo", "ZaloPay", "VNPay", "ví điện tử", "Vietcombank", "Techcombank", "BIDV", "tài khoản thanh toán", "tài khoản tiết kiệm"]
CHANNELS = ["VTV1", "VTV3", "VTV6", "HTV7", "HTV9", "K+", "S+ Sport", "VTC3", "Netflix", "YouTube"]
ARTISTS = ["Sơn Tùng M-TP", "Đen Vâu", "Mỹ Tâm", "Hà Anh Tuấn", "Hoàng Thùy Linh", "Vũ", "Bích Phương", "Taylor Swift", "Ed Sheeran", "Blackpink", "Noo Phước Thịnh", "Đức Phúc", "Min", "Coldplay"]
ROOMS = ["phòng khách", "phòng ngủ", "phòng bếp", "phòng làm việc", "phòng ngủ con", "ban công", "nhà tắm", "phòng ăn", "gác lửng"]
DEVICES = ["đèn", "quạt", "điều hoà", "máy lọc không khí", "rèm", "bình nóng lạnh", "tivi", "máy giặt", "robot hút bụi"]
DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()
UNITS = ["", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
DAYS = ["thứ hai", "thứ ba", "thứ tư", "thứ năm", "thứ sáu", "thứ bảy", "chủ nhật"]
WHEN = ["sáng mai", "chiều mai", "tối nay", "tối mai", "trưa nay", "sáng thứ hai", "chiều thứ sáu", "cuối tuần này", "thứ bảy tuần sau", "ngày kia", "đầu tháng sau"]
SHORT = ["Dạ {app} đi ạ.", "Ừ, {app} cũng được.", "Dạ đúng rồi.", "Thôi khỏi nha.", "Cái thứ hai đi em.", "Lấy cái đầu tiên nhé.", "Ừ, cái rẻ nhất đó.", "Dạ không cần đâu.", "Thôi để mai tính.", "Ừ, gửi luôn đi.", "Dạ, nhắn qua {app} nha.", "À thôi, khỏi đặt nữa.", "Ừ đúng người đó.", "Dạ, cái {num} giờ ấy.", "Thôi hủy đi em.", "Ờ, chiếc màu đỏ nhé.", "Dạ chị chọn gói cá nhân.", "Ừ, {person} đó.", "Dạ vâng, làm đi.", "Không, để nguyên vậy."]
DIALECT = ["Coi giùm tui {thing} còn bao nhiêu rứa?", "Mai trời ở {place} răng hè?", "Bữa ni có lịch chi không em?", "Nhắn cho {person} là tui về trễ nghen.", "Mở {device} {room} lên giùm tui cái.", "Chiều ni đi {place} thì đi đường mô cho nhanh?", "Gọi cho {relation} giùm con với nghen.", "Tắt {device} ở {room} dùm chị với, nóng quá trời.", "Đặt giùm anh cái xe ra {place} lúc {time} hỉ.", "Coi thử {channel} tối ni chiếu chi hè.", "Ví {wallet} của tui còn nhiêu tiền rứa em?", "Bật nhạc {artist} lên nghe chơi hè."]
TEMPLATES = [
    "Gọi cho {person} giúp em với.", "Nhắn {app} cho {person} là {message} nhé.", "Gọi giúp tôi số {phone} nhé.", "Lưu số {phone} vào danh bạ tên là {person} nha.",
    "Sửa email của {person} trong danh bạ thành {email} giúp chị.", "Soạn email nháp gửi {email}, tiêu đề {subject}, nói là {message}.", "Gửi email cho {email} báo là {message} nhé.",
    "Chuyển {money} cho {person} bằng {wallet} giúp anh.", "Nạp {money} vào số {phone} cho em nhé.", "Thanh toán hoá đơn điện bằng {wallet} giúp tôi.",
    "Đặt báo thức {time} {when} nhé.", "Nhắc tôi {task} lúc {time} {when}.", "Tạo lịch {event} {when} lúc {time} ở {place} giúp chị.", "Dời lịch {event} sang {day} lúc {time} nhé.",
    "Còn {minutes} phút nữa nhắc em {task} nha.", "Đặt xe bốn chỗ từ nhà ra {place} lúc {time} {when}.", "Tìm đường từ {place} đến {place2} giúp em.", "Lưu {place} vào bản đồ tên là {label} nhé.",
    "Bật {device} {room} lên {percent} phần trăm.", "Chỉnh điều hoà {room} về {temp} độ nhé.", "Tắt hết đèn ở {room} giúp anh.", "Mở {channel} đi em.", "Phát bài mới nhất của {artist} giùm mình.",
    "Đặt {qty} phần {food} trên {shop} giao về nhà nhé.", "Thêm {qty} hộp {grocery} vào giỏ {shop} giúp chị.", "Đặt hai vé xem phim {movie} suất {time} {when} nha.",
    "Dịch câu {phrase} sang tiếng Anh giúp em.", "Tìm podcast về {topic} cho anh nghe.", "Xem giúp tôi {person2} có nhắn gì trên {app} không.", "Đọc tin nhắn mới nhất của {person} giúp chị.",
    "Mai {person} có hẹn với {foreign} ở {place} lúc {time}, ghi lịch giúp anh.", "Gửi email cho {foreign} xác nhận cuộc họp {when} lúc {time} nhé.", "Gọi video cho {foreign} qua {app} giùm em.",
]
MESSAGES = ["tối nay về muộn", "em tới nơi rồi", "mai họp lúc chín giờ", "nhớ mang áo mưa", "đã chuyển tiền rồi nhé", "chiều nay hủy hẹn", "con đang trên đường về", "gửi giúp em file báo cáo", "nhà hết gạo rồi", "đã đóng tiền điện rồi"]
SUBJECTS = ["Báo cáo tuần", "Xác nhận lịch họp", "Hoá đơn tháng mười", "Kế hoạch dã ngoại", "Đề xuất ngân sách", "Phản hồi hồ sơ"]
TASKS = ["uống thuốc", "gọi lại cho khách", "đi đón con", "nộp báo cáo", "tưới cây", "đổ xăng", "mua sữa", "đóng tiền nhà", "tắt bếp", "đi tập gym"]
EVENTS = ["họp team", "khám răng", "đi đá bóng", "học tiếng Anh", "sinh nhật mẹ", "phỏng vấn", "họp phụ huynh", "ăn tối với đối tác"]
FOODS = ["bún chả", "phở bò", "cơm tấm", "bánh mì", "trà sữa", "gà rán", "bún bò Huế", "mì Quảng"]
GROCERY = ["sữa tươi", "trứng gà", "dầu ăn", "cà phê", "mì gói", "nước mắm", "gạo ST25", "bột giặt"]
MOVIES = ["Mai", "Lật Mặt 7", "Avengers", "Inside Out 2", "Dune", "Doraemon"]
PHRASES = ["xin chào", "cảm ơn rất nhiều", "hẹn gặp lại", "tôi bị dị ứng hải sản", "nhà vệ sinh ở đâu"]
TOPICS = ["tài chính cá nhân", "sức khoẻ", "khởi nghiệp", "lịch sử Việt Nam", "khoa học vũ trụ", "nuôi dạy con"]
LABELS = ["chỗ hẹn đối tác", "nhà bà ngoại", "quán quen", "chỗ gửi xe", "văn phòng mới"]
THINGS = ["ví", "tài khoản", "điểm tích luỹ", "dung lượng 4G"]


def spoken_number(n: int) -> str:
    """Vietnamese reading of 0..999 as the transcripts write it (hai mươi mốt, một trăm lẻ năm)."""
    if n < 10:
        return DIGITS[n]
    hundreds, rest = divmod(n, 100)
    tens, ones = divmod(rest, 10)
    parts = [DIGITS[hundreds], "trăm"] if hundreds else []
    if tens == 0 and ones and hundreds:
        parts += ["lẻ", DIGITS[ones]]
    elif tens == 1:
        parts += ["mười"] + (["lăm" if ones == 5 else DIGITS[ones]] if ones else [])
    elif tens:
        parts += [DIGITS[tens], "mươi"] + ([{1: "mốt", 4: "tư", 5: "lăm"}.get(ones, DIGITS[ones])] if ones else [])
    return " ".join(parts)


def phone(rng: random.Random) -> str:
    digits = [0, rng.choice([3, 7, 8, 9])] + [rng.randrange(10) for _ in range(8)]
    groups = [digits[:4], digits[4:7], digits[7:]] if rng.random() < 0.6 else [digits]
    return ", ".join(" ".join(DIGITS[d] for d in g) for g in groups)


def money(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.4:
        return f"{spoken_number(rng.choice([20, 50, 100, 150, 200, 250, 300, 350, 500, 750]))} {rng.choice(['nghìn', 'ngàn'])}"
    if kind < 0.7:
        return f"{rng.choice([50, 100, 200, 300, 500])} nghìn"
    return rng.choice(["một triệu", "một triệu rưỡi", "hai triệu", "ba triệu năm trăm", "1,5 triệu", "2 triệu"])


def clock(rng: random.Random) -> str:
    hour = rng.randrange(1, 13)
    tail = rng.choice(["", " rưỡi", " mười lăm", " bốn lăm", " kém mười lăm", " ba mươi"])
    return f"{spoken_number(hour)} giờ{tail}" if rng.random() < 0.75 else f"{hour} giờ{tail}"


def person(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.45:
        return f"{rng.choice(TITLES)} {rng.choice(GIVEN)}"
    if kind < 0.65:
        return rng.choice(RELATIONS)
    if kind < 0.85:
        return rng.choice(FULL)
    return rng.choice(FOREIGN)


def email(rng: random.Random) -> str:
    user = rng.choice(MAIL_USERS + [f"{rng.choice(GIVEN).lower()} {spoken_number(rng.randrange(1, 99))}"])
    return f"{user} a còng {rng.choice(MAIL_DOMAINS)}"


def fill(template: str, rng: random.Random) -> str:
    slots = {
        "person": lambda: person(rng), "person2": lambda: person(rng), "relation": lambda: rng.choice(RELATIONS), "foreign": lambda: rng.choice(FOREIGN),
        "app": lambda: rng.choice(APPS), "message": lambda: rng.choice(MESSAGES), "phone": lambda: phone(rng), "email": lambda: email(rng),
        "subject": lambda: rng.choice(SUBJECTS), "money": lambda: money(rng), "wallet": lambda: rng.choice(WALLETS), "time": lambda: clock(rng),
        "when": lambda: rng.choice(WHEN), "day": lambda: rng.choice(DAYS), "task": lambda: rng.choice(TASKS), "event": lambda: rng.choice(EVENTS),
        "place": lambda: rng.choice(PLACES), "place2": lambda: rng.choice(PLACES), "label": lambda: rng.choice(LABELS), "minutes": lambda: rng.choice(["mười lăm", "hai mươi", "ba mươi", "bốn lăm", "45", "90"]),
        "device": lambda: rng.choice(DEVICES), "room": lambda: rng.choice(ROOMS), "percent": lambda: rng.choice([spoken_number(n) for n in (20, 30, 45, 64, 70, 80)] + ["50", "75"]),
        "temp": lambda: rng.choice(["hai bốn", "hai lăm", "hai sáu", "27", "hai mươi tám"]), "channel": lambda: rng.choice(CHANNELS), "artist": lambda: rng.choice(ARTISTS),
        "qty": lambda: rng.choice(["một", "hai", "ba", "bốn", "2", "3"]), "food": lambda: rng.choice(FOODS), "shop": lambda: rng.choice(SHOPS), "grocery": lambda: rng.choice(GROCERY),
        "movie": lambda: rng.choice(MOVIES), "phrase": lambda: rng.choice(PHRASES), "topic": lambda: rng.choice(TOPICS), "thing": lambda: rng.choice(THINGS), "num": lambda: spoken_number(rng.randrange(1, 12)),
    }
    text = re.sub(r"\{(\w+)\}", lambda m: slots[m.group(1)](), template)
    text = text[0].upper() + text[1:]
    return re.sub(r"\s+", " ", text)


def drop_dev_only_values(dev_text: str, train_text: str) -> None:
    """Remove pool values seen in dev transcripts but in no train transcript."""
    norm = lambda s: unicodedata.normalize("NFC", s).lower()
    dev_text, train_text = norm(dev_text), norm(train_text)
    for pool in (FULL, FOREIGN, PLACES, MAIL_USERS, ARTISTS, CHANNELS, SHOPS, MOVIES, LABELS, SUBJECTS, MESSAGES, EVENTS, TASKS):
        pool[:] = [v for v in pool if not (norm(v) in dev_text and norm(v) not in train_text)]


def generate(count: int, seed: int) -> List[Dict[str, str]]:
    rng = random.Random(seed)
    mix = [(TEMPLATES, 0.7), (SHORT, 0.15), (DIALECT, 0.15)]
    seen, rows = set(), []
    while len(rows) < count:
        group = rng.choices([g for g, _ in mix], [w for _, w in mix])[0]
        text = fill(rng.choice(group), rng)
        if text not in seen:
            seen.add(text)
            rows.append({"id": f"synth_{len(rows):05d}", "text": text})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/synth_asr/texts.jsonl"))
    args = parser.parse_args()

    text_of = lambda split: " ".join(gold_transcripts(load_samples(args.root, "train", read_ids(Path(f"splits/{split}.txt")))).values())
    drop_dev_only_values(text_of("dev"), text_of("train_fit") + " " + text_of("unseen_apps"))
    rows = generate(args.count, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{args.out}: {len(rows)} câu")


if __name__ == "__main__":
    main()
