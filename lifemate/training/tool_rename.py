"""Consistent renaming of apps and tools inside one sample: the model sees `meal_delivery.find_restaurants`, the simulator and the scorer
still get `food_delivery.search_restaurants`.

Why: the fine-tuned model refuses or asks on the 34 tools that exist only in public_test (empty submissions 26 -> 74), and the offline sets
do not show it because every train tool name is familiar. Renaming the train tools gives (a) an offline test of "unfamiliar tool names"
with real labels, and (c) training data in which tool names are not something to memorise, only to read from the schema.

Two disjoint name pools, so that a model trained with renaming is still tested on names it never saw:
  pool="eval"   the second alternative of every app and verb (the offline test, lifemate.py --rename)
  pool="train"  the first alternative, or (half of the time) a made-up two-word app name such as "nova_hub" (sft/build_data.py --rename_p)

Only names change (app prefix, and with probability `verb_p` the first word of the tool part); parameter names, descriptions and argument
values stay as they are. `sys.*` is never renamed. The map covers the whole catalog of the split, so the fixed examples, the retrieved
examples, the history, the guard hints and the tool list all show the same new names. A call to an original name that was renamed (the
model remembering it) is turned into an unknown tool, so it is rejected as it would be on public_test.
"""
import copy
import random
import re

# alternative app names; none of them is an app name of the train or public_test catalog
APP_ALT = {
    "alarm": ["wake_clock", "alarm_clock"], "appliances": ["home_devices", "appliance_hub"], "banking": ["bank_app", "bank_account"],
    "bike_rental": ["bike_share", "cycle_hire"], "bill_payment": ["bill_pay", "utility_bills"], "calculator": ["math_tool", "calc"],
    "calendar": ["schedule", "agenda"], "chat_ott": ["messenger", "chat_app"], "contacts": ["address_book", "people"],
    "door_lock": ["smart_lock", "lock_control"], "email": ["mail", "mailbox"], "ewallet": ["wallet", "e_pay"],
    "exchange_rate": ["currency_rates", "fx_rates"], "fitness": ["workout", "health_tracker"], "flights": ["air_travel", "flight_booking"],
    "food_delivery": ["meal_delivery", "food_order"], "fuel_price": ["petrol_price", "gas_prices"], "gold_price": ["gold_rates", "precious_metals"],
    "home_automation": ["home_scenes", "automation_hub"], "home_energy": ["power_usage", "energy_meter"],
    "home_security": ["security_cam", "home_alarm"], "household_chores": ["chores", "housework"], "learning": ["study", "courses"],
    "library": ["book_lending", "libro"], "lottery": ["lotto", "xo_so"], "loyalty": ["rewards", "points_club"], "maps": ["navigation", "places"],
    "medication": ["pill_reminder", "meds"], "music": ["songs", "music_player"], "news": ["headlines", "newsfeed"],
    "notes": ["memo", "notebook"], "package_tracking": ["parcel_tracker", "shipments"], "phone": ["dialer", "calls"],
    "podcast_radio": ["audio_shows", "radio_app"], "reminders": ["reminder_app", "nudges"], "ride_hailing": ["taxi", "car_booking"],
    "robot_vacuum": ["vacuum_bot", "cleaning_robot"], "shopping_list": ["buy_list", "purchase_list"],
    "smart_home": ["home_control", "smart_devices"], "sms": ["text_messages", "sms_inbox"], "subscriptions": ["memberships", "recurring_plans"],
    "tasks": ["todo", "task_manager"], "tv": ["television", "tv_remote"], "video_meeting": ["video_call", "meetings"],
    "weather": ["forecast", "weather_service"],
}
# alternatives for the first word of the tool part (search_restaurants -> find_restaurants)
VERB_ALT = {
    "search": ["find", "lookup"], "list": ["get_all", "show"], "get": ["fetch", "view"], "create": ["add", "new"],
    "update": ["edit", "modify"], "cancel": ["revoke", "drop"], "delete": ["remove", "erase"], "remove": ["delete", "drop"],
    "send": ["post", "deliver"], "book": ["reserve", "order"], "reserve": ["book", "hold"], "pay": ["settle", "make_payment"],
    "start": ["begin", "run"], "stop": ["end", "halt"], "set": ["configure", "adjust"], "add": ["insert", "put"],
    "play": ["stream", "start_playing"], "read": ["open", "view"], "check": ["verify", "inspect"], "place": ["submit", "make"],
    "track": ["follow", "trace"], "transfer": ["move", "wire"], "topup": ["recharge", "reload"], "subscribe": ["follow", "join"],
    "queue": ["enqueue", "line_up"], "log": ["record", "note"], "redeem": ["claim", "use"], "complete": ["finish", "mark_done"],
}


# made-up app names for the train pool: meaningless on purpose, the model has to read the descriptions
GENERIC = ["nova", "zen", "luma", "orbit", "pixel", "kite", "maple", "echo", "atlas", "comet", "delta", "ember", "flux", "harbor", "iris",
           "juniper", "koala", "lotus", "mango", "nimbus", "opal", "prism", "quartz", "river", "sage", "tango", "umbra", "vista", "willow"]
SUFFIX = ["hub", "app", "go", "plus", "box", "link", "center", "zone", "pro", "mate"]
ALL_APPS = set(APP_ALT) | {"sys", "ecommerce", "event_tickets", "grocery", "habit_tracker", "pantry", "parking", "public_transit",
                           "recipes", "stocks", "train_bus_tickets", "translator"}  # every app name of both catalogs


def make_map(catalog_names, key, frac=1.0, verb_p=0.5, pool="eval"):
    """{original tool name: new name} for one sample. key: anything hashable that is fixed per sample (e.g. "seed:sample_id")."""
    assert pool in ("eval", "train")
    pick = 1 if pool == "eval" else 0
    rng = random.Random(f"{pool}:{key}")
    by_app = {}
    for n in sorted(catalog_names):
        app, _, tool = n.partition(".")
        if app != "sys" and app in APP_ALT:
            by_app.setdefault(app, []).append(tool)
    out = {}
    for app, tools in by_app.items():
        if rng.random() >= frac:
            continue
        new_app, used = APP_ALT[app][pick], set()
        if pool == "train" and rng.random() < 0.5:
            new_app = f"{rng.choice(GENERIC)}_{rng.choice(SUFFIX)}"
            while new_app in ALL_APPS or new_app in {n.split(".")[0] for n in out.values()}:
                new_app = f"{rng.choice(GENERIC)}_{rng.choice(SUFFIX)}"
        for tool in tools:
            first, _, rest = tool.partition("_")
            new_tool = tool
            if first in VERB_ALT and rng.random() < verb_p:
                cand = VERB_ALT[first][pick] + (f"_{rest}" if rest else "")
                if cand not in tools and cand not in used:  # never two tools of one app with the same name
                    new_tool = cand
            used.add(new_tool)
            out[f"{app}.{tool}"] = f"{new_app}.{new_tool}"
    return out


class Renamer:
    def __init__(self, mapping):
        self.fwd = dict(mapping)
        self.inv = {v: k for k, v in self.fwd.items()}
        assert len(self.inv) == len(self.fwd), "two tools renamed to the same name"
        assert not set(self.inv) & set(self.fwd), "a new name equals an original name"
        alt = lambda names: "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
        self.re_fwd = re.compile(rf"(?<![\w.@]){'(?:' + alt(self.fwd) + ')'}(?![\w])") if self.fwd else None
        self.re_back = re.compile(rf"(?<![\w.@]){'(?:' + alt(list(self.fwd) + list(self.inv)) + ')'}(?![\w])") if self.fwd else None
        self.hidden = 0

    def text(self, s):
        return self.re_fwd.sub(lambda m: self.fwd[m.group(0)], s) if self.re_fwd and isinstance(s, str) else s

    def name(self, n):
        return self.fwd.get(n, n)

    def _deep(self, v):  # every string value (descriptions say "lấy từ alarm.list"); keys, i.e. parameter names, stay
        if isinstance(v, dict):
            return {k: self._deep(x) for k, x in v.items()}
        if isinstance(v, list):
            return [self._deep(x) for x in v]
        return self.text(v)

    def tools(self, tools):
        out = [self._deep(copy.deepcopy(t)) for t in tools]
        for t in out:
            t["function"]["name"] = self.name(t["function"]["name"])
        return out

    def msgs(self, msgs):
        out = []
        for m in msgs:
            m = dict(m)
            m["content"] = self.text(m.get("content"))
            if m.get("tool_calls"):
                m["tool_calls"] = [{**c, "function": {**c["function"], "name": self.name(c["function"]["name"]),
                                                      "arguments": self._deep(c["function"].get("arguments"))}} for c in m["tool_calls"]]
            out.append(m)
        return out

    def back(self, s):
        """Model output -> original names. A renamed tool called by its original name becomes 'hidden.<name>' (unknown to the simulator)."""
        if not self.re_back:
            return s

        def sub(m):
            n = m.group(0)
            if n in self.inv:
                return self.inv[n]
            self.hidden += 1
            return "hidden." + n
        return self.re_back.sub(sub, s)
