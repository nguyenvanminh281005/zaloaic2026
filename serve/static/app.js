"use strict";

const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// Example chips by group (serve/record.py records every one of them for replay mode).
const EXAMPLE_GROUPS = {
  home: [
    "Tắt đèn phòng khách rồi bật điều hoà phòng khách 26 độ giúp anh",
    "Cho robot hút bụi dọn phòng khách với bếp",
    "Bật tivi kênh VTV3",
    "Anh ra khỏi nhà đây, tắt hết đèn đang bật rồi bật chế độ vắng nhà",
    "Có cảnh báo an ninh nào gần đây không?",
  ],
  plan: [
    "Đặt báo thức 5 giờ 45 sáng mai rồi nhắn cho mẹ là tối nay con về muộn",
    "Ngày mai anh có lịch gì không?",
    "Nhắc anh 8 giờ tối nay uống thuốc huyết áp",
    "Dời họp team sang 9 giờ sáng thứ bảy",
    "Mai trời có mưa không em?",
  ],
  talk: [
    "Nhắn Hương là mai 7 giờ gặp ở quán cũ nhé",
    "Gọi cho Sếp Dũng",
    "Bật bài Nơi này có anh",
    "Thêm vào ghi chú đi chợ cuối tuần: mua thêm cà chua",
  ],
  money: [
    "Chuyển cho Tuấn 200 nghìn",
    "Đặt cho anh một tô bún bò Huế đặc biệt",
    "Thêm hai hộp sữa tươi vào danh sách đi chợ",
    "Đặt ô tô 4 chỗ từ công ty về nhà lúc 5 giờ chiều nay",
  ],
  hard: [
    "Nếu mai mưa thì nhắc anh 7 giờ sáng mang áo mưa",
    "Chuyển cho Tuấn một ít tiền",
    "Đặt báo thức 6 giờ sáng mai, à không, 6 rưỡi",
    "Tăng đèn phòng khách thêm 20 phần trăm",
    "Đặt khách sạn ở Huế cho anh",
  ],
};
const GROUP_LABELS = { home: "🏠 Nhà", plan: "📅 Lịch & nhắc", talk: "💬 Liên lạc & giải trí", money: "👛 Ví & mua sắm", hard: "🧠 Câu khó", other: "📼 Khác" };

// Clicking an app tile fills the input with one of these (cycled).
const SUGGEST = {
  smart_home: ["Tắt đèn phòng khách", "Bật điều hoà phòng ngủ 25 độ", "Mở quạt phòng khách số 3"],
  home_security: ["Bật chế độ an ninh vắng nhà", "Camera cổng có đang online không em?"],
  robot_vacuum: ["Cho robot lau cả nhà luôn", "Robot hút bụi còn bao nhiêu pin?"],
  tv: ["Bật tivi kênh VTV3", "Chỉnh âm lượng tivi 20"],
  alarm: ["Đặt báo thức 6 giờ sáng thứ bảy này", "Xoá báo thức uống thuốc đi"],
  reminders: ["Nhắc anh 9 giờ sáng mai gọi điện cho khách hàng"],
  calendar: ["Huỷ lịch hẹn cà phê với Minh", "Tạo lịch đi khám răng từ 10 giờ đến 11 giờ sáng thứ sáu"],
  notes: ["Tạo ghi chú tiêu đề Wifi, nội dung mật khẩu mới là hoamai2026"],
  contacts: ["Số điện thoại của Bác Ba là gì em?"],
  sms: ["Nhắn mẹ là tối nay con về muộn"],
  phone: ["Gọi cho Tuấn giúp anh"],
  weather: ["Thứ bảy này trời có nắng không?"],
  music: ["Mở playlist nhạc chill buổi tối"],
  food_delivery: ["Đặt 2 ly trà sữa trân châu đường đen"],
  ride_hailing: ["Gọi xe máy từ nhà ra sân bay Đà Nẵng"],
  ewallet: ["Ví còn bao nhiêu tiền?", "Nạp 50 nghìn điện thoại cho mẹ"],
  medication: ["Thêm lịch uống vitamin C mỗi ngày lúc 8 giờ sáng"],
  shopping_list: ["Đánh dấu đã mua nước giặt"],
};
const suggestTurn = {};

const APP_ICONS = {
  smart_home: "💡", home_security: "🛡️", robot_vacuum: "🧹", tv: "📺", alarm: "⏰", reminders: "🔔", calendar: "📅", notes: "📝",
  contacts: "👥", sms: "💬", phone: "📞", weather: "🌦️", music: "🎵", food_delivery: "🍜", ride_hailing: "🛵", ewallet: "👛",
  medication: "💊", shopping_list: "🛒", sys: "❓",
};

let info = null;          // /api/info
let state = {};           // current app states
let initial = {};         // states at page load / reset, to mark new items
let busy = false;

// ---------- formatting helpers ----------
const WEEKDAYS = ["CN", "T2", "T3", "T4", "T5", "T6", "T7"];
function fmtTime(iso) {
  if (!iso || typeof iso !== "string") return "";
  const m = iso.match(/^(\d{4})-(\d{2})-(\d{2})(?:T(\d{2}):(\d{2}))?/);
  if (!m) return iso;
  const d = new Date(+m[1], +m[2] - 1, +m[3]);
  const day = `${WEEKDAYS[d.getDay()]} ${m[3]}/${m[2]}`;
  return m[4] ? `${m[4]}:${m[5]} ${day}` : day;
}
const money = (n) => (typeof n === "number" ? n.toLocaleString("vi-VN") + " đ" : esc(n));
const pick = (o, keys) => { for (const k of keys) if (o && o[k] != null && o[k] !== "") return o[k]; return ""; };
const ids = (list) => new Set((list || []).map((x) => x && x.id));
function isNew(app, key, item) {
  const before = (initial[app] || {})[key];
  if (!Array.isArray(before) || !item || item.id == null) return false;
  return !ids(before).has(item.id);
}
function list(app, key, items, render, empty = "Trống") {
  if (!items || !items.length) return `<div class="empty">${empty}</div>`;
  return "<ul>" + items.map((it) => render(it, isNew(app, key, it))).join("") + "</ul>";
}

// ---------- tiles ----------
function who(m) {
  const id = pick(m, ["contact_id", "to"]);
  const c = ((state.contacts || {}).contacts || []).find((x) => x.id === id);
  return c ? c.name : pick(m, ["to_name", "contact_name", "name", "contact_id", "to", "number"]);
}
const DEVICE_ICON = { light: "💡", climate: "❄️", fan: "🌀", switch: "🔌", curtain: "🪟", tv: "📺" };
function deviceState(d) {
  const s = d.state || {};
  if (d.type === "climate") return s.mode && s.mode !== "off" ? [true, `${s.mode}${s.temperature ? " · " + s.temperature + "°C" : ""}`] : [false, "tắt"];
  if (s.power === "on") {
    const extra = s.brightness != null ? ` · ${s.brightness}%` : s.speed != null ? ` · số ${s.speed}` : "";
    return [true, "bật" + extra];
  }
  if (s.power === "off") return [false, "tắt"];
  if (s.position != null) return [s.position > 0, `mở ${s.position}%`];
  return [false, Object.entries(s).map(([k, v]) => `${k}: ${v}`).join(", ")];
}

const RENDER = {
  smart_home(s, changed) {
    const before = Object.fromEntries(((initial.smart_home || {}).devices || []).map((d) => [d.id, JSON.stringify(d.state)]));
    return `<div class="devices">` + (s.devices || []).map((d) => {
      const [on, txt] = deviceState(d);
      const diff = before[d.id] !== undefined && before[d.id] !== JSON.stringify(d.state);
      return `<div class="dev ${on ? "on" : ""} ${diff ? "changed" : ""}"><span class="dn">${DEVICE_ICON[d.type] || "🔘"} ${esc(d.name)}</span><span class="ds">${esc(txt)}</span></div>`;
    }).join("") + `</div>`;
  },
  home_security(s) {
    const alerts = (s.alerts || []).filter((a) => !a.acknowledged);
    return `<div>Chế độ: <b>${esc(VALUE[s.mode] || s.mode)}</b></div>` +
      list("home_security", "cameras", s.cameras, (c) => `<li><span>${esc(c.name)}</span><span class="t">${c.recording ? "🔴 đang ghi" : c.online ? "online" : "offline"}</span></li>`) +
      (alerts.length ? `<div class="t" style="margin-top:4px">⚠️ ${alerts.length} cảnh báo chưa xem</div>` : "");
  },
  robot_vacuum(s) {
    const job = s.current_job;
    return `<div><b>${esc(VALUE[s.status] || s.status)}</b> · pin ${esc(s.battery)}% · ${esc(VALUE[s.mode] || s.mode)}</div>` +
      (job ? `<div class="t" style="margin-top:4px">Đang dọn: ${esc(((job.rooms || job.room_ids || [])).join ? (job.rooms || job.room_ids).join(", ") : JSON.stringify(job))}</div>` : "");
  },
  tv(s) { return `<div><b>${s.power === "on" ? "Đang bật" : "Tắt"}</b>${s.channel ? " · " + esc(s.channel) : ""}${s.volume != null ? " · âm lượng " + esc(s.volume) : ""}</div>`; },
  alarm(s) {
    const items = [...(s.alarms || [])].sort((a, b) => String(a.time).localeCompare(String(b.time)));
    return list("alarm", "alarms", items, (a, n) => `<li class="${n ? "new" : ""} ${a.enabled === false ? "off" : ""}"><span>${esc(fmtTime(a.time))}</span><span class="t">${esc(a.label || a.repeat || "")}</span></li>`);
  },
  reminders(s) {
    return list("reminders", "reminders", s.reminders, (r, n) => `<li class="${n ? "new" : ""} ${r.completed || r.done ? "off" : ""}"><span>${esc(pick(r, ["title", "content", "text"]))}</span><span class="t">${esc(fmtTime(pick(r, ["time", "due", "remind_at"])))}</span></li>`, "Chưa có nhắc việc");
  },
  calendar(s) {
    const items = [...(s.events || [])].sort((a, b) => String(a.start).localeCompare(String(b.start)));
    return list("calendar", "events", items, (e, n) => `<li class="${n ? "new" : ""} ${e.status === "cancelled" ? "off" : ""}"><span>${esc(e.title)}</span><span class="t">${esc(fmtTime(e.start))}</span></li>`);
  },
  notes(s) { return list("notes", "notes", s.notes, (x, n) => `<li class="${n ? "new" : ""}"><span>${esc(pick(x, ["title", "content"]))}</span></li>`); },
  contacts(s) { return list("contacts", "contacts", s.contacts, (c) => `<li><span>${esc(c.name)}</span><span class="t">${esc(c.relation || "")}</span></li>`); },
  sms(s) {
    return list("sms", "messages", s.messages, (m, n) => `<li class="${n ? "new" : ""}"><span>→ ${esc(who(m))}: ${esc(pick(m, ["content", "text", "body"]))}</span></li>`, "Chưa có tin nhắn");
  },
  phone(s) { return list("phone", "calls", s.calls, (c, n) => `<li class="${n ? "new" : ""}"><span>📞 ${esc(who(c))}</span><span class="t">${esc(fmtTime(c.time))}</span></li>`, "Chưa có cuộc gọi"); },
  weather(s) {
    const cur = (s.current || [])[0];
    return (cur ? `<div><span class="big">${esc(cur.temperature_c)}°</span> ${esc(cur.condition)} · ${esc(cur.location)}</div>` : "") +
      list("weather", "forecast", (s.forecast || []).slice(0, 4), (f) => `<li><span>${esc(fmtTime(f.date))}</span><span class="t">${f.rain ? "🌧" : "☀️"} ${esc(f.temp_min)}–${esc(f.temp_max)}°</span></li>`);
  },
  music(s) {
    const np = s.now_playing;
    const track = np && (s.tracks || []).find((t) => t.id === (np.track_id || np.id));
    const label = np ? (track ? `${track.title} – ${track.artist}` : pick(np, ["title", "name", "playlist_id", "track_id"]) || JSON.stringify(np)) : "";
    return np ? `<div>▶️ <b>${esc(label)}</b></div>` : `<div class="empty">Không phát nhạc</div>`;
  },
  food_delivery(s) {
    const orders = s.orders || [];
    return orders.length ? list("food_delivery", "orders", orders, (o, n) => `<li class="${n ? "new" : ""} ${o.status === "cancelled" ? "off" : ""}"><span>${esc(pick(o, ["restaurant_name", "restaurant_id"]))}</span><span class="t">${money(pick(o, ["total", "amount"]))}</span></li>`)
      : `<div class="empty">${(s.restaurants || []).length} quán gần nhà · chưa có đơn</div>`;
  },
  ride_hailing(s) {
    return list("ride_hailing", "rides", s.rides, (r, n) => `<li class="${n ? "new" : ""} ${r.status === "cancelled" ? "off" : ""}"><span>${esc(pick(r, ["vehicle"]))} → ${esc(pick(r, ["destination", "dropoff", "to"]))}</span><span class="t">${money(pick(r, ["price", "fare"]))}</span></li>`, "Chưa đặt xe");
  },
  ewallet(s) {
    return `<div class="big">${money(s.balance)}</div>` + list("ewallet", "transactions", (s.transactions || []).slice(-3), (t, n) => `<li class="${n ? "new" : ""}"><span>${esc(pick(t, ["description", "type", "to"]))}</span><span class="t">${money(t.amount)}</span></li>`, "");
  },
  medication(s) {
    return list("medication", "schedules", s.schedules, (m, n) => `<li class="${n ? "new" : ""}"><span>${esc(pick(m, ["name", "drug", "medicine"]))}</span><span class="t">${esc([].concat(pick(m, ["times", "time"]) || []).join(", "))}</span></li>`, "Chưa có lịch uống thuốc");
  },
  shopping_list(s) {
    return list("shopping_list", "items", s.items, (i, n) => `<li class="${n ? "new" : ""} ${i.checked ? "off" : ""}"><span>${esc(i.name)}</span><span class="t">×${esc(i.quantity)}</span></li>`);
  },
};

function renderTiles(changed = []) {
  const tiles = $("tiles");
  tiles.innerHTML = "";
  for (const app of info.apps) {
    const s = state[app.id] || {};
    const el = document.createElement("div");
    const canSuggest = SUGGEST[app.id] && info.mode !== "replay";
    el.className = "tile" + (app.id === "smart_home" ? " wide" : "") + (changed.includes(app.id) ? " changed" : "") + (canSuggest ? " suggest" : "");
    if (canSuggest) el.addEventListener("click", () => suggest(app.id));
    el.id = "tile-" + app.id;
    let body;
    try { body = (RENDER[app.id] || ((x) => `<pre>${esc(JSON.stringify(x).slice(0, 200))}</pre>`))(s); }
    catch (e) { body = `<div class="empty">(không hiển thị được)</div>`; }
    el.innerHTML = `<h3><span class="ico">${APP_ICONS[app.id] || "📱"}</span>${esc(app.name)}</h3>${body}`;
    tiles.appendChild(el);
  }
  const first = changed.length && $("tile-" + changed[0]);
  if (first) first.scrollIntoView({ behavior: "smooth", block: "nearest" });
  window.__lifemateState = state;
  window.LifeMate3D?.updateState(state);
  syncMusicPlayer(state.music);
}

function suggest(appId) {
  if (busy) return;
  const list = SUGGEST[appId];
  if (!list) return;
  const i = suggestTurn[appId] = ((suggestTurn[appId] ?? -1) + 1) % list.length;
  const input = $("textInput");
  input.value = list[i];
  if (phone.matches) setView("chat");
  input.focus();
  input.select();
}
window.suggestForApp = (appId) => { if (info?.mode !== "replay") suggest(appId); };

// ---------- what changed: a readable diff of the app states ----------
const FIELD = { power: "nguồn", brightness: "độ sáng", mode: "chế độ", temperature: "nhiệt độ", speed: "tốc độ", status: "trạng thái",
  enabled: "bật", checked: "đã mua", acknowledged: "đã xem", done: "xong", balance: "số dư", channel: "kênh", volume: "âm lượng",
  now_playing: "đang phát", current_job: "đang làm", time: "giờ", start: "bắt đầu", end: "kết thúc", title: "tiêu đề", content: "nội dung",
  label: "nhãn", quantity: "số lượng", phone: "số điện thoại", email: "email", location: "địa điểm", color: "màu", scheduled_time: "hẹn lúc" };
const VALUE = { on: "bật", off: "tắt", returning: "đang về dock", idle: "rảnh", cancelled: "đã huỷ", confirmed: "đã xác nhận", cool: "làm mát", heat: "sưởi", dry: "hút ẩm", fan: "quạt",
  away: "vắng nhà", home: "ở nhà", cleaning: "đang dọn", docked: "ở dock", booked: "đã đặt", pending: "chờ xác nhận", vacuum: "hút bụi", mop: "lau", both: "hút + lau" };
function fmtVal(key, v) {
  if (v === null || v === undefined || v === "") return "—";
  if (typeof v === "boolean") return v ? "có" : "không";
  if (key === "balance" || key === "amount") return money(v);
  if (typeof v === "string" && /^\d{4}-\d\d-\d\dT/.test(v)) return fmtTime(v);
  if (key === "brightness" || key === "volume") return v + (key === "brightness" ? "%" : "");
  if (key === "temperature") return v + "°C";
  if (typeof v === "object") return Array.isArray(v) ? v.map((x) => fmtVal("", x)).join(", ") : (pick(v, ["title", "name", "track_id", "playlist_id", "id"]) || "…");
  return VALUE[v] || String(v);
}
function itemLabel(app, x) {
  if (app === "alarm") return `báo thức ${fmtTime(x.time)}${x.label ? " · " + x.label : ""}`;
  if (app === "sms") return `tin nhắn → ${who(x)}: “${x.content || ""}”`;
  if (app === "phone") return `cuộc gọi → ${who(x)}`;
  if (app === "reminders") return `nhắc “${pick(x, ["content", "title"])}” lúc ${fmtTime(x.time)}`;
  if (app === "calendar") return `lịch “${x.title}” ${fmtTime(x.start)}`;
  if (app === "ewallet") return `${pick(x, ["type", "description"])} ${money(Math.abs(x.amount || 0))}${x.note ? " · " + x.note : ""}`;
  if (app === "shopping_list") return `${x.name} ×${x.quantity}`;
  if (app === "ride_hailing") return `xe ${pick(x, ["vehicle"])} → ${pick(x, ["dropoff", "destination"])}`;
  if (app === "food_delivery") return `đơn ${pick(x, ["restaurant_name", "restaurant_id"])} ${money(pick(x, ["total", "amount"]))}`;
  if (app === "medication") return `thuốc ${pick(x, ["name"])} ${[].concat(x.times || []).join(", ")}`;
  return pick(x, ["name", "title", "content", "label", "id"]);
}
function flat(o, prefix = "") {
  const out = {};
  for (const [k, v] of Object.entries(o || {})) {
    if (v && typeof v === "object" && !Array.isArray(v) && k === "state") Object.assign(out, flat(v, ""));
    else out[prefix + k] = v;
  }
  return out;
}
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
function diffStates(before, after) {
  const lines = [];
  for (const app of Object.keys(after)) {
    const A = before[app] || {}, B = after[app] || {};
    if (same(A, B)) continue;
    for (const key of new Set([...Object.keys(A), ...Object.keys(B)])) {
      const va = A[key], vb = B[key];
      if (same(va, vb)) continue;
      if (Array.isArray(va) || Array.isArray(vb)) {
        const la = va || [], lb = vb || [];
        if (!lb.every((x) => x && x.id != null)) { lines.push({ app, text: `${FIELD[key] || key} thay đổi` }); continue; }
        const ma = new Map(la.map((x) => [x.id, x]));
        const mb = new Map(lb.map((x) => [x.id, x]));
        for (const [id, x] of mb) {
          if (!ma.has(id)) { lines.push({ app, cls: "add", text: "+ " + itemLabel(app, x) }); continue; }
          const fa = flat(ma.get(id)), fb = flat(x);
          const diffs = Object.keys({ ...fa, ...fb }).filter((k) => !same(fa[k], fb[k]))
            .map((k) => `${FIELD[k] || k}: ${fmtVal(k, fa[k])} → ${fmtVal(k, fb[k])}`);
          if (diffs.length) lines.push({ app, text: `${itemLabel(app, x)} · ${diffs.slice(0, 3).join(" · ")}` });
        }
        for (const [id, x] of ma) if (!mb.has(id)) lines.push({ app, cls: "del", text: "− " + itemLabel(app, x) });
      } else {
        lines.push({ app, text: `${FIELD[key] || key}: ${fmtVal(key, va)} → ${fmtVal(key, vb)}` });
      }
    }
  }
  return lines;
}
function changesBox(lines) {
  const el = document.createElement("div");
  el.className = "changes";
  const appName = (id) => (info.apps.find((a) => a.id === id) || {}).name || id;
  el.innerHTML = `<b>✨ Đã thay đổi trong nhà</b><ul>` + lines.slice(0, 12).map((l) =>
    `<li class="${l.cls || ""}"><span class="ap">${APP_ICONS[l.app] || "📱"} ${esc(appName(l.app))}</span>${esc(l.text)}</li>`).join("") +
    (lines.length > 12 ? `<li class="muted">… và ${lines.length - 12} thay đổi khác</li>` : "") + `</ul>`;
  return el;
}
function latencyBar(t, load) {
  const parts = [["l-load", "nạp model", load || 0], ["l-asr", "ASR", t.asr], ["l-agent", "LLM + app", t.agent], ["l-reply", "trả lời", t.reply]]
    .filter((p) => p[2] > 0.05);
  const total = parts.reduce((n, p) => n + p[2], 0) || 1;
  return `<div class="latency">` + parts.map(([cls, name, sec]) =>
    `<span class="${cls}" style="flex:${sec / total}" title="${name} ${sec.toFixed(2)}s">${name} ${sec.toFixed(1)}s</span>`).join("") + `</div>`;
}

// ---------- YouTube music mini-player ----------
let ytPlayer = null, ytReady = false, ytLoadingApi = false, ytPendingId = null, currentMusicKey = "", currentVideoMeta = null;

function ensureYtApi() {
  if (window.YT?.Player) {
    if (!ytPlayer) {
      ytPlayer = new window.YT.Player("ytPlayer", {
        height: "1", width: "1",
        playerVars: { autoplay: 1, playsinline: 1 },
        events: {
          onReady() { ytReady = true; if (ytPendingId) { ytPlayer.loadVideoById(ytPendingId); ytPendingId = null; } },
          onStateChange(e) {
            const playing = e.data === window.YT.PlayerState.PLAYING;
            $("musicEq")?.classList.toggle("playing", playing);
            if ($("musicToggle")) $("musicToggle").textContent = playing ? "⏸" : "▶";
            if (currentVideoMeta) window.LifeMate3D?.setTvStream({ ...currentVideoMeta, playing });
          },
        },
      });
    }
    return;
  }
  if (ytLoadingApi) return;
  ytLoadingApi = true;
  window.onYouTubeIframeAPIReady = () => ensureYtApi();
  const s = document.createElement("script");
  s.src = "https://www.youtube.com/iframe_api";
  document.head.appendChild(s);
}

function stopMusicPlayer() {
  currentMusicKey = "";
  currentVideoMeta = null;
  ytPendingId = null;
  if (ytReady && ytPlayer?.stopVideo) ytPlayer.stopVideo();
  $("musicEq")?.classList.remove("playing");
  if ($("musicBar")) $("musicBar").hidden = true;
  window.LifeMate3D?.setTvStream(null);
}

async function syncMusicPlayer(m) {
  const np = m && m.now_playing;
  if (!np) { stopMusicPlayer(); return; }
  const track = (m.tracks || []).find((t) => t.id === (np.track_id || np.id));
  const title = track ? track.title : (pick(np, ["title", "name", "playlist_id", "track_id"]) || "Nhạc");
  const artist = track ? track.artist : (np.artist || "");
  const query = [title, artist].filter(Boolean).join(" ");
  const paused = !!(np.paused || np.status === "paused");

  $("musicBar").hidden = false;
  $("musicTitle").textContent = artist ? `${title} – ${artist}` : title;
  playYouTubeQuery(query, paused);
}

function playYouTubeVideo(data, paused = false) {
  if (!data || !data.videoId) return;
  currentMusicKey = data.videoId;
  currentVideoMeta = { videoId: data.videoId, title: data.title || "YouTube", channel: data.channel || "" };
  $("musicBar").hidden = false;
  $("musicTitle").textContent = currentVideoMeta.title;
  $("musicSub").textContent = currentVideoMeta.channel ? `YouTube · ${currentVideoMeta.channel}` : "YouTube";
  ensureYtApi();
  window.LifeMate3D?.setTvStream({ ...currentVideoMeta, playing: !paused });
  if (ytReady && ytPlayer?.loadVideoById) {
    ytPlayer.loadVideoById(data.videoId);
    if (paused) ytPlayer.pauseVideo();
  } else {
    ytPendingId = data.videoId;
  }
}

async function playYouTubeQuery(query, paused = false) {
  if (!query) return;
  $("musicBar").hidden = false;
  if (!$("musicTitle").textContent || $("musicTitle").textContent === "—") $("musicTitle").textContent = query;
  if (query !== currentMusicKey) {
    currentMusicKey = query;
    $("musicSub").textContent = "Đang tìm trên YouTube…";
    ensureYtApi();
    try {
      const r = await fetch(`/api/music/search?q=${encodeURIComponent(query)}`);
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
      const data = await r.json();
      if (currentMusicKey !== query) return;
      $("musicTitle").textContent = data.title || query;
      $("musicSub").textContent = data.channel ? `YouTube · ${data.channel}` : "YouTube";
      currentVideoMeta = { videoId: data.videoId, title: data.title || query, channel: data.channel || "" };
      window.LifeMate3D?.setTvStream({ ...currentVideoMeta, playing: !paused });
      if (ytReady && ytPlayer?.loadVideoById) {
        ytPlayer.loadVideoById(data.videoId);
        if (paused) ytPlayer.pauseVideo();
      } else {
        ytPendingId = data.videoId;
      }
    } catch (e) {
      $("musicSub").textContent = `Không phát được (${e.message})`;
      $("musicEq")?.classList.remove("playing");
    }
  } else if (ytReady && ytPlayer) {
    if (paused && ytPlayer.getPlayerState?.() === window.YT?.PlayerState?.PLAYING) ytPlayer.pauseVideo();
    else if (!paused && ytPlayer.getPlayerState?.() === window.YT?.PlayerState?.PAUSED) ytPlayer.playVideo();
  }
}

// ---------- spoken reply (browser speech synthesis) ----------
let tts = localStorage.getItem("lifemate_tts") === "1";
function setTts(on) {
  tts = on && (serverTts || "speechSynthesis" in window);
  localStorage.setItem("lifemate_tts", tts ? "1" : "0");
  $("ttsBtn").textContent = tts ? "🔊 Đọc to" : "🔇 Đọc to";
  $("ttsBtn").classList.toggle("on", tts);
  if (!tts && "speechSynthesis" in window) speechSynthesis.cancel();
  if (!tts && player) player.pause();
}
let serverTts = false, player = null;
async function speak(text) {
  if (!tts || !text) return;
  if (serverTts) {  // Piper voice on the server: the same voice on every device
    try {
      const form = new FormData(); form.append("text", text);
      const r = await fetch("/api/tts", { method: "POST", body: form });
      if (!r.ok) throw new Error(r.statusText);
      if (player) { player.pause(); URL.revokeObjectURL(player.src); }
      player = new Audio(URL.createObjectURL(await r.blob()));
      await player.play();
      return;
    } catch (e) { /* fall back to the browser voice */ }
  }
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "vi-VN";
  const voice = speechSynthesis.getVoices().find((v) => v.lang && v.lang.toLowerCase().startsWith("vi"));
  if (voice) u.voice = voice;
  speechSynthesis.cancel();
  speechSynthesis.speak(u);
}

// ---------- per-visitor quota (only on the public link; none for local use) ----------
function showQuota(left, windowSeconds) {
  const el = $("quota");
  if (left === null || left === undefined) return;
  left = Number(left);
  const mins = Math.round(Number(windowSeconds) / 60);
  const span = mins >= 1440 ? "hôm nay" : mins >= 60 ? `${Math.round(mins / 60)} giờ tới` : `${mins} phút tới`;
  el.hidden = false;
  el.classList.toggle("low", left <= 3);
  el.textContent = left > 0 ? `Còn ${left} lượt hỏi trong ${span}` : `Đã hết lượt hỏi trong ${span}`;
}

// ---------- model picker: the project's model on the GPU when it has room, a free API model otherwise ----------
const MODEL_NAMES = { "nvidia/nemotron-3.5-super-vl:free": "Nemotron 3.5 Super", "nvidia/nemotron-3-ultra-550b-a55b:free": "Nemotron 3 Ultra" };
let backend = null, lastModels = null;
const isLocal = (name) => (info?.local_backends || []).includes(name);
function modelName(name) {
  if (isLocal(name)) return "Qwen3.5-4B LoRA";
  const id = info?.backend_models?.[name] || name;
  return MODEL_NAMES[id] || id.split("/").pop().replace(/:free$/, "").replace(/-/g, " ");
}
const fallbackBackend = () => (info?.backends || []).find((n) => !isLocal(n));
function renderBackends() {
  const names = info.backends || [];
  $("modelBar").hidden = !names.length || info.mode === "replay";
  const saved = localStorage.getItem("lifemate_backend");
  backend = names.includes(saved) ? saved : names[0];
  $("backendSeg").hidden = names.length < 2;
  $("backendSeg").innerHTML = names.map((n) => `<button type="button" role="radio" data-name="${esc(n)}">` +
    (isLocal(n) ? `🖥️ Model của dự án<small>${esc(modelName(n))} · GPU</small>` : `☁️ API miễn phí<small>${esc(modelName(n))}</small>`) + `</button>`).join("");
  updateGpu(lastModels);
}
function selectBackend(name, remember = false) {
  backend = name;
  if (remember) localStorage.setItem("lifemate_backend", name);
  document.querySelectorAll("#backendSeg button").forEach((b) => { b.classList.toggle("active", b.dataset.name === name); b.setAttribute("aria-checked", b.dataset.name === name); });
  const stage = document.querySelector('.stage[data-stage="llm"] b');
  stage.textContent = isLocal(name) ? "LLM 4B" : "LLM API";
  stage.title = modelName(name);
}
function updateGpu(models) {
  lastModels = models;
  if (!info || info.mode === "replay") return;
  const locals = info.local_backends || [], note = $("gpuNote");
  const gb = (mb) => (mb / 1024).toFixed(1);
  let available = false;
  if (!locals.length) {
    $("modelBar").hidden = true;
  } else if (!models) {
    $("modelBar").hidden = true;
  } else if (models.gpu?.ok === false) {
    $("modelBar").hidden = false;
    note.className = "gpu-note busy"; note.textContent = "⚠️ GPU tạm mất, đang dùng API dự phòng.";
  } else if (models.loaded) {
    $("modelBar").hidden = true;
    available = true;
  } else if (models.available) {
    $("modelBar").hidden = true;
    available = true;
  } else {
    $("modelBar").hidden = false;
    const room = models.free_mb != null ? ` (${gb(models.free_mb)}/${gb(models.need_mb)} GB)` : "";
    note.className = "gpu-note busy";
    note.textContent = `⏳ GPU đang bận${room} · tạm dùng API.`;
  }
  document.querySelectorAll("#backendSeg button").forEach((b) => {
    const off = isLocal(b.dataset.name) && !available;
    b.disabled = off;
    b.title = off ? "GPU đang bận, chưa nạp được model của dự án" : "";
  });
  const want = localStorage.getItem("lifemate_backend");
  if (isLocal(backend) && !available) selectBackend(fallbackBackend() || backend);
  else if (want && isLocal(want) && available && (info.backends || []).includes(want)) selectBackend(want);  // GPU came back: the visitor's choice again
  else selectBackend(backend);
}

// ---------- model status (GPU worker loaded / idle / replay) ----------
function showStatus(models, mode) {
  const el = $("modelStatus");
  if (mode === "replay") { el.hidden = false; el.className = "status replay"; el.textContent = "Xem lại bản ghi"; el.title = "GPU tắt: phát lại các lượt chạy thật"; return; }
  updateGpu(models);
  if (!models) { el.hidden = true; return; }
  el.hidden = false;
  const g = models.gpu || {};
  const vram = g.ok ? ` · GPU ${(g.used_mb / 1024).toFixed(1)}/${(g.total_mb / 1024).toFixed(0)} GB` : "";
  if (g.ok === false) {
    el.className = "status loading"; el.textContent = "GPU tạm mất, đang khởi động lại";
    el.title = "Server không thấy GPU (" + (g.error || "") + "); container sẽ tự khởi động lại trong vài phút.";
    return;
  }
  if (models.loaded) {
    const left = Math.max(0, Math.round((models.unload_after - models.idle_seconds) / 60));
    el.className = "status on"; el.textContent = "Model dự án trên GPU" + vram;
    el.title = `Model đang ở trên GPU; nghỉ thêm khoảng ${left} phút không ai hỏi thì tự trả VRAM.`;
  } else {
    el.className = "status idle"; el.textContent = "Model dự án đang nghỉ" + vram;
    el.title = "Model đã được gỡ khỏi GPU để nhường VRAM; yêu cầu tiếp theo sẽ nạp lại" +
      (models.last_load_seconds ? ` (lần trước mất ${models.last_load_seconds}s).` : ".");
  }
}
async function pollStatus() {
  try {
    const r = await fetch("/api/health"); const d = await r.json(); showStatus(d.models, d.mode);
  } catch (e) {
    const el = $("modelStatus"); el.hidden = false; el.className = "status loading"; el.textContent = "Server đang khởi động lại…";
  }
}

// ---------- trace ----------
function setStage(name, mode) {
  document.querySelectorAll(".stage").forEach((el) => {
    if (mode === "reset") el.classList.remove("active", "done");
    else if (el.dataset.stage === name) { el.classList.add(mode); if (mode === "done") el.classList.remove("active"); }
  });
}
const STATUS = { executed: "đã chạy", invalid: "bị từ chối", duplicate: "lặp, bỏ qua", blocked: "bị chặn" };
function resultSummary(r) {
  if (!r || typeof r !== "object") return esc(r);
  if (r.ok === false) return "❌ " + esc(r.error);
  if (r.done === false) return "ℹ️ " + esc(r.message || "không thực hiện");
  if (typeof r.message === "string") return esc(r.message);
  const lists = Object.entries(r).filter(([, v]) => Array.isArray(v));
  if (lists.length) return lists.map(([k, v]) => `${esc(k)}: ${v.length} mục`).join(" · ");
  const parts = [];
  for (const [k, v] of Object.entries(r)) {
    if (k === "ok") continue;
    if (v && typeof v === "object") parts.push(`${esc(k)}: ${esc(pick(v, ["title", "name", "content", "label", "id"]) || "đã lưu")}`);
    else parts.push(`${esc(k)}=${esc(v)}`);
  }
  return "✓ " + (parts.slice(0, 4).join(", ") || "ok");
}
function callCard(ev) {
  const app = ev.name.split(".")[0];
  const appName = (info.apps.find((a) => a.id === app) || {}).name || (app === "sys" ? "Hệ thống" : app);
  const args = ev.arguments && typeof ev.arguments === "object"
    ? Object.entries(ev.arguments).map(([k, v]) => `<span class="arg"><i>${esc(k)}</i> ${esc(typeof v === "object" ? JSON.stringify(v) : v)}</span>`).join("")
    : `<span class="arg">${esc(ev.arguments)}</span>`;
  const el = document.createElement("div");
  el.className = "call " + ev.status;
  el.innerHTML = `<div class="head"><span>${APP_ICONS[app] || "📱"} <span class="name">${esc(ev.name)}</span> <span class="app">${esc(appName)}</span></span>` +
    `<span class="badge ${ev.status}">${STATUS[ev.status] || ev.status}</span></div>` +
    `<div class="args">${args || '<span class="arg"><i>không tham số</i></span>'}</div>` +
    `<div class="result">${resultSummary(ev.result)}</div>` +
    `<details><summary>JSON kết quả</summary><pre>${esc(JSON.stringify(ev.result, null, 1))}</pre></details>`;
  return el;
}
function thinking(text) {
  const el = document.createElement("div");
  el.className = "thinking";
  el.innerHTML = `<span class="spinner"></span>${esc(text)}`;
  return el;
}

// ---------- phone layout: one panel at a time ----------
const phone = window.matchMedia("(max-width: 760px)");
function setView(v) {
  $("grid").dataset.view = v;
  document.querySelectorAll("#views button").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === v);
    if (b.dataset.view === v) b.classList.remove("has-new");
  });
  if (v === "chat") $("messages").scrollTop = $("messages").scrollHeight;
  if (v === "trace") $("steps").scrollTop = $("steps").scrollHeight;
  if (v === "home") requestAnimationFrame(() => window.LifeMate3D?.resize());
}
function markView(v, cls, on = true) {  // dot on a tab: "live" while running, "has-new" until the tab is opened
  if (cls === "has-new" && $("grid").dataset.view === v) return;
  document.querySelector(`#views button[data-view="${v}"]`)?.classList.toggle(cls, on);
}
function peekButtons(el, items) {
  for (const [view, label] of items) {
    const b = document.createElement("button");
    b.type = "button"; b.className = "peek"; b.textContent = label;
    b.addEventListener("click", () => setView(view));
    el.appendChild(b);
  }
}

// ---------- chat ----------
function bubble(cls, text, meta = "") {
  $("hint")?.remove();
  const el = document.createElement("div");
  el.className = "bubble " + cls;
  el.textContent = text;
  if (meta) { const m = document.createElement("span"); m.className = "meta"; m.textContent = meta; el.appendChild(m); }
  $("messages").appendChild(el);
  $("messages").scrollTop = $("messages").scrollHeight;
  return el;
}
function setBusy(b) {
  busy = b;
  const replay = info && info.mode === "replay";
  $("sendBtn").disabled = b || replay; $("micBtn").disabled = (b && !recorder) || replay || !info?.asr; $("textInput").disabled = b || replay;
  document.querySelectorAll(".chip").forEach((c) => (c.disabled = b));
}

async function ask({ text, wav }) {
  if (busy) return;
  setBusy(true);
  setStage(null, "reset");
  const steps = $("steps");
  steps.innerHTML = "";
  $("timing").textContent = "";
  let before = structuredClone(state);
  let loadSeconds = 0, loadTimer = null;
  const userBubble = text ? bubble("user", text) : bubble("user", "🎤 …");
  const pending = bubble("bot pending", "Đang xử lý…");
  peekButtons(pending, [["trace", "⚙️ Xem agent đang làm"]]);
  markView("trace", "live");
  let spin = null, pendingMusicQuery = "", ytTurnOverride = false;
  const swapSpin = (el) => { spin?.remove(); spin = el; if (el) steps.appendChild(el); steps.scrollTop = steps.scrollHeight; };

  const form = new FormData();
  if (wav) {
    form.append("audio", wav, "voice.wav");
    setStage("asr", "active");
    swapSpin(thinking("Đang nghe và chuyển giọng nói thành chữ…"));
    window.LifeMate3D?.setPhase("asr", "🎤 Bot đang nghe…");
  } else {
    form.append("text", text);
    window.LifeMate3D?.setPhase("thinking", "🧠 Bot đang đọc yêu cầu…");
  }
  let used = backend;
  if (backend) form.append("backend", backend);

  try {
    const resp = await fetch("/api/ask", { method: "POST", body: form });
    showQuota(resp.headers.get("X-Quota-Left"), resp.headers.get("X-Quota-Window"));
    if (resp.status === 429) throw new Error((await resp.json().catch(() => ({}))).detail || "Hỏi nhiều quá, thử lại sau nhé.");
    if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || resp.statusText);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        const line = chunk.split("\n").find((l) => l.startsWith("data: "));
        if (!line) continue;
        const ev = JSON.parse(line.slice(6));
        handle(ev);
      }
    }
  } catch (e) {
    swapSpin(null);
    pending.className = "bubble bot error";
    pending.textContent = "Lỗi: " + e.message;
    window.LifeMate3D?.setPhase("idle");
  } finally {
    swapSpin(null);
    clearInterval(loadTimer);
    markView("trace", "live", false);
    setBusy(false);
    pollStatus();
  }

  function handle(ev) {
    if (ev.type === "world") {  // replay: every recorded request starts from the original household
      state = structuredClone(ev.state); initial = structuredClone(ev.state); before = structuredClone(ev.state); renderTiles();
    } else if (ev.type === "fallback") {
      used = ev.to;
      selectBackend(ev.to);
      const room = ev.free_mb != null ? ` (còn trống ${(ev.free_mb / 1024).toFixed(1)} GB, cần khoảng ${(ev.need_mb / 1024).toFixed(1)} GB)` : "";
      const el = document.createElement("div");
      el.className = "fallback";
      el.textContent = `⏳ GPU vừa bận việc khác${room}, nên câu này chạy bằng ${modelName(ev.to)} qua API.`;
      steps.appendChild(el);
      pollStatus();
    } else if (ev.type === "loading") {
      const el = document.createElement("div");
      el.className = "loadbox";
      const hint = ev.expected_seconds ? ` (lần trước mất ${Math.round(ev.expected_seconds)}s)` : "";
      const what = ev.what === "asr" ? "Đang nạp model nhận dạng giọng nói…" : "Model của dự án đang nghỉ để nhường GPU, đang nạp lại lên GPU…";
      el.innerHTML = `<span class="spinner"></span><span>${what} <b id="loadSec">0</b>s${hint}</span>`;
      swapSpin(el);
      if (ev.what !== "asr") { $("modelStatus").className = "status loading"; $("modelStatus").textContent = "Đang nạp model"; $("modelStatus").hidden = false; }
      const t0 = performance.now();
      loadTimer = setInterval(() => { const s = document.getElementById("loadSec"); if (s) s.textContent = Math.round((performance.now() - t0) / 1000); }, 500);
    } else if (ev.type === "loaded") {
      clearInterval(loadTimer);
      loadSeconds += ev.seconds || 0;
      swapSpin(null);
      const n = document.createElement("p"); n.className = "muted";
      n.textContent = ev.what === "asr" ? `Đã nạp model nhận dạng giọng nói lên ${ev.device === "cpu" ? "CPU (GPU đang đầy)" : "GPU"} trong ${ev.seconds}s.` : `Đã nạp model lên GPU trong ${ev.seconds}s.`;
      steps.appendChild(n);
      pollStatus();
    } else if (ev.type === "queued" && ev.ahead > 0) swapSpin(thinking(`Đang chờ ${ev.ahead} yêu cầu khác…`));
    else if (ev.type === "transcript") {
      setStage("asr", "done"); setStage("llm", "active");
      if (wav) userBubble.textContent = ev.text || "(không nghe rõ)";
      const t = document.createElement("div");
      t.className = "transcript";
      t.innerHTML = `<small>${wav ? `ASR nghe được (${ev.seconds.toFixed(1)}s)` : "Yêu cầu (gõ tay)"}</small>${esc(ev.text)}`;
      steps.appendChild(t);
    } else if (ev.type === "step") {
      setStage("llm", "active");
      swapSpin(thinking(ev.step === 0 ? "LLM đang đọc yêu cầu và chọn tool…" : `Bước ${ev.step + 1}: LLM đọc kết quả, quyết định làm tiếp…`));
      window.LifeMate3D?.setPhase("thinking", "🧠 Bot đang suy nghĩ…");
    } else if (ev.type === "call") {
      setStage("tools", "active");
      spin?.remove(); spin = null;
      steps.appendChild(callCard(ev));
      steps.scrollTop = steps.scrollHeight;
      window.LifeMate3D?.onToolCall(ev);
      if (ev.name === "music.list_tracks" && ev.arguments) {
        pendingMusicQuery = ev.arguments.query || ev.arguments.q || ev.arguments.title || "";
      } else if (ev.name === "music.play") {
        pendingMusicQuery = "";
      }
      if (ev.changed && Object.keys(ev.changed).length) {
        Object.assign(state, ev.changed);
        if (!ytTurnOverride) renderTiles(Object.keys(ev.changed));
      }
    } else if (ev.type === "yt_play") {
      pendingMusicQuery = "";
      ytTurnOverride = true;
      playYouTubeVideo(ev, false);
    } else if (ev.type === "responding") {
      setStage("llm", "done"); setStage("tools", "done"); setStage("reply", "active");
      swapSpin(thinking("Đang soạn câu trả lời…"));
      window.LifeMate3D?.setPhase("reply", "💬 Bot đang trả lời…");
    } else if (ev.type === "done") {
      setStage("reply", "done");
      window.LifeMate3D?.setPhase("idle");
      swapSpin(null);
      const lines = diffStates(before, state);
      if (lines.length) steps.appendChild(changesBox(lines));
      if (!ev.tool_calls.length) {
        const n = document.createElement("p"); n.className = "muted"; n.textContent = "Không gọi tool nào (ngoài phạm vi các app, hoặc chỉ là trò chuyện).";
        steps.appendChild(n);
      }
      pending.className = "bubble bot";
      pending.textContent = ev.reply || ev.final_text || "Xong.";
      const spoken = pending.textContent;
      peekButtons(pending, [["trace", `⚙️ ${ev.tool_calls.length} lời gọi tool`], ...(lines.length ? [["home", `🏠 ${lines.length} thay đổi`]] : [])]);
      markView("trace", "has-new");
      if (ev.changed.length) markView("home", "has-new");
      const t = ev.timing;
      $("timing").textContent = (ev.replayed ? "▶ bản ghi · " : used ? modelName(used) + " · " : "") + `${ev.tool_calls.length} lời gọi · ${ev.steps} bước LLM · ${ev.prompt_tokens} token prompt · ` +
        `tổng ${(t.total + loadSeconds).toFixed(1)}s`;
      $("timing").insertAdjacentHTML("beforeend", latencyBar(t, loadSeconds));
      steps.scrollTop = steps.scrollHeight;
      speak(spoken);
      if (ev.changed.length && !ytTurnOverride) renderTiles(ev.changed);
      if (pendingMusicQuery && !(state.music && state.music.now_playing)) {
        $("musicTitle").textContent = pendingMusicQuery;
        playYouTubeQuery(pendingMusicQuery, false);
        pendingMusicQuery = "";
      }
    } else if (ev.type === "error") {
      pending.className = "bubble bot error";
      pending.textContent = "Lỗi: " + ev.message;
    }
  }
}

// ---------- recording: 16 kHz mono 16-bit WAV, encoded in the browser ----------
let recorder = null;
function micError(e) {
  const ua = navigator.userAgent;
  const inApp = /Zalo|FBAN|FBAV|FB_IAB|Instagram|Messenger|Line\/|TikTok|; wv\)/i.test(ua);
  let msg;
  if (!window.isSecureContext) msg = "Trang đang mở qua http nên trình duyệt chặn micro. Hãy mở bằng địa chỉ https.";
  else if (inApp || !navigator.mediaDevices?.getUserMedia) msg = "Trình duyệt trong app (Zalo, Messenger…) không cho dùng micro. Bấm ⋯ rồi chọn “Mở bằng trình duyệt” (Chrome/Safari), hoặc gõ yêu cầu.";
  else if (e && (e.name === "NotAllowedError" || e.name === "SecurityError")) msg = "Micro đang bị chặn. Bấm biểu tượng 🔒/ⓘ cạnh thanh địa chỉ → Quyền → Micro → Cho phép, rồi thử lại. Trên iPhone: Cài đặt → Safari → Micro.";
  else if (e && (e.name === "NotFoundError" || e.name === "OverconstrainedError")) msg = "Không tìm thấy micro trên thiết bị.";
  else if (e && e.name === "NotReadableError") msg = "Micro đang bị app khác dùng (cuộc gọi, ghi âm…). Tắt app đó rồi thử lại.";
  else msg = "Không mở được micro" + (e ? ": " + (e.message || e.name) : "") + ".";
  bubble("bot error", "🎤 " + msg);
}
async function startRec() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) { micError(null); return; }
  // Create and resume the AudioContext inside the tap itself: iOS Safari keeps a context made after an await suspended,
  // which records nothing.
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  const resumed = ctx.resume().catch(() => {});
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } }); }
  catch (e) { ctx.close(); micError(e); return; }
  await resumed;
  if (ctx.state !== "running") await ctx.resume().catch(() => {});
  const src = ctx.createMediaStreamSource(stream);
  const proc = ctx.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  proc.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
  src.connect(proc); proc.connect(ctx.destination);
  const t0 = performance.now();
  const timer = setInterval(() => {
    const s = (performance.now() - t0) / 1000;
    $("recTime").textContent = s.toFixed(1);
    if (s > 25) stopRec(true);
  }, 100);
  recorder = { stream, ctx, proc, src, chunks, timer };
  $("micBtn").classList.add("rec"); $("recbar").hidden = false;
}
function stopRec(send) {
  if (!recorder) return;
  const { stream, ctx, proc, src, chunks, timer } = recorder;
  recorder = null;
  clearInterval(timer);
  src.disconnect(); proc.disconnect(); stream.getTracks().forEach((t) => t.stop());
  $("micBtn").classList.remove("rec"); $("recbar").hidden = true;
  const rate = ctx.sampleRate; ctx.close();
  if (!send) return;
  const total = chunks.reduce((n, c) => n + c.length, 0);
  if (total === 0) { bubble("bot error", "🎤 Không nhận được âm thanh từ micro. Thử tải lại trang, hoặc mở bằng Chrome/Safari."); return; }
  if (total < rate * 0.3) { bubble("bot error", "Bản ghi quá ngắn, bấm micro, nói xong rồi bấm lần nữa."); return; }
  const pcm = new Float32Array(total); let o = 0; for (const c of chunks) { pcm.set(c, o); o += c.length; }
  ask({ wav: encodeWav(resample(pcm, rate, 16000), 16000) });
}
function resample(x, from, to) {
  if (from === to) return x;
  const n = Math.round(x.length * to / from), out = new Float32Array(n), r = (x.length - 1) / Math.max(1, n - 1);
  for (let i = 0; i < n; i++) { const p = i * r, j = Math.floor(p), f = p - j; out[i] = x[j] * (1 - f) + (x[j + 1] ?? x[j]) * f; }
  return out;
}
function encodeWav(x, rate) {
  const buf = new ArrayBuffer(44 + x.length * 2), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); w(8, "WAVE"); w(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
  v.setUint16(22, 1, true); v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 0x7fff, true);
  return new Blob([buf], { type: "audio/wav" });
}

// ---------- boot ----------
function applyInfo(data) {
  info = data;
  state = structuredClone(data.state);
  initial = structuredClone(data.state);
  $("userName").textContent = data.user.name;
  $("appCount").textContent = data.apps.length;
  const d = new Date(data.clock.slice(0, 19));
  $("clock").textContent = "🕒 " + d.toLocaleString("vi-VN", { hour: "2-digit", minute: "2-digit", weekday: "short", day: "2-digit", month: "2-digit" });
  renderBackends();
  if (data.mode === "replay") {
    $("replayBanner").hidden = false;
    $("textInput").disabled = true; $("sendBtn").disabled = true;
    $("textInput").placeholder = "Chọn một câu mẫu ở trên";
    $("micBtn").disabled = true; $("micBtn").title = "Chế độ xem lại: micro tắt khi GPU không chạy";
    setExamples(data.examples || []);
    $("tileHint").hidden = true;
  } else if (!data.asr) { $("micBtn").disabled = true; $("micBtn").title = "Máy chủ chưa bật ASR, hãy gõ yêu cầu"; }
  renderTiles();
}

let groups = EXAMPLE_GROUPS;
function showGroup(key) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.key === key));
  $("examples").innerHTML = (groups[key] || []).map((e) => `<button class="chip" type="button">${esc(e)}</button>`).join("");
}
function setExamples(texts) {
  // replay mode: only recorded requests can run; keep the groups they belong to, the rest under "Khác"
  if (texts) {
    const left = new Set(texts);
    groups = {};
    for (const [k, list] of Object.entries(EXAMPLE_GROUPS)) {
      const kept = list.filter((t) => left.has(t));
      kept.forEach((t) => left.delete(t));
      if (kept.length) groups[k] = kept;
    }
    if (left.size) groups.other = [...left];
  }
  $("exTabs").innerHTML = Object.keys(groups).map((k) => `<button class="tab" type="button" data-key="${k}">${GROUP_LABELS[k] || k}</button>`).join("");
  showGroup(Object.keys(groups)[0]);
}

async function boot() {
  setExamples(null);
  $("views").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setView(b.dataset.view); });
  $("homeTabs")?.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const mode = b.dataset.home;
    document.querySelectorAll("#homeTabs button").forEach((x) => x.classList.toggle("active", x === b));
    $("home3d").hidden = mode !== "3d";
    $("tiles").hidden = mode !== "tiles";
    if (mode === "3d") requestAnimationFrame(() => window.LifeMate3D?.resize());
  });
  if (["#trace", "#home"].includes(location.hash)) setView(location.hash.slice(1));
  $("exTabs").addEventListener("click", (e) => { const t = e.target.closest(".tab"); if (t) showGroup(t.dataset.key); });
  $("ttsBtn").addEventListener("click", () => setTts(!tts));
  $("backendSeg").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b && !b.disabled && !busy) selectBackend(b.dataset.name, true); });
  setTts(tts);
  if ("speechSynthesis" in window) speechSynthesis.getVoices();  // voices load asynchronously
  setInterval(pollStatus, 15000);
  $("examples").addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) ask({ text: b.textContent }); });
  $("examples").addEventListener("wheel", (e) => { if (phone.matches && Math.abs(e.deltaY) > Math.abs(e.deltaX)) { $("examples").scrollLeft += e.deltaY; e.preventDefault(); } }, { passive: false });
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); const t = $("textInput").value.trim(); if (t) { $("textInput").value = ""; ask({ text: t }); } });
  $("micBtn").addEventListener("click", () => (recorder ? stopRec(true) : busy ? null : startRec()));
  $("resetBtn").addEventListener("click", async () => {
    if (busy) return;
    const r = await fetch("/api/reset", { method: "POST" });
    applyInfo(await r.json());
    $("messages").innerHTML = ""; $("steps").innerHTML = '<p class="muted">Ngôi nhà đã về trạng thái ban đầu.</p>'; $("timing").textContent = "";
    setStage(null, "reset");
  });
  $("howBtn").addEventListener("click", () => $("howDialog").showModal());
  $("howClose").addEventListener("click", () => $("howDialog").close());
  $("musicToggle")?.addEventListener("click", () => {
    if (!ytReady || !ytPlayer) return;
    if (ytPlayer.getPlayerState?.() === window.YT?.PlayerState?.PLAYING) ytPlayer.pauseVideo();
    else ytPlayer.playVideo();
  });
  $("musicStop")?.addEventListener("click", stopMusicPlayer);
  const r = await fetch("/api/info");
  const data = await r.json();
  applyInfo(data);
  showStatus(data.models, data.mode);
  serverTts = !!data.tts;
  setTts(tts || localStorage.getItem("lifemate_tts") === "1");
  if (data.quota) showQuota(data.quota.left, data.quota.window_seconds);
  for (const t of data.history || []) { bubble("user", t.text); bubble("bot", t.reply); }
}
boot();
