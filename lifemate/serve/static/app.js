"use strict";

const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const EXAMPLES = [
  "Tắt đèn phòng khách rồi bật điều hoà phòng khách 26 độ giúp anh",
  "Đặt báo thức 5 giờ 45 sáng mai rồi nhắn cho mẹ là tối nay con về muộn",
  "Mai trời có mưa không em?",
  "Cho robot hút bụi dọn phòng khách với bếp",
  "Thêm hai hộp sữa tươi vào danh sách đi chợ",
  "Ngày mai anh có lịch gì không?",
  "Bật bài Nơi này có anh",
  "Nhắc anh 8 giờ tối nay uống thuốc huyết áp",
];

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
    return `<div>Chế độ: <b>${esc(s.mode)}</b></div>` +
      list("home_security", "cameras", s.cameras, (c) => `<li><span>${esc(c.name)}</span><span class="t">${c.recording ? "🔴 đang ghi" : c.online ? "online" : "offline"}</span></li>`) +
      (alerts.length ? `<div class="t" style="margin-top:4px">⚠️ ${alerts.length} cảnh báo chưa xem</div>` : "");
  },
  robot_vacuum(s) {
    const job = s.current_job;
    return `<div><b>${esc(s.status)}</b> · pin ${esc(s.battery)}% · ${esc(s.mode)}</div>` +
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
    el.className = "tile" + (app.id === "smart_home" ? " wide" : "") + (changed.includes(app.id) ? " changed" : "");
    el.id = "tile-" + app.id;
    let body;
    try { body = (RENDER[app.id] || ((x) => `<pre>${esc(JSON.stringify(x).slice(0, 200))}</pre>`))(s); }
    catch (e) { body = `<div class="empty">(không hiển thị được)</div>`; }
    el.innerHTML = `<h3><span class="ico">${APP_ICONS[app.id] || "📱"}</span>${esc(app.name)}</h3>${body}`;
    tiles.appendChild(el);
  }
  const first = changed.length && $("tile-" + changed[0]);
  if (first) first.scrollIntoView({ behavior: "smooth", block: "nearest" });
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
  const userBubble = text ? bubble("user", text) : bubble("user", "🎤 …");
  const pending = bubble("bot pending", "Đang xử lý…");
  let spin = null;
  const swapSpin = (el) => { spin?.remove(); spin = el; if (el) steps.appendChild(el); steps.scrollTop = steps.scrollHeight; };

  const form = new FormData();
  if (wav) { form.append("audio", wav, "voice.wav"); setStage("asr", "active"); swapSpin(thinking("Đang nghe và chuyển giọng nói thành chữ…")); }
  else form.append("text", text);
  if (!$("backendWrap").hidden) form.append("backend", $("backend").value);

  try {
    const resp = await fetch("/api/ask", { method: "POST", body: form });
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
  } finally {
    swapSpin(null);
    setBusy(false);
  }

  function handle(ev) {
    if (ev.type === "world") {  // replay: every recorded request starts from the original household
      state = structuredClone(ev.state); initial = structuredClone(ev.state); renderTiles();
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
    } else if (ev.type === "call") {
      setStage("tools", "active");
      spin?.remove(); spin = null;
      steps.appendChild(callCard(ev));
      steps.scrollTop = steps.scrollHeight;
      if (ev.changed && Object.keys(ev.changed).length) {
        Object.assign(state, ev.changed);
        renderTiles(Object.keys(ev.changed));
      }
    } else if (ev.type === "responding") {
      setStage("llm", "done"); setStage("tools", "done"); setStage("reply", "active");
      swapSpin(thinking("Đang soạn câu trả lời…"));
    } else if (ev.type === "done") {
      setStage("reply", "done");
      swapSpin(null);
      if (!ev.tool_calls.length) {
        const n = document.createElement("p"); n.className = "muted"; n.textContent = "Không gọi tool nào (ngoài phạm vi các app, hoặc chỉ là trò chuyện).";
        steps.appendChild(n);
      }
      pending.className = "bubble bot";
      pending.textContent = ev.reply || ev.final_text || "Xong.";
      const t = ev.timing;
      $("timing").textContent = (ev.replayed ? "▶ bản ghi · " : "") + `${ev.tool_calls.length} lời gọi · ${ev.steps} bước LLM · ${ev.prompt_tokens} token prompt · ` +
        (t.asr ? `ASR ${t.asr}s · ` : "") + `agent ${t.agent}s · trả lời ${t.reply}s · tổng ${t.total}s`;
      if (ev.changed.length) renderTiles(ev.changed);
    } else if (ev.type === "error") {
      pending.className = "bubble bot error";
      pending.textContent = "Lỗi: " + ev.message;
    }
  }
}

// ---------- recording: 16 kHz mono 16-bit WAV, encoded in the browser ----------
let recorder = null;
async function startRec() {
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } }); }
  catch (e) { alert("Không mở được micro: " + e.message + "\n(Trình duyệt chỉ cho dùng micro trên https hoặc localhost.)"); return; }
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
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
  $("clock").textContent = "🕒 Trong nhà: " + d.toLocaleString("vi-VN", { weekday: "long", day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
  if (data.backends.length > 1) {
    $("backendWrap").hidden = false;
    $("backend").innerHTML = data.backends.map((b) => `<option>${esc(b)}</option>`).join("");
  }
  if (data.mode === "replay") {
    $("replayBanner").hidden = false;
    $("textInput").disabled = true; $("sendBtn").disabled = true;
    $("textInput").placeholder = "Chọn một câu mẫu ở trên";
    $("micBtn").disabled = true; $("micBtn").title = "Chế độ xem lại: micro tắt khi GPU không chạy";
    setExamples(data.examples || []);
  } else if (!data.asr) { $("micBtn").disabled = true; $("micBtn").title = "Máy chủ chưa bật ASR, hãy gõ yêu cầu"; }
  renderTiles();
}

function setExamples(texts) {
  $("examples").innerHTML = texts.map((e) => `<button class="chip" type="button">${esc(e)}</button>`).join("");
}

async function boot() {
  setExamples(EXAMPLES);
  $("examples").addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) ask({ text: b.textContent }); });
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
  const r = await fetch("/api/info");
  const data = await r.json();
  applyInfo(data);
  for (const t of data.history || []) { bubble("user", t.text); bubble("bot", t.reply); }
}
boot();
