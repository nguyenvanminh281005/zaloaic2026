import * as THREE from "/static/vendor/three.module.min.js?v=20261206i";
import { OrbitControls } from "/static/vendor/OrbitControls.js?v=20261206i";

const FLOOR2_Y = 3.2;

const ROOMS = {
  living:   { x: -2.0, y: 0,        z:  0.4, label: "Phòng khách",     suggest: "smart_home" },
  kitchen:  { x:  3.0, y: 0,        z:  0.2, label: "Bếp",             suggest: "food_delivery" },
  porch:    { x: -2.0, y: 0,        z:  4.3, label: "Cổng & An ninh",  suggest: "home_security" },
  bedroom:  { x: -2.4, y: FLOOR2_Y, z:  0.2, label: "Phòng ngủ",       suggest: "alarm" },
  office:   { x:  1.4, y: FLOOR2_Y, z: -1.6, label: "Phòng làm việc",  suggest: "calendar" },
  bedroom2: { x:  1.4, y: FLOOR2_Y, z:  1.8, label: "Phòng ngủ nhỏ",   suggest: "medication" },
};

const WANDER_POINTS = [
  { x: -2.7, y: 0,        z:  1.5, room: "Phòng khách" },
  { x: -0.5, y: 0,        z: -1.4, room: "Phòng khách" },
  { x:  2.3, y: 0,        z:  1.6, room: "Bếp" },
  { x:  3.2, y: 0,        z: -1.6, room: "Bếp" },
  { x: -1.6, y: 0,        z:  4.2, room: "Sân hoa anh đào" },
  { x: -2.4, y: FLOOR2_Y, z:  1.4, room: "Phòng ngủ" },
  { x:  1.4, y: FLOOR2_Y, z: -1.2, room: "Phòng làm việc" },
  { x:  1.5, y: FLOOR2_Y, z:  1.8, room: "Phòng ngủ nhỏ" },
  { x:  4.0, y: FLOOR2_Y, z:  0.0, room: "Hành lang tầng 2" },
];

const STAIR_BOTTOM = { x: 4.1, y: 0, z: 2.95 };
const STAIR_TOP    = { x: 4.1, y: FLOOR2_Y, z: -2.25 };

// Exact top surface Y of each stair step (step i = 0..9 at z = 2.4 - i*0.46, top = 0.23 + i*0.31)
function stairStepY(z) {
  let bestY = null;
  let bestD = Infinity;
  for (let i = 0; i < 10; i++) {
    const sz = 2.4 - i * 0.46;
    const d = Math.abs(z - sz);
    if (d <= 0.25 && d < bestD) {
      bestD = d;
      bestY = 0.23 + i * 0.31;
    }
  }
  return bestY;
}

const CAM_PRESETS = {
  overview: { pos: [10.6, 9.6, 12.4], target: [0.0, 1.8, 0.2] },
  floor1:   { pos: [0.2, 7.2, 10.6],  target: [0.0, 0.6, 0.4] },
  floor2:   { pos: [0.2, 10.6, 10.2], target: [0.0, 3.6, 0.2] },
};

const canvas = document.getElementById("scene3d");
const container = document.getElementById("home3d");

let renderer, scene, camera, controls;
let botGroup, botBodyGroup, botHead, botAntennaOrb, botLeftArm, botRightArm, botLeftLeg, botRightLeg, botRing;
let botFaceCtx, botFaceTex, botJetL, botJetR, botRemote, botBeam;
let vacuumGroup, vacuumLed;
let tvScreen, tvCtx, tvTex, tvStream = null, tvThumbImg = null, tvThumbId = "";
let musicSpeaker;
let securityBeacon, securityMat;

const switchesMap = new Map(); // roomKey -> { lever, on }

const lightsMap = new Map();
const fansMap   = new Map();
const acMap     = new Map();
const clickableMeshes = [];
const pulses    = [];
const particles = []; // floating anime notes / sparkles / snowflakes
const clouds    = [];

let currentState = {};
let camMode = "overview";
let camLerpTarget = null;
let lastFaceKey = "";

const bot = {
  pos: new THREE.Vector3(-1.8, 0, 1.2),
  rotY: 0,
  queue: [],
  mode: "wander", // wander | thinking | acting | reply
  speed: 2.1,
  waitTimer: 1.0,
  walkCycle: 0,
  hopTime: 0,
  spinTime: 0,
  blinkTimer: 2.5,
  isBlinking: false,
  roomLabel: "Phòng khách",
  gesture: "none", // none | switch | remote | type | tap
  gestureTimer: 0,
  faceTarget: null, // {x, y, z} to look at while acting
};

const vac = {
  pos: new THREE.Vector3(-4.2, 0.08, -2.8),
  dock: new THREE.Vector3(-4.2, 0.08, -2.8),
  target: new THREE.Vector3(-4.2, 0.08, -2.8),
  cleaning: false,
  rooms: [],
  wait: 0,
};

function setHudStatus(mode, text) {
  const pill = document.getElementById("botStatus");
  const txt = document.getElementById("botStatusText");
  if (!pill || !txt) return;
  pill.className = "bot-pill" + (mode === "acting" ? " acting" : mode === "thinking" ? " thinking" : "");
  txt.textContent = text;
}

let toastTimer = null;
function showToast(text) {
  const el = document.getElementById("hudToast");
  if (!el) return;
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 3200);
}

// ---------- Procedural Textures ----------
function makeCheckerTexture(c1, c2, tiles = 8) {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const ctx = c.getContext("2d");
  const s = 128 / tiles;
  for (let y = 0; y < tiles; y++) {
    for (let x = 0; x < tiles; x++) {
      ctx.fillStyle = (x + y) % 2 === 0 ? c1 : c2;
      ctx.fillRect(x * s, y * s, s, s);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeWoodTexture(base, stripe) {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const ctx = c.getContext("2d");
  ctx.fillStyle = base;
  ctx.fillRect(0, 0, 128, 128);
  ctx.fillStyle = stripe;
  for (let y = 0; y < 128; y += 16) {
    ctx.fillRect(0, y, 128, 2);
    ctx.fillRect(((y * 3) % 96) + 12, y, 2, 16);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeEmojiSprite(emoji, scale = 0.45) {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const ctx = c.getContext("2d");
  ctx.font = "44px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(emoji, 32, 34);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true });
  const sp = new THREE.Sprite(mat);
  sp.scale.set(scale, scale, 1);
  return sp;
}

function spawnParticle(emoji, x, y, z, vy = 0.9, life = 1.4, scale = 0.42) {
  const sp = makeEmojiSprite(emoji, scale);
  sp.position.set(x, y, z);
  scene.add(sp);
  particles.push({ sp, vx: (Math.random() - 0.5) * 0.4, vy, vz: (Math.random() - 0.5) * 0.4, age: 0, life });
}

// ---------- Anime Bot Face ----------
function drawBotFace(expr, blink = false) {
  const key = expr + (blink ? "_b" : "");
  if (key === lastFaceKey || !botFaceCtx) return;
  lastFaceKey = key;
  const ctx = botFaceCtx;
  ctx.fillStyle = "#161b2e";
  ctx.fillRect(0, 0, 128, 64);

  // Cute rosy cheeks
  ctx.fillStyle = expr === "happy" || expr === "act" ? "rgba(251, 113, 133, 0.55)" : "rgba(251, 113, 133, 0.35)";
  ctx.beginPath(); ctx.ellipse(22, 46, 10, 5, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(106, 46, 10, 5, 0, 0, Math.PI * 2); ctx.fill();

  ctx.strokeStyle = expr === "act" ? "#fde047" : expr === "think" ? "#a5b4fc" : "#5eead4";
  ctx.fillStyle = ctx.strokeStyle;
  ctx.lineWidth = 5;
  ctx.lineCap = "round";

  if (blink) {
    ctx.beginPath(); ctx.moveTo(26, 28); ctx.lineTo(46, 28); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(82, 28); ctx.lineTo(102, 28); ctx.stroke();
  } else if (expr === "happy") {
    // ^  ^ eyes
    ctx.beginPath(); ctx.moveTo(26, 33); ctx.lineTo(36, 21); ctx.lineTo(46, 33); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(82, 33); ctx.lineTo(92, 21); ctx.lineTo(102, 33); ctx.stroke();
  } else if (expr === "act") {
    // >  < mischievous/determined eyes
    ctx.beginPath(); ctx.moveTo(26, 20); ctx.lineTo(44, 28); ctx.lineTo(26, 36); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(102, 20); ctx.lineTo(84, 28); ctx.lineTo(102, 36); ctx.stroke();
  } else if (expr === "think") {
    // o  o + ?
    ctx.beginPath(); ctx.arc(36, 28, 9, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(92, 28, 9, 0, Math.PI * 2); ctx.stroke();
  } else {
    // Big sparkling anime eyes
    for (const ex of [36, 92]) {
      ctx.beginPath(); ctx.ellipse(ex, 28, 9, 12, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath(); ctx.arc(ex - 3, 23, 3.5, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(ex + 3, 33, 1.8, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = ctx.strokeStyle;
    }
  }

  // Cute cat/anime mouth
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  if (expr === "happy" || expr === "act") {
    ctx.arc(64, 42, 8, 0.1, Math.PI - 0.1);
  } else if (expr === "think") {
    ctx.arc(64, 46, 4, 0, Math.PI * 2);
  } else {
    ctx.arc(58, 43, 5, 0.1, Math.PI - 0.1);
    ctx.arc(70, 43, 5, 0.1, Math.PI - 0.1);
  }
  ctx.stroke();
  botFaceTex.needsUpdate = true;
}

// ---------- Geometry Helpers ----------
function box(w, h, d, color, opts = {}) {
  const mat = new THREE.MeshStandardMaterial({
    color,
    map: opts.map ?? null,
    roughness: opts.roughness ?? 0.6,
    metalness: opts.metalness ?? 0.05,
    transparent: opts.transparent ?? false,
    opacity: opts.opacity ?? 1,
    emissive: opts.emissive ?? 0x000000,
    emissiveIntensity: opts.emissiveIntensity ?? 0,
    flatShading: opts.flat ?? false,
  });
  return new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
}

function cyl(rt, rb, h, seg, color, opts = {}) {
  const mat = new THREE.MeshStandardMaterial({
    color,
    roughness: opts.roughness ?? 0.45,
    metalness: opts.metalness ?? 0.12,
    emissive: opts.emissive ?? 0x000000,
    emissiveIntensity: opts.emissiveIntensity ?? 0,
  });
  return new THREE.Mesh(new THREE.CylinderGeometry(rt, rb, h, seg), mat);
}

function addTree(x, z, crownColor = 0xf9a8d4) {
  const grp = new THREE.Group();
  grp.position.set(x, 0, z);
  const trunk = cyl(0.11, 0.16, 0.9, 7, 0x92400e);
  trunk.position.y = 0.45;
  grp.add(trunk);
  const c1 = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.62, 0),
    new THREE.MeshStandardMaterial({ color: crownColor, flatShading: true, roughness: 0.7 })
  );
  c1.position.y = 1.15;
  grp.add(c1);
  const c2 = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.42, 0),
    new THREE.MeshStandardMaterial({ color: crownColor, flatShading: true, roughness: 0.7 })
  );
  c2.position.set(0.28, 1.45, 0.15);
  grp.add(c2);
  scene.add(grp);
}

function addPlant(x, y, z, potColor = 0xfb7185) {
  const grp = new THREE.Group();
  grp.position.set(x, y, z);
  const pot = cyl(0.18, 0.13, 0.28, 8, potColor);
  pot.position.y = 0.14;
  grp.add(pot);
  const leafMat = new THREE.MeshStandardMaterial({ color: 0x34d399, flatShading: true, roughness: 0.6 });
  for (let i = 0; i < 3; i++) {
    const lf = new THREE.Mesh(new THREE.DodecahedronGeometry(0.18, 0), leafMat);
    lf.position.set(Math.cos(i * 2.1) * 0.1, 0.36 + i * 0.04, Math.sin(i * 2.1) * 0.1);
    grp.add(lf);
  }
  scene.add(grp);
}

function addRoomPad(roomKey, x, y, z, w, d, color, map = null) {
  const pad = box(w, 0.16, d, color, { map, roughness: 0.75 });
  pad.position.set(x, y - 0.08, z);
  scene.add(pad);
  clickableMeshes.push({ mesh: pad, roomKey });
  return pad;
}

function buildHouse() {
  // Colorful low-poly grass island base
  const island = box(14.2, 0.35, 11.8, 0x86efac, { roughness: 0.85 });
  island.position.set(0, -0.32, 0.6);
  scene.add(island);
  const earth = box(14.0, 0.4, 11.6, 0xd6b48c, { roughness: 0.9 });
  earth.position.set(0, -0.68, 0.6);
  scene.add(earth);

  // Cute Sakura & Mint low-poly trees around the house
  addTree(-6.1,  3.2, 0xf9a8d4); // sakura pink
  addTree(-6.0, -2.5, 0x4ade80); // mint green
  addTree( 6.1,  2.8, 0xfbcfe8); // light sakura
  addTree( 6.0, -2.8, 0x6ee7b7); // pastel green

  // Fluffy low-poly clouds
  for (const [cx, cy, cz] of [[-5.5, 7.6, -4.5], [4.5, 8.2, -5.0], [0.5, 8.8, -6.2]]) {
    const cl = new THREE.Group();
    const cMat = new THREE.MeshStandardMaterial({ color: 0xffffff, flatShading: true, roughness: 0.8 });
    for (let i = 0; i < 3; i++) {
      const puff = new THREE.Mesh(new THREE.IcosahedronGeometry(0.55 - i * 0.08, 0), cMat);
      puff.position.set((i - 1) * 0.55, i === 1 ? 0.18 : 0, 0);
      cl.add(puff);
    }
    cl.position.set(cx, cy, cz);
    scene.add(cl);
    clouds.push({ grp: cl, baseX: cx, speed: 0.18 + Math.random() * 0.12 });
  }

  // Floor 1 Pads
  const woodTex = makeWoodTexture("#fde6ba", "#f6cf8e");
  const tileTex = makeCheckerTexture("#ffffff", "#ccfbf1", 6);
  addRoomPad("living",  -2.0, 0,  0.0, 6.0, 7.0, 0xffffff, woodTex);
  addRoomPad("kitchen",  3.0, 0,  0.0, 4.0, 7.0, 0xffffff, tileTex);
  addRoomPad("porch",   -2.0, 0,  4.2, 5.6, 1.5, 0xfde2e4);

  // Stepping stones
  for (let i = 0; i < 3; i++) {
    const st = cyl(0.32, 0.35, 0.08, 7, 0xfef3c7);
    st.position.set(-2.0 + (i % 2 === 0 ? -0.3 : 0.3), -0.11, 5.2 + i * 0.75);
    scene.add(st);
  }

  // Pastel Walls
  const wallColor = 0xfffbf5;
  const backWall1 = box(10.1, 3.1, 0.18, wallColor);
  backWall1.position.set(0, 1.55, -3.5);
  scene.add(backWall1);
  const leftWall1 = box(0.18, 3.1, 7.1, 0xfef3c7);
  leftWall1.position.set(-5.0, 1.55, 0);
  scene.add(leftWall1);
  const div1 = box(0.14, 3.0, 2.3, 0xe0f2fe);
  div1.position.set(1.0, 1.5, -2.35);
  scene.add(div1);

  // Window on Floor 1 kitchen back wall
  const win1 = box(1.5, 1.1, 0.22, 0xbae6fd, { emissive: 0x7dd3fc, emissiveIntensity: 0.35 });
  win1.position.set(2.5, 1.85, -3.5);
  scene.add(win1);

  // Pastel Stairs + Handrail
  for (let i = 0; i < 10; i++) {
    const step = box(1.2, 0.14, 0.48, i % 2 === 0 ? 0xfda4af : 0xfecdd3);
    step.position.set(4.1, 0.16 + i * 0.31, 2.4 - i * 0.46);
    scene.add(step);
  }

  // Floor 2 Pads
  addRoomPad("bedroom",  -2.4, FLOOR2_Y,  0.0, 5.2, 7.0, 0xf5d0fe); // soft lavender-pink
  addRoomPad("office",    1.6, FLOOR2_Y, -1.7, 2.8, 3.6, 0xdbeafe); // pastel sky
  addRoomPad("bedroom2",  1.6, FLOOR2_Y,  1.8, 2.8, 3.4, 0xfef9c3); // pastel butter
  const landing = box(1.8, 0.16, 2.2, 0xe0e7ff);
  landing.position.set(4.1, FLOOR2_Y - 0.08, -2.4);
  scene.add(landing);

  // Floor 2 Walls
  const backWall2 = box(10.1, 2.6, 0.18, 0xfffbf5);
  backWall2.position.set(0, FLOOR2_Y + 1.3, -3.5);
  scene.add(backWall2);
  const leftWall2 = box(0.18, 2.6, 7.1, 0xfce7f3);
  leftWall2.position.set(-5.0, FLOOR2_Y + 1.3, 0);
  scene.add(leftWall2);
  const div2WallMat = { transparent: true, opacity: 0.72 };
  // Floor 2 divider at x = 0.2 with two real doorways at z = -1.7 (office) and z = +1.7 (bedroom2)
  const d2a = box(0.12, 2.4, 1.25, 0xf1f5f9, div2WallMat); d2a.position.set(0.2, FLOOR2_Y + 1.2, -2.875); scene.add(d2a);
  const d2b = box(0.12, 2.4, 2.3,  0xf1f5f9, div2WallMat); d2b.position.set(0.2, FLOOR2_Y + 1.2,  0.0);   scene.add(d2b);
  const d2c = box(0.12, 2.4, 1.25, 0xf1f5f9, div2WallMat); d2c.position.set(0.2, FLOOR2_Y + 1.2,  2.875); scene.add(d2c);
  // Doorway lintels & pastel frames at z = -1.7 and z = +1.7
  for (const dz of [-1.7, 1.7]) {
    const lintel = box(0.14, 0.35, 1.1, 0xf1f5f9, div2WallMat);
    lintel.position.set(0.2, FLOOR2_Y + 2.225, dz);
    scene.add(lintel);
    const frameTop = box(0.18, 0.08, 1.16, 0xfda4af);
    frameTop.position.set(0.2, FLOOR2_Y + 2.04, dz);
    scene.add(frameTop);
    for (const side of [-0.55, 0.55]) {
      const post = box(0.18, 2.04, 0.08, 0xfda4af);
      post.position.set(0.2, FLOOR2_Y + 1.02, dz + side);
      scene.add(post);
    }
  }

  // Glass railing
  const rail = box(8.0, 0.55, 0.06, 0x7dd3fc, { transparent: true, opacity: 0.38 });
  rail.position.set(-1.0, FLOOR2_Y + 0.28, 3.48);
  scene.add(rail);

  // ---------- Cute Colorful Furniture ----------
  // Living room
  const rug = cyl(1.6, 1.6, 0.03, 24, 0x5eead4);
  rug.position.set(-2.2, 0.015, 0.3);
  scene.add(rug);

  const sofaBase = box(2.3, 0.42, 0.95, 0xfb7185); // coral sofa!
  sofaBase.position.set(-2.2, 0.21, -0.6);
  scene.add(sofaBase);
  const sofaBack = box(2.3, 0.55, 0.24, 0xf43f5e);
  sofaBack.position.set(-2.2, 0.55, -0.98);
  scene.add(sofaBack);
  // Cushions
  const cush1 = box(0.4, 0.28, 0.28, 0xfde047); cush1.position.set(-2.9, 0.52, -0.65); cush1.rotation.z = 0.15; scene.add(cush1);
  const cush2 = box(0.4, 0.28, 0.28, 0x67e8f9); cush2.position.set(-1.5, 0.52, -0.65); cush2.rotation.z = -0.15; scene.add(cush2);

  const coffeeTable = box(1.2, 0.32, 0.65, 0xfbbf24);
  coffeeTable.position.set(-2.2, 0.16, 0.45);
  scene.add(coffeeTable);

  addPlant(-4.3, 0, 2.6, 0xf472b6);

  // TV & Smart Speaker
  const tvStand = box(1.85, 0.45, 0.48, 0xfdba74);
  tvStand.position.set(-2.2, 0.225, -3.1);
  scene.add(tvStand);
  const tvFrame = box(1.55, 0.9, 0.08, 0x1e293b);
  tvFrame.position.set(-2.2, 1.0, -3.15);
  scene.add(tvFrame);
  const tc = document.createElement("canvas");
  tc.width = 256; tc.height = 144;
  tvCtx = tc.getContext("2d");
  tvTex = new THREE.CanvasTexture(tc);
  tvTex.colorSpace = THREE.SRGBColorSpace;
  tvScreen = new THREE.Mesh(
    new THREE.BoxGeometry(1.42, 0.78, 0.03),
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: tvTex,
      emissive: 0xffffff,
      emissiveMap: tvTex,
      emissiveIntensity: 0,
      roughness: 0.2,
    })
  );
  tvScreen.position.set(-2.2, 1.0, -3.1);
  scene.add(tvScreen);

  musicSpeaker = cyl(0.15, 0.17, 0.3, 14, 0x14b8a6, { emissive: 0x2dd4bf, emissiveIntensity: 0 });
  musicSpeaker.position.set(-1.05, 0.6, -3.05);
  scene.add(musicSpeaker);

  // Kitchen: colorful counter, fridge, dining
  const counter = box(2.3, 0.88, 0.75, 0xfef08a);
  counter.position.set(2.3, 0.44, -3.0);
  scene.add(counter);
  const counterTop = box(2.36, 0.07, 0.8, 0xffffff);
  counterTop.position.set(2.3, 0.91, -3.0);
  scene.add(counterTop);
  const fridge = box(0.8, 1.85, 0.8, 0x7dd3fc);
  fridge.position.set(4.1, 0.925, -2.95);
  scene.add(fridge);

  const dining = cyl(0.72, 0.72, 0.08, 16, 0xfdba74);
  dining.position.set(2.4, 0.68, 0.4);
  scene.add(dining);
  const legD = cyl(0.09, 0.14, 0.68, 8, 0xffffff);
  legD.position.set(2.4, 0.34, 0.4);
  scene.add(legD);

  // Floor 2 Bedroom: cute pastel bed
  const bedFrame = box(1.9, 0.34, 2.3, 0xf9a8d4);
  bedFrame.position.set(-3.4, FLOOR2_Y + 0.17, -1.6);
  scene.add(bedFrame);
  const mattress = box(1.76, 0.2, 2.15, 0xffffff);
  mattress.position.set(-3.4, FLOOR2_Y + 0.42, -1.6);
  scene.add(mattress);
  const blanket = box(1.78, 0.22, 1.35, 0x38bdf8);
  blanket.position.set(-3.4, FLOOR2_Y + 0.43, -1.2);
  scene.add(blanket);
  const pillow = box(1.1, 0.14, 0.4, 0xfef08a);
  pillow.position.set(-3.4, FLOOR2_Y + 0.56, -2.4);
  scene.add(pillow);

  // Floor 2 Office: desk + glowing monitor + plant
  const desk = box(1.7, 0.74, 0.8, 0xfef3c7);
  desk.position.set(1.5, FLOOR2_Y + 0.37, -2.85);
  scene.add(desk);
  const monitor = box(0.92, 0.54, 0.05, 0x1e293b, { emissive: 0x818cf8, emissiveIntensity: 0.45 });
  monitor.position.set(1.5, FLOOR2_Y + 1.06, -2.95);
  scene.add(monitor);
  addPlant(2.15, FLOOR2_Y + 0.74, -2.85, 0x38bdf8);

  // Floor 2 Bedroom 2
  const bed2 = box(1.15, 0.36, 1.9, 0xa78bfa);
  bed2.position.set(1.6, FLOOR2_Y + 0.18, 2.1);
  scene.add(bed2);
  const mat2 = box(1.06, 0.18, 1.78, 0xfef9c3);
  mat2.position.set(1.6, FLOOR2_Y + 0.43, 2.1);
  scene.add(mat2);

  // Security lantern
  const secPost = cyl(0.08, 0.1, 1.0, 10, 0x475569);
  secPost.position.set(-4.4, 0.5, 4.1);
  scene.add(secPost);
  securityMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, emissive: 0x000000, emissiveIntensity: 0 });
  securityBeacon = new THREE.Mesh(new THREE.OctahedronGeometry(0.18, 0), securityMat);
  securityBeacon.position.set(-4.4, 1.12, 4.1);
  scene.add(securityBeacon);

  // Smart Devices
  createLight("light_living",   -2.2, 2.75,  0.2, "phòng khách");
  createLight("light_kitchen",   2.4, 2.75, -0.3, "bếp");
  createLight("light_bedroom",  -2.6, FLOOR2_Y + 2.35, -0.2, "phòng ngủ");
  createLight("light_office",    1.5, FLOOR2_Y + 2.35, -1.6, "phòng làm việc");
  createLight("light_bedroom2",  1.5, FLOOR2_Y + 2.35,  1.8, "phòng ngủ nhỏ");

  createFan("fan_living", -2.2, 2.88, -1.4);
  createFan("fan_office",  1.5, FLOOR2_Y + 2.45, -0.5);

  createAC("ac_living",  -4.82, 2.45,  0.2, true);
  createAC("ac_bedroom", -4.82, FLOOR2_Y + 2.1, -1.5, true);

  // Wall light switches for the bot to physically press!
  createSwitch("living",   -4.88, 1.05,  1.5, true);
  createSwitch("kitchen",   2.0,  1.05, -3.38, false);
  createSwitch("bedroom",  -4.88, FLOOR2_Y + 1.0, 1.2, true);
  createSwitch("office",    0.6,  FLOOR2_Y + 1.0, -3.38, false);
  createSwitch("bedroom2",  0.32, FLOOR2_Y + 1.0, 1.8, true);

  // Cute Robot Vacuum
  const dock = box(0.55, 0.12, 0.25, 0x334155);
  dock.position.set(-4.2, 0.06, -3.25);
  scene.add(dock);

  vacuumGroup = new THREE.Group();
  vacuumGroup.add(cyl(0.32, 0.34, 0.11, 18, 0xf43f5e));
  vacuumGroup.add(cyl(0.24, 0.24, 0.12, 18, 0xffffff));
  vacuumLed = new THREE.Mesh(
    new THREE.SphereGeometry(0.055, 10, 10),
    new THREE.MeshStandardMaterial({ color: 0x22c55e, emissive: 0x22c55e, emissiveIntensity: 0.9 })
  );
  vacuumLed.position.set(0, 0.09, 0.12);
  vacuumGroup.add(vacuumLed);
  vacuumGroup.position.copy(vac.pos);
  scene.add(vacuumGroup);
}

function createLight(id, x, y, z, room) {
  const cord = cyl(0.02, 0.02, 0.28, 6, 0x64748b);
  cord.position.set(x, y + 0.16, z);
  scene.add(cord);

  const bulbMat = new THREE.MeshStandardMaterial({
    color: 0xfef08a,
    emissive: 0xf59e0b,
    emissiveIntensity: 0,
    roughness: 0.2,
  });
  const bulb = new THREE.Mesh(new THREE.IcosahedronGeometry(0.19, 1), bulbMat);
  bulb.position.set(x, y, z);
  scene.add(bulb);

  const haloMat = new THREE.MeshBasicMaterial({ color: 0xfde68a, transparent: true, opacity: 0, depthWrite: false });
  const halo = new THREE.Mesh(new THREE.SphereGeometry(0.6, 12, 12), haloMat);
  halo.position.set(x, y, z);
  scene.add(halo);

  lightsMap.set(id, { bulbMat, haloMat, room });
}

function createSwitch(roomKey, x, y, z, onLeftWall) {
  const grp = new THREE.Group();
  grp.position.set(x, y, z);
  if (onLeftWall) grp.rotation.y = Math.PI / 2;
  grp.add(box(0.22, 0.3, 0.05, 0xffffff));
  const lever = box(0.08, 0.14, 0.06, 0xf59e0b);
  lever.position.z = 0.03;
  lever.rotation.x = 0.35;
  grp.add(lever);
  scene.add(grp);
  switchesMap.set(roomKey, { lever, x, y, z, onLeftWall });
}

function createFan(id, x, y, z) {
  const grp = new THREE.Group();
  grp.position.set(x, y, z);
  grp.add(cyl(0.12, 0.12, 0.12, 10, 0x38bdf8));
  const blades = new THREE.Group();
  const colors = [0xf472b6, 0x38bdf8, 0xfacc15];
  for (let i = 0; i < 3; i++) {
    const b = box(0.75, 0.02, 0.15, colors[i]);
    b.position.x = 0.42;
    const arm = new THREE.Group();
    arm.rotation.y = (i * Math.PI * 2) / 3;
    arm.add(b);
    blades.add(arm);
  }
  grp.add(blades);
  scene.add(grp);
  fansMap.set(id, { blades, on: false, speed: 2 });
}

function createAC(id, x, y, z, onLeftWall) {
  const grp = new THREE.Group();
  grp.position.set(x, y, z);
  if (onLeftWall) grp.rotation.y = Math.PI / 2;
  grp.add(box(1.15, 0.34, 0.26, 0xffffff));
  const ledMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, emissive: 0x38bdf8, emissiveIntensity: 0 });
  const led = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.05, 0.04), ledMat);
  led.position.set(0.32, 0, 0.13);
  grp.add(led);
  const mist = new THREE.Mesh(
    new THREE.BoxGeometry(0.95, 0.25, 0.55),
    new THREE.MeshBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0 })
  );
  mist.position.set(0, -0.22, 0.35);
  grp.add(mist);
  scene.add(grp);
  acMap.set(id, { ledMat, mist, on: false, x, y, z });
}

function buildBot() {
  botGroup = new THREE.Group();
  botBodyGroup = new THREE.Group();
  botGroup.add(botBodyGroup);

  botRing = new THREE.Mesh(
    new THREE.RingGeometry(0.36, 0.46, 28),
    new THREE.MeshBasicMaterial({ color: 0x14b8a6, side: THREE.DoubleSide, transparent: true, opacity: 0.6 })
  );
  botRing.rotation.x = -Math.PI / 2;
  botRing.position.y = 0.02;
  botGroup.add(botRing);

  // Chibi legs
  botLeftLeg = cyl(0.085, 0.075, 0.28, 10, 0x38bdf8);
  botLeftLeg.position.set(-0.11, 0.14, 0);
  botBodyGroup.add(botLeftLeg);

  botRightLeg = cyl(0.085, 0.075, 0.28, 10, 0x38bdf8);
  botRightLeg.position.set(0.11, 0.14, 0);
  botBodyGroup.add(botRightLeg);

  // Chibi rounded torso
  const torso = cyl(0.22, 0.18, 0.38, 14, 0x14b8a6, { roughness: 0.3 });
  torso.position.y = 0.45;
  botBodyGroup.add(torso);

  // Cute backpack + turbo thrusters
  const pack = box(0.26, 0.24, 0.14, 0xfb7185);
  pack.position.set(0, 0.46, -0.2);
  botBodyGroup.add(pack);
  botJetL = new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.18, 8), new THREE.MeshBasicMaterial({ color: 0xfde047, transparent: true, opacity: 0 }));
  botJetL.rotation.x = Math.PI;
  botJetL.position.set(-0.07, 0.28, -0.22);
  botBodyGroup.add(botJetL);
  botJetR = new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.18, 8), new THREE.MeshBasicMaterial({ color: 0xfde047, transparent: true, opacity: 0 }));
  botJetR.rotation.x = Math.PI;
  botJetR.position.set(0.07, 0.28, -0.22);
  botBodyGroup.add(botJetR);

  // Chibi arms
  botLeftArm = cyl(0.065, 0.055, 0.3, 10, 0xffffff);
  botLeftArm.position.set(-0.27, 0.46, 0);
  botBodyGroup.add(botLeftArm);

  botRightArm = cyl(0.065, 0.055, 0.3, 10, 0xffffff);
  botRightArm.position.set(0.27, 0.46, 0);
  botBodyGroup.add(botRightArm);

  // Cute mini remote held in right hand (visible when aiming at TV / AC)
  botRemote = box(0.07, 0.04, 0.16, 0x1e293b, { emissive: 0x38bdf8, emissiveIntensity: 0.5 });
  botRemote.position.set(0, -0.15, 0.09);
  botRemote.visible = false;
  botRightArm.add(botRemote);

  botBeam = new THREE.Mesh(
    new THREE.CylinderGeometry(0.015, 0.06, 1.4, 8),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.65 })
  );
  botBeam.rotation.x = Math.PI / 2;
  botBeam.position.set(0, -0.15, 0.85);
  botBeam.visible = false;
  botRightArm.add(botBeam);

  // Big cute anime head!
  botHead = new THREE.Group();
  botHead.position.y = 0.86;
  botHead.add(box(0.46, 0.36, 0.38, 0xffffff, { roughness: 0.22 }));

  // Cat/mecha ears!
  for (const sx of [-1, 1]) {
    const ear = new THREE.Mesh(
      new THREE.ConeGeometry(0.085, 0.16, 4),
      new THREE.MeshStandardMaterial({ color: 0xfb7185, flatShading: true })
    );
    ear.position.set(sx * 0.16, 0.24, 0);
    ear.rotation.z = -sx * 0.25;
    botHead.add(ear);
  }

  // Dynamic anime face canvas
  const fc = document.createElement("canvas");
  fc.width = 128; fc.height = 64;
  botFaceCtx = fc.getContext("2d");
  botFaceTex = new THREE.CanvasTexture(fc);
  botFaceTex.colorSpace = THREE.SRGBColorSpace;
  const visor = new THREE.Mesh(
    new THREE.PlaneGeometry(0.36, 0.2),
    new THREE.MeshBasicMaterial({ map: botFaceTex })
  );
  visor.position.set(0, 0.0, 0.195);
  botHead.add(visor);
  drawBotFace("idle", false);

  // Antenna
  const ant = cyl(0.018, 0.018, 0.14, 8, 0x94a3b8);
  ant.position.y = 0.25;
  botHead.add(ant);
  botAntennaOrb = new THREE.Mesh(
    new THREE.SphereGeometry(0.06, 10, 10),
    new THREE.MeshStandardMaterial({ color: 0x2dd4bf, emissive: 0x2dd4bf, emissiveIntensity: 0.9 })
  );
  botAntennaOrb.position.y = 0.34;
  botHead.add(botAntennaOrb);

  botBodyGroup.add(botHead);
  botGroup.position.copy(bot.pos);
  scene.add(botGroup);
}

function spawnPulse(x, y, z, color = 0xf59e0b) {
  const ring = new THREE.Mesh(
    new THREE.RingGeometry(0.15, 0.28, 28),
    new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
  );
  ring.rotation.x = -Math.PI / 2;
  ring.position.set(x, y + 0.05, z);
  scene.add(ring);
  pulses.push({ mesh: ring, age: 0 });
}

function routeSameFloor(from, to, floorY, out) {
  if (floorY > 1.5) {
    // Floor 2: divider wall at x = 0.2 has doorways at z = -1.7 and z = +1.7
    const crossWall = (from.x < 0.2 && to.x > 0.2) || (from.x > 0.2 && to.x < 0.2);
    if (crossWall) {
      const doorZ = Math.abs(from.z - 1.7) + Math.abs(to.z - 1.7) < Math.abs(from.z + 1.7) + Math.abs(to.z + 1.7) ? 1.7 : -1.7;
      out.push({ x: from.x < 0.2 ? -0.35 : 0.75, y: FLOOR2_Y, z: doorZ });
      out.push({ x: from.x < 0.2 ?  0.75 : -0.35, y: FLOOR2_Y, z: doorZ });
    }
  } else {
    // Floor 1: partial divider at x = 1.0, z in [-3.5, -1.2] -> route through archway at z >= -0.8
    const crossDiv1 = ((from.x < 1.0 && to.x > 1.0) || (from.x > 1.0 && to.x < 1.0)) && (from.z < -1.0 || to.z < -1.0);
    if (crossDiv1) {
      out.push({ x: from.x < 1.0 ? 0.4 : 1.6, y: 0, z: -0.7 });
      out.push({ x: from.x < 1.0 ? 1.6 : 0.4, y: 0, z: -0.7 });
    }
  }
}

function enqueueBotMove(target, onArriveRoom, actionLabel) {
  bot.queue = [];
  const onFloor2Now = bot.pos.y > 1.5;
  const targetFloor2 = target.y > 1.5;
  let cur = { x: bot.pos.x, y: onFloor2Now ? FLOOR2_Y : 0, z: bot.pos.z };

  if (onFloor2Now !== targetFloor2) {
    if (!onFloor2Now) {
      routeSameFloor(cur, STAIR_BOTTOM, 0, bot.queue);
      bot.queue.push({ ...STAIR_BOTTOM });
      for (let i = 0; i < 10; i++) {
        bot.queue.push({ x: 4.1, y: 0.23 + i * 0.31, z: 2.4 - i * 0.46, onStair: true });
      }
      bot.queue.push({ ...STAIR_TOP });
      cur = { ...STAIR_TOP };
      routeSameFloor(cur, target, FLOOR2_Y, bot.queue);
    } else {
      routeSameFloor(cur, STAIR_TOP, FLOOR2_Y, bot.queue);
      bot.queue.push({ ...STAIR_TOP });
      for (let i = 9; i >= 0; i--) {
        bot.queue.push({ x: 4.1, y: 0.23 + i * 0.31, z: 2.4 - i * 0.46, onStair: true });
      }
      bot.queue.push({ ...STAIR_BOTTOM });
      cur = { ...STAIR_BOTTOM };
      routeSameFloor(cur, target, 0, bot.queue);
    }
  } else {
    routeSameFloor(cur, target, targetFloor2 ? FLOOR2_Y : 0, bot.queue);
  }
  bot.queue.push({ x: target.x, y: target.y, z: target.z, room: onArriveRoom, actionLabel });
}

function pickNextWander() {
  const p = WANDER_POINTS[Math.floor(Math.random() * WANDER_POINTS.length)];
  bot.mode = "wander";
  bot.speed = 2.0;
  enqueueBotMove(p, p.room, "");
  setHudStatus("wander", `🤖 Bot đang tung tăng · ${p.room}`);
}

function mapToolToTarget(name, args = {}) {
  const app = (name || "").split(".")[0];
  const fn  = (name || "").split(".")[1] || "";
  const argStr = JSON.stringify(args).toLowerCase();

  if (app === "smart_home") {
    let rk = "living";
    if (argStr.includes("bếp") || argStr.includes("kitchen")) rk = "kitchen";
    else if (argStr.includes("ngủ nhỏ") || argStr.includes("bedroom2")) rk = "bedroom2";
    else if (argStr.includes("ngủ") || argStr.includes("bedroom")) rk = "bedroom";
    else if (argStr.includes("làm việc") || argStr.includes("office")) rk = "office";

    if (fn.includes("climate") || argStr.includes("điều hoà") || argStr.includes("ac_")) {
      const y = rk === "bedroom" ? FLOOR2_Y : 0;
      const z = rk === "bedroom" ? -1.5 : 0.2;
      return { x: -3.2, y, z, gesture: "remote", face: { x: -4.82, y: y + 2.2, z }, label: "Cầm điều khiển bật ĐH", room: ROOMS[rk].label };
    }
    const sw = switchesMap.get(rk);
    if (sw) {
      const standX = sw.onLeftWall ? sw.x + 0.55 : sw.x;
      const standZ = sw.onLeftWall ? sw.z : sw.z + 0.55;
      return { x: standX, y: ROOMS[rk].y, z: standZ, gesture: "switch", roomKey: rk, face: { x: sw.x, y: sw.y, z: sw.z }, label: `Bấm công tắc ${ROOMS[rk].label}`, room: ROOMS[rk].label };
    }
    return { ...ROOMS[rk], gesture: "switch", label: `Điều khiển ${ROOMS[rk].label}` };
  }
  if (app === "tv") return { x: -2.2, y: 0, z: 0.2, gesture: "remote", face: { x: -2.2, y: 1.0, z: -3.1 }, label: "Cầm điều khiển bấm TV", room: "Phòng khách" };
  if (app === "music") return { x: -1.05, y: 0, z: -2.4, gesture: "tap", face: { x: -1.05, y: 0.6, z: -3.05 }, label: "Chạm loa mở nhạc", room: "Phòng khách" };
  if (app === "robot_vacuum") return { x: -3.6, y: 0, z: -2.5, gesture: "tap", face: { x: -4.2, y: 0.1, z: -2.8 }, label: "Bấm nút Robot hút bụi", room: "Phòng khách" };
  if (app === "home_security") return { x: -3.8, y: 0, z: 4.1, gesture: "switch", face: { x: -4.4, y: 1.1, z: 4.1 }, label: "Bấm bảng An ninh", room: "Cổng" };
  if (app === "alarm" || app === "medication") return { x: -2.2, y: FLOOR2_Y, z: -1.4, gesture: "tap", face: { x: -3.4, y: FLOOR2_Y + 0.5, z: -1.6 }, label: app === "alarm" ? "Chỉnh đồng hồ báo thức" : "Kiểm tra hộp thuốc", room: "Phòng ngủ" };
  if (app === "food_delivery" || app === "shopping_list") return { x: 2.3, y: 0, z: -2.2, gesture: "tap", face: { x: 2.3, y: 0.9, z: -3.0 }, label: app === "food_delivery" ? "Đặt đồ ăn ở bếp" : "Ghi danh sách đi chợ", room: "Bếp" };
  return { x: 1.5, y: FLOOR2_Y, z: -2.1, gesture: "type", face: { x: 1.5, y: FLOOR2_Y + 1.0, z: -2.95 }, label: `Gõ máy tính (${app})`, room: "Phòng làm việc" };
}

function applyWorldState(state) {
  currentState = state || {};
  const sh = currentState.smart_home || {};
  let lightsOn = 0, acOn = 0;

  for (const d of sh.devices || []) {
    const s = d.state || {};
    if (d.type === "light" && lightsMap.has(d.id)) {
      const entry = lightsMap.get(d.id);
      const on = s.power === "on";
      const br = (s.brightness ?? 70) / 100;
      if (on) lightsOn++;
      entry.bulbMat.emissiveIntensity = on ? 0.65 + br * 1.1 : 0;
      entry.haloMat.opacity = on ? 0.14 + br * 0.24 : 0;
    } else if (d.type === "fan" && fansMap.has(d.id)) {
      const entry = fansMap.get(d.id);
      entry.on = s.power === "on";
      entry.speed = s.speed ?? 2;
    } else if (d.type === "climate" && acMap.has(d.id)) {
      const entry = acMap.get(d.id);
      const on = s.mode && s.mode !== "off";
      if (on) acOn++;
      entry.on = on;
      entry.ledMat.emissiveIntensity = on ? 1.1 : 0;
      entry.mist.material.opacity = on ? 0.22 : 0;
    }
  }

  const tv = currentState.tv || {};
  const tvOn = tv.power === "on";
  if (tvScreen) {
    tvScreen.material.emissiveIntensity = (tvStream || tvOn) ? 0.95 : 0;
    if (!tvStream && !tvOn && tvCtx) {
      tvCtx.fillStyle = "#1e293b";
      tvCtx.fillRect(0, 0, 256, 144);
      tvTex.needsUpdate = true;
    }
  }

  const playing = !!(currentState.music && currentState.music.now_playing);
  if (musicSpeaker) musicSpeaker.material.emissiveIntensity = playing ? 1.0 : 0;

  const sec = currentState.home_security || {};
  if (securityMat) {
    if (sec.mode === "away") { securityMat.color.setHex(0xf43f5e); securityMat.emissive.setHex(0xf43f5e); securityMat.emissiveIntensity = 0.9; }
    else if (sec.mode === "home") { securityMat.color.setHex(0x10b981); securityMat.emissive.setHex(0x10b981); securityMat.emissiveIntensity = 0.8; }
    else { securityMat.color.setHex(0x94a3b8); securityMat.emissiveIntensity = 0; }
  }

  const rv = currentState.robot_vacuum || {};
  vac.cleaning = rv.status === "cleaning";
  if (vac.cleaning && rv.current_job) {
    const rms = rv.current_job.rooms || rv.current_job.room_ids || [];
    vac.rooms = Array.isArray(rms) ? rms : [];
  } else if (!vac.cleaning) {
    vac.target.copy(vac.dock);
  }
  if (vacuumLed) {
    vacuumLed.material.color.setHex(vac.cleaning ? 0x38bdf8 : 0x22c55e);
    vacuumLed.material.emissive.setHex(vac.cleaning ? 0x38bdf8 : 0x22c55e);
  }

  const statsEl = document.getElementById("hudStats");
  if (statsEl) {
    const badges = [
      `<span class="hud-badge ${lightsOn ? "on" : ""}">💡 ${lightsOn} đèn</span>`,
      `<span class="hud-badge ${acOn ? "sec" : ""}">❄️ ${acOn} ĐH</span>`,
      `<span class="hud-badge ${tvOn ? "on" : ""}">📺 ${tvOn ? (tv.channel || "Bật") : "Tắt"}</span>`,
      `<span class="hud-badge ${vac.cleaning ? "sec" : ""}">🧹 ${vac.cleaning ? "Đang dọn" : "Dock"}</span>`,
      `<span class="hud-badge ${sec.mode && sec.mode !== "off" ? "sec" : ""}">🛡️ ${sec.mode === "away" ? "Vắng nhà" : sec.mode === "home" ? "Ở nhà" : "Tắt"}</span>`,
    ];
    if (playing) badges.push(`<span class="hud-badge on">🎵 Nhạc</span>`);
    statsEl.innerHTML = badges.join("");
  }
}

let lastTime = performance.now();
let noteTimer = 0;
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - lastTime) / 1000);
  lastTime = now;
  const t = now * 0.001;

  // Drift fluffy clouds
  for (const cl of clouds) {
    cl.grp.position.x = cl.baseX + Math.sin(t * cl.speed) * 1.2;
  }

  // Spin fans
  for (const f of fansMap.values()) {
    if (f.on) f.blades.rotation.y += dt * (4 + f.speed * 3);
  }

  // AC mist & occasional snowflake
  noteTimer += dt;
  if (noteTimer > 0.7) {
    noteTimer = 0;
    if (currentState.music?.now_playing) {
      spawnParticle(Math.random() > 0.5 ? "🎵" : "🎶", -1.05, 0.9, -3.05, 1.0, 1.3, 0.4);
    }
    for (const a of acMap.values()) {
      if (a.on && Math.random() > 0.4) spawnParticle("❄️", a.x + 0.4, a.y - 0.25, a.z, -0.35, 1.1, 0.32);
    }
  }

  if (tvScreen && tvCtx && (tvStream || currentState.tv?.power === "on")) {
    tvScreen.material.emissiveIntensity = 0.92;
    if (tvStream) {
      if (tvThumbImg && tvThumbImg.complete && tvThumbImg.naturalWidth > 0) {
        tvCtx.drawImage(tvThumbImg, 0, 0, 256, 144);
      } else {
        const g = tvCtx.createLinearGradient(0, 0, 256, 144);
        g.addColorStop(0, "#0f766e"); g.addColorStop(1, "#6366f1");
        tvCtx.fillStyle = g; tvCtx.fillRect(0, 0, 256, 144);
      }
      // Dark bottom bar + animated equalizer + scrolling title
      tvCtx.fillStyle = "rgba(15, 23, 42, 0.72)";
      tvCtx.fillRect(0, 102, 256, 42);
      const bars = 12;
      for (let i = 0; i < bars; i++) {
        const h = tvStream.playing ? 6 + Math.abs(Math.sin(t * 7 + i * 0.9)) * 24 : 5;
        tvCtx.fillStyle = `hsl(${(i * 28 + t * 60) % 360}, 90%, 62%)`;
        tvCtx.fillRect(156 + i * 8, 138 - h, 5, h);
      }
      tvCtx.fillStyle = "#ffffff";
      tvCtx.font = "bold 13px sans-serif";
      const label = "▶ " + (tvStream.title || "YouTube");
      tvCtx.fillText(label.slice(0, 22), 8, 128);
      tvTex.needsUpdate = true;
    } else {
      const ch = currentState.tv?.channel || "TV";
      const g = tvCtx.createLinearGradient(0, 0, 256, 144);
      g.addColorStop(0, `hsl(${(t * 25) % 360}, 70%, 45%)`);
      g.addColorStop(1, `hsl(${(t * 25 + 120) % 360}, 70%, 45%)`);
      tvCtx.fillStyle = g; tvCtx.fillRect(0, 0, 256, 144);
      tvCtx.fillStyle = "rgba(0,0,0,0.35)"; tvCtx.fillRect(0, 52, 256, 40);
      tvCtx.fillStyle = "#fff"; tvCtx.font = "bold 22px sans-serif"; tvCtx.textAlign = "center";
      tvCtx.fillText(`📺 ${ch}`, 128, 79);
      tvCtx.textAlign = "left";
      tvTex.needsUpdate = true;
    }
  }
  if (musicSpeaker && currentState.music?.now_playing) {
    const s = 1 + 0.09 * Math.sin(t * 9.0);
    musicSpeaker.scale.set(s, 1, s);
  } else if (musicSpeaker) {
    musicSpeaker.scale.set(1, 1, 1);
  }

  // Bot animation & mischievous chibi movement
  if (botGroup) {
    bot.blinkTimer -= dt;
    if (bot.blinkTimer <= 0) {
      bot.isBlinking = !bot.isBlinking;
      bot.blinkTimer = bot.isBlinking ? 0.14 : (1.8 + Math.random() * 2.5);
    }
    const expr = bot.hopTime > 0 ? "happy" : bot.mode === "acting" ? "act" : bot.mode === "thinking" ? "think" : "idle";
    drawBotFace(expr, bot.isBlinking && expr === "idle");

    const moving = bot.queue.length > 0;
    if (moving) {
      const wp = bot.queue[0];
      const targetVec = new THREE.Vector3(wp.x, wp.y, wp.z);
      const diff = targetVec.clone().sub(bot.pos);
      const dist = diff.length();
      if (dist < 0.08) {
        bot.pos.copy(targetVec);
        bot.queue.shift();
        if (bot.queue.length === 0) {
          if (wp.room) bot.roomLabel = wp.room;
          if (bot.mode === "acting") {
            spawnPulse(bot.pos.x, bot.pos.y, bot.pos.z, 0xf59e0b);
            spawnParticle("✨", bot.pos.x, bot.pos.y + 1.35, bot.pos.z, 0.8, 1.0, 0.48);
            if (bot.faceTarget) {
              bot.rotY = Math.atan2(bot.faceTarget.x - bot.pos.x, bot.faceTarget.z - bot.pos.z);
            }
            if (bot.roomKey && switchesMap.has(bot.roomKey)) {
              const sw = switchesMap.get(bot.roomKey);
              sw.lever.rotation.x = -sw.lever.rotation.x; // flip physical switch!
            }
            bot.gestureTimer = 1.6;
            bot.waitTimer = 1.7;
          } else {
            bot.waitTimer = 1.0 + Math.random() * 1.6;
          }
        }
      } else {
        const step = Math.min(dist, bot.speed * dt);
        diff.normalize();
        bot.pos.addScaledVector(diff, step);
        // Snap feet onto exact stair step surface when walking on stairs
        if (wp.onStair || (Math.abs(bot.pos.x - 4.1) < 0.65 && bot.pos.z <= 2.65 && bot.pos.z >= -2.05 && bot.pos.y > 0.05 && bot.pos.y < FLOOR2_Y - 0.05)) {
          const sy = stairStepY(bot.pos.z);
          if (sy !== null) bot.pos.y = sy;
        }
        const desiredRot = Math.atan2(diff.x, diff.z);
        let dRot = desiredRot - bot.rotY;
        while (dRot > Math.PI) dRot -= Math.PI * 2;
        while (dRot < -Math.PI) dRot += Math.PI * 2;
        bot.rotY += dRot * Math.min(1, dt * 11);
        bot.walkCycle += dt * bot.speed * 5.2;
      }
      botLeftArm.rotation.x = Math.sin(bot.walkCycle) * 0.65;
      botRightArm.rotation.x = -Math.sin(bot.walkCycle) * 0.65;
      botLeftLeg.rotation.x = -Math.sin(bot.walkCycle) * 0.65;
      botRightLeg.rotation.x = Math.sin(bot.walkCycle) * 0.65;
      botBodyGroup.position.y = Math.abs(Math.sin(bot.walkCycle)) * 0.07; // bouncy walk!
      botHead.rotation.z = Math.sin(bot.walkCycle * 0.5) * 0.08;
    } else {
      botLeftArm.rotation.x *= 0.85;
      botRightArm.rotation.x *= 0.85;
      botLeftLeg.rotation.x *= 0.85;
      botRightLeg.rotation.x *= 0.85;
      botBodyGroup.position.y *= 0.85;
      botHead.rotation.z *= 0.85;

      if (bot.mode === "wander") {
        botRemote.visible = false;
        botBeam.visible = false;
        bot.waitTimer -= dt;
        botHead.rotation.y = Math.sin(t * 2.2) * 0.35;
        if (bot.waitTimer <= 0) pickNextWander();
      } else if (bot.mode === "acting") {
        bot.waitTimer -= dt;
        bot.gestureTimer = Math.max(0, bot.gestureTimer - dt);
        if (bot.gesture === "switch") {
          // Reach arm forward & press wall switch!
          botRightArm.rotation.x = -1.35 - Math.sin(t * 16) * 0.25;
          botHead.rotation.y = 0;
        } else if (bot.gesture === "remote") {
          // Aim remote control at TV / AC with pulsing IR beam!
          botRightArm.rotation.x = -1.45;
          botRemote.visible = true;
          botBeam.visible = Math.sin(t * 22) > 0;
          botHead.rotation.y = 0;
        } else if (bot.gesture === "type") {
          // Rapidly type on office keyboard!
          botLeftArm.rotation.x = -1.1 + Math.sin(t * 24) * 0.3;
          botRightArm.rotation.x = -1.1 + Math.cos(t * 24) * 0.3;
        } else if (bot.gesture === "tap") {
          // Lean & boop speaker / vacuum / counter!
          botRightArm.rotation.x = -1.2 + Math.sin(t * 14) * 0.35;
        }
        if (bot.waitTimer <= 0) {
          bot.gesture = "none";
          botRemote.visible = false;
          botBeam.visible = false;
          bot.mode = "wander";
          pickNextWander();
        }
      }
    }

    // Jetpack flame when dashing
    const dashing = moving && bot.mode === "acting";
    botJetL.material.opacity = dashing ? 0.75 + 0.25 * Math.sin(t * 30) : 0;
    botJetR.material.opacity = dashing ? 0.75 + 0.25 * Math.cos(t * 30) : 0;

    // Playful anime hop + spin on reply
    let hopY = 0;
    if (bot.hopTime > 0) {
      bot.hopTime = Math.max(0, bot.hopTime - dt);
      hopY = Math.abs(Math.sin(bot.hopTime * Math.PI * 3.5)) * 0.32;
    }
    if (bot.spinTime > 0) {
      bot.spinTime = Math.max(0, bot.spinTime - dt);
      botBodyGroup.rotation.y = bot.spinTime * Math.PI * 4;
    } else {
      botBodyGroup.rotation.y = 0;
    }

    botGroup.position.set(bot.pos.x, bot.pos.y + hopY, bot.pos.z);
    botGroup.rotation.y = bot.rotY;

    const col = bot.mode === "thinking" ? 0x818cf8 : bot.mode === "acting" ? 0xf59e0b : 0x2dd4bf;
    botAntennaOrb.material.color.setHex(col);
    botAntennaOrb.material.emissive.setHex(col);
    botRing.material.color.setHex(col);
  }

  // Robot vacuum patrol
  if (vacuumGroup) {
    if (vac.cleaning) {
      const d = vac.target.clone().sub(vac.pos);
      if (d.length() < 0.1) {
        vac.wait -= dt;
        if (vac.wait <= 0) {
          const inKitchen = vac.rooms.some((r) => String(r).includes("bếp") || r === "room_02") && Math.random() > 0.45;
          vac.target.set(
            inKitchen ? 1.5 + Math.random() * 2.2 : -4.2 + Math.random() * 4.4,
            0.08,
            -2.6 + Math.random() * 5.2
          );
          vac.wait = 0.2;
        }
      } else {
        vac.pos.addScaledVector(d.normalize(), Math.min(d.length(), dt * 1.55));
      }
    } else {
      const d = vac.dock.clone().sub(vac.pos);
      if (d.length() > 0.05) vac.pos.addScaledVector(d.normalize(), Math.min(d.length(), dt * 1.5));
    }
    vacuumGroup.position.copy(vac.pos);
  }

  // Pulse rings
  for (let i = pulses.length - 1; i >= 0; i--) {
    const p = pulses[i];
    p.age += dt;
    const s = 1 + p.age * 3.5;
    p.mesh.scale.set(s, s, 1);
    p.mesh.material.opacity = Math.max(0, 0.9 - p.age * 1.1);
    if (p.age > 0.85) {
      scene.remove(p.mesh);
      p.mesh.geometry.dispose();
      p.mesh.material.dispose();
      pulses.splice(i, 1);
    }
  }

  // Floating anime particles
  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i];
    p.age += dt;
    p.sp.position.x += p.vx * dt;
    p.sp.position.y += p.vy * dt;
    p.sp.position.z += p.vz * dt;
    p.sp.material.opacity = Math.max(0, 1 - p.age / p.life);
    if (p.age >= p.life) {
      scene.remove(p.sp);
      p.sp.material.map.dispose();
      p.sp.material.dispose();
      particles.splice(i, 1);
    }
  }

  // Camera
  if (camMode === "follow" && botGroup) {
    const desiredTarget = new THREE.Vector3(bot.pos.x, bot.pos.y + 0.8, bot.pos.z);
    controls.target.lerp(desiredTarget, 0.08);
    const desiredCam = new THREE.Vector3(bot.pos.x + 3.6, bot.pos.y + 3.4, bot.pos.z + 4.4);
    camera.position.lerp(desiredCam, 0.05);
  } else if (camLerpTarget) {
    camera.position.lerp(camLerpTarget.pos, 0.09);
    controls.target.lerp(camLerpTarget.target, 0.09);
    if (camera.position.distanceTo(camLerpTarget.pos) < 0.05) camLerpTarget = null;
  }

  controls.update();
  renderer.render(scene, camera);
}

function resize() {
  if (!renderer || !container) return;
  const w = container.clientWidth || 400;
  const h = container.clientHeight || 360;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}

function init() {
  if (!canvas || !container) return;
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;

  scene = new THREE.Scene();

  camera = new THREE.PerspectiveCamera(42, 1, 0.1, 100);
  camera.position.set(...CAM_PRESETS.overview.pos);

  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI / 2 - 0.05;
  controls.minDistance = 4;
  controls.maxDistance = 24;
  controls.target.set(...CAM_PRESETS.overview.target);

  const hemi = new THREE.HemisphereLight(0xffffff, 0xc7d2fe, 1.05);
  scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xfffbeb, 0.85);
  sun.position.set(8, 14, 10);
  scene.add(sun);

  buildHouse();
  buildBot();
  pickNextWander();
  if (window.__lifemateState) applyWorldState(window.__lifemateState);
  resize();

  window.addEventListener("resize", resize);
  new ResizeObserver(resize).observe(container);

  const ray = new THREE.Raycaster();
  const ptr = new THREE.Vector2();
  let downXY = null;
  canvas.addEventListener("pointerdown", (e) => { downXY = [e.clientX, e.clientY]; });
  canvas.addEventListener("pointerup", (e) => {
    if (!downXY) return;
    if (Math.hypot(e.clientX - downXY[0], e.clientY - downXY[1]) > 6) return;
    const rect = canvas.getBoundingClientRect();
    ptr.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    ptr.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    ray.setFromCamera(ptr, camera);
    const hits = ray.intersectObjects(clickableMeshes.map((c) => c.mesh));
    if (hits.length) {
      const found = clickableMeshes.find((c) => c.mesh === hits[0].object);
      if (found && ROOMS[found.roomKey]) {
        const rm = ROOMS[found.roomKey];
        spawnPulse(hits[0].point.x, rm.y, hits[0].point.z, 0x0f766e);
        showToast(`📍 ${rm.label} — đã điền câu gợi ý`);
        if (typeof window.suggestForApp === "function") window.suggestForApp(rm.suggest);
      }
    }
  });

  document.getElementById("camPills")?.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (b) window.LifeMate3D?.setCamera(b.dataset.cam);
  });

  requestAnimationFrame(animate);
}

window.LifeMate3D = {
  updateState(state) {
    applyWorldState(state);
  },
  setPhase(phase, text) {
    if (phase === "thinking" || phase === "asr") {
      bot.mode = "thinking";
      bot.queue = [];
      spawnParticle("💭", bot.pos.x, bot.pos.y + 1.4, bot.pos.z, 0.6, 1.2, 0.45);
      setHudStatus("thinking", text || "🧠 Bot đang suy nghĩ…");
    } else if (phase === "reply") {
      bot.hopTime = 0.75;
      bot.spinTime = 0.5;
      spawnParticle("💖", bot.pos.x, bot.pos.y + 1.4, bot.pos.z, 0.9, 1.2, 0.45);
      setHudStatus("wander", text || "💬 Bot đang trả lời…");
    } else if (phase === "idle") {
      if (bot.mode !== "acting") pickNextWander();
    }
  },
  onToolCall(ev) {
    const t = mapToolToTarget(ev.name, ev.arguments);
    bot.mode = "acting";
    bot.speed = 3.9; // turbo dash!
    bot.gesture = t.gesture || "tap";
    bot.faceTarget = t.face || null;
    bot.roomKey = t.roomKey || null;
    botRemote.visible = bot.gesture === "remote";
    botBeam.visible = false;
    enqueueBotMove(t, t.room || t.label, t.label);
    spawnParticle("⚡", bot.pos.x, bot.pos.y + 1.35, bot.pos.z, 0.8, 0.9, 0.42);
    setHudStatus("acting", `⚡ ${t.label}`);
    showToast(`🤖 ${t.label} (${ev.name})`);
  },
  setCamera(preset) {
    camMode = preset;
    document.querySelectorAll("#camPills button").forEach((b) => b.classList.toggle("active", b.dataset.cam === preset));
    if (CAM_PRESETS[preset]) {
      camLerpTarget = {
        pos: new THREE.Vector3(...CAM_PRESETS[preset].pos),
        target: new THREE.Vector3(...CAM_PRESETS[preset].target),
      };
    }
  },
  setTvStream(stream) {
    tvStream = stream;
    if (stream && stream.videoId && stream.videoId !== tvThumbId) {
      tvThumbId = stream.videoId;
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.src = `https://i.ytimg.com/vi/${stream.videoId}/hqdefault.jpg`;
      tvThumbImg = img;
    } else if (!stream) {
      tvThumbId = "";
      tvThumbImg = null;
      if (tvScreen && tvCtx && currentState.tv?.power !== "on") {
        tvScreen.material.emissiveIntensity = 0;
        tvCtx.fillStyle = "#1e293b";
        tvCtx.fillRect(0, 0, 256, 144);
        tvTex.needsUpdate = true;
      }
    }
  },
  resize,
};

try {
  init();
} catch (err) {
  console.warn("3D scene init failed:", err);
  if (container) {
    container.innerHTML = `<div style="padding:20px;color:#6b6f76;font-size:13px;">Không khởi tạo được WebGL 3D (${err.message}). Bạn có thể chuyển sang tab <b>📱 18 App</b> ở trên.</div>`;
  }
}
