// CubeStitch 網頁 (無框架)。事件流:/api/events (SSE)
"use strict";
const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const SVGNS = "http://www.w3.org/2000/svg";

const JOB_NAMES = { stitch: "縫合", scan: "看一看", draw: "照計畫畫", calibrate: "叉叉校正", calibrate_scan: "掃描校正", home: "回家", check: "檢查筆跡", pen: "夾筆", release: "放開筆" };
const STAGE_NAMES = { scan: "掃描", photo: "拍照", seams: "找縫", plan: "規劃", draw: "描繪", check: "檢查", touch: "對高度", measure: "量記號", home: "回家", open: "張開", close: "夾緊" };
const PRESETS = { photo_l: "照片 L 形", row3: "一排三個", tower: "疊高塔", grid2x2: "2×2", rotated: "斜放", steps: "高低差", random: "隨機" };
const FIELDS = [
  ["speed_travel", "空中移動速度 %", "number"], ["speed_draw", "描繪速度 %", "number"],
  ["speed_continuous", "連續模式速度 % (≤15)", "number"], ["step_mm", "逐點間距 mm", "number"],
  ["press_mm", "下筆再壓 mm", "number"], ["approach_mm", "下筆前停在上方 mm", "number"],
  ["clear_mm", "空中高度 = 最高面 + mm", "number"], ["end_trim_mm", "外緣端點內縮 mm", "number"],
  ["wall_clear_mm", "離高牆至少 mm (筆身)", "number"], ["draw_steps", "高低差邊也畫 (畫在低面)", "checkbox"],
  ["dot_spacing_mm", "點關鍵點:直線上最多每隔 mm", "number"], ["dot_press_mm", "點關鍵點:碰到後再壓 mm", "number"],
  ["dot_hop_mm", "點關鍵點:兩點之間抬高 mm", "number"],
  ["use_feedback", "套用筆跡回饋修正", "checkbox"], ["calib_shape", "校正記號", "select:x=叉叉 X,plus=十字 +"],
  ["calib_reuse_height", "校正沿用記憶的紙面高度 (背高度)", "checkbox"], ["calib_press_mm", "校正下筆再壓 mm", "number"],
  ["aruco_tag_mm", "ArUco 名目邊長 mm (掃描校正會量真的)", "number"],
  ["scan_dxy", "掃描校正水平範圍 mm", "number"], ["scan_dz", "掃描校正下降範圍 mm", "number"],
  ["scan_reuse_pen", "掃描校正沿用上次的碰點 (只有板子動過時)", "checkbox"],
  ["robot_ip", "手臂 IP", "text"], ["sim_time_scale", "模擬時間倍率 (1 = 真實)", "number"],
];

let S = null;            // 最新狀態
let imgVer = 0;
let busy = false;
let prompt = null;
let doneStrokes = new Set();
let pose = null;

// ------------------------------------------------------------------ API
async function api(path, body) {
  const r = await fetch(path, { method: body === undefined ? "GET" : "POST", headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body) });
  const j = await r.json();
  if (!j.ok && j.error) toast(j.error, true);
  return j;
}
function toast(msg, err) {
  const t = $("#toast");
  t.textContent = msg; t.className = "toast" + (err ? " error" : ""); t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 3500);
}
const run = (job) => { doneStrokes.clear(); return api("/api/run", { job }); };

// ------------------------------------------------------------------ 事件流
function connect() {
  const es = new EventSource("/api/events");
  es.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    const d = m.data;
    switch (m.type) {
      case "state": S = d; renderAll(); break;
      case "log": addLog(d); break;
      case "job":
        if (S && !S.job && d) clearTrail();          // 新工作:清掉上一次的同步筆跡
        if (S) S.job = d; renderJob(); markNowStroke(); break;
      case "job_end": if (S) S.job = null; renderJob(); markNowStroke(); toast(d.ok ? `完成 (${d.dt} s)` : "結束 (看紀錄)", !d.ok); break;
      case "prompt": prompt = d; renderPrompt(); break;
      case "pose": case "arm": if (d && (d.pose || d.robot)) onPose(d.pose || d); break;
      case "image": if (d.name !== "touch_target") { imgVer++; loadPhoto(); } break;   // 提示圖只在對話框裡顯示
      case "result": if (S) { S.result = d.result; S.view = d.view; } renderOverlay(); renderStats(); break;
      case "stroke_done": doneStrokes.add(d.id); renderOverlay(); break;
      case "view": if (S) S.view = d; renderOverlay(); break;
    }
  };
  es.onerror = () => { $("#poseTag").textContent = "連線中斷,重試…"; };
}

// ------------------------------------------------------------------ 畫面
function renderAll() {
  if (!S) return;
  const st = S.settings;
  $$("#modeSwitch button").forEach((b) => b.classList.toggle("on", b.dataset.v === st.mode));
  $$("#motionToggle button").forEach((b) => b.classList.toggle("on", b.dataset.v === st.motion));
  $$("#touchSeg button").forEach((b) => b.classList.toggle("on", b.dataset.v === st.touch));
  $$("#boardSeg button").forEach((b) => b.classList.toggle("on", b.dataset.v === st.board));
  $$("#styleSeg button").forEach((b) => b.classList.toggle("on", b.dataset.v === st.draw_style));
  $("#styleNote").textContent = st.draw_style === "dots"
    ? `按縫合只點:端點、轉角、直線上每 ≤${st.dot_spacing_mm} mm 一點。每點垂直點下去再抬起,筆不在表面拖,方塊沒黏也不會被推動;點完量每點落在哪。`
    : "";
  $("#boardNote").textContent = st.board === "aruco"
    ? "灰綠板面、四角 ArUco 5×5 (ID 1~4)。用「掃描校正」:手臂平移掃過板子,你只要把筆尖對準一個 tag 角。"
    : "白色護貝紙、四角 AprilTag 36h11。用「叉叉校正」。";
  $("#calBtn").classList.toggle("dim", st.board === "aruco");
  $("#scanCalBtn").classList.toggle("dim", st.board !== "aruco");
  $("#simCard").style.display = S.sim ? "" : "none";
  $("#scenes").innerHTML = "";
  for (const [k, v] of Object.entries(PRESETS)) {
    const b = document.createElement("button");
    b.textContent = v; b.className = k === st.sim_scene ? "on" : "";
    b.onclick = () => api("/api/scene", { preset: k, seed: +$("#seed").value });
    $("#scenes").appendChild(b);
  }
  $("#seed").value = st.sim_seed;
  const cal = S.calibration;
  const ct = $("#calTag");
  if (S.calibrated) { ct.textContent = `已校正 · rms ${cal.rms_mm} mm`; ct.className = "tag ok"; }
  else { ct.textContent = "未校正 (用匯入的換算)"; ct.className = "tag warn"; }
  if (S.pen_stale) { ct.textContent = "換過筆 · 要重做校正"; ct.className = "tag warn"; }
  renderPen();
  $("#log").innerHTML = ""; (S.logs || []).forEach(addLog);
  prompt = S.prompt; renderPrompt();
  if (S.pose) onPose(S.pose);
  renderJob(); renderOverlay(); renderStats(); renderSettings(); renderMemory();
  if ((S.images || []).includes("photo")) loadPhoto();
}

function addLog(r) {
  const el = document.createElement("div");
  el.className = r.level;
  el.innerHTML = `<span class="t">${r.t}</span>`;
  el.appendChild(document.createTextNode(r.msg));
  const box = $("#log");
  box.appendChild(el);
  while (box.children.length > 200) box.removeChild(box.firstChild);
  box.scrollTop = box.scrollHeight;
}

function renderJob() {
  const j = S && S.job;
  busy = !!j;
  $("#sewBtn").classList.toggle("busy", busy);
  ["#sewBtn", "#scanBtn", "#drawBtn", "#calBtn", "#scanCalBtn", "#checkBtn", "#penBtn", "#releaseBtn"].forEach((s) => ($(s).disabled = busy));
  $$("#modeSwitch button, #scenes button, #sceneBtn, #boardSeg button").forEach((b) => (b.disabled = busy));
  const stages = j ? j.stages : ["photo", "seams", "plan", "draw", "check"];
  $("#stages").innerHTML = stages.map((s) => {
    const cls = j && j.stage === s ? "now" : j && j.done.includes(s) ? "done" : "";
    return `<li class="${cls}"><i></i>${STAGE_NAMES[s] || s}</li>`;
  }).join("");
  $("#prog").textContent = j && j.progress ? j.progress.text : j ? `進行中:${JOB_NAMES[j.name] || j.name}` : "";
}

const photo = { url: null, W: 1280, H: 720 };
function loadPhoto() {
  const im = new Image();
  const url = `/api/img/photo.jpg?v=${imgVer}-${Date.now()}`;
  im.onload = () => {
    photo.url = url; photo.W = im.naturalWidth; photo.H = im.naturalHeight;
    $("#empty").style.display = "none"; renderOverlay();
  };
  im.src = url;
}

function layerOn(n) { const c = $(`#layers input[data-l="${n}"]`); return !c || c.checked; }

function el(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
const pts = (a) => a.map((p) => p.join(",")).join(" ");

function renderOverlay() {
  const svg = $("#overlay");
  svg.innerHTML = "";
  const W = photo.W, H = photo.H;
  const v = S && S.view;
  const k0 = v && v.size ? W / v.size[0] : 1;
  const c = v && v.crop && $("#zoomChk").checked ? v.crop.map((x) => x * k0) : [0, 0, W, H];
  if (!camView) svg.setAttribute("viewBox", c.join(" "));
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  if (photo.url) el("image", { href: photo.url, x: 0, y: 0, width: W, height: H }, svg);
  if (v && v.size) {
    const k = k0;
    const sc = (a) => a.map((p) => [p[0] * k, p[1] * k]);
    const g = el("g", {}, svg);
    if (layerOn("groups")) for (const gr of v.groups) {
      for (const o of gr.outline) el("polygon", { points: pts(sc(o)), class: "g-outline" }, g);
      if (gr.outline.length) {
        const c = sc(gr.outline[0]).reduce((a, p) => [a[0] + p[0], a[1] + p[1]], [0, 0]).map((x) => x / gr.outline[0].length);
        el("text", { x: c[0], y: c[1] - 26, class: "g-label", "text-anchor": "middle" }, g).textContent = `${gr.level} mm`;
      }
    }
    if (layerOn("steps")) for (const s of v.steps) el("polyline", { points: pts(sc(s.px)), class: "step" }, g);
    if (layerOn("seams")) for (const s of v.seams) {
      const l = el("polyline", { points: pts(sc(s.px)), class: "seam" }, g);
      l.addEventListener("mouseenter", () => ($("#hoverInfo").textContent = `接縫 #${s.id}:${s.len} mm,高 ${s.h} mm,分數 ${s.score}`));
      l.addEventListener("mouseleave", () => ($("#hoverInfo").textContent = ""));
    }
    if (layerOn("strokes") && v.strokes.length) {
      let prev = null;
      const dotsMode = S && S.result && S.result.plan && S.result.plan.style === "dots";
      v.strokes.forEach((s, i) => {
        const p = sc(s.px);
        if (prev) el("line", { x1: prev[0], y1: prev[1], x2: p[0][0], y2: p[0][1], class: "travel" }, g);
        const done = doneStrokes.has(s.id);
        el("polyline", { points: pts(p), class: "stroke-path" + (dotsMode ? " dots" : "") + (done ? " done" : ""), "data-sid": s.id }, g);
        if (dotsMode) for (const d of sc(s.dots || [])) el("circle", { cx: d[0], cy: d[1], r: 3.2, class: "key-dot" + (done ? " done" : "") }, g);
        el("circle", { cx: p[0][0], cy: p[0][1], r: 9, class: "stroke-dot" + (done ? " done" : "") }, g);
        el("text", { x: p[0][0], y: p[0][1], class: "stroke-num" }, g).textContent = i + 1;
        prev = p[p.length - 1];
      });
    }
  }
  if (v && v.dotcheck && v.dotcheck.length) {
    const g2 = el("g", { class: "dotcheck" }, svg);
    const sc = (a) => a.map((p) => [p[0] * k0, p[1] * k0]);
    for (const d of v.dotcheck) {
      const t = sc([d.t])[0];
      el("circle", { cx: t[0], cy: t[1], r: 6, class: "dc-target" + (d.found ? "" : " miss") }, g2);
      if (d.found) {
        const f = sc([d.f])[0];
        el("line", { x1: t[0], y1: t[1], x2: f[0], y2: f[1], class: "dc-err" }, g2);
        el("circle", { cx: f[0], cy: f[1], r: 2.4, class: "dc-found" }, g2);
        el("text", { x: f[0] + 7, y: f[1] - 6, class: "dc-label" }, g2).textContent = d.err.toFixed(1);
      }
    }
  }
  el("g", { id: "trail" }, svg);
  el("g", { id: "needle" }, svg);
  baseView = c;
  markNowStroke();
  drawTrail();
  renderNeedle();
}

// ------------------------------------------------------------------ 描繪同步動畫
// 伺服器約 15 Hz 送筆尖位置 (已投影到這張俯視照片上,含高度視差);這裡用 requestAnimationFrame 補間,
// 下筆時把走過的路徑畫成墨水,「跟著筆」時視野跟著筆尖移動。
const trail = [];          // 每段下筆的路徑 [[x, y], ...] (照片像素)
let curSeg = null;
let target = null;         // 最新收到的位置
let shown = null;          // 畫面上目前的位置 (補間)
let baseView = [0, 0, 1280, 720];
let camView = null;        // 目前 viewBox (跟著筆時補間)
let lastT = 0;

function clearTrail() { trail.splice(0, trail.length); curSeg = null; drawTrail(); }

function onPose(p) {
  pose = p;
  if (!p || !p.px || !S || !S.view || !S.view.size) return;
  const k = photo.W / S.view.size[0];
  target = { x: p.px[0] * k, y: p.px[1] * k, x0: p.px0[0] * k, y0: p.px0[1] * k, down: !!p.down };
  if (!shown) shown = Object.assign({}, target);
  updatePenTag();
}

function updatePenTag() {
  const t = $("#poseTag");
  if (!pose || !pose.robot) return;
  let txt = `筆尖 x ${pose.robot[0].toFixed(1)} y ${pose.robot[1].toFixed(1)} z ${pose.robot[2].toFixed(1)}` +
    (pose.h !== undefined ? ` · 離紙 ${pose.h} mm` : "");
  if (pose.down) txt = "✎ 下筆中 · " + txt;
  t.textContent = txt;
  t.className = "tag" + (pose.down ? " ink" : "");
}

function markNowStroke() {
  const j = S && S.job;
  const sid = j && j.progress ? j.progress.stroke : null;
  $$("#overlay .stroke-path").forEach((e) => e.classList.toggle("now", sid !== null && sid !== undefined && +e.dataset.sid === sid));
}

function drawTrail() {
  const g = document.getElementById("trail");
  if (!g) return;
  g.innerHTML = "";
  if (!layerOn("needle")) return;
  for (const seg of trail) {
    if (seg.length > 1) el("polyline", { points: pts(seg), class: "ink-trail" }, g);
    else if (seg.length === 1) el("circle", { cx: seg[0][0], cy: seg[0][1], r: 2.6, class: "ink-dot" }, g);   // 點關鍵點:點一下
  }
}

function tick(t) {
  const dt = Math.min(0.1, (t - lastT) / 1000 || 0.016);
  lastT = t;
  if (target && shown) {
    const a = 1 - Math.exp(-dt * 18);                 // 補間:約 50 ms 追上
    for (const key of ["x", "y", "x0", "y0"]) shown[key] += (target[key] - shown[key]) * a;
    shown.down = target.down;
    if (target.down) {
      if (!curSeg) { curSeg = [[target.x, target.y]]; trail.push(curSeg); drawTrail(); }
      const last = curSeg[curSeg.length - 1];
      if (Math.hypot(shown.x - last[0], shown.y - last[1]) > 0.6) { curSeg.push([shown.x, shown.y]); drawTrail(); }
    } else curSeg = null;
    renderNeedle();
  }
  // 跟著筆:viewBox 以筆尖為中心、寬 = 紙範圍的 40%
  const svg = $("#overlay");
  let want = baseView;
  if ($("#followChk").checked && shown && busy) {
    const w = baseView[2] * 0.4, h = baseView[3] * 0.4;
    want = [shown.x - w / 2, shown.y - h / 2, w, h];
  }
  if (!camView) camView = want.slice();
  const b = 1 - Math.exp(-dt * 4);
  for (let i = 0; i < 4; i++) camView[i] += (want[i] - camView[i]) * b;
  if (svg) svg.setAttribute("viewBox", camView.map((v) => v.toFixed(2)).join(" "));
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

function renderNeedle() {
  const g = document.getElementById("needle");
  if (!g) return;
  g.innerHTML = "";
  if (!layerOn("needle") || !shown) return;
  const x = shown.x, y = shown.y, x0 = shown.x0, y0 = shown.y0, down = shown.down;
  const r = camView ? Math.max(2.5, camView[2] / 150) : 7;     // 放大時針頭不要變超大
  el("ellipse", { cx: x0, cy: y0, rx: r, ry: r / 2, class: "needle-shadow" }, g);
  el("line", { x1: x0, y1: y0, x2: x, y2: y, class: "needle-line", "stroke-width": r / 5 }, g);
  if (down) el("circle", { cx: x, cy: y, r: r * 2.2, class: "needle-ripple" }, g);
  el("circle", { cx: x, cy: y, r: r, class: "needle-tip" + (down ? " down" : ""), "stroke-width": r / 2.5 }, g);
}

function renderStats() {
  const r = S && S.result;
  const box = $("#stats");
  if (!r || !r.plan) { box.innerHTML = "<h3>本次</h3>還沒有規劃"; return; }
  const p = r.plan, d = r.detect;
  let h = `<h3>本次</h3>頂面平台 <b>${d.groups.length}</b> · 接縫 <b>${d.seams.length}</b> · 高低差 <b>${d.steps.length}</b><br>` +
    `筆畫 <b>${p.strokes.length}</b> · 描繪 <b>${p.draw_mm}</b> mm · 空中 <b>${p.travel_mm}</b> mm`;
  if (p.wall_cut_mm) h += `<br>靠近高牆略過 <b>${p.wall_cut_mm}</b> mm`;
  if (r.check && r.check.kind === "dots") {
    h += `<br>點了 <b>${r.check.n}</b> 點,找到 <b>${r.check.found}</b>`;
    if (r.check.err_mean_mm != null) h += `<br>落點誤差 平均 <b>${r.check.err_mean_mm}</b> / 最大 ${r.check.err_max_mm} mm` +
      `<br>垂直接縫 平均 <b>${r.check.lateral_mean_mm}</b> / 最大 ${r.check.lateral_max_mm} mm` +
      `<br>整體偏移 ${r.check.offset_paper.map((v) => v.toFixed(2)).join(", ")} mm · 散布 ${r.check.spread_mm} mm`;
    box.innerHTML = h;
    return;
  }
  if (r.report) h += `<br>畫完 <b>${r.report.done.length}</b> 條 (${r.report.mode_used === "continuous" ? "連續" : r.report.mode_used === "dots" ? "點關鍵點" : "逐點"})` +
    (r.report.z_fix ? ` · 下筆修正 <b>${r.report.z_fix > 0 ? "+" : ""}${r.report.z_fix}</b> mm` : "");
  if (r.check) h += `<br>筆跡覆蓋 <b>${Math.round(r.check.coverage * 100)}%</b>` +
    (r.check.offset_paper ? ` · 偏移 <b>${r.check.offset_paper.map((v) => v.toFixed(2)).join(", ")}</b> mm` : "");
  box.innerHTML = h;
}

function renderSettings() {
  const st = S.settings;
  const f = $("#settingsForm");
  if (f.contains(document.activeElement)) return;
  f.innerHTML = "";
  for (const [k, label, type] of FIELDS) {
    const row = document.createElement("label");
    row.className = "field";
    row.innerHTML = `<span>${label}</span>`;
    let inp;
    if (type.startsWith("select:")) {
      inp = document.createElement("select");
      for (const o of type.slice(7).split(",")) { const [v, t] = o.split("="); const op = new Option(t, v); inp.add(op); }
      inp.value = st[k];
    } else {
      inp = document.createElement("input");
      inp.type = type;
      if (type === "checkbox") inp.checked = !!st[k]; else inp.value = st[k];
      if (type === "number") inp.step = "any";
    }
    inp.onchange = () => {
      const val = type === "checkbox" ? inp.checked : type === "number" ? +inp.value : inp.value;
      api("/api/settings", { [k]: val });
    };
    row.appendChild(inp);
    f.appendChild(row);
  }
}

function renderMemory() {
  const c = S.calibration, fb = S.feedback;
  let h = S.calibrated && c.method === "scan"
    ? `掃描校正 (不畫):${c.n} 個姿態,殘差 rms <b>${c.rms_mm}</b> mm · tag 實際比例 ${c.tag_scale}` +
      (c.depth_scale ? ` (深度 ${c.depth_scale})` : "") + (c.imu_deg != null ? ` · IMU 夾角 ${c.imu_deg}°` : "") +
      ` · 板面傾斜 ${c.board_tilt_deg}°<br>碰點高度 z = <b>${(+c.z_touch).toFixed(2)}</b> mm · ${c.created || ""}`
    : S.calibrated
    ? `校正:${c.source},${c.n} 點,rms <b>${c.rms_mm}</b> mm,LOO 最大 ${c.loo_max_mm} mm<br>紙面接觸高度 z = <b>${(+c.z_touch).toFixed(2)}</b> mm · ${c.created || ""}`
    : `尚未叉叉校正:使用 ${c.source}`;
  if (fb.height_bias.length) h += `<br>下筆高度修正 (最近):${fb.height_bias.map((r) => (r.dz > 0 ? "+" : "") + r.dz).join(", ")} mm`;
  if (fb.xy_offset.length) h += `<br>xy 修正 (最近):${fb.xy_offset.map((r) => "[" + r.d.map((v) => v.toFixed(2)).join(", ") + "]").join(" ")} mm`;
  $("#memory").innerHTML = h;
}

function renderPen() {
  const el = $("#penStatus");
  if (S.pen === "released") { el.textContent = "目前:夾爪張開,沒有筆 → 先按「✋ 夾筆」"; el.className = "note warn"; return; }
  if (S.pen === "gripped") {
    el.textContent = "目前:筆夾好了" + (S.pen_stale ? " · 換過筆,要先重做校正" : "");
    el.className = S.pen_stale ? "note warn" : "note";
    return;
  }
  el.textContent = "目前:不確定有沒有筆 (還沒用過夾筆)";
  el.className = "note";
}

function renderPenPrompt() {
  const m = $("#penModal");
  if (!prompt || prompt.kind !== "pen") { m.hidden = true; return; }
  const i = prompt.info;
  m.hidden = false;
  $("#penTitle").textContent = i.title;
  $("#penText").textContent = i.text || "";
  $("#penCount").hidden = !i.count;
  $("#penCount").textContent = i.count || "";
  const box = $("#penBtns");
  box.innerHTML = "";
  (i.buttons || []).forEach(([action, label, cls]) => {
    const b = document.createElement("button");
    b.className = cls || "";
    b.textContent = label;
    b.onclick = () => answer(action);
    box.appendChild(b);
  });
}

function renderPrompt() {
  renderPenPrompt();
  const m = $("#touchModal");
  if (!prompt || prompt.kind !== "touch") { m.hidden = true; return; }
  const i = prompt.info;
  m.hidden = false;
  $("#touchTitle").textContent = i.title;
  $("#tDz").textContent = (i.dz > 0 ? "+" : "") + i.dz.toFixed(2);
  $("#tSkip").style.display = i.skip ? "" : "none";
  const gap = i.sim_gap;
  $("#tGap").textContent = gap === undefined ? "看著筆尖,剛好碰到就按確定" : `模擬:筆尖離表面 ${gap.toFixed(2)} mm` + (gap <= 0.15 ? " (碰到了)" : "");
  $("#xyPad").hidden = !i.xy;
  if (i.xy) {
    $("#tXY").innerHTML = `已水平移動 <b>${(i.dx > 0 ? "+" : "") + i.dx.toFixed(2)}, ${(i.dy > 0 ? "+" : "") + i.dy.toFixed(2)}</b> mm` +
      (i.sim_xy ? ` · 模擬:離 tag 角還差 ${i.sim_xy.map((v) => v.toFixed(2)).join(", ")} mm` : "");
  }
  const shown = gap === undefined ? i.dz : gap;
  $("#gaugePen").style.bottom = `${40 + Math.max(-6, Math.min(30, shown)) * 2.5}px`;
  // 提示圖 (掃描校正:要對準哪個角、手臂 +X / +Y 往哪):同一個對話框只載一次
  const img = $("#tImg");
  if (i.img) {
    const src = `/api/img/${i.img}.jpg?p=${prompt.id}`;
    if (img.dataset.src !== src) { img.src = src; img.dataset.src = src; }
    img.hidden = false;
  } else { img.hidden = true; }
  // 走到限制:說明原因,還能放寬就出現「放寬」按鈕
  const lim = i.limit;
  $("#tLimit").hidden = !lim;
  if (lim) {
    $("#tLimitText").textContent = lim.text;
    $("#tExtend").hidden = !lim.button;
    $("#tExtend").textContent = lim.button || "";
  }
}

async function answer(action, dz, dx, dy) {
  if (!prompt) return;
  await api("/api/answer", { id: prompt.id, action, dz, dx, dy });
}

function nudgeXY(dx, dy) {
  const k = +$("#xyStep").value;
  answer("nudge", 0, dx * k, dy * k);
}

// ------------------------------------------------------------------ 操作
function bind() {
  $("#sewBtn").onclick = () => run("stitch");
  $("#scanBtn").onclick = () => run("scan");
  $("#drawBtn").onclick = () => run("draw");
  $("#calBtn").onclick = () => {
    if (confirm("叉叉校正:手臂會在紙上 (避開方塊) 畫 3×3 個記號。筆夾好了嗎?")) run("calibrate");
  };
  $("#scanCalBtn").onclick = () => {
    if (S.settings.board !== "aruco") { alert("掃描校正是給「最早的板子」(四角 ArUco) 用的:先切換工作台"); return; }
    if (confirm("掃描校正 (不畫記號):手臂會在板子上方平移拍約 10 張,接著請你把筆尖對準一個 tag 的外角、降到剛好碰到。筆夾好了嗎?")) run("calibrate_scan");
  };
  $$("#boardSeg button").forEach((b) => (b.onclick = () => api("/api/settings", { board: b.dataset.v })));
  $$("#styleSeg button").forEach((b) => (b.onclick = () => api("/api/settings", { draw_style: b.dataset.v })));
  $$("#xyPad button").forEach((b) => (b.onclick = () => nudgeXY(+(b.dataset.dx || 0), +(b.dataset.dy || 0))));
  $("#checkBtn").onclick = () => run("check");
  $("#penBtn").onclick = () => run("pen");
  $("#releaseBtn").onclick = () => run("release");
  $("#stopBtn").onclick = async () => { await api("/api/stop", {}); setTimeout(() => { if (!busy) run("home"); }, 400); };
  $$("#modeSwitch button").forEach((b) => (b.onclick = () => {
    if (b.dataset.v === "real" && !confirm("切到實機:會連線 Modbus 手臂與 RealSense。確定?")) return;
    api("/api/settings", { mode: b.dataset.v });
  }));
  $$("#motionToggle button").forEach((b) => (b.onclick = () => api("/api/settings", { motion: b.dataset.v })));
  $$("#touchSeg button").forEach((b) => (b.onclick = () => api("/api/settings", { touch: b.dataset.v })));
  $("#sceneBtn").onclick = () => api("/api/scene", { seed: +$("#seed").value });
  $$("#layers input").forEach((c) => (c.onchange = renderOverlay));
  $("#clearTrail").onclick = clearTrail;
  $$(".nudges button").forEach((b) => (b.onclick = () => answer("nudge", +b.dataset.dz)));
  $("#tOk").onclick = () => answer("ok");
  $("#tSkip").onclick = () => answer("skip");
  $("#tExtend").onclick = () => answer("extend");
  $("#drawerBtn").onclick = () => ($("#drawer").hidden = false);
  $("#drawerClose").onclick = () => ($("#drawer").hidden = true);
  $("#forgetFb").onclick = () => api("/api/forget", { what: "feedback" });
  $("#forgetCal").onclick = () => { if (confirm("忘記叉叉校正,回到匯入的換算?")) api("/api/forget", { what: "calibration" }); };
  window.addEventListener("resize", renderOverlay);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { $("#stopBtn").click(); return; }
    if (!prompt) return;
    if (prompt.kind === "pen") {           // 夾筆:只有「夾緊」「知道了」可以按 Enter (張開一定要用滑鼠按,免得誤觸讓筆掉下來)
      if (e.key === "Enter" && prompt.info.enter) { answer("ok"); e.preventDefault(); }
      return;
    }
    const big = e.shiftKey ? 1 : 0.2;
    if (e.key === "ArrowUp") { answer("nudge", big); e.preventDefault(); }
    if (e.key === "ArrowDown") { answer("nudge", -big); e.preventDefault(); }
    if (e.key === "PageUp") { answer("nudge", 5); e.preventDefault(); }
    if (e.key === "PageDown") { answer("nudge", -5); e.preventDefault(); }
    if (e.key === "Enter") { answer("ok"); e.preventDefault(); }
    if (prompt.info && prompt.info.xy) {
      const m = { a: [-1, 0], d: [1, 0], w: [0, 1], s: [0, -1] }[e.key.toLowerCase()];
      if (m) { nudgeXY(m[0], m[1]); e.preventDefault(); }
    }
  });
}

bind();
api("/api/state").then((s) => { if (s && s.settings) { S = s; renderAll(); } });
connect();
