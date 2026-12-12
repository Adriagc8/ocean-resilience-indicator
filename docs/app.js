import { ori, spearman, cellMap, hauls as countHauls } from "./ori.js";

const $ = id => document.getElementById(id);
const css = name => getComputedStyle(document.body).getPropertyValue(name).trim();
const fmt = (x, d = 2) => (x == null ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d));
const f2 = x => (x == null ? "–" : x.toFixed(2));
const NS = "http://www.w3.org/2000/svg";
const IND = { lfi: "Large fish indicator", mean_len: "Mean length", mml: "Mean max. length" };
const SCHEME_NOTE = {
  W1: "Equal weights.", W2: "First principal component (gives condition almost no weight).",
  W3: "CRITIC: contrast and conflict between components.",
  W4: "Data-derived: share of each component in the biomass model (primary scheme).",
  W5: "Expert-style: condition 0.5, resistance and recovery 0.25.",
};
// sequential blue ramp, light -> dark (reference palette steps 100..700)
const RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];

const d = await (await fetch("data.json")).json();
const h = d.hauls, nC = d.cells.lat.length, nInCell = countHauls(h.cell, nC);
const state = { w: { ...d.weights.W4 }, scheme: "W4", layer: "ori", haul: null };
const ref = { W4: ori(h, d.weights.W4), W5: ori(h, d.weights.W5) };
const refCells = cellMap(ref.W4, h.cell, h.year, nC);
const tip = $("tip");

function showTip(e, html) { tip.innerHTML = html; tip.hidden = false; tip.style.left = e.clientX + 14 + "px"; tip.style.top = e.clientY + 12 + "px"; }
function hideTip() { tip.hidden = true; }
function svgEl(tag, attrs, parent) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (parent) parent.appendChild(el);
  return el;
}
const dark = () => matchMedia("(prefers-color-scheme: dark)").matches && document.documentElement.dataset.theme !== "light";
function ramp() { return dark() ? [...RAMP].reverse() : RAMP; }
function rampColor(t) {
  const RAMP = ramp();
  t = Math.max(0, Math.min(1, t)) * (RAMP.length - 1);
  const i = Math.min(Math.floor(t), RAMP.length - 2), f = t - i;
  const a = RAMP[i].match(/\w\w/g).map(x => parseInt(x, 16)), b = RAMP[i + 1].match(/\w\w/g).map(x => parseInt(x, 16));
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",")})`;
}

// ---------- 1. weights ----------
const wC = $("wC"), wS = $("wS");
for (const k of Object.keys(d.weights)) {
  const b = document.createElement("button");
  b.textContent = k; b.dataset.k = k;
  b.onclick = () => { state.scheme = k; state.w = { ...d.weights[k] }; syncSliders(); update(); };
  $("schemes").appendChild(b);
}
function syncSliders() { wC.value = state.w.C; wS.value = state.w.S; }
function onSlide(e) {
  let c = +wC.value, s = +wS.value;
  if (c + s > 1) { if (e.target === wC) s = 1 - c; else c = 1 - s; wC.value = c; wS.value = s; }
  state.w = { C: c, S: s, R: Math.max(0, 1 - c - s) };
  state.scheme = Object.keys(d.weights).find(k => ["C", "S"].every(j => Math.abs(d.weights[k][j] - state.w[j]) < 0.005)) || null;
  update();
}
wC.oninput = wS.oninput = onSlide;

function layerValues() {
  if (state.layer === "ori") return ori(h, state.w);
  return h[state.layer];
}

function update() {
  const w = state.w;
  $("wC-out").textContent = w.C.toFixed(2); $("wS-out").textContent = w.S.toFixed(2); $("wR-out").textContent = w.R.toFixed(2);
  const bars = $("wbar").children; bars[0].style.flex = w.C; bars[1].style.flex = w.S; bars[2].style.flex = w.R;
  for (const b of $("schemes").children) b.setAttribute("aria-pressed", b.dataset.k === state.scheme);
  $("scheme-note").textContent = state.scheme ? SCHEME_NOTE[state.scheme] : "Custom weights.";
  const v = ori(h, w);
  // H6 table
  const rows = Object.entries(IND).map(([k, lab]) => {
    const r = [spearman(v, h[k]), spearman(ref.W4, h[k]), spearman(ref.W5, h[k])];
    const best = Math.max(...r);
    return `<tr><td>${lab}</td>${r.map(x => `<td class="${x === best ? "best" : ""}">${fmt(x, 3)}</td>`).join("")}</tr>`;
  });
  $("h6").innerHTML = `<tr><th>Indicator</th><th>These weights</th><th>W4 data-derived</th><th>W5 expert-style</th></tr>${rows.join("")}`;
  const cells = cellMap(v, h.cell, h.year, nC);
  $("agree").textContent = `Agreement of the cell ranking with W4: ρ = ${spearman(cells, refCells).toFixed(2)} (the thesis calls the indicator robust to weighting only if every pair of schemes agrees at ρ ≥ 0.70).`;
  drawMap();
  if (state.haul != null) drawHaul(state.haul);
}

// ---------- map ----------
const canvas = $("map"), ctx = canvas.getContext("2d");
const BB = { lon0: -11.6, lon1: -0.9, lat0: 41.7, lat1: 51.9 };
const kx = Math.cos((47 * Math.PI) / 180);
let scale, ox, oy;
function setupCanvas() {
  const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth || 560;
  const sx = W / ((BB.lon1 - BB.lon0) * kx);
  const H = Math.round((BB.lat1 - BB.lat0) * sx);
  canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.height = H + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  scale = sx; ox = BB.lon0; oy = BB.lat1;
}
const px = (lon, lat) => [(lon - ox) * kx * scale, (oy - lat) * scale];
const unpx = (x, y) => [x / (kx * scale) + ox, oy - y / scale];
let lastCells = null;

function drawMap() {
  setupCanvas();
  const W = canvas.clientWidth, H = parseFloat(canvas.style.height);
  ctx.fillStyle = css("--surface-1"); ctx.fillRect(0, 0, W, H);
  // graticule
  ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1; ctx.fillStyle = css("--text-secondary"); ctx.font = "11px system-ui";
  for (let lon = -11; lon <= -1; lon += 2) { const [x] = px(lon, 0); ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); ctx.fillText(`${-lon}°W`, x + 3, H - 4); }
  for (let lat = 43; lat <= 51; lat += 2) { const [, y] = px(0, lat); ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); ctx.fillText(`${lat}°N`, 3, y - 3); }
  // coast
  ctx.strokeStyle = css("--coast"); ctx.lineWidth = 0.8;
  for (const line of d.coast) {
    ctx.beginPath();
    line.forEach(([lo, la], i) => { const [x, y] = px(lo, la); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
  }
  // cells
  const v = layerValues();
  const cells = cellMap(v, h.cell, h.year, nC);
  const vals = cells.filter(x => x != null).sort((a, b) => a - b);
  const lo = vals[Math.floor(0.05 * vals.length)], hi = vals[Math.floor(0.95 * vals.length)];
  const half = 0.05, sz = Math.max(2, 0.1 * scale - 1);
  for (let c = 0; c < nC; c++) {
    if (cells[c] == null) continue;
    const [x, y] = px(d.cells.lon[c] - half, d.cells.lat[c] + half);
    ctx.fillStyle = rampColor((cells[c] - lo) / (hi - lo || 1));
    ctx.fillRect(x, y, sz * kx + 1, sz);
  }
  lastCells = cells;
  // selected haul
  if (state.haul != null) {
    const [x, y] = px(h.lon[state.haul], h.lat[state.haul]);
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 2 * Math.PI);
    ctx.lineWidth = 2; ctx.strokeStyle = css("--surface-1"); ctx.stroke();
    ctx.lineWidth = 2; ctx.strokeStyle = css("--neg"); ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 2 * Math.PI); ctx.stroke();
  }
  const name = $("layer").selectedOptions[0].textContent;
  $("legend").innerHTML = `<span>${lo.toFixed(2)}</span><span class="ramp" style="background:linear-gradient(90deg,${ramp().join(",")})"></span><span>${hi.toFixed(2)}</span><span>${name}, 5th–95th percentile of cells</span>`;
  $("map-caption").textContent = `${vals.length} cells of 0.1°, hauls inside the area of applicability, 2012–2022. Hover a cell for its value; click to inspect the nearest haul. Red circle: selected haul, shown in section 2 (default: the haul with the most plastic items).`;
}

function nearestCell(lon, lat) {
  let best = -1, bd = Infinity;
  for (let c = 0; c < nC; c++) {
    const dd = ((d.cells.lon[c] - lon) * kx) ** 2 + (d.cells.lat[c] - lat) ** 2;
    if (dd < bd) { bd = dd; best = c; }
  }
  return bd < 0.08 ** 2 ? best : -1;
}
function nearestHaul(lon, lat) {
  let best = -1, bd = Infinity;
  for (let i = 0; i < h.lat.length; i++) {
    const dd = ((h.lon[i] - lon) * kx) ** 2 + (h.lat[i] - lat) ** 2;
    if (dd < bd) { bd = dd; best = i; }
  }
  return best;
}
function mouseLonLat(e) { const r = canvas.getBoundingClientRect(); return unpx(e.clientX - r.left, e.clientY - r.top); }
canvas.addEventListener("mousemove", e => {
  const c = nearestCell(...mouseLonLat(e));
  if (c < 0 || lastCells[c] == null) return hideTip();
  showTip(e, `<b>${f2(lastCells[c])}</b> ${$("layer").value === "ori" ? "ORI" : $("layer").value.replace("_a", "-a")}<br>${d.cells.lat[c].toFixed(2)}°N ${Math.abs(d.cells.lon[c]).toFixed(2)}°W · ${nInCell[c]} hauls`);
});
canvas.addEventListener("mouseleave", hideTip);
canvas.addEventListener("click", e => { const i = nearestHaul(...mouseLonLat(e)); state.haul = i; drawMap(); drawHaul(i); });
$("layer").onchange = () => { state.layer = $("layer").value; drawMap(); };
window.addEventListener("resize", () => drawMap());

// ---------- 2. one haul ----------
const QNAME = ["lowest", "second", "middle", "fourth", "highest"];
function drawHaul(i) {
  $("haul-head").innerHTML = `<b>${h.survey[i]} ${h.year[i]}</b> · ${h.lat[i].toFixed(2)}°N ${Math.abs(h.lon[i]).toFixed(2)}°W · depth ${h.depth[i]} m · ${h.plastic_items[i]} plastic items in the net · trawling pressure in the <b>${QNAME[h.trawl_q[i] - 1]} fifth</b> of hauls`;
  const w = state.w, cur = h.C[i] ** w.C * h.S[i] ** w.S * h.R[i] ** w.R;
  const comp = [["Condition C", h.C[i]], ["Resistance proxy S", h.S[i]], ["Recovery R", h.R[i]], ["S-a (E9, exploratory)", h.S_a[i]]];
  const ws = Object.entries(d.weights).map(([k, ww]) => [`ORI ${k}`, h.C[i] ** ww.C * h.S[i] ** ww.S * h.R[i] ** ww.R]);
  $("comp").innerHTML = `<tr><th>Score (0–1)</th><th>This haul</th></tr>` +
    [...comp, ["ORI, these weights", cur], ...ws].map(([k, x]) => `<tr><td>${k}</td><td>${f2(x)}</td></tr>`).join("") +
    `<tr><td>Large fish indicator</td><td>${f2(h.lfi[i])}</td></tr><tr><td>Mean length (cm)</td><td>${h.mean_len[i]?.toFixed(1) ?? "–"}</td></tr>`;
  drawShap(i); drawAle(i);
}

function drawShap(i) {
  const svg = $("shap"); svg.innerHTML = "";
  const rows = h.shap[i], W = svg.clientWidth || 360, rowH = 22, labW = 170, H = rows.length * rowH + 20;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.height = H + "px";
  const m = Math.max(...rows.map(r => Math.abs(r[1]))) || 1, half = (W - labW - 110) / 2, cx = labW + 55 + half;
  svgEl("line", { x1: cx, x2: cx, y1: 0, y2: H - 14, stroke: css("--grid"), "stroke-width": 1 }, svg);
  rows.forEach(([f, v], k) => {
    const y = k * rowH + 4, len = (Math.abs(v) / m) * half;
    const t = svgEl("text", { x: labW - 6, y: y + 13, "text-anchor": "end" }, svg); t.textContent = d.features[f];
    const r = svgEl("rect", { x: v >= 0 ? cx : cx - len, y: y + 3, width: Math.max(len, 1), height: rowH - 8, rx: 3, fill: v >= 0 ? css("--pos") : css("--neg") }, svg);
    const vt = svgEl("text", { x: v >= 0 ? cx + len + 4 : cx - len - 4, y: y + 13, "text-anchor": v >= 0 ? "start" : "end", class: "val" }, svg);
    vt.textContent = fmt(v, 3);
    r.addEventListener("mousemove", e => showTip(e, `${d.features[f]}: <b>${fmt(v, 3)}</b>`)); r.addEventListener("mouseleave", hideTip);
  });
  const lg = svgEl("text", { x: cx, y: H - 2, "text-anchor": "middle" }, svg); lg.textContent = "← lowers prediction · raises prediction →";
}

function drawAle(i) {
  const box = $("ale"); box.innerHTML = "";
  const own = { log_plastic_density: h.log_plastic_density[i], log_nonplastic_density: h.log_nonplastic_density[i] };
  for (const [f, a] of Object.entries(d.ale)) {
    const fig = document.createElement("figure"), svg = document.createElementNS(NS, "svg");
    const W = 170, H = 110, P = { l: 30, r: 6, t: 6, b: 18 };
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const ymin = Math.min(...a.y, -0.05), ymax = Math.max(...a.y, 0.05);
    const X = x => P.l + ((x - a.x[0]) / (a.x.at(-1) - a.x[0])) * (W - P.l - P.r);
    const Y = y => P.t + (1 - (y - ymin) / (ymax - ymin)) * (H - P.t - P.b);
    svgEl("line", { x1: P.l, x2: W - P.r, y1: Y(0), y2: Y(0), stroke: css("--grid") }, svg);
    for (const yv of [ymin, ymax]) { const t = svgEl("text", { x: P.l - 3, y: Y(yv) + 4, "text-anchor": "end" }, svg); t.textContent = yv.toFixed(2); }
    svgEl("path", { d: a.x.map((x, k) => `${k ? "L" : "M"}${X(x)},${Y(a.y[k])}`).join(""), fill: "none", stroke: css("--series-1"), "stroke-width": 2 }, svg);
    const xl = svgEl("text", { x: (W + P.l) / 2, y: H - 3, "text-anchor": "middle" }, svg); xl.textContent = "log(1 + pressure)";
    if (f in own && own[f] <= a.x.at(-1)) {
      const xv = own[f], yv = a.y[a.x.findIndex(x => x >= xv)] ?? a.y.at(-1);
      svgEl("circle", { cx: X(xv), cy: Y(yv), r: 4.5, fill: css("--neg"), stroke: css("--surface-1"), "stroke-width": 2 }, svg);
    }
    const cap = document.createElement("figcaption");
    cap.textContent = a.label + (f === "log_trawl_h_3x3" ? ` (this haul: ${QNAME[h.trawl_q[i] - 1]} fifth)` : "");
    fig.append(svg, cap); box.appendChild(fig);
  }
}

// ---------- 3. components ----------
function drawC28() {
  const comps = { C: "Condition C", S: "Resistance proxy S", R: "Recovery R" };
  const inds = ["Large fish indicator", "Mean length", "Mean maximum length"];
  const rows = Object.entries(comps).map(([c, lab]) => {
    const r = d.c28.filter(x => x.component === c), ok = r.filter(x => x.ok).length >= 2;
    return `<tr><td>${lab}</td>${inds.map(k => `<td>${fmt(r.find(x => x.indicator === k).rho, 2)}</td>`).join("")}<td><b>${ok ? "Yes" : "No"}</b></td></tr>`;
  });
  $("c28").innerHTML = `<tr><th>Component</th><th>LFI</th><th>Mean length</th><th>MML</th><th>Validated</th></tr>${rows.join("")}`;
}

function drawE9() {
  const svg = $("e9"); svg.innerHTML = "";
  const W = svg.clientWidth || 460, H = 220, P = { l: 40, r: 90, t: 10, b: 36 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.style.height = H + "px";
  const X = k => P.l + (k / 4) * (W - P.l - P.r), Y = y => P.t + (1 - (y - 0.5) / 0.4) * (H - P.t - P.b);
  for (const yv of [0.5, 0.6, 0.7, 0.8, 0.9]) {
    svgEl("line", { x1: P.l, x2: W - P.r, y1: Y(yv), y2: Y(yv), stroke: css("--grid") }, svg);
    const t = svgEl("text", { x: P.l - 5, y: Y(yv) + 4, "text-anchor": "end" }, svg); t.textContent = yv.toFixed(1);
  }
  QNAME.forEach((q, k) => { const t = svgEl("text", { x: X(k), y: H - 20, "text-anchor": "middle" }, svg); t.textContent = q; });
  const xl = svgEl("text", { x: (W - P.r + P.l) / 2, y: H - 4, "text-anchor": "middle" }, svg); xl.textContent = "fifth of hauls by trawling pressure";
  const series = [["S", "S (own pressure)", "--series-1"], ["S_a", "S-a (common window)", "--series-2"]];
  for (const [k, lab, col] of series) {
    const ys = d.e9_by_trawl_q[k];
    svgEl("path", { d: ys.map((y, j) => `${j ? "L" : "M"}${X(j)},${Y(y)}`).join(""), fill: "none", stroke: css(col), "stroke-width": 2 }, svg);
    ys.forEach((y, j) => {
      const c = svgEl("circle", { cx: X(j), cy: Y(y), r: 4.5, fill: css(col), stroke: css("--surface-1"), "stroke-width": 2 }, svg);
      c.addEventListener("mousemove", e => showTip(e, `${lab}, ${QNAME[j]} fifth: <b>${y.toFixed(3)}</b> (mean)`)); c.addEventListener("mouseleave", hideTip);
    });
    const t = svgEl("text", { x: X(4) + 8, y: Y(ys[4]) + 4, class: "val" }, svg); t.textContent = lab.split(" ")[0];
  }
  const legend = document.createElement("p"); legend.className = "hint";
  legend.innerHTML = `Mean score by fifth of trawling pressure, 1,905 hauls. <span style="color:${css("--series-1")}">■</span> S, resistance proxy at the haul's own pressure · <span style="color:${css("--series-2")}">■</span> S-a, same pressure window for every haul (E9). Out of fold, the two pressure values predict 61% of the variance of S and none of S-a.`;
  svg.after(legend);
}

const fromHash = location.hash.slice(1).toUpperCase();
if (d.weights[fromHash]) { state.scheme = fromHash; state.w = { ...d.weights[fromHash] }; }
window.addEventListener("hashchange", () => { const k = location.hash.slice(1).toUpperCase(); if (d.weights[k]) { state.scheme = k; state.w = { ...d.weights[k] }; syncSliders(); update(); } });
syncSliders();
drawC28(); drawE9();
const start = h.plastic_items.indexOf(Math.max(...h.plastic_items));
state.haul = start;
update();
drawHaul(start);
