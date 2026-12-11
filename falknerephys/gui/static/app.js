// FalknerEphys GUI: presentation only. Every number comes from the Python server (/api/...).
"use strict";
{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const color = name => { const e = document.createElement("i"); e.style.color = `var(${name})`; document.body.append(e); const c = getComputedStyle(e).color; e.remove(); return c; };
const fmtBytes = b => b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${(b / 1e6).toFixed(0)} MB`;

async function api(url, opts) {
  const r = await fetch(url, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || body.detail || `${r.status} ${r.statusText}`);
  return body;
}
const q = params => new URLSearchParams(params).toString();
function showMsg(text) { $("msg").textContent = text; $("msg").hidden = !text; }

const st = {path: "", rec: null, probe: null, shank: 0, center: 0, nch: 32, win: 0.1, t: 0, gain: 200,
            trace: null, traceReq: 0, daq: null, sorting: null, polls: {}};

// ------------------------------------------------------------------ tabs
function tab(name) {
  for (const t of TABS) {
    $("tab-" + t).setAttribute("aria-selected", t === name);
    $("pane-" + t).hidden = t !== name;
  }
  history.replaceState(null, "", "#" + name);
  if (name === "sorting") loadSorting();
  else if (name === "curation") loadCuration();
  else if (name === "register") loadRegister();
  else if (name === "analysis") loadAnalysis();
  else drawAll();
}
const TABS = ["recording", "sorting", "curation", "register", "analysis"];
for (const t of TABS) $("tab-" + t).onclick = () => tab(t);

// ------------------------------------------------------------------ recording
async function loadRecording(path) {
  showMsg("");
  st.path = path; st.rec = null; st.sorting = null; st.trace = null; st.daq = null;
  $("rec").hidden = true; $("rec-empty").hidden = false; $("rec-empty").textContent = "Reading the recording's .meta files…";
  try { localStorage.setItem("fe-path", path); } catch {}
  try {
    st.rec = await api("/api/recording?" + q({path}));
  } catch (e) { $("rec-empty").textContent = "Type a recording folder above and press Load."; showMsg(e.message); return; }
  const rec = st.rec, probes = Object.keys(rec.probes);
  $("rec-empty").hidden = true; $("rec").hidden = false;
  $("streams").tBodies[0].innerHTML = rec.streams.map(s =>
    `<tr><td>${esc(s.name)}</td><td class="n">${s.fs.toLocaleString(undefined, {maximumFractionDigits: 1})}</td><td class="n">${s.n_chans}</td><td class="n">${s.has_bin ? fmtBytes(s.size_bytes) : "no .bin"}</td></tr>`).join("");
  const longest = Math.max(...rec.streams.map(s => s.duration_s));
  $("dur").textContent = `${(longest / 60).toFixed(1)} min`;
  $("sortnote").textContent = rec.sortings.length ? `${rec.sortings.length} sorting(s) found` : "Not sorted yet";
  $("probesel").innerHTML = probes.map(p => `<option>${esc(p)}</option>`).join("");
  $("probesel-l").hidden = probes.length < 2;
  const daqs = rec.streams.flatMap(s => s.has_bin ? s.analog.map(a => ({stream: s.name, column: a.column, label: `${s.name} ${a.label}`})) : []);
  $("daqsel").innerHTML = daqs.map((d, i) => `<option value="${i}">${esc(d.label)}</option>`).join("");
  $("daqsel").dataset.list = JSON.stringify(daqs);
  $("daqsel").parentElement.parentElement.hidden = !daqs.length; $("daq").hidden = !daqs.length;
  if (!probes.length) { showMsg("No probe (.ap.meta) in this recording."); return; }
  selectProbe(probes[0]);
  if (daqs.length) loadDaq(0);
  if (!$("pane-sorting").hidden) loadSorting();
  if (!$("pane-curation").hidden) loadCuration();
  if (!$("pane-register").hidden) loadRegister();
  if (!$("pane-analysis").hidden) loadAnalysis();
}

function probeStream() { return st.rec.streams.find(s => s.name === st.probe); }

function selectProbe(name) {
  st.probe = name;
  const p = st.rec.probes[name];
  st.byShank = {};
  p.shank.forEach((s, i) => (st.byShank[s] = st.byShank[s] || []).push(i));
  for (const s in st.byShank) st.byShank[s].sort((a, b) => p.y[a] - p.y[b] || p.x[a] - p.x[b]);
  st.shank = Math.min(...p.shank); st.center = Math.floor(st.byShank[st.shank].length / 2);
  const s = probeStream();
  st.t = Math.min(st.t, Math.max(0, s.duration_s - st.win));
  if (!s.has_bin) showMsg(`${name}: no .ap.bin (sorted-only recording), so there are no raw traces to show.`);
  fetchTraces();
}

function chans() {  // indices into the probe's contact list, sorted by depth
  const list = st.byShank[st.shank], n = Math.min(st.nch, list.length);
  const a = Math.max(0, Math.min(list.length - n, st.center - Math.floor(n / 2)));
  st.center = a + Math.floor(n / 2);
  return list.slice(a, a + n);
}

let traceTimer = null;
function fetchTraces() {
  clearTimeout(traceTimer);
  traceTimer = setTimeout(doFetchTraces, 120);
  drawProbe();
}
async function doFetchTraces() {
  const s = probeStream(); if (!s || !s.has_bin) return;
  const p = st.rec.probes[st.probe], idx = chans();
  st.t = Math.max(0, Math.min(st.t, s.duration_s - st.win));
  $("tstart").value = st.t.toFixed(3);
  const req = ++st.traceReq;
  $("tracebusy").hidden = false;
  try {
    const d = await api("/api/traces?" + q({path: st.path, stream: st.probe, t_start: st.t, t_end: st.t + st.win,
      channels: idx.map(i => p.columns[i]).join(","), width: Math.max(200, Math.floor($("trace").clientWidth - 60))}));
    if (req !== st.traceReq) return;
    st.trace = {...d, idx};
    $("scopenote").textContent = `${st.probe} · shank ${st.shank} · high-pass 300 Hz + CAR`;
    drawTrace(); drawDaq();
  } catch (e) { if (req === st.traceReq) showMsg(e.message); }
  finally { if (req === st.traceReq) $("tracebusy").hidden = true; }
}

function drawTrace() {
  const fig = $("trace"), c = fig.querySelector("canvas"), r = devicePixelRatio || 1, W = fig.clientWidth, H = fig.clientHeight;
  c.width = W * r; c.height = H * r;
  const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
  const d = st.trace; if (!d) return;
  const p = st.rec.probes[st.probe], L = 44, B = 22, pw = W - L - 8, ph = H - B - 6;
  const ink = color("--ink"), mute = color("--mute"), rule = color("--rule");
  g.font = "11px 'Segoe UI',system-ui,sans-serif"; g.lineWidth = 1;
  const dur = d.t_end - d.t_start, ms0 = d.t_start * 1000;
  const step = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].find(s => dur * 1000 / s <= 8);
  g.strokeStyle = rule; g.fillStyle = mute;
  for (let t = Math.ceil(ms0 / step) * step; t <= ms0 + dur * 1000; t += step) {
    const x = L + (t - ms0) / (dur * 1000) * pw;
    g.beginPath(); g.moveTo(x, 6); g.lineTo(x, 6 + ph); g.stroke();
    if (x + 40 < W) g.fillText(t >= 10000 ? `${(t / 1000).toFixed(step < 1000 ? 2 : 0)} s` : `${t} ms`, x - 14, H - 6);
  }
  const n = d.channels.length, rowH = ph / n, k = rowH * 1.6 / st.gain, cols = d.lo[0].length, dx = pw / cols;
  g.strokeStyle = ink;
  for (let row = 0; row < n; row++) {
    const y0 = 6 + ph - (row + 0.5) * rowH, lo = d.lo[row], hi = d.hi[row];
    if (n <= 48 || row % 2 === 0) { g.fillStyle = mute; g.fillText(`${p.y[d.idx[row]].toFixed(0)}`, 4, y0 + 4); }
    g.beginPath();
    for (let x = 0; x < cols; x++) {
      const px = L + x * dx + 0.5;
      g.moveTo(px, y0 - hi[x] * k); g.lineTo(px, y0 - lo[x] * k + 0.5);
    }
    g.stroke();
  }
  g.fillStyle = mute; g.fillText("µm", 4, H - 6);
}

function drawProbe() {
  const fig = $("probe"), W = fig.clientWidth, H = fig.clientHeight, p = st.rec && st.rec.probes[st.probe];
  if (!p || !W) return;
  const x0 = Math.min(...p.x) - 20, x1 = Math.max(...p.x) + 20, y0 = Math.min(...p.y) - 30, y1 = Math.max(...p.y) + 15;
  const sx = v => (v - x0) / (x1 - x0) * W, sy = v => H - 22 - (v - y0) / (y1 - y0) * (H - 30);
  const sel = new Set(chans());
  const cw = Math.max(3, Math.min(9, W / ((x1 - x0) / 32) * 0.45)), chh = Math.max(2, (H - 30) / ((y1 - y0) / 15) * 0.8);
  let s = "";
  for (const k of Object.keys(st.byShank)) {
    const l = st.byShank[k], xm = l.reduce((a, i) => a + p.x[i], 0) / l.length;
    const top = Math.max(...l.map(i => p.y[i])), bot = Math.min(...l.map(i => p.y[i]));
    s += `<path d="M${sx(xm) - cw * 2.2},${sy(top) - 6}V${sy(bot) + 6}L${sx(xm)},${sy(bot) + 16}L${sx(xm) + cw * 2.2},${sy(bot) + 6}V${sy(top) - 6}Z" fill="var(--soft)" stroke="${+k === st.shank ? "var(--red)" : "var(--rule)"}"/>`;
    if (p.n_shanks > 1) s += `<text x="${sx(xm)}" y="${H - 2}" text-anchor="middle">${k}</text>`;
  }
  p.x.forEach((x, i) => { s += `<rect x="${sx(x) - cw / 2}" y="${sy(p.y[i]) - chh / 2}" width="${cw}" height="${chh}" fill="${sel.has(i) ? "var(--red)" : "var(--mute)"}" opacity="${sel.has(i) ? 1 : 0.5}"/>`; });
  fig.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${s}</svg>`;
  fig.onclick = e => {
    const r = fig.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    let best = 0, bd = Infinity;
    p.x.forEach((x, i) => { const dd = (sx(x) - px) ** 2 + (sy(p.y[i]) - py) ** 2; if (dd < bd) { bd = dd; best = i; } });
    st.shank = p.shank[best]; st.center = st.byShank[st.shank].indexOf(best); fetchTraces();
  };
}

async function loadDaq(i) {
  const d = JSON.parse($("daqsel").dataset.list || "[]")[i]; if (!d) return;
  st.daq = null; $("daq").innerHTML = `<svg><text x="0" y="40">Reading ${esc(d.label)} across the session…</text></svg>`;
  try { st.daq = await api("/api/envelope?" + q({path: st.path, stream: d.stream, column: d.column})); st.daq.label = d.label; drawDaq(); }
  catch (e) { $("daq").innerHTML = `<svg><text x="0" y="40">${esc(e.message)}</text></svg>`; }
}

function drawDaq() {
  const fig = $("daq"), o = st.daq, W = fig.clientWidth, H = fig.clientHeight;
  if (!o || !W) return;
  const L = 44, B = 18, lo = Math.min(...o.lo), hi = Math.max(...o.hi), T = o.duration_s;
  const sx = t => L + t / T * (W - L - 8), sy = v => 6 + (1 - (v - lo) / ((hi - lo) || 1)) * (H - B - 8);
  let d = "";
  o.t.forEach((t, i) => { d += `M${sx(t).toFixed(1)},${sy(o.hi[i]).toFixed(1)}V${(sy(o.lo[i]) + 0.5).toFixed(1)}`; });
  const stepMin = [1, 2, 5, 10, 15, 30, 60].find(m => T / 60 / m <= (W < 520 ? 4 : 8)) || 60;
  let ticks = "";
  for (let t = 0; t <= T; t += stepMin * 60) ticks += `<text x="${sx(t)}" y="${H - 2}" text-anchor="middle">${t / 60} min</text>`;
  const x = sx(st.t);
  fig.innerHTML = `<svg viewBox="0 0 ${W} ${H}"><path d="${d}" stroke="var(--ink)"/>` +
    `<rect x="${x - 1}" y="2" width="${Math.max(2, sx(st.t + st.win) - x)}" height="${H - B - 2}" fill="var(--red)"/>` +
    `<text x="0" y="${sy(hi) + 10}">${hi.toPrecision(2)} ${esc(o.units)}</text><text x="0" y="${sy(lo)}">${lo.toPrecision(2)}</text>${ticks}</svg>`;
  fig.onclick = e => { const r = fig.getBoundingClientRect(); st.t = Math.max(0, (e.clientX - r.left - L) / (W - L - 8) * T - st.win / 2); fetchTraces(); };
}

function drawAll() { if (st.rec && !$("pane-recording").hidden) { drawProbe(); drawTrace(); drawDaq(); } }

$("pathform").onsubmit = e => { e.preventDefault(); const p = $("path").value.trim(); if (p) loadRecording(p); };
$("probesel").onchange = e => selectProbe(e.target.value);
$("win").onchange = e => { st.win = +e.target.value; fetchTraces(); };
$("tstart").onchange = e => { st.t = +e.target.value || 0; fetchTraces(); };
$("prev").onclick = () => { st.t -= st.win; fetchTraces(); };
$("next").onclick = () => { st.t += st.win; fetchTraces(); };
$("gain").oninput = e => { st.gain = +e.target.value; $("gainv").textContent = `±${st.gain} µV`; drawTrace(); };
$("gainv").textContent = `±${st.gain} µV`;
$("daqsel").onchange = e => loadDaq(+e.target.value);

// ------------------------------------------------------------------ spike sorting
async function loadSorting() {
  if (!st.rec) { $("sort-empty").hidden = false; $("sort-empty").textContent = "Load a recording first."; $("sortcards").innerHTML = ""; $("sortdev").hidden = true; return; }
  if (st.sorting && st.sorting.path === st.path) return;
  $("sort-empty").hidden = false; $("sort-empty").textContent = "Checking Kilosort4 and the GPU…"; $("sortcards").innerHTML = "";
  const path = st.path;
  let info;
  try { info = await api("/api/sorting?" + q({path})); } catch (e) { $("sort-empty").textContent = e.message; return; }
  if (path !== st.path) return;
  st.sorting = {...info, path};
  $("sort-empty").hidden = !!info.probes.length;
  $("sort-empty").textContent = "No .ap.bin to sort in this recording.";
  $("sortdev").hidden = !info.device_warning; $("sortdev").textContent = info.device_warning ? "Device check: " + info.device_warning : "";
  $("sortcards").innerHTML = info.probes.map((p, i) => `
    <div class="card sortcard" id="ks${i}">
      <header><h2>Kilosort4 · ${esc(p.stream)}</h2><span class="note">${p.sorted ? "already sorted" : "not sorted yet"}${info.device ? " · device " + esc(info.device) : ""}</span></header>
      <dl class="kv">
        <dt>Input</dt><dd><code>${esc(p.bin_path)}</code></dd>
        <dt>Output</dt><dd><code>${esc(p.out_dir)}</code></dd>
        <dt><label for="bs${i}">Batch size</label></dt><dd><input id="bs${i}" type="number" value="60000" step="1000" min="1000"></dd>
        <dt><label for="nb${i}">Drift blocks</label></dt><dd><input id="nb${i}" type="number" value="5" min="0"></dd>
        <dt><label for="dev${i}">Device</label></dt><dd><select id="dev${i}"><option value="auto">auto (GPU if usable)</option><option value="cpu">cpu</option><option value="cuda">cuda</option></select></dd>
      </dl>
      <div class="row"><button class="go" id="run${i}">${p.sorted ? "Sort again" : "Run Kilosort4"}</button><button id="cancel${i}" hidden>Cancel</button><span class="status" id="stat${i}"></span></div>
      <pre id="log${i}" hidden></pre>
    </div>`).join("");
  info.probes.forEach((p, i) => {
    $("run" + i).onclick = () => startSort(i);
    if (p.running_job) watchJob(i, p.running_job);
  });
}

async function startSort(i) {
  const p = st.sorting.probes[i];
  if (p.sorted && !confirmInline(i)) return;
  try {
    const job = await api("/api/jobs", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({task: "kilosort", kwargs: {bin_path: p.bin_path, batch_size: +$("bs" + i).value,
        num_blocks: +$("nb" + i).value, device: $("dev" + i).value}})});
    $("log" + i).textContent = "";
    watchJob(i, job.id);
  } catch (e) { $("stat" + i).textContent = e.message; }
}

function confirmInline(i) {  // second click confirms re-sorting over an existing sorting
  const b = $("run" + i);
  if (b.dataset.armed) { delete b.dataset.armed; return true; }
  b.dataset.armed = "1"; b.textContent = "Click again to overwrite";
  setTimeout(() => { delete b.dataset.armed; b.textContent = "Sort again"; }, 4000);
  return false;
}

function watchJob(i, id) {
  const log = $("log" + i), run = $("run" + i), cancel = $("cancel" + i), stat = $("stat" + i);
  log.hidden = false; run.disabled = true; cancel.hidden = false;
  cancel.onclick = () => api(`/api/jobs/${id}/cancel`, {method: "POST"}).catch(e => (stat.textContent = e.message));
  let since = 0;
  clearInterval(st.polls[i]);
  const poll = async () => {
    let j;
    try { j = await api(`/api/jobs/${id}?since=${since}`); } catch (e) { stat.textContent = e.message; return; }
    since = j.next;
    if (j.lines.length) {
      const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
      log.textContent += j.lines.join("\n") + "\n";
      if (atEnd) log.scrollTop = log.scrollHeight;
    }
    const mins = ((j.ended || Date.now() / 1000) - j.started) / 60;
    stat.textContent = `Job ${j.id}: ${j.status} · ${mins.toFixed(1)} min`;
    if (j.status !== "running") {
      clearInterval(st.polls[i]); run.disabled = false; cancel.hidden = true;
      if (j.status === "done") { st.sorting.probes[i].sorted = true; $("ks" + i).querySelector(".note").textContent = "sorted"; run.textContent = "Sort again"; }
    }
  };
  poll(); st.polls[i] = setInterval(poll, 1000);
}

// ------------------------------------------------------------------ curation
const LBL = {good: "Good", mua: "MUA", noise: "Noise"};
const cur = {info: null, sorting: "", rows: [], sel: null, unit: null, unitReq: 0, sortKey: "shank", sortDir: 1, filter: "all", poll: null};

async function loadCuration(force) {
  if (!st.rec) { $("cur-empty").hidden = false; $("cur-empty").textContent = "Load a recording first."; $("cur").hidden = true; return; }
  let rec = st.rec;
  try { rec = st.rec = await api("/api/recording?" + q({path: st.path})); } catch {}  // refresh: a sort may have finished
  const list = rec.sortings.map(s => s.path);
  if (!list.length) { $("cur-empty").hidden = false; $("cur-empty").textContent = "No sorting in this recording yet: run Kilosort4 in the Spike sorting tab."; $("cur").hidden = true; return; }
  $("cursel").innerHTML = list.map(p => `<option>${esc(p)}</option>`).join("");
  $("cursel-l").hidden = list.length < 2;
  const want = list.includes(cur.sorting) ? cur.sorting : list[0];
  $("cursel").value = want;
  if (force || want !== cur.sorting || !cur.info) await openSorting(want);
}

async function openSorting(sorting) {
  cur.sorting = sorting; cur.info = null; cur.sel = null; cur.unit = null; cur.unitReq++;
  $("cur-empty").hidden = false; $("cur-empty").textContent = "Computing unit metrics…"; $("cur").hidden = true;
  let info;
  try { info = await api("/api/curation?" + q({sorting})); } catch (e) { $("cur-empty").textContent = e.message; return; }
  if (sorting !== cur.sorting) return;
  cur.info = info;
  const u = info.units;
  cur.rows = u.id.map((id, i) => Object.fromEntries(Object.keys(u).map(k => [k, u[k] ? u[k][i] : null])));
  $("cur-empty").hidden = true; $("cur").hidden = false;
  $("phycmd").textContent = info.phy_command;
  $("bcrun").textContent = info.bombcell ? "Run Bombcell again" : "Run Bombcell";
  $("bcrun").disabled = !info.has_raw;
  $("bcrun").title = info.has_raw ? "Bombcell's quality labels (a few minutes)" : "Needs the raw .ap.bin next to the sorting";
  $("units").querySelector('[data-k="bc_label"]').hidden = !info.bombcell;
  drawCounts(); drawUnits();
  if (info.running_job) watchBombcell(info.running_job);
  const first = visibleRows()[0];
  if (first) selectUnit(first.id);
}

function drawCounts() {
  const c = {good: 0, mua: 0, noise: 0, none: 0};
  for (const r of cur.rows) c[r.label || "none"]++;
  const info = cur.info, bc = info.bombcell;
  $("curcounts").innerHTML = `<b>${cur.rows.length}</b> units · ` +
    ["good", "mua", "noise"].map(k => `<span class="pill ${k}">${c[k]} ${LBL[k]}</span>`).join(" ") +
    (c.none ? ` <span class="pill">${c.none} unlabeled</span>` : "") +
    (bc ? ` · Bombcell: ${bc.counts.good} GOOD, ${bc.counts.mua} MUA, ${bc.counts.noise} NOISE${bc.counts["non-soma"] ? `, ${bc.counts["non-soma"]} NON-SOMA` : ""}` : " · Bombcell not run");
  $("curstate").textContent = info.curated ? "curated labels" : "Kilosort's automatic labels: not curated yet";
}

function visibleRows() {
  const f = cur.filter, k = cur.sortKey, d = cur.sortDir;
  const keep = r => f === "all" ? true : f === "none" ? !r.label : f === "bcgood" ? r.bc_label === "GOOD" :
    f === "disagree" ? (r.label === "good") !== (r.bc_label === "GOOD") : r.label === f;
  const val = r => r[k] === null || r[k] === undefined ? "" : r[k];
  const tie = (a, b) => a.shank - b.shank || (a.depth || 0) - (b.depth || 0) || a.id - b.id;
  return cur.rows.filter(keep).sort((a, b) => { const x = val(a), y = val(b); return x < y ? -d : x > y ? d : tie(a, b); });
}

const fmt = (v, nd) => v === null || v === undefined ? "–" : (+v).toFixed(nd);
function drawUnits() {
  const bc = !!cur.info.bombcell;
  for (const th of $("units").tHead.rows[0].cells) th.dataset.sort = th.dataset.k === cur.sortKey ? (cur.sortDir > 0 ? "asc" : "desc") : "";
  $("units").tBodies[0].innerHTML = visibleRows().map(r => `
    <tr data-id="${r.id}" class="${r.id === cur.sel ? "sel" : ""}">
      <td class="n">${r.id}</td><td class="n">${r.shank}</td><td class="n">${fmt(r.depth, 0)}</td><td class="n">${r.n_spikes}</td>
      <td class="n">${fmt(r.fr_hz, 1)}</td><td class="n">${fmt(r.amp, 1)}</td><td class="n">${r.isi_viol === null ? "–" : (100 * r.isi_viol).toFixed(1) + "%"}</td>
      <td class="n">${fmt(r.presence_ratio, 2)}</td><td class="n">${fmt(r.ks_contam, 0)}</td><td>${esc(r.ks_label || "")}</td>
      ${bc ? `<td>${esc(r.bc_label || "–")}</td>` : ""}<td>${r.label ? `<span class="pill ${r.label}">${LBL[r.label]}</span>` : ""}</td>
    </tr>`).join("");
}

$("units").tHead.onclick = e => {
  const k = e.target.closest("th") && e.target.closest("th").dataset.k; if (!k) return;
  cur.sortDir = cur.sortKey === k ? -cur.sortDir : 1; cur.sortKey = k; drawUnits();
};
$("units").tBodies[0].onclick = e => { const tr = e.target.closest("tr"); if (tr) selectUnit(+tr.dataset.id); };
$("curfilter").onchange = e => { cur.filter = e.target.value; drawUnits(); };
$("cursel").onchange = e => openSorting(e.target.value);

async function selectUnit(id) {
  cur.sel = id;
  for (const tr of $("units").tBodies[0].rows) tr.classList.toggle("sel", +tr.dataset.id === id);
  const tr = $("units").querySelector(`tr[data-id="${id}"]`); if (tr) tr.scrollIntoView({block: "nearest"});
  const r = cur.rows.find(x => x.id === id);
  $("unit-title").textContent = `Unit ${id}`;
  $("unit-note").textContent = `shank ${r.shank} · ${fmt(r.depth, 0)} µm · channel ${r.channel} · ${r.n_spikes} spikes`;
  drawLabelBar();
  const req = ++cur.unitReq;
  $("unit").classList.add("loading");
  try {
    const d = await api("/api/curation/unit?" + q({sorting: cur.sorting, cluster: id}));
    if (req !== cur.unitReq) return;
    cur.unit = d; drawUnitViews();
  } catch (e) { if (req === cur.unitReq) showMsg(e.message); }
  finally { if (req === cur.unitReq) $("unit").classList.remove("loading"); }
}

function drawLabelBar() {
  const r = cur.rows.find(x => x.id === cur.sel);
  for (const b of $("unit").querySelectorAll(".labelbar button")) b.setAttribute("aria-pressed", r && (r.label || "") === b.dataset.label && !!b.dataset.label);
}

async function setLabel(label) {
  const r = cur.rows.find(x => x.id === cur.sel); if (!r) return;
  const before = r.label, order = visibleRows().map(x => x.id), at = order.indexOf(r.id);
  r.label = label || null; drawLabelBar(); drawCounts(); drawUnits();
  try {
    const res = await api("/api/curation/labels", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({sorting: cur.sorting, labels: {[r.id]: label || null}})});
    cur.info.curated = res.curated; drawCounts();
  } catch (e) { r.label = before; drawLabelBar(); drawCounts(); drawUnits(); showMsg("Label not saved: " + e.message); return; }
  if ($("advance").checked) {
    const next = visibleRows().map(x => x.id), i = next.indexOf(r.id);
    const go = i >= 0 ? next[i + 1] : next[Math.min(at, next.length - 1)];
    if (go !== undefined) selectUnit(go);
  }
}
for (const b of $("unit").querySelectorAll(".labelbar button")) b.onclick = () => setLabel(b.dataset.label);

function moveSel(step) {
  const ids = visibleRows().map(x => x.id); if (!ids.length) return;
  const i = ids.indexOf(cur.sel);
  selectUnit(ids[Math.max(0, Math.min(ids.length - 1, i < 0 ? 0 : i + step))]);
}
document.addEventListener("keydown", e => {
  if ($("pane-curation").hidden || !cur.info || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.target.closest && e.target.closest("input, select, textarea, summary")) return;
  const k = e.key.toLowerCase();
  if (k === "arrowdown" || k === "j") { e.preventDefault(); moveSel(1); }
  else if (k === "arrowup" || k === "k") { e.preventDefault(); moveSel(-1); }
  else if (k === "g") setLabel("good");
  else if (k === "m") setLabel("mua");
  else if (k === "n") setLabel("noise");
});

function svgFig(id) { const f = $(id); return {f, W: f.clientWidth, H: f.clientHeight}; }

function drawUnitViews() {
  const d = cur.unit; if (!d || !cur.info || $("pane-curation").hidden || !$("acg").clientWidth) return;
  drawWave(d); drawAcg(d); drawAmps(d); drawBombcell(d);
}

function drawWave(d) {
  const {f, W, H} = svgFig("wave"), w = d.waveforms;
  if (!w) { f.innerHTML = `<svg><text x="0" y="20">No templates in this sorting.</text></svg>`; return; }
  const raw = !!w.raw_mean, main = raw ? w.raw_mean : w.template;
  $("wave-cap").textContent = raw ? `Waveforms: mean of ${w.n_raw} raw spikes (${w.raw.length} shown), Kilosort template (red, scaled to match)` : "Template (no raw .ap.bin: raw spikes not shown)";
  const xs = [...new Set(w.x)].sort((a, b) => a - b), ys = [...new Set(w.y)].sort((a, b) => a - b);
  // one time axis for both: sample offsets from the spike time, as the server gives them
  const nT = w.template[0].length, nR = raw ? main[0].length : nT, s0 = raw ? Math.min(w.raw_start, w.template_start) : w.template_start;
  const s1 = raw ? Math.max(w.raw_start + nR, w.template_start + nT) : w.template_start + nT, ns = s1 - s0;
  const cw = (W - 16) / xs.length, rh = (H - 22) / ys.length;
  const peak = Math.max(...main.map(r => Math.max(...r.map(v => Math.abs(v || 0))))) || 1;
  const k = rh * 0.9 / peak;  // the biggest deflection fills ~90% of a row
  // template on raw's scale: match peak-to-peak on the peak channel
  const pi = main.map(r => Math.max(...r) - Math.min(...r)).reduce((b, v, i, a) => v > a[b] ? i : b, 0);
  const tpp = Math.max(...w.template[pi]) - Math.min(...w.template[pi]);
  const tk = raw && tpp ? (Math.max(...main[pi]) - Math.min(...main[pi])) / tpp : 1;
  const path = (row, scale, ci, start) => {
    const dx = cw * 0.88 / (ns - 1), x0 = 8 + xs.indexOf(w.x[ci]) * cw + cw * 0.06 + (start - s0) * dx;
    const y0 = 8 + (ys.length - 1 - ys.indexOf(w.y[ci]) + 0.5) * rh;
    return row.map((v, j) => `${j ? "L" : "M"}${(x0 + j * dx).toFixed(1)},${(y0 - (v || 0) * scale * k).toFixed(1)}`).join("");
  };
  let s = "";
  if (raw && w.raw) for (const spike of w.raw) s += `<path d="${spike.map((row, ci) => path(row, 1, ci, w.raw_start)).join("")}" stroke="var(--mute)" stroke-width="0.6" opacity="0.35"/>`;
  if (raw) s += `<path d="${main.map((row, ci) => path(row, 1, ci, w.raw_start)).join("")}" stroke="var(--ink)" stroke-width="1.6"/>`;
  s += `<path d="${w.template.map((row, ci) => path(row, tk, ci, w.template_start)).join("")}" stroke="var(--red)" stroke-width="1.3" ${raw ? 'stroke-dasharray="4 2"' : ""}/>`;
  w.channels.forEach((c, ci) => { s += `<text x="${8 + xs.indexOf(w.x[ci]) * cw + 2}" y="${8 + (ys.length - 1 - ys.indexOf(w.y[ci])) * rh + 11}" class="tiny">${c}</text>`; });
  if (raw) {
    const bar = [10, 20, 50, 100, 200, 500].find(b => b * k > rh * 0.3) || 500;
    s += `<path d="M${W - 6},${H - 4}v${-bar * k}" stroke="var(--ink)" stroke-width="2"/><text x="${W - 10}" y="${H - 4}" text-anchor="end">${bar} µV</text>`;
  }
  s += `<text x="8" y="${H - 4}">${(ns / w.fs * 1000).toFixed(1)} ms per trace · channel numbers top-left</text>`;
  f.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${s}</svg>`;
}

function drawAcg(d) {
  const {f, W, H} = svgFig("acg"), c = d.acg.counts, n = c.length, B = 18;
  const max = Math.max(1, ...c), bw = (W - 8) / (2 * n), mid = W / 2, sy = v => (H - B) - v / max * (H - B - 6);
  let s = `<rect x="${mid - 3 * bw}" y="4" width="${6 * bw}" height="${H - B - 4}" fill="var(--soft)"/>`, p = "";
  c.forEach((v, i) => {
    if (!v) return;
    for (const x of [mid + i * bw, mid - (i + 1) * bw]) p += `M${x.toFixed(1)},${H - B}V${sy(v).toFixed(1)}h${Math.max(0.6, bw - 0.6).toFixed(1)}V${H - B}`;
  });
  s += `<path d="${p}" fill="var(--ink)"/><path d="M4,${H - B}H${W - 4}" stroke="var(--rule)"/>`;
  for (const ms of [-50, -25, 0, 25, 50]) s += `<text x="${mid + ms / d.acg.bin_ms * bw}" y="${H - 3}" text-anchor="${ms < 0 && ms === -50 ? "start" : ms === 50 ? "end" : "middle"}">${ms}${ms === 50 ? " ms" : ""}</text>`;
  s += `<text x="${W - 4}" y="12" text-anchor="end">${max} max</text>`;
  f.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${s}</svg>`;
}

function drawAmps(d) {
  const {f, W, H} = svgFig("amps"), t = d.amplitude.t, a = d.amplitude.a, L = 34, B = 18;
  const T = d.duration_s || Math.max(...t, 1), hi = Math.max(...a.filter(v => v !== null), 1);
  const sx = v => L + v / T * (W - L - 6), sy = v => 6 + (1 - v / hi) * (H - B - 8);
  let p = "";
  t.forEach((v, i) => { if (a[i] !== null) p += `M${sx(v).toFixed(1)},${sy(a[i]).toFixed(1)}h1.6`; });
  const step = [1, 2, 5, 10, 30, 60, 300, 600, 1800].find(s => T / s <= 6) || 3600;
  let ticks = "";
  for (let x = 0; x <= T; x += step) ticks += `<text x="${sx(x)}" y="${H - 3}" text-anchor="middle">${step >= 60 ? x / 60 + " min" : x + " s"}</text>`;
  f.innerHTML = `<svg viewBox="0 0 ${W} ${H}"><path d="${p}" stroke="var(--ink)" stroke-width="1.6" stroke-linecap="round"/>` +
    `<text x="0" y="12">${hi.toFixed(0)}</text><text x="0" y="${H - B}">0</text>${ticks}</svg>`;
}

function drawBombcell(d) {
  const el = $("bcpanel"), b = d.bombcell;
  if (!cur.info.bombcell) { el.innerHTML = `<p class="note">Bombcell hasn't been run on this sorting. ${cur.info.has_raw ? "Run it from the bar above to see its label and the tests behind it." : "It needs the raw .ap.bin, which isn't next to this sorting."}</p>`; return; }
  if (!b) { el.innerHTML = `<p class="note">Bombcell has no label for this unit (empty template).</p>`; return; }
  const v = x => x === null ? "NaN" : typeof x === "number" ? (Math.abs(x) >= 100 || Number.isInteger(x) ? x.toFixed(0) : x.toPrecision(3)) : esc(x);
  const res = t => t.fails === null ? `<span class="note">n/a</span>` : t.fails ? `<b class="bad">fails → ${t.label}</b>` : "passes";
  el.innerHTML = `<h3>Bombcell: <span class="pill bc">${esc(b.label)}</span></h3>
    <table class="bctests"><thead><tr><th>Test</th><th class="n">Value</th><th>Fails if</th><th>Result</th></tr></thead><tbody>
    ${b.tests.map(t => `<tr class="${t.fails ? "failrow" : ""}"><td>${esc(t.metric)}</td><td class="n">${v(t.value)}</td><td>${t.test} ${v(t.threshold)}</td><td>${res(t)}</td></tr>`).join("")}
    </tbody></table>
    <p class="note">The label is Bombcell's own; the rows show which of its 0.89 tests the unit fails. NaN passes every MUA test in 0.89 (n/a here). NON-SOMA comes from separate waveform-shape rules not listed.</p>`;
}

$("bcrun").onclick = async () => {
  try {
    const job = await api("/api/jobs", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({task: "bombcell", kwargs: {phy_path: cur.sorting}})});
    $("bclog").textContent = ""; watchBombcell(job.id);
  } catch (e) { showMsg(e.message); }
};

function watchBombcell(id) {
  $("bcjob").hidden = false; $("bcrun").disabled = true; $("bccancel").hidden = false;
  $("bccancel").onclick = () => api(`/api/jobs/${id}/cancel`, {method: "POST"}).catch(e => showMsg(e.message));
  let since = 0; const sorting = cur.sorting, log = $("bclog");
  clearInterval(cur.poll);
  const poll = async () => {
    let j;
    try { j = await api(`/api/jobs/${id}?since=${since}`); } catch (e) { $("bcstat").textContent = e.message; return; }
    since = j.next;
    if (j.lines.length) { log.textContent += j.lines.join("\n") + "\n"; log.scrollTop = log.scrollHeight; }
    $("bcstat").textContent = `Bombcell job ${j.id}: ${j.status} · ${(((j.ended || Date.now() / 1000) - j.started) / 60).toFixed(1)} min`;
    if (j.status !== "running") {
      clearInterval(cur.poll); $("bccancel").hidden = true; $("bcrun").disabled = false;
      if (j.status === "done" && sorting === cur.sorting) { const sel = cur.sel; await openSorting(sorting); if (sel !== null) selectUnit(sel); }
    }
  };
  poll(); cur.poll = setInterval(poll, 1000);
}

// ------------------------------------------------------------------ analysis
// Families of analyses (buttons on the left); Population has one sub-button per method.
// Each family keeps its own parameters, since sensible bins differ (10 ms for rates, 100 ms for embeddings).
const ana = {sorting: "", fam: "rates", method: "pca", req: 0, data: {},  // results by view: "rates", "pca", "umap", "tsne"
             params: {rates: {bin: 10, kernel: "gaussian", width: 100}, population: {bin: 100, kernel: "gaussian", width: 200}}};
const METHOD = {pca: "PCA", umap: "UMAP", tsne: "t-SNE"};
const view = () => ana.fam === "rates" ? "rates" : ana.method;

async function loadAnalysis() {
  if (!st.rec) { $("an-empty").hidden = false; $("an-empty").textContent = "Load a recording first."; $("an").hidden = true; return; }
  let rec = st.rec;
  try { rec = st.rec = await api("/api/recording?" + q({path: st.path})); } catch {}
  const list = rec.sortings.map(s => s.path);
  if (!list.length) { $("an-empty").hidden = false; $("an-empty").textContent = "No sorting in this recording yet: run Kilosort4 in the Spike sorting tab."; $("an").hidden = true; return; }
  $("an-empty").hidden = true; $("an").hidden = false;
  $("ansel").innerHTML = list.map(p => `<option>${esc(p)}</option>`).join("");
  $("ansel-l").hidden = list.length < 2;
  if (!list.includes(ana.sorting)) { ana.sorting = list[0]; ana.data = {}; }
  $("ansel").value = ana.sorting;
  showFamily();
}

function showFamily() {
  const pop = ana.fam === "population", p = ana.params[ana.fam];
  for (const b of document.querySelectorAll(".fam")) b.setAttribute("aria-pressed", b.dataset.fam === ana.fam);
  for (const b of document.querySelectorAll(".meth")) b.setAttribute("aria-pressed", b.dataset.method === ana.method);
  $("popsub").hidden = !pop;
  $("an-title").textContent = pop ? `Population · ${METHOD[ana.method]}` : "Firing rates";
  $("anbin").value = p.bin; $("ankernel").value = p.kernel; $("anwidth").value = p.width;
  $("annorm-l").hidden = pop; $("anz-l").hidden = !pop; $("ancomp-l").hidden = !pop;
  $("anview-rates").hidden = pop; $("anview-pop").hidden = !pop;
  $("anrun").textContent = pop ? `Run ${METHOD[ana.method]}` : "Compute";
  $("an-note").textContent = pop ? "one point per time bin · color = time in the recording" : "units sorted by shank, then depth (shallow at top)";
  const d = ana.data[view()];
  $("anstat").textContent = d && d.stat ? d.stat : "";
  drawAnalysis();
}

function readParams() {
  const p = ana.params[ana.fam];
  p.bin = +$("anbin").value || p.bin; p.kernel = $("ankernel").value; p.width = +$("anwidth").value || 0;
  return p;
}

async function runAnalysis() {
  const p = readParams(), fam = ana.fam, method = ana.method, key = view(), req = ++ana.req;
  const base = {sorting: ana.sorting, units: $("anunits").value, bin_ms: p.bin, smooth_ms: p.width, kernel: p.kernel};
  $("anrun").disabled = true; $("an").classList.add("loading");
  $("anstat").textContent = fam === "population" && method !== "pca" ? `Running ${METHOD[method]}… (10–30 s; the first run also loads numba)` : "Computing…";
  const t0 = performance.now();
  try {
    const d = fam === "rates"
      ? await api("/api/analysis/rates?" + q({...base, norm: $("annorm").value, width: Math.max(200, Math.floor($("heat").clientWidth - 60))}))
      : await api("/api/analysis/embed?" + q({...base, method, n_components: $("ancomp").value, zscore: $("anz").checked}));
    if (req !== ana.req) return;
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    d.stat = fam === "rates" ? `${d.unit_ids.length} units · ${secs} s`
      : `${d.n_units} units · ${d.n_points.toLocaleString()} points${d.n_points < d.n_bins ? ` (every ${(d.n_bins / d.n_points).toFixed(1)}th of ${d.n_bins.toLocaleString()} bins)` : ""} · ${secs} s`;
    ana.data[key] = d;
    if (key === view()) { $("anstat").textContent = d.stat; drawAnalysis(); }
  } catch (e) { if (req === ana.req) $("anstat").textContent = e.message; }
  finally { if (req === ana.req) { $("anrun").disabled = false; $("an").classList.remove("loading"); } }
}

// colormap for presentation: dark blue -> teal -> yellow (viridis-like stops)
const RAMP = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
function ramp(v) {
  v = Math.max(0, Math.min(1, v)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(v)), f = v - i, a = RAMP[i], b = RAMP[i + 1];
  return [0, 1, 2].map(k => Math.round(a[k] + (b[k] - a[k]) * f));
}
const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;

function drawAnalysis() {
  if ($("pane-analysis").hidden || $("an").hidden) return;
  if (ana.fam === "rates") { drawHeat(); drawPopRate(); } else drawScatters();
}

function tickStep(T, n) { return [0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800].find(s => T / s <= n) || 3600; }
const tlabel = (t, step) => step >= 60 ? `${+(t / 60).toFixed(1)} min` : `${+t.toFixed(1)} s`;

function drawHeat() {
  const fig = $("heat"), c = fig.querySelector("canvas"), r = devicePixelRatio || 1, W = fig.clientWidth, H = fig.clientHeight;
  c.width = W * r; c.height = H * r;
  const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
  const d = ana.data.rates;
  g.font = "11px 'Segoe UI',system-ui,sans-serif"; g.fillStyle = color("--mute");
  if (!d) { g.fillText("Press Compute to bin and smooth every unit's spikes.", 8, 20); return; }
  const L = 52, B = 20, R = 64, pw = W - L - R, ph = H - B - 4, n = d.heat.length, cols = d.heat[0].length;
  // color limits: z-score -1..3, fraction 0..1, Hz 0..max
  const [lo, hi] = d.norm === "zscore" ? [-1, 3] : d.norm === "max" ? [0, 1] : [0, Math.max(1, ...d.heat.map(row => Math.max(...row.map(v => v || 0))))];
  const img = g.createImageData(cols, n);
  d.heat.forEach((row, i) => row.forEach((v, j) => {
    const cc = ramp(((v ?? lo) - lo) / (hi - lo)), o = 4 * (i * cols + j);
    img.data[o] = cc[0]; img.data[o + 1] = cc[1]; img.data[o + 2] = cc[2]; img.data[o + 3] = 255;
  }));
  const off = document.createElement("canvas"); off.width = cols; off.height = n; off.getContext("2d").putImageData(img, 0, 0);
  g.imageSmoothingEnabled = false; g.drawImage(off, L, 4, pw, ph);
  // shank boundaries and depth labels
  const rowH = ph / n;
  g.strokeStyle = color("--panel"); g.lineWidth = 1.5;
  let lastLabel = -1e9;
  for (let i = 0; i < n; i++) {
    const y = 4 + i * rowH;
    if (d.shank && i && d.shank[i] !== d.shank[i - 1]) { g.beginPath(); g.moveTo(L, y); g.lineTo(L + pw, y); g.stroke(); }
    if (d.depth && y - lastLabel > 16) { g.fillText(`${d.shank ? "s" + d.shank[i] + " " : ""}${d.depth[i] ?? ""}`, 2, y + Math.min(rowH, 12)); lastLabel = y; }
  }
  const T = d.duration_s, step = tickStep(T, 8);
  for (let t = 0; t <= T; t += step) g.fillText(tlabel(t, step), L + t / T * pw - 10, H - 4);
  // color bar
  const cbx = L + pw + 14;
  for (let k = 0; k < ph; k++) { g.fillStyle = rgb(ramp(1 - k / ph)); g.fillRect(cbx, 4 + k, 10, 1); }
  g.fillStyle = color("--mute");
  const unit = d.norm === "zscore" ? "z" : d.norm === "max" ? "" : " Hz";
  g.fillText(`${+hi.toFixed(1)}${unit}`, cbx + 13, 12); g.fillText(`${lo}${unit}`, cbx + 13, 4 + ph);
  g.fillText("µm", 2, H - 4);
}

function drawPopRate() {
  const {f, W, H} = svgFig("poprate"), d = ana.data.rates;
  if (!d) { f.innerHTML = ""; return; }
  const L = 52, R = 64, B = 18, y = d.pop_hz, hi = Math.max(...y.map(v => v || 0), 0.1), T = d.duration_s;
  const sx = i => L + (d.t0 + i * d.dt) / T * (W - L - R), sy = v => 6 + (1 - v / hi) * (H - B - 8);
  const p = y.map((v, i) => `${i ? "L" : "M"}${sx(i).toFixed(1)},${sy(v || 0).toFixed(1)}`).join("");
  f.innerHTML = `<svg viewBox="0 0 ${W} ${H}"><path d="${p}" stroke="var(--ink)" fill="none" stroke-width="1.2"/>` +
    `<path d="M${L},${H - B}H${W - R}" stroke="var(--rule)"/><text x="0" y="12">${hi.toFixed(1)} Hz</text><text x="0" y="${H - B}">0</text></svg>`;
}

function drawScatters() {
  const el = $("scatters"), d = ana.data[ana.method];
  if (!d) {
    el.innerHTML = `<p class="note">Press Run ${METHOD[ana.method]} to embed the population's smoothed rates (one point per time bin).</p>`;
    $("popnote").textContent = ""; return;
  }
  const k = d.coords.length, pairs = k >= 3 ? [[0, 1], [0, 2], [1, 2]] : [[0, 1]];
  const name = i => `${METHOD[d.method]} ${i + 1}${d.explained ? ` (${(100 * d.explained[i]).toFixed(1)}%)` : ""}`;
  el.innerHTML = pairs.map(() => `<figure><div class="fig scatter"><canvas></canvas></div></figure>`).join("");
  const T = d.duration_s;
  [...el.querySelectorAll(".scatter")].forEach((fig, n) => {
    const [a, b] = pairs[n], xs = d.coords[a], ys = d.coords[b];
    const c = fig.querySelector("canvas"), r = devicePixelRatio || 1, W = fig.clientWidth, H = fig.clientHeight;
    c.width = W * r; c.height = H * r;
    const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
    const L = 8, B = 22, x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const sx = v => L + (v - x0) / ((x1 - x0) || 1) * (W - 2 * L), sy = v => 6 + (1 - (v - y0) / ((y1 - y0) || 1)) * (H - B - 12);
    g.globalAlpha = 0.6;
    xs.forEach((x, i) => { g.fillStyle = rgb(ramp(d.t[i] / T)); g.fillRect(sx(x) - 1.5, sy(ys[i]) - 1.5, 3, 3); });
    g.globalAlpha = 1; g.font = "11px 'Segoe UI',system-ui,sans-serif"; g.fillStyle = color("--mute");
    g.fillText(`x: ${name(a)} · y: ${name(b)}`, L, H - 6);
  });
  $("popnote").innerHTML = `Color: time, <span class="rampkey"></span> 0 → ${tlabel(T, T >= 120 ? 60 : 1)}.` +
    (d.explained ? ` Variance explained by the first ${k}: ${(100 * d.explained.reduce((s, v) => s + v, 0)).toFixed(1)}%.` : "");
  const key = $("popnote").querySelector(".rampkey");
  key.style.background = `linear-gradient(to right, ${RAMP.map(rgb).join(",")})`;
}

for (const b of document.querySelectorAll(".fam")) b.onclick = () => { readParams(); ana.fam = b.dataset.fam; showFamily(); };
for (const b of document.querySelectorAll(".meth")) b.onclick = () => { ana.method = b.dataset.method; showFamily(); };
$("anrun").onclick = runAnalysis;
$("ansel").onchange = e => { ana.sorting = e.target.value; ana.data = {}; showFamily(); };
$("anunits").onchange = () => { ana.data = {}; showFamily(); };

// ------------------------------------------------------------------ register
// Histology -> atlas with brainreg (a job), then 2D checks (slices drawn here from the server's
// 8-bit planes), a 3D page exported by brainrender, or a desktop viewer on the server's machine.
const reg = {info: null, path: "", res: null, slices: [null, null, null], idx: [null, null, null], req: [0, 0, 0], poll: null, scenePoll: null};
const post = (task, kwargs) => api("/api/jobs", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({task, kwargs})});
const factorLabel = f => f === 1 ? "full resolution" : `downsampled ×${f}`;

async function loadRegister(force) {
  if (!st.rec && !st.path) { $("reg-empty").hidden = false; $("reg-empty").textContent = "Load a recording first."; $("reg").hidden = true; return; }
  if (!force && reg.info && reg.path === st.path) return;
  $("reg-empty").hidden = false; $("reg-empty").textContent = "Looking for histology stacks…";
  const path = st.path;
  let info;
  try { info = await api("/api/register?" + q({path})); } catch (e) { $("reg-empty").textContent = e.message; $("reg").hidden = true; return; }
  if (path !== st.path) return;
  const keep = reg.info && reg.path === path ? {stack: $("regstack").value, res: $("regres").value} : null;
  reg.info = info; reg.path = path;
  if (!info.stacks.length) { $("reg-empty").textContent = "No histology stack (.tif/.tiff) in this recording folder or one level below it."; $("reg").hidden = true; return; }
  $("reg-empty").hidden = true; $("reg").hidden = false;
  $("regstack").innerHTML = info.stacks.map((s, i) => `<option value="${i}">${esc(s.path)}</option>`).join("");
  if (keep && +keep.stack < info.stacks.length) $("regstack").value = keep.stack;
  if (!$("vz").value) { [$("vz").value, $("vy").value, $("vx").value] = info.vox_dims; $("regatlas").value = info.atlas; }
  showStack();
  // finished registrations, any stack, any resolution
  const done = info.stacks.flatMap(s => s.registrations.filter(r => r.done).map(r => ({...r, stack: s.path})));
  $("regres").innerHTML = done.map(r => `<option value="${esc(r.out_dir)}">${esc(r.out_dir)}</option>`).join("");
  $("regview").hidden = $("reg3d").hidden = !done.length;
  if (done.length) {
    const want = keep && done.some(r => r.out_dir === keep.res) ? keep.res : (reg.res && done.some(r => r.out_dir === reg.res.out_dir) ? reg.res.out_dir : done[0].out_dir);
    $("regres").value = want; openResult(done.find(r => r.out_dir === want));
  }
  const running = info.stacks.flatMap(s => s.registrations).find(r => r.running_job);
  if (running) watchReg(running.running_job);
}

function currentReg() {
  const s = reg.info.stacks[+$("regstack").value], f = +$("regds").value;
  return {stack: s, r: s.registrations.find(r => r.downsample === f)};
}

function showStack() {
  const {stack: s, r} = currentReg(), [z, y, x] = s.shape;
  $("regshape").textContent = `${z} × ${y} × ${x} · ${s.dtype} · ${fmtBytes(s.size_bytes)}`;
  const f = +$("regds").value;
  $("regdsnote").textContent = f === 1 ? "brainreg reads the whole stack" : `${z} × ${Math.round(y * f)} × ${Math.round(x * f)} stack, made first and kept in the output folder`;
  $("regout").textContent = r.out_dir;
  $("regrun").disabled = !!r.done || !!r.running_job;
  $("regrun").textContent = r.done ? "Registered" : "Run brainreg";
  $("regstat").textContent = r.done ? `Done${r.provenance ? " · " + r.provenance.finished : ""}. To register again, delete the output folder.` : "";
}

$("regstack").onchange = showStack;
$("regds").onchange = showStack;
$("regrun").onclick = async () => {
  const {stack: s} = currentReg();
  try {
    const job = await post("brainreg", {tiff_path: s.path, downsample: +$("regds").value, orientation: $("regorient").value.trim(),
      atlas: $("regatlas").value.trim(), vox_dims: [+$("vz").value, +$("vy").value, +$("vx").value]});
    $("reglog").textContent = ""; watchReg(job.id);
  } catch (e) { $("regstat").textContent = e.message; }
};

// One job at a time per panel: poll its log, enable Cancel, and call done(job) when it ends.
function pollJob(id, {log, stat, cancel, label, done}) {
  let since = 0;
  if (cancel) { cancel.hidden = false; cancel.onclick = () => api(`/api/jobs/${id}/cancel`, {method: "POST"}).catch(e => (stat.textContent = e.message)); }
  if (log) log.hidden = false;
  const timer = setInterval(poll, 1000);
  async function poll() {
    let j;
    try { j = await api(`/api/jobs/${id}?since=${since}`); } catch (e) { stat.textContent = e.message; clearInterval(timer); return; }
    since = j.next;
    if (log && j.lines.length) {
      const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
      log.textContent += j.lines.join("\n") + "\n";
      if (atEnd) log.scrollTop = log.scrollHeight;
    }
    stat.textContent = `${label} job ${j.id}: ${j.status} · ${(((j.ended || Date.now() / 1000) - j.started) / 60).toFixed(1)} min`;
    if (j.status !== "running") {
      clearInterval(timer); if (cancel) cancel.hidden = true;
      if (!log && j.status === "failed") stat.textContent += ` · ${j.lines.slice(-1)[0] || ""}`;
      done(j);
    }
  }
  poll();
  return timer;
}

function watchReg(id) {
  clearInterval(reg.poll);
  $("regrun").disabled = true;
  reg.poll = pollJob(id, {log: $("reglog"), stat: $("regstat"), cancel: $("regcancel"), label: "brainreg",
    done: j => { $("regrun").disabled = false; if (j.status === "done") loadRegister(true); }});
}

// ---- 2D check
function openResult(r) {
  if (!r) return;
  const same = reg.res && reg.res.out_dir === r.out_dir;
  reg.res = r;
  if (!same) { reg.idx = [null, null, null]; reg.slices = [null, null, null]; $("sceneframe").hidden = true; $("sceneframe").removeAttribute("src"); }
  const p = r.provenance;
  $("reg-note").textContent = "";
  $("scenestat").textContent = r.scene ? "" : "No 3D view built yet for this result.";
  $("regscene").textContent = r.scene ? "Rebuild 3D view" : "Build 3D view";
  if (r.scene) showScene();
  $("regtracks").hidden = false; loadTracks();
  $("slicestat").textContent = p ? `${factorLabel(p.downsample)} · brainreg voxels ${p.brainreg_voxel_um.map(v => v.toFixed(2)).join(" × ")} µm · ${r.atlas}` : r.atlas;
  for (let a = 0; a < 3; a++) fetchSlice(a);
}

let sliceTimers = [];
function fetchSlice(a, delay = 0) {
  clearTimeout(sliceTimers[a]);
  sliceTimers[a] = setTimeout(() => doFetchSlice(a), delay);
}
async function doFetchSlice(a) {
  const r = reg.res; if (!r) return;
  const space = $("regspace").value, req = ++reg.req[a];
  const params = {out_dir: r.out_dir, space, axis: a};
  if (reg.idx[a] !== null) params.index = reg.idx[a];
  try {
    const d = await api("/api/register/slice?" + q(params));
    if (req !== reg.req[a] || r !== reg.res) return;
    const raw = atob(d.image), bnd = atob(d.boundaries);
    d.px = Uint8Array.from(raw, c => c.charCodeAt(0)); d.edge = Uint8Array.from(bnd, c => c.charCodeAt(0));
    reg.slices[a] = d; reg.idx[a] = d.index;
    const sl = $("slr" + a); sl.max = d.n - 1; sl.value = d.index;
    const plane = r.planes ? r.planes[a] : `axis ${a}`;
    $("slcap" + a).textContent = `${plane[0].toUpperCase() + plane.slice(1)} · plane ${d.index + 1} of ${d.n}`;
    drawSlice(a);
  } catch (e) { if (req === reg.req[a]) $("slicestat").textContent = e.message; }
}

function drawSlice(a) {
  const d = reg.slices[a], fig = $("sl" + a), c = fig.querySelector("canvas");
  if (!d || $("pane-register").hidden || !fig.clientWidth) return;
  const gain = +$("regcon").value / 100, outline = $("regbound").checked;
  const off = document.createElement("canvas"); off.width = d.cols; off.height = d.rows;
  const g0 = off.getContext("2d"), img = g0.createImageData(d.cols, d.rows);
  for (let i = 0; i < d.px.length; i++) {
    const o = 4 * i;
    if (outline && d.edge[i]) { img.data[o] = 232; img.data[o + 1] = 37; img.data[o + 2] = 26; }
    else { const v = Math.min(255, d.px[i] * gain); img.data[o] = img.data[o + 1] = img.data[o + 2] = v; }
    img.data[o + 3] = 255;
  }
  g0.putImageData(img, 0, 0);
  const r = devicePixelRatio || 1, W = fig.clientWidth, H = fig.clientHeight;
  c.width = W * r; c.height = H * r;
  const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
  const [sx, sy, sw, sh] = viewWindow(d);
  const k = Math.min(W / sw, H / sh), w = sw * k, h = sh * k;  // voxels are square: keep the aspect
  g.imageSmoothingEnabled = false; g.drawImage(off, sx, sy, sw, sh, (W - w) / 2, (H - h) / 2, w, h);
  d.view = {ox: (W - w) / 2, oy: (H - h) / 2, k, sx, sy};
  if (d.overlay) { g.save(); g.beginPath(); g.rect(d.view.ox, d.view.oy, w, h); g.clip(); drawOverlay(g, d); g.restore(); }
}

// The part of a plane to show (voxels: x, y, width, height): all of it, or around the tracks and points when zoomed.
function viewWindow(d) {
  const all = [0, 0, d.cols, d.rows], o = d.overlay;
  if (!$("regzoom").checked || !o) return all;
  const rc = [...o.tracks.flatMap(t => t.shanks.flatMap(s => s.rc)), ...o.clicks.map(c => c.rc)];
  if (!rc.length) return all;
  const pad = 25, rows = rc.map(p => p[0]), cols = rc.map(p => p[1]);
  let x0 = Math.min(...cols) - pad, x1 = Math.max(...cols) + pad, y0 = Math.min(...rows) - pad, y1 = Math.max(...rows) + pad;
  const side = Math.max(x1 - x0, y1 - y0, 60), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;  // square, at least 60 voxels
  x0 = Math.max(0, Math.round(cx - side / 2)); y0 = Math.max(0, Math.round(cy - side / 2));
  return [x0, y0, Math.min(d.cols - x0, Math.round(side)), Math.min(d.rows - y0, Math.round(side))];
}

// Tracks and clicks from the server, already in this plane's (row, col) voxels: draw them.
const TRACK_COLORS = ["#44AA99", "#88CCEE", "#D0C590", "#CC6677", "#AA4499", "#DDCC77"];
function drawOverlay(g, d) {
  const {ox, oy, k, sx, sy} = d.view, X = c => ox + (c - sx + 0.5) * k, Y = r => oy + (r - sy + 0.5) * k;
  for (const t of d.overlay.tracks) for (const s of t.shanks) {
    const col = TRACK_COLORS[s.shank % TRACK_COLORS.length];
    g.strokeStyle = col; g.lineWidth = 2; g.globalAlpha = 0.6; g.beginPath();
    s.rc.forEach(([r, c], i) => i ? g.lineTo(X(c), Y(r)) : g.moveTo(X(c), Y(r))); g.stroke();
    g.globalAlpha = 1; g.lineWidth = 4; g.beginPath();
    s.rc.forEach(([r, c], i) => (s.near[i] && i && s.near[i - 1]) ? g.lineTo(X(c), Y(r)) : g.moveTo(X(c), Y(r))); g.stroke();
    g.lineWidth = 2; g.globalAlpha = s.tip_near ? 1 : 0.5; g.beginPath(); g.arc(X(s.tip[1]), Y(s.tip[0]), 6, 0, 2 * Math.PI); g.stroke();
  }
  for (const c of d.overlay.clicks) {
    g.strokeStyle = c.shank === null ? "#ffffff" : TRACK_COLORS[c.shank % TRACK_COLORS.length];
    g.globalAlpha = c.near ? 1 : 0.35; g.lineWidth = 2;
    const x = X(c.rc[1]), y = Y(c.rc[0]), z = c.tip ? 7 : 5;
    g.beginPath(); g.moveTo(x - z, y - z); g.lineTo(x + z, y + z); g.moveTo(x - z, y + z); g.lineTo(x + z, y - z); g.stroke();
    if (c.tip) { g.beginPath(); g.arc(x, y, 9, 0, 2 * Math.PI); g.stroke(); }
  }
  g.globalAlpha = 1;
}
function drawSlices() { for (let a = 0; a < 3; a++) drawSlice(a); }

for (let a = 0; a < 3; a++) $("slr" + a).oninput = e => { reg.idx[a] = +e.target.value; fetchSlice(a, 60); };
$("regres").onchange = e => {
  const r = reg.info.stacks.flatMap(s => s.registrations).find(x => x.out_dir === e.target.value); openResult(r);
};
$("regspace").onchange = () => { reg.idx = [null, null, null]; for (let a = 0; a < 3; a++) fetchSlice(a); };
$("regbound").onchange = drawSlices;
$("regzoom").onchange = drawSlices;
$("regcon").oninput = drawSlices;

// ---- 3D: an exported page in an iframe, or a desktop viewer on the server's machine
function showScene() {
  const f = $("sceneframe");
  f.src = "/api/register/scene?" + q({out_dir: reg.res.out_dir, v: Date.now()});
  f.hidden = false;
}
$("regscene").onclick = () => buildScene();
async function buildScene() {
  const r = reg.res; if (!r || $("regscene").disabled) return;
  try {
    const job = await post("scene_html", {out_dir: r.out_dir, min_sig: +$("regsig").value});
    $("regscene").disabled = true;
    clearInterval(reg.scenePoll);
    reg.scenePoll = pollJob(job.id, {stat: $("scenestat"), label: "3D export",
      done: j => { $("regscene").disabled = false; if (j.status === "done" && r === reg.res) { r.scene = true; $("regscene").textContent = "Rebuild 3D view"; showScene(); } }});
  } catch (e) { $("scenestat").textContent = e.message; }
}
async function openViewer(viewer) {
  const r = reg.res; if (!r) return;
  try {
    const job = await post("view_registration", {out_dir: r.out_dir, viewer, min_sig: +$("regsig").value});
    $("scenestat").textContent = `Opening ${viewer} on the server's machine (job ${job.id}); it ends when you close the window.`;
    pollJob(job.id, {stat: $("scenestat"), label: viewer, done: () => {}});
  } catch (e) { $("scenestat").textContent = e.message; }
}
$("regbr").onclick = () => openViewer("brainrender");
$("regnap").onclick = () => openViewer("napari");

// ---- probe tracks: automatic (a job), manual (clicks saved on the server), channel tables
const trk = {info: null, groups: null, poll: null};
const postJSON = (url, body) => api(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
const um = v => v ? v.map(x => (x / 1000).toFixed(2)).join(" / ") : "–";

async function loadTracks() {
  const r = reg.res; if (!r) return;
  let info;
  try { info = await api("/api/register/tracks?" + q({out_dir: r.out_dir, path: st.path})); } catch (e) { $("trkstat").textContent = e.message; return; }
  if (r !== reg.res) return;
  const prev = trk.info && trk.info.out_dir === r.out_dir ? probeSettings() : {};
  trk.info = {...info, out_dir: r.out_dir};
  const saved = Object.fromEntries(info.tracks.map(t => [t.name, t]));
  $("trkprobes").tBodies[0].innerHTML = info.probes.map(p => {
    const was = prev[p.name] || {}, t = saved[p.name];
    const order = was.shank_order || (t ? t.shank_order : "PostToAnt");
    const depth = was.insertion_depth_um ?? (t && t.insertion_depth_um !== null ? t.insertion_depth_um : "");
    return `<tr data-name="${esc(p.name)}"><td><input type="checkbox" class="tuse" ${was.use === false ? "" : "checked"} aria-label="Use ${esc(p.name)}"></td>
      <td>${esc(p.name)} <span class="note">${esc(p.part_number)} · ${p.n_shanks} shank${p.n_shanks > 1 ? "s" : ""}</span></td>
      <td><select class="torder" ${p.n_shanks < 2 ? "disabled" : ""}>${info.shank_orders.map(o => `<option ${o === order ? "selected" : ""}>${o}</option>`).join("")}</select></td>
      <td><input type="number" class="tdepth" min="0" step="10" placeholder="signal end" value="${esc(depth)}"> µm</td>
      <td class="grpcol" hidden><select class="tgroup"><option value="">auto</option></select></td></tr>`;
  }).join("");
  $("trkprobenote").textContent = info.probes.length ? "" : "No probe (.ap.meta) in this recording: tracks need each probe's geometry.";
  fillGroups();
  $("trkcprobe").innerHTML = info.probes.map(p => `<option>${esc(p.name)}</option>`).join("");
  shankChoices();
  showTrackSummary(info.tracks);
  showClickCount();
  if (info.running_job) watchTracks(info.running_job);
}

function probeSettings() {
  const out = {};
  for (const tr of $("trkprobes").tBodies[0].rows) {
    const g = tr.querySelector(".tgroup").value;
    out[tr.dataset.name] = {use: tr.querySelector(".tuse").checked, shank_order: tr.querySelector(".torder").value,
      insertion_depth_um: tr.querySelector(".tdepth").value, group: g};
  }
  return out;
}
function chosenProbes(only) {
  const set = probeSettings();
  return trk.info.probes.filter(p => only ? p.name === only : set[p.name].use).map(p => {
    const s = set[p.name], g = s.group !== "" && trk.groups ? trk.groups[+s.group] : null;
    return {meta: p.meta, name: p.name, shank_order: s.shank_order, insertion_depth_um: s.insertion_depth_um === "" ? null : +s.insertion_depth_um,
            near_um: g ? g.deepest_um : null};
  });
}
function fillGroups() {
  for (const sel of document.querySelectorAll("#trkprobes .tgroup")) {
    const v = sel.value;
    sel.innerHTML = `<option value="">auto</option>` + (trk.groups || []).map((g, i) => `<option value="${i}">group ${i + 1}</option>`).join("");
    if (v && trk.groups && +v < trk.groups.length) sel.value = v;
  }
  const many = !!(trk.groups && trk.groups.length > 1);  // a group to pick only matters with several
  for (const el of document.querySelectorAll("#trkprobes .grpcol")) el.hidden = !many;
}
function shankChoices() {
  const p = trk.info && trk.info.probes.find(x => x.name === $("trkcprobe").value);
  const n = p ? p.n_shanks : 1;
  $("trkcshank").innerHTML = `<option value="">auto</option>` + Array.from({length: n}, (_, i) => `<option value="${i}">${i}</option>`).join("");
}
$("trkcprobe").onchange = shankChoices;

function showClickCount() {
  const c = trk.info ? trk.info.clicks : [];
  const per = {}; for (const x of c) per[x.probe] = (per[x.probe] || 0) + 1;
  $("trkcstat").textContent = c.length ? "Points: " + Object.entries(per).map(([k, v]) => `${k} ${v}`).join(", ") : "No points clicked yet.";
}

function showTrackSummary(tracks) {
  if (!tracks.length) { $("trksummary").innerHTML = `<p class="note">No tracks yet: Find tracks, or click points in Manual.</p>`; $("trkchan").hidden = true; return; }
  $("trkchan").hidden = false;
  const tipBy = {signal: "tips where the signal ends", clicks: "tips from the points", insertion_depth: "tips at the insertion depth"};
  $("trksummary").innerHTML = tracks.map(t => {
    const lens = t.shanks.map(s => s.length_um / 1000);
    return `<p class="trkline"><b>${esc(t.name)}</b> · ${t.shanks.length} shank${t.shanks.length > 1 ? "s" : ""} · ${esc(tipBy[t.tip_method] || t.tip_method)} · depth ${Math.min(...lens).toFixed(2)}–${Math.max(...lens).toFixed(2)} mm <span class="note">${t.mode === "auto" ? "automatic" : t.mode === "manual" ? "manual" : "automatic, corrected"}</span></p>
    ${t.warnings.map(w => `<p class="trkwarn">${esc(w)}</p>`).join("")}
    <details><summary>Per shank</summary><table class="trktable"><thead><tr><th>Shank</th><th class="n">Points</th><th>Tip AP / DV / ML (mm)</th><th>Entry AP / DV / ML (mm)</th><th class="n">Bend (µm)</th></tr></thead>
    <tbody>${t.shanks.map(s => `<tr><td><span class="swatch" style="background:${TRACK_COLORS[s.shank % TRACK_COLORS.length]}"></span>${s.shank}</td><td class="n">${s.n_points}</td>
      <td>${um(s.tip)}</td><td>${um(s.entry)}</td><td class="n">${s.max_bend_um === null ? "–" : s.max_bend_um.toFixed(0)}</td></tr>`).join("")}</tbody></table>
    <p class="note">${esc(t.shank_order)} · shank spacing ×${t.spacing_scale.toFixed(2)} of the probe's</p></details>`;
  }).join("");
}

// After new tracks: redraw the slices, the summary, and the 3D page (it shows tracks and channels).
function refreshSlicesAndTracks() { for (let a = 0; a < 3; a++) fetchSlice(a); loadTracks(); buildScene(); }

// Automatic / Manual tabs inside the Probe tracks card
function trkTab(name) {
  for (const t of ["auto", "manual"]) { $("trktab-" + t).setAttribute("aria-selected", t === name); $("trkpane-" + t).hidden = t !== name; }
  if (name !== "manual" && $("trkclick").checked) { $("trkclick").checked = false; $("trkclick").onchange(); }
}
$("trktab-auto").onclick = () => trkTab("auto");
$("trktab-manual").onclick = () => trkTab("manual");

$("trkdetect").onclick = async () => {
  const r = reg.res; if (!r) return;
  $("trkstat").textContent = "Counting probes…";
  try {
    const d = await api("/api/register/detect?" + q({out_dir: r.out_dir, min_sig: +$("trksig").value}));
    trk.groups = d.groups; fillGroups();
    const n = chosenProbes().length;
    $("trkstat").textContent = d.groups.length ? `Found ${d.groups.length} probe-like group(s) of tracks${d.groups.length !== n ? ` (${n} probe(s) selected)` : ""}: ` +
      d.groups.map((g, i) => `group ${i + 1}: ${g.n_points} points, ~${g.n_shanks_est} shank(s), deepest at ${um(g.deepest_um)} mm`).join("; ")
      : "No tracks above this signal.";
  } catch (e) { $("trkstat").textContent = e.message; }
};
$("trkauto").onclick = async () => {
  const r = reg.res; if (!r) return;
  const probes = chosenProbes();
  if (!probes.length) { $("trkstat").textContent = "Select at least one probe."; return; }
  try {
    const job = await post("segment", {out_dir: r.out_dir, probes, min_sig: +$("trksig").value});
    $("trklog").textContent = ""; watchTracks(job.id);
  } catch (e) { $("trkstat").textContent = e.message; }
};
function watchTracks(id) {
  clearInterval(trk.poll);
  $("trkauto").disabled = true;
  trk.poll = pollJob(id, {log: $("trklog"), stat: $("trkstat"), cancel: $("trkcancel"), label: "Tracks",
    done: j => { $("trkauto").disabled = false; if (j.status === "done") refreshSlicesAndTracks(); }});
}

// clicks: the canvas position -> the plane's (row, col); the server turns it into a 3D point
$("trkclick").onchange = () => {
  for (let a = 0; a < 3; a++) $("sl" + a).classList.toggle("clicking", $("trkclick").checked);
  if ($("trkclick").checked && $("regspace").value !== "atlas") { $("regspace").value = "atlas"; $("regspace").onchange(); }
};
for (let a = 0; a < 3; a++) $("sl" + a).querySelector("canvas").addEventListener("click", async ev => {
  const d = reg.slices[a];
  if (!$("trkclick").checked || !d || !d.view || d.space !== "atlas" || !trk.info) return;
  const rect = ev.currentTarget.getBoundingClientRect(), {ox, oy, k, sx, sy} = d.view;
  const col = (ev.clientX - rect.left - ox) / k + sx - 0.5, row = (ev.clientY - rect.top - oy) / k + sy - 0.5;
  if (row < -0.5 || col < -0.5 || row > d.rows - 0.5 || col > d.cols - 0.5) return;
  const probe = $("trkcprobe").value; if (!probe) { $("trkcstat").textContent = "No probe to add points for."; return; }
  const shank = $("trkcshank").value;
  try {
    const res = await postJSON("/api/register/clicks", {out_dir: reg.res.out_dir, action: "add", probe, axis: a, index: d.index, row, col,
      shank: shank === "" ? null : +shank, tip: $("trkctip").checked});
    trk.info.clicks = res.clicks; showClickCount(); for (let b = 0; b < 3; b++) fetchSlice(b);
  } catch (e) { $("trkcstat").textContent = e.message; }
});
async function clickAction(body) {
  try {
    const res = await postJSON("/api/register/clicks", {out_dir: reg.res.out_dir, ...body});
    trk.info.clicks = res.clicks; showClickCount(); for (let b = 0; b < 3; b++) fetchSlice(b);
  } catch (e) { $("trkcstat").textContent = e.message; }
}
$("trkundo").onclick = () => clickAction({action: "remove", i: -1});
$("trkclear").onclick = () => clickAction({action: "clear", probe: $("trkcprobe").value});
$("trkfit").onclick = async () => {
  const r = reg.res; if (!r || !trk.info) return;
  const probes = chosenProbes($("trkcprobe").value);
  $("trkcstat").textContent = "Fitting…";
  try {
    await postJSON("/api/register/manual", {out_dir: r.out_dir, probes, refine: $("trkrefine").checked});
    refreshSlicesAndTracks();
  } catch (e) { $("trkcstat").textContent = e.message; }
};

$("trkchan").onclick = async () => {
  const r = reg.res; if (!r) return;
  $("trkchanstat").textContent = "Writing channel tables…";
  try {
    const d = await postJSON("/api/register/channels", {out_dir: r.out_dir});
    $("trkchanstat").textContent = d.tables.map(t => `${t.probe}: ${t.n_channels} channels -> ${t.path}`).join(" · ");
    $("trkregions").innerHTML = d.tables.map(t => {
      const by = {}; for (const x of t.regions) (by[x.shank] = by[x.shank] || []).push(x);
      return `<p><b>${esc(t.probe)}</b> <span class="note">regions of the recorded channels, from the tip up</span></p>` +
        Object.entries(by).map(([k, runs]) => `<p class="regions"><span class="swatch" style="background:${TRACK_COLORS[k % TRACK_COLORS.length]}"></span>shank ${k}: ` +
          runs.map(x => `<b>${esc(x.region)}</b> ${x.n} ch (${x.depth_from_um.toFixed(0)}–${x.depth_to_um.toFixed(0)} µm)`).join(" · ") + "</p>").join("");
    }).join("");
  } catch (e) { $("trkchanstat").textContent = e.message; }
};

// ------------------------------------------------------------------ start
const ro = new ResizeObserver(() => drawAll());
ro.observe($("trace")); ro.observe($("daq"));
const ro2 = new ResizeObserver(() => drawUnitViews());
ro2.observe($("wave")); ro2.observe($("acg"));
const ro3 = new ResizeObserver(() => drawAnalysis());
ro3.observe($("heat")); ro3.observe($("scatters"));
const ro4 = new ResizeObserver(() => drawSlices());
ro4.observe($("sl0"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { drawAll(); drawUnitViews(); drawAnalysis(); });
(async () => {
  let start = "";
  try { start = (await api("/api/config")).default_path; } catch {}
  try { start = start || localStorage.getItem("fe-path") || ""; } catch {}
  $("path").value = start;
  tab(TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "recording");
  if (start) loadRecording(start);
})();
}
