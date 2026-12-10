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
  else drawAll();
}
const TABS = ["recording", "sorting", "curation"];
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

// ------------------------------------------------------------------ start
const ro = new ResizeObserver(() => drawAll());
ro.observe($("trace")); ro.observe($("daq"));
const ro2 = new ResizeObserver(() => drawUnitViews());
ro2.observe($("wave")); ro2.observe($("acg"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { drawAll(); drawUnitViews(); });
(async () => {
  let start = "";
  try { start = (await api("/api/config")).default_path; } catch {}
  try { start = start || localStorage.getItem("fe-path") || ""; } catch {}
  $("path").value = start;
  tab(TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "recording");
  if (start) loadRecording(start);
})();
}
