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
  for (const t of ["recording", "sorting"]) {
    $("tab-" + t).setAttribute("aria-selected", t === name);
    $("pane-" + t).hidden = t !== name;
  }
  history.replaceState(null, "", "#" + name);
  if (name === "sorting") loadSorting();
  else drawAll();
}
$("tab-recording").onclick = () => tab("recording");
$("tab-sorting").onclick = () => tab("sorting");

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

// ------------------------------------------------------------------ start
const ro = new ResizeObserver(() => drawAll());
ro.observe($("trace")); ro.observe($("daq"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawAll);
(async () => {
  let start = "";
  try { start = (await api("/api/config")).default_path; } catch {}
  try { start = start || localStorage.getItem("fe-path") || ""; } catch {}
  $("path").value = start;
  tab(location.hash === "#sorting" ? "sorting" : "recording");
  if (start) loadRecording(start);
})();
}
