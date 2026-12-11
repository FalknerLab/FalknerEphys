"""
The GUI's web server: a thin JSON API over the library, plus the static page.

Rules (``docs/features/web-gui.md``): every endpoint calls public library functions and
reshapes their results for the browser; analysis and file logic stay in the library. Raw data
never goes to the browser whole: traces come reduced to the screen's width, DAQ channels as
an envelope. Paths are paths on this machine, so the server listens on localhost only by default.
"""
import os
import warnings
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from falknerephys import rawview
from falknerephys.io.recording import find_sortings, probe_files_for_sorting
from falknerephys.io.spikeglx import find_streams

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_TRACE_CHANNELS = 96
MAX_WIDTH = 4000
RAW_HALF_WIDTH = 41  # raw spike waveforms: +-41 samples (2.7 ms at 30 kHz) around each spike


def _round(a, nd=1):
    return np.round(np.asarray(a, dtype=np.float64), nd).tolist()


def _folder(path):
    p = Path(path).expanduser()
    if not p.is_dir():
        raise FileNotFoundError(f"Not a folder: {p}")
    return p


def _streams(path):
    streams = find_streams(_folder(path))
    if not streams:
        raise FileNotFoundError(f"No SpikeGLX .meta files in {path} or 2 levels below it")
    return streams


def _stream(path, name):
    streams = _streams(path)
    if name not in streams:
        raise KeyError(f"No stream {name!r} in {path}; found {', '.join(streams)}")
    return streams[name]


def _analog_columns(stream):
    """[(column, label)] of a stream's analog channels, e.g. (0, 'XA0'); none for probes."""
    if stream.kind == "imec":
        return []
    out = []
    for group, sl in stream.groups.items():
        for i, col in enumerate(range(sl.start, sl.stop)):
            if not np.isnan(stream.conversion[col]):
                out.append((col, f"{group.upper()}{i}"))
    return out


def recording_info(path):
    """What the Recording tab shows: the streams, each probe's geometry, existing sortings."""
    from falknerephys.io.probe import channel_positions
    streams = _streams(path)
    out = {"path": str(_folder(path)), "streams": [], "probes": {}, "sortings": []}
    for name, s in streams.items():
        out["streams"].append({
            "name": name, "kind": s.kind, "fs": s.fs, "n_chans": s.n_chans, "n_samples": s.n_samples,
            "duration_s": s.n_samples / s.fs, "size_bytes": 2 * s.n_chans * s.n_samples,
            "has_bin": s.bin_path is not None, "units": s.units,
            "analog": [{"column": c, "label": lab} for c, lab in _analog_columns(s)]})
        if s.kind == "imec" and s.band == "ap":
            xy, shank = channel_positions(s.meta_path)
            group = s.groups["ap"]
            out["probes"][name] = {"part_number": s.meta.get("imDatPrb_pn", ""), "n_shanks": int(shank.max()) + 1,
                                   "columns": list(range(group.start, group.stop)),
                                   "x": _round(xy[:, 0]), "y": _round(xy[:, 1]), "shank": shank.tolist()}
    for ks_dir in find_sortings(out["path"]):
        try:
            ap_bin, ap_meta = probe_files_for_sorting(ks_dir)
        except ValueError:
            ap_meta = None
        out["sortings"].append({"path": str(ks_dir), "probe_meta": str(ap_meta) if ap_meta else None})
    return out


def traces(path, stream, t_start, t_end, channels, width=1200, highpass_hz=300.0):
    """A filtered probe window, min/max-reduced to ``width`` columns."""
    s = _stream(path, stream)
    chans = [int(c) for c in channels]
    if not 0 < len(chans) <= MAX_TRACE_CHANNELS:
        raise ValueError(f"Ask for 1 to {MAX_TRACE_CHANNELS} channels")
    ts = rawview.filter_window(s, t_start, t_end, chans, highpass_hz=highpass_hz)
    lo, hi = rawview.minmax_columns(ts.data, max(1, min(int(width), MAX_WIDTH)))
    return {"stream": stream, "t_start": ts.t0, "t_end": ts.t0 + ts.n_samples / ts.fs, "fs": ts.fs,
            "channels": ts.channels, "units": ts.units, "lo": _round(lo.T), "hi": _round(hi.T)}


@lru_cache(maxsize=32)
def _envelope_cached(meta_path, mtime, column, bins):
    from falknerephys.io.spikeglx import Stream
    s = Stream.open(meta_path)
    return rawview.envelope(s, column, bins), s.units


def daq_envelope(path, stream, column, bins=2000):
    s = _stream(path, stream)
    (t, lo, hi), units = _envelope_cached(str(s.meta_path), os.path.getmtime(s.meta_path), int(column), int(bins))
    return {"stream": stream, "column": int(column), "units": units, "t": _round(t, 4),
            "lo": _round(lo, 4), "hi": _round(hi, 4), "duration_s": s.n_samples / s.fs}


def sorting_info(path, jobs=None):
    """What the Spike sorting tab shows: each probe's .ap.bin, where its sorting goes, the device."""
    from falknerephys import kilosort4  # imports torch and kilosort: only when this tab opens
    out = {"probes": [], "device": None, "device_warning": None}
    for name, s in _streams(path).items():
        if s.kind != "imec" or s.band != "ap" or s.bin_path is None:
            continue
        b = str(s.bin_path)
        out["probes"].append({"stream": name, "bin_path": b, "out_dir": kilosort4.ks4_out_dir(b),
                              "sorted": kilosort4.is_sorted(b),
                              "running_job": next((j.id for j in (jobs.running("kilosort", bin_path=b) if jobs else [])), None)})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out["device"] = str(kilosort4.select_device())
        except RuntimeError as e:
            out["device_warning"] = str(e)
    out["device_warning"] = out["device_warning"] or next((str(w.message) for w in caught), None)
    return out


def _clean(a, nd=None):
    """A list for JSON: NaN -> None, optionally rounded."""
    a = np.asarray(a)
    if a.dtype.kind in "fc":
        a = np.round(a.astype(np.float64), nd) if nd is not None else a.astype(np.float64)
        return [None if np.isnan(v) else float(v) for v in a]
    return a.tolist()


def _sorting(sorting):
    from falknerephys.io.recording import is_sorting
    p = Path(sorting).expanduser()
    if not is_sorting(p):
        raise FileNotFoundError(f"Not a Phy folder (no spike_times.npy): {p}")
    return p


def _mtime(p, *names):
    return tuple(os.path.getmtime(p / n) if (p / n).exists() else 0 for n in names)


@lru_cache(maxsize=8)
def _metrics_cached(sorting, mtimes):
    from falknerephys import curation
    clock, duration, ap_meta, ap_bin = curation.sorting_clock(sorting)
    return curation.unit_metrics(sorting, clock, duration), clock, duration, ap_meta, ap_bin


def _metrics(p):
    return _metrics_cached(str(p), _mtime(p, "spike_times.npy", "spike_clusters.npy", "templates.npy", "params.py"))


@lru_cache(maxsize=8)
def _bombcell_cached(sorting, mtime):
    from falknerephys.bombcell import read_results
    return read_results(sorting)


def _bombcell(p):
    from falknerephys.bombcell import METRICS_FILE, RESULTS_DIR, has_results
    if not has_results(p):
        return None
    return _bombcell_cached(str(p), _mtime(p, f"{RESULTS_DIR}/{METRICS_FILE}"))


def curation_info(sorting, jobs=None):
    """What the Curation tab shows: every unit's metrics and labels, Bombcell's if it ran."""
    from falknerephys import curation
    from falknerephys.io.spikes import labels_curated, read_labels
    p = _sorting(sorting)
    m, clock, duration, ap_meta, ap_bin = _metrics(p)
    labels = read_labels(p)
    bc = _bombcell(p)
    ids = m["cluster_id"].tolist()
    units = {"id": ids,
             "n_spikes": m["n_spikes"].tolist(), "fr_hz": _clean(m["fr_hz"], 2), "isi_viol": _clean(m["isi_viol"], 4),
             "presence_ratio": _clean(m["presence_ratio"], 3), "amp": _clean(m["amp"], 1),
             "channel": m["channel"].tolist(), "depth": _clean(m["depth"], 0), "shank": m["shank"].tolist(),
             "ks_contam": _clean(m["ks_contam"], 1), "ks_label": m["ks_label"].tolist(),
             "label": [labels.get(c) for c in ids],
             "bc_label": [bc[0].get(c) for c in ids] if bc else None}
    out = {"sorting": str(p), "probe_meta": str(ap_meta) if ap_meta else None, "has_raw": ap_bin is not None,
           "fs": clock.fs, "duration_s": duration, "curated": labels_curated(p), "phy_command": curation.phy_command(p),
           "units": units, "bombcell": None,
           "running_job": next((j.id for j in (jobs.running("bombcell", phy_path=str(p)) if jobs else [])), None)}
    if bc:
        params = bc[2]
        out["bombcell"] = {"counts": curation.label_counts({c: lab.lower() for c, lab in bc[0].items()}),
                           "extract_raw": bool(params.get("extractRaw", False)),
                           "rpv_method": params.get("rpv_method"), "sample_rate": params.get("ephys_sample_rate")}
    return out


def unit_detail(sorting, cluster, n_channels=12, n_raw=100, n_raw_shown=20):
    """One unit's views: waveforms on its nearest channels, autocorrelogram, amplitude over time,
    Bombcell's tests. Everything reduced to a few thousand numbers."""
    from falknerephys import curation
    from falknerephys.bombcell import explain_unit
    from falknerephys.io.spikeglx import Stream
    p = _sorting(sorting)
    m, clock, duration, ap_meta, ap_bin = _metrics(p)
    ids = m["cluster_id"]
    if int(cluster) not in set(ids.tolist()):
        raise KeyError(f"No cluster {cluster} in {p}")
    row = int(np.flatnonzero(ids == int(cluster))[0])
    times, spike_index = curation.unit_spike_times(p, cluster, clock)
    lags, acg = curation.autocorrelogram(times, bin_s=0.0005, window_s=0.05)
    at, aa = curation.amplitude_series(p, spike_index, times, max_points=3000)
    out = {"cluster": int(cluster), "n_spikes": int(len(times)), "duration_s": duration,
           "acg": {"bin_ms": 0.5, "counts": acg.tolist()},
           "amplitude": {"t": _clean(at, 3), "a": _clean(aa, 2)}, "waveforms": None, "bombcell": None}

    channel = int(m["channel"][row])
    if channel >= 0:
        chan_map = np.load(p / "channel_map.npy").ravel()
        pos = np.load(p / "channel_positions.npy")
        idx = curation.nearest_channels(p, channel, n_channels)
        template = int(m["template"][row])
        tw = curation.template_waveforms(p, template, idx)
        # *_start: sample of each waveform's first point, relative to the spike time
        wf = {"channels": chan_map[idx].tolist(), "x": _clean(pos[idx, 0], 1), "y": _clean(pos[idx, 1], 1),
              "template": [_clean(r, 4) for r in tw], "template_start": -curation.template_spike_index(tw.shape[1]),
              "fs": clock.fs, "raw_mean": None, "raw": None, "raw_start": -RAW_HALF_WIDTH, "n_raw": 0}
        if ap_bin is not None:
            samples = np.load(p / "spike_times.npy", mmap_mode="r")[spike_index]
            raw, used = curation.raw_waveforms(Stream.open(ap_meta), samples, chan_map[idx], n_spikes=n_raw,
                                               half_width=RAW_HALF_WIDTH)
            if len(used):
                wf["raw_mean"] = [_clean(r, 1) for r in raw.mean(axis=0)]
                show = raw[:: max(1, len(raw) // n_raw_shown)][:n_raw_shown]
                wf["raw"] = [[_clean(r, 1) for r in spike] for spike in show]
                wf["n_raw"] = int(len(used))
        out["waveforms"] = wf

    bc = _bombcell(p)
    if bc and int(cluster) in bc[0]:
        tests = explain_unit(bc[1][int(cluster)], bc[2])
        out["bombcell"] = {"label": bc[0][int(cluster)],
                           "tests": [{**t, "value": None if isinstance(t["value"], float) and np.isnan(t["value"]) else t["value"]}
                                     for t in tests]}
    return out


def set_labels(sorting, labels):
    """Write labels (``{cluster_id: 'good'|'mua'|'noise'|None}``) to the sorting's cluster_group.tsv."""
    from falknerephys.curation import label_counts
    from falknerephys.io.spikes import write_labels
    p = _sorting(sorting)
    known = set(_metrics(p)[0]["cluster_id"].tolist())
    unknown = [c for c in labels if int(c) not in known]
    if unknown:
        raise KeyError(f"No cluster(s) {', '.join(map(str, unknown))} in {p}")
    merged = write_labels(p, {int(c): lab for c, lab in labels.items()})
    return {"labels": {int(c): merged.get(int(c)) for c in labels}, "counts": label_counts(merged), "curated": True}


MAX_RATE_CELLS = 30_000_000  # time bins x units held in memory for one Analysis request (~240 MB)
MAX_EMBED_POINTS = 4000       # time bins given to UMAP / t-SNE (evenly spaced); keeps a request to ~10-20 s


@lru_cache(maxsize=8)
def _units_cached(sorting, units, mtimes):
    from falknerephys.analysis import sorting_units
    return sorting_units(sorting, units)


def _rates(sorting, units, bin_ms, smooth_ms, kernel):
    from falknerephys.analysis import unit_rates
    p = _sorting(sorting)
    st, duration = _units_cached(str(p), units, _mtime(p, "spike_times.npy", "spike_clusters.npy", "cluster_group.tsv"))
    if not st.n_units:
        raise ValueError(f"No {units} units in this sorting: label some in the Curation tab, or pick all units")
    bin_s = float(bin_ms) / 1000
    if bin_s <= 0:
        raise ValueError("Bin must be > 0 ms")
    if duration / bin_s * st.n_units > MAX_RATE_CELLS:
        raise ValueError(f"{st.n_units} units x {duration / bin_s:,.0f} bins is too much at once: use bins of at least "
                         f"{1000 * duration * st.n_units / MAX_RATE_CELLS:.0f} ms")
    kernel = None if kernel in ("", "none", None) else kernel
    return st, duration, unit_rates(st, bin_s=bin_s, smooth_s=float(smooth_ms) / 1000, kernel=kernel, t_end=duration)


def _depth_order(st):
    """Unit order for display: by shank, then depth (highest y, the shallowest, first), then ID."""
    ids = np.asarray(st.unit_ids)
    if "depth" not in st.info:
        return np.arange(len(ids))
    return np.lexsort((ids, -np.asarray(st.info["depth"], float), np.asarray(st.info["shank"])))


def analysis_rates(sorting, units="good", bin_ms=10.0, smooth_ms=100.0, kernel="gaussian", norm="zscore", width=1200):
    """The Firing rates view: every unit's smoothed rate as a (units x time) heatmap reduced to the
    screen's width (bin means), each unit's mean rate, and the population mean rate."""
    from falknerephys.analysis import normalize_rates
    st, duration, rates = _rates(sorting, units, bin_ms, smooth_ms, kernel)
    cols = max(50, min(int(width), MAX_WIDTH))
    shown = rates.resample(cols / duration, t_start=0.0, t_end=duration) if rates.n_samples > cols else rates
    order = _depth_order(st)
    heat = normalize_rates(shown.data, None if norm in ("", "none") else norm)[:, order]
    info = {k: np.asarray(v)[order] for k, v in st.info.items()}
    return {"units": units, "unit_ids": [int(st.unit_ids[i]) for i in order],
            "depth": _clean(info["depth"], 0) if "depth" in info else None,
            "shank": info["shank"].tolist() if "shank" in info else None,
            "mean_hz": _clean(rates.data.mean(axis=0)[order], 2),
            "t0": shown.t0, "dt": 1 / shown.fs, "duration_s": duration, "bin_ms": float(bin_ms), "norm": norm,
            "heat": [_clean(r, 2) for r in heat.T], "pop_hz": _clean(shown.data.mean(axis=1), 2)}


def analysis_embed(sorting, units="good", method="pca", n_components=3, bin_ms=100.0, smooth_ms=200.0,
                   kernel="gaussian", zscore=True):
    """The Population view: one point per time bin, embedded with PCA, UMAP or t-SNE."""
    from falknerephys.analysis import embed_rates
    st, duration, rates = _rates(sorting, units, bin_ms, smooth_ms, kernel)
    e = embed_rates(rates, method=method, n_components=int(n_components), zscore=bool(zscore),
                    max_points=MAX_EMBED_POINTS)
    out = {"method": method, "units": units, "n_units": len(e["unit_ids"]), "n_points": int(len(e["times"])),
           "n_bins": int(rates.n_samples), "duration_s": duration,
           "coords": [_clean(c, 4) for c in e["coords"].T], "t": _clean(e["times"], 3), "explained": None}
    if "explained_variance_ratio" in e:
        out["explained"] = _clean(e["explained_variance_ratio"], 4)
    return out


def register_info(path, jobs=None):
    """What the Register tab shows: the recording's histology stacks and, for each, the brainreg
    output folder at every downsampling factor (finished or not), plus running jobs."""
    from falknerephys import register
    from falknerephys.io.recording import find_histology
    out = {"stacks": [], "factors": list(register.DOWNSAMPLE_FACTORS), "vox_dims": list(register.DEFAULT_VOX_DIMS),
           "atlas": register.DEFAULT_ATLAS, "running_job": None}
    for t in find_histology(_folder(path)):
        s = register.stack_info(t)
        s["registrations"] = []
        for f in register.DOWNSAMPLE_FACTORS:
            info = register.registration_info(register.registration_dir(t, f))
            info["downsample"] = f
            info["running_job"] = next((j.id for j in (jobs.running("brainreg", tiff_path=str(t), downsample=f) if jobs else [])), None)
            s["registrations"].append(info)
        out["stacks"].append(s)
    if jobs:  # any registration job (brainreg, scene export) still running, for the log panel
        out["running_job"] = next((j.id for j in jobs.running() if j.task in ("brainreg", "scene_html")), None)
    return out


def _registration(out_dir):
    from falknerephys.register import registration_info
    info = registration_info(Path(out_dir).expanduser())
    if not info["done"]:
        raise FileNotFoundError(f"No finished registration in {out_dir}")
    return info


@lru_cache(maxsize=8)
def _range_cached(out_dir, space, mtime):
    from falknerephys.register import intensity_range
    return intensity_range(out_dir, space)


def register_slice(out_dir, space="atlas", axis=0, index=None, lo=None, hi=None):
    """One plane of a registration as 8-bit gray (scaled between the volume's display limits, or
    ``lo``/``hi``) and an outline mask, both base64 row-major, for the browser to draw."""
    import base64
    from falknerephys.register import SPACE_FILES, registration_slice
    _registration(out_dir)
    p = Path(out_dir).expanduser()
    d = registration_slice(p, space, axis, index)
    vlo, vhi = _range_cached(str(p), space, os.path.getmtime(p / SPACE_FILES[space]))
    lo = vlo if lo is None else float(lo)
    hi = vhi if hi is None else float(hi)
    img = np.clip((d["image"].astype(np.float32) - lo) / ((hi - lo) or 1) * 255, 0, 255).astype(np.uint8)
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")
    out = {"space": space, "axis": d["axis"], "index": d["index"], "n": d["n"], "rows": int(img.shape[0]),
           "cols": int(img.shape[1]), "lo": lo, "hi": hi, "range": [vlo, vhi],
           "image": b64(img), "boundaries": b64(d["boundaries"].astype(np.uint8))}
    if space == "atlas":  # tracks and clicks live in atlas space
        from falknerephys.probe_tracks import slice_overlay
        out["overlay"] = slice_overlay(p, d["axis"], d["index"])
    return out


def _recording_probes(path):
    """The recording's probes (imec AP streams): name, .ap.meta, part number, shank count."""
    from falknerephys.probe_tracks import ProbeGeometry, probe_name
    out = []
    for s in _streams(path).values():
        if s.kind == "imec" and s.band == "ap":
            g = ProbeGeometry.from_meta(s.meta_path)
            out.append({"name": probe_name(s.meta_path), "meta": str(s.meta_path), "part_number": g.part_number,
                        "n_shanks": g.n_shanks})
    return sorted(out, key=lambda p: p["name"])


def _track_summary(t):
    r = lambda v: None if v is None else _round(np.asarray(v), 1)
    return {"name": t.name, "mode": t.settings.get("mode", "auto"), "tip_method": t.tip_method,
            "shank_order": t.shank_order, "spacing_scale": round(float(t.spacing_scale), 3),
            "insertion_depth_um": t.insertion_depth_um, "warnings": list(t.warnings), "meta": t.meta_path,
            "shanks": [{"shank": s.shank, "n_points": s.n_points, "tip": r(s.tip), "entry": r(s.entry),
                        "signal_tip": r(s.signal_tip), "length_um": round(float(np.linalg.norm(np.diff(
                            np.vstack([s.points, s.tip[None]]), axis=0), axis=1).sum()), 1),
                        "rms_um": None if s.rms_um is None else round(float(s.rms_um), 1),
                        "max_bend_um": None if s.max_bend_um is None else round(float(s.max_bend_um), 1)}
                       for s in t.shanks]}


def register_tracks(out_dir, path=None, jobs=None):
    """The Register tab's probe-track panel: the recording's probes, the tracks and clicks saved
    with this registration, and a running segmentation job."""
    from falknerephys import probe_tracks as pt
    _registration(out_dir)
    p = Path(out_dir).expanduser()
    tracks = pt.load_tracks(p) if (p / pt.TRACKS_FILE).is_file() else []
    running = next((j.id for j in (jobs.running("segment", out_dir=str(out_dir)) if jobs else [])), None)
    return {"probes": _recording_probes(path) if path else [], "tracks": [_track_summary(t) for t in tracks],
            "clicks": pt.load_clicks(p), "shank_orders": list(pt.SHANK_ORDERS), "running_job": running}


def register_clicks(out_dir, action, probe=None, axis=None, index=None, row=None, col=None, shank=None, tip=False,
                    i=-1):
    """Add (a pixel of an atlas-space plane, as a 3D point), remove or clear manual clicks."""
    from falknerephys import probe_tracks as pt
    _registration(out_dir)
    p = Path(out_dir).expanduser()
    if action == "add":
        _, vox = pt.registration_atlas(p)
        return {"clicks": pt.add_click(p, probe, pt.plane_point(axis, index, row, col, vox), shank, tip)}
    if action == "remove":
        return {"clicks": pt.remove_click(p, i)}
    if action == "clear":
        return {"clicks": pt.clear_clicks(p, probe)}
    raise ValueError(f"action must be add, remove or clear, not {action!r}")


def register_manual(out_dir, probes, refine=False, tip="clicks"):
    from falknerephys import probe_tracks as pt
    _registration(out_dir)
    tracks = pt.segment_clicks(Path(out_dir).expanduser(), probes, refine=bool(refine), tip=tip)
    return {"tracks": [_track_summary(t) for t in tracks]}


def register_channels(out_dir):
    from falknerephys import probe_tracks as pt
    _registration(out_dir)
    return {"tables": pt.export_channel_tables(Path(out_dir).expanduser())}


def register_detect(out_dir, min_sig=350.0):
    from falknerephys import probe_tracks as pt
    _registration(out_dir)
    return {"groups": pt.detect_registration(Path(out_dir).expanduser(), float(min_sig))}


class LabelRequest(BaseModel):
    sorting: str
    labels: dict


class JobRequest(BaseModel):
    task: str
    kwargs: dict = {}


class ClickRequest(BaseModel):
    out_dir: str
    action: str
    probe: str = None
    axis: int = None
    index: float = None
    row: float = None
    col: float = None
    shank: int = None
    tip: bool = False
    i: int = -1


class ManualRequest(BaseModel):
    out_dir: str
    probes: list
    refine: bool = False
    tip: str = "clicks"


class OutDirRequest(BaseModel):
    out_dir: str


def create_app(default_path=None, jobs=None):
    from falknerephys.gui.jobs import JobManager
    from falknerephys.gui.tasks import TASKS
    jobs = jobs or JobManager()

    @asynccontextmanager
    async def lifespan(app):
        yield
        jobs.shutdown()  # don't leave sorter processes running after the server stops

    app = FastAPI(title="FalknerEphys", lifespan=lifespan)
    app.state.jobs = jobs

    @app.exception_handler(FileNotFoundError)
    @app.exception_handler(ValueError)
    @app.exception_handler(KeyError)
    @app.exception_handler(IndexError)
    async def _bad_request(request: Request, exc: Exception):
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        return JSONResponse(status_code=400, content={"error": f"{msg}"})

    @app.get("/api/config")
    def config():
        return {"default_path": str(default_path) if default_path else ""}

    @app.get("/api/recording")
    def recording(path: str):
        return recording_info(path)

    @app.get("/api/traces")
    def get_traces(path: str, stream: str, t_start: float, t_end: float, channels: str, width: int = 1200,
                   highpass_hz: float = 300.0):
        return traces(path, stream, t_start, t_end, [c for c in channels.split(",") if c], width, highpass_hz)

    @app.get("/api/envelope")
    def get_envelope(path: str, stream: str, column: int, bins: int = 2000):
        return daq_envelope(path, stream, column, bins)

    @app.get("/api/sorting")
    def sorting(path: str):
        return sorting_info(path, jobs)

    @app.get("/api/curation")
    def curation(sorting: str):
        return curation_info(sorting, jobs)

    @app.get("/api/curation/unit")
    def curation_unit(sorting: str, cluster: int):
        return unit_detail(sorting, cluster)

    @app.post("/api/curation/labels")
    def curation_labels(req: LabelRequest):
        return set_labels(req.sorting, req.labels)

    @app.get("/api/analysis/rates")
    def get_analysis_rates(sorting: str, units: str = "good", bin_ms: float = 10.0, smooth_ms: float = 100.0,
                           kernel: str = "gaussian", norm: str = "zscore", width: int = 1200):
        return analysis_rates(sorting, units, bin_ms, smooth_ms, kernel, norm, width)

    @app.get("/api/analysis/embed")
    def get_analysis_embed(sorting: str, units: str = "good", method: str = "pca", n_components: int = 3,
                           bin_ms: float = 100.0, smooth_ms: float = 200.0, kernel: str = "gaussian",
                           zscore: bool = True):
        return analysis_embed(sorting, units, method, n_components, bin_ms, smooth_ms, kernel, zscore)

    @app.get("/api/register")
    def register(path: str):
        return register_info(path, jobs)

    @app.get("/api/register/slice")
    def get_register_slice(out_dir: str, space: str = "atlas", axis: int = 0, index: int = None,
                           lo: float = None, hi: float = None):
        return register_slice(out_dir, space, axis, index, lo, hi)

    @app.get("/api/register/scene")
    def register_scene(out_dir: str):
        from falknerephys.register import SCENE_FILE
        _registration(out_dir)
        page = Path(out_dir).expanduser() / SCENE_FILE
        if not page.is_file():
            raise FileNotFoundError(f"No 3D scene exported in {out_dir} yet")
        return FileResponse(page, media_type="text/html")

    @app.get("/api/register/tracks")
    def get_register_tracks(out_dir: str, path: str = None):
        return register_tracks(out_dir, path, jobs)

    @app.get("/api/register/detect")
    def get_register_detect(out_dir: str, min_sig: float = 350.0):
        return register_detect(out_dir, min_sig)

    @app.post("/api/register/clicks")
    def post_register_clicks(req: ClickRequest):
        return register_clicks(**req.model_dump())

    @app.post("/api/register/manual")
    def post_register_manual(req: ManualRequest):
        return register_manual(req.out_dir, req.probes, req.refine, req.tip)

    @app.post("/api/register/channels")
    def post_register_channels(req: OutDirRequest):
        return register_channels(req.out_dir)

    @app.post("/api/jobs")
    def start_job(req: JobRequest):
        if req.task not in TASKS or req.task.startswith("_"):
            raise HTTPException(400, f"Unknown task {req.task!r}")
        if req.task == "kilosort":
            busy = jobs.running("kilosort", bin_path=req.kwargs.get("bin_path"))
            if busy:
                raise HTTPException(409, f"Already sorting this file (job {busy[0].id})")
        if req.task == "bombcell":
            req.kwargs["phy_path"] = str(_sorting(req.kwargs.get("phy_path", "")))
            busy = jobs.running("bombcell", phy_path=req.kwargs["phy_path"])
            if busy:
                raise HTTPException(409, f"Bombcell is already running on this sorting (job {busy[0].id})")
        if req.task == "brainreg":
            req.kwargs["downsample"] = float(req.kwargs.get("downsample", 1.0))
            busy = jobs.running("brainreg", tiff_path=req.kwargs.get("tiff_path"), downsample=req.kwargs["downsample"])
            if busy:
                raise HTTPException(409, f"Already registering this stack at this resolution (job {busy[0].id})")
        if req.task == "segment":
            busy = jobs.running("segment", out_dir=req.kwargs.get("out_dir"))
            if busy:
                raise HTTPException(409, f"Already finding tracks in this registration (job {busy[0].id})")
        if req.task == "scene_html":
            busy = jobs.running("scene_html", out_dir=req.kwargs.get("out_dir"))
            if busy:
                raise HTTPException(409, f"Already exporting this scene (job {busy[0].id})")
        return jobs.start(req.task, req.kwargs).summary()

    @app.get("/api/jobs")
    def list_jobs():
        return [j.summary() for j in jobs.jobs.values()]

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str, since: int = 0):
        job = jobs.get(job_id)
        lines, nxt = job.read(since)
        return {**job.summary(), "lines": lines, "next": nxt}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        return jobs.cancel(job_id).summary()

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def serve(path=None, host="127.0.0.1", port=8765, open_browser=True):
    """Start the GUI at http://host:port (blocking). ``path``: recording folder to open first."""
    import threading
    import webbrowser

    import uvicorn
    url = f"http://{host}:{port}/"
    print(f"FalknerEphys GUI at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(path), host=host, port=port, log_level="warning")
