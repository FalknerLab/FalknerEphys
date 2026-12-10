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


class JobRequest(BaseModel):
    task: str
    kwargs: dict = {}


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

    @app.post("/api/jobs")
    def start_job(req: JobRequest):
        if req.task not in TASKS or req.task.startswith("_"):
            raise HTTPException(400, f"Unknown task {req.task!r}")
        if req.task == "kilosort":
            busy = jobs.running("kilosort", bin_path=req.kwargs.get("bin_path"))
            if busy:
                raise HTTPException(409, f"Already sorting this file (job {busy[0].id})")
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
