"""The web GUI's library helpers (rawview), its JSON API and its job runner, on synthetic SpikeGLX files."""
import time

import numpy as np
import pytest

from falknerephys import rawview
from falknerephys.io.spikeglx import Stream
from sglx_fixtures import write_imec, write_obx

FS = 30000.0


def _probe_with_spike(folder, n=6000, spike_chan=10, spike_at=3000):
    """NP2 4-shank AP data: a shared slow drift on every channel plus one sharp spike on one channel."""
    t = np.arange(n)
    data = np.zeros((n, 385), np.int16)
    data[:, :384] = (200 * np.sin(2 * np.pi * 5 * t / FS)).astype(np.int16)[:, None]  # 5 Hz, common to all
    data[spike_at:spike_at + 6, spike_chan] -= np.array([40, 120, 200, 120, 40, 10], np.int16)
    return write_imec(folder, probe="np2_4shank", data=data, imChan0apGain=100)


def test_filter_window_removes_slow_and_common_signal_and_keeps_time(tmp_path):
    s = Stream.open(_probe_with_spike(tmp_path))
    ts = rawview.filter_window(s, 0.08, 0.12, channels=[10, 11])
    assert ts.channels == [10, 11]
    assert ts.t0 == pytest.approx(0.08) and ts.n_samples == round(0.04 * FS)
    spike_uv = 200 * s.conversion[10]
    i = 3000 - round(0.08 * FS) + 2
    assert ts.data[i, 0] < -0.5 * spike_uv          # the spike survives the filter
    assert np.abs(ts.data[:, 1]).max() < 0.1 * spike_uv  # the shared 5 Hz drift is gone


def test_filter_window_checks_its_inputs(tmp_path):
    s = Stream.open(_probe_with_spike(tmp_path))
    with pytest.raises(IndexError):
        rawview.filter_window(s, 0, 0.01, channels=[384])  # the SY column is not a neural channel
    with pytest.raises(ValueError):
        rawview.filter_window(s, 0.1, 0.1)
    with pytest.raises(ValueError):
        rawview.filter_window(s, 0, rawview.MAX_WINDOW_S + 1)
    obx = Stream.open(write_obx(tmp_path / "obx"))
    with pytest.raises(ValueError):
        rawview.filter_window(obx, 0, 0.001)


def test_minmax_columns_keeps_extremes():
    x = np.zeros((1000, 2))
    x[123, 0], x[777, 1] = 5, -7
    lo, hi = rawview.minmax_columns(x, 100)
    assert lo.shape == hi.shape == (100, 2)
    assert hi[:, 0].max() == 5 and lo[:, 1].min() == -7
    lo, hi = rawview.minmax_columns(x[:50], 100)  # fewer samples than columns: unchanged
    assert np.array_equal(lo, x[:50]) and np.array_equal(hi, x[:50])


@pytest.mark.parametrize("chunk", [7, 1000, 10**6])
def test_envelope_matches_brute_force(tmp_path, chunk):
    xa = np.random.default_rng(3).integers(-3000, 3000, (1003, 2)).astype(np.int16)
    s = Stream.open(write_obx(tmp_path, xa=xa))
    t, lo, hi = rawview.envelope(s, 1, n_bins=10, chunk=chunk)
    edges = np.linspace(0, 1003, 11).astype(int)
    conv = s.conversion[1]
    assert np.allclose(t, edges[:-1] / s.fs)
    assert np.allclose(lo, [xa[a:b, 1].min() * conv for a, b in zip(edges[:-1], edges[1:])])
    assert np.allclose(hi, [xa[a:b, 1].max() * conv for a, b in zip(edges[:-1], edges[1:])])


def test_envelope_refuses_big_files_and_digital_columns(tmp_path):
    s = Stream.open(write_obx(tmp_path))
    with pytest.raises(ValueError, match="limit"):
        rawview.envelope(s, 0, max_bytes=10)
    with pytest.raises(ValueError, match="digital"):
        rawview.envelope(s, 2)  # the XD word


# ----------------------------------------------------------------------------- API

@pytest.fixture
def client(tmp_path):
    pytest.importorskip("fastapi", reason="headless install (no gui extra)")
    from fastapi.testclient import TestClient
    from falknerephys.gui.server import create_app
    rec = tmp_path / "rec"
    _probe_with_spike(rec)
    write_obx(rec, xa=np.arange(2000, dtype=np.int16).reshape(1000, 2))
    return TestClient(create_app(default_path=rec)), rec


def test_api_recording_traces_and_envelope(client):
    c, rec = client
    assert c.get("/api/config").json()["default_path"] == str(rec)
    info = c.get("/api/recording", params={"path": str(rec)}).json()
    assert {s["name"] for s in info["streams"]} == {"imec0.ap", "obx0"}
    probe = info["probes"]["imec0.ap"]
    assert probe["n_shanks"] == 4 and len(probe["x"]) == len(probe["columns"]) == 384
    obx = next(s for s in info["streams"] if s["name"] == "obx0")
    assert [a["label"] for a in obx["analog"]] == ["XA0", "XA1"]

    tr = c.get("/api/traces", params={"path": str(rec), "stream": "imec0.ap", "t_start": 0.05, "t_end": 0.15,
                                      "channels": "10,11,12", "width": 300}).json()
    assert tr["channels"] == [10, 11, 12] and len(tr["lo"]) == 3 and len(tr["lo"][0]) == 300
    assert tr["t_start"] == pytest.approx(0.05)

    env = c.get("/api/envelope", params={"path": str(rec), "stream": "obx0", "column": 0, "bins": 50}).json()
    assert len(env["t"]) == len(env["lo"]) == 50 and env["units"] == "V"


def test_api_errors_are_400_with_a_message(client, tmp_path):
    c, rec = client
    r = c.get("/api/recording", params={"path": str(tmp_path / "nope")})
    assert r.status_code == 400 and "Not a folder" in r.json()["error"]
    r = c.get("/api/traces", params={"path": str(rec), "stream": "imec9.ap", "t_start": 0, "t_end": 0.1, "channels": "1"})
    assert r.status_code == 400 and "imec9.ap" in r.json()["error"]
    r = c.get("/api/envelope", params={"path": str(rec), "stream": "imec0.ap", "column": 384})
    assert r.status_code == 400 and "digital" in r.json()["error"]  # the SY word
    assert c.post("/api/jobs", json={"task": "rm -rf", "kwargs": {}}).status_code == 400


def test_api_sorting_lists_probe_and_device(client):
    c, rec = client
    info = c.get("/api/sorting", params={"path": str(rec)}).json()
    assert [p["stream"] for p in info["probes"]] == ["imec0.ap"]
    assert info["probes"][0]["out_dir"].endswith("run_g0_t0.imec0_kilosort4")
    assert info["probes"][0]["sorted"] is False
    assert info["device"] or info["device_warning"]


# ----------------------------------------------------------------------------- jobs

def _wait(job, timeout=60):
    end = time.time() + timeout
    while job.ended is None and time.time() < end:  # the process has exited and its output is read
        time.sleep(0.1)
    return job


def test_job_runs_task_in_a_subprocess_and_keeps_output():
    from falknerephys.gui.jobs import JobManager
    jm = JobManager()
    job = _wait(jm.start("echo", {"text": "héllo from the job"}))
    assert job.status == "done" and job.returncode == 0
    lines, nxt = job.read()
    assert "héllo from the job" in lines and nxt == len(lines)
    assert job.read(nxt) == ([], nxt)

    bad = _wait(jm.start("echo", {"fail": True}))
    assert bad.status == "failed" and any("asked to fail" in line for line in bad.read()[0])


def test_job_cancel_stops_the_process():
    from falknerephys.gui.jobs import JobManager
    jm = JobManager()
    job = jm.start("echo", {"text": "started", "sleep": 60})
    end = time.time() + 30
    while "started" not in job.read()[0] and time.time() < end:
        time.sleep(0.1)
    assert job.proc.poll() is None  # still sleeping
    jm.cancel(job.id)
    _wait(job, timeout=20)
    assert job.status == "cancelled" and job.proc.poll() is not None
    assert jm.running() == []


def test_job_log_drops_old_lines_but_keeps_counting(monkeypatch):
    from falknerephys.gui import jobs
    monkeypatch.setattr(jobs, "MAX_LINES", 3)
    job = jobs.Job(id="1", task="echo", kwargs={})
    for i in range(5):
        job.add_line(str(i))
    assert job.read() == (["2", "3", "4"], 5)
    assert job.read(4) == (["4"], 5)


def test_tasks_rejects_unknown_task():
    from falknerephys.gui.tasks import main
    assert main(["nope", "{}"]) == 2
