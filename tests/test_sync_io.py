"""Sync pulse extraction (falknerephys.io.sync) and saving it with a sorting."""
import numpy as np
import pytest

from falknerephys.io import sync
from falknerephys.timeseries import Clock

N_CHANS = 385


def write_ap(folder, sy_word, ap_lf_sy="384,0,1", subset="all", n_chans=N_CHANS, stem="run_g0_t0.imec0"):
    """An .ap.bin whose last column is ``sy_word`` (other channels noise) + its .meta."""
    folder.mkdir(parents=True, exist_ok=True)
    n = len(sy_word)
    data = np.random.default_rng(0).integers(-500, 500, (n, n_chans), dtype=np.int16)
    data[:, -1] = sy_word
    bin_path = folder / f"{stem}.ap.bin"
    data.tofile(bin_path)
    (folder / f"{stem}.ap.meta").write_text(
        f"typeThis=imec\nimSampRate=30000\nnSavedChans={n_chans}\nfileSizeBytes={data.nbytes}\n"
        f"snsApLfSy={ap_lf_sy}\nsnsSaveChanSubset={subset}\n")
    return bin_path


def square_wave(n, period, phase=0):
    """Sync bit (6) toggling with ``period`` samples, plus random status bits 0-5 as noise."""
    rng = np.random.default_rng(1)
    level = (((np.arange(n) + phase) // (period // 2)) % 2).astype(np.int16)
    return (level << sync.IMEC_SYNC_BIT) | rng.integers(0, 64, n).astype(np.int16)


def expected_rising(n, period, phase=0):
    level = ((np.arange(n) + phase) // (period // 2)) % 2
    return np.flatnonzero(np.diff(level) == 1) + 1


def test_rising_edges_ignore_other_bits_and_chunk_borders(tmp_path, monkeypatch):
    n, period = 10_000, 600
    ap = write_ap(tmp_path, square_wave(n, period))
    monkeypatch.setattr(sync, "CHUNK_SAMPLES", 977)  # edges fall on chunk borders too
    edges = sync.imec_sync_edges(ap)
    np.testing.assert_array_equal(edges, expected_rising(n, period))
    assert edges.dtype == np.int64


def test_high_at_start_is_not_an_edge(tmp_path):
    n, period = 3000, 600
    ap = write_ap(tmp_path, square_wave(n, period, phase=300))  # bit high at sample 0
    edges = sync.imec_sync_edges(ap)
    assert edges[0] > 0
    np.testing.assert_array_equal(edges, expected_rising(n, period, phase=300))


def test_sy_column_with_saved_subset():
    meta = {"typeThis": "imec", "nSavedChans": "385", "snsApLfSy": "384,384,1", "snsSaveChanSubset": "0:383,768"}
    assert sync.imec_sync_column(meta) == 384
    meta["snsSaveChanSubset"], meta["nSavedChans"] = "0:383", "384"
    assert sync.imec_sync_column(meta) is None


def test_save_and_load_with_sorting(tmp_path):
    n, period = 6000, 600
    ap = write_ap(tmp_path, square_wave(n, period))
    ks = tmp_path / "run_g0_t0_kilosort4"
    ks.mkdir()
    out = sync.save_sync_edges(ap, ks)
    assert out == ks / sync.SYNC_FILE
    np.testing.assert_array_equal(sync.load_sync_edges(ks), expected_rising(n, period))
    assert sorted(p.name for p in ks.iterdir()) == [sync.SYNC_FILE]  # no temp file left behind


def test_no_sy_channel_warns_and_writes_nothing(tmp_path):
    ap = write_ap(tmp_path, np.zeros(1000, np.int16), ap_lf_sy="385,0,0")
    ks = tmp_path / "ks"
    ks.mkdir()
    with pytest.warns(UserWarning, match="no SY channel"):
        assert sync.save_sync_edges(ap, ks) is None
    assert sync.load_sync_edges(ks) is None


def test_flat_sync_warns_and_writes_nothing(tmp_path):
    ap = write_ap(tmp_path, np.full(1000, 5, np.int16))  # status bits only, sync bit never set
    ks = tmp_path / "ks"
    ks.mkdir()
    with pytest.warns(UserWarning, match="No sync pulses"):
        assert sync.save_sync_edges(ap, ks) is None


def test_saved_edges_align_probe_clock_to_daq():
    """Saved edges (probe samples) + the same pulses' times on the DAQ fit the probe's Clock."""
    true_fs, t0 = 30000.37, 0.85  # probe's real rate, and its start on the DAQ clock
    pulse_t = np.arange(1.0, 600.0, 1.0)  # 1 Hz sync, times on the probe from its start
    edges = np.round(pulse_t * true_fs).astype(np.int64)
    clock = Clock.from_sync(edges, t0 + edges / true_fs)
    assert clock.fs == pytest.approx(true_fs, abs=1e-3)
    assert clock.to_seconds(np.array([0]))[0] == pytest.approx(t0, abs=1e-6)


def test_run_ks4_saves_sync_and_survives_failure(tmp_path, monkeypatch):
    ks4 = pytest.importorskip("falknerephys.kilosort4")
    n, period = 6000, 600
    good = write_ap(tmp_path / "a", square_wave(n, period))
    bad = tmp_path / "b" / "run_g0_t0.imec0.ap.bin"  # no .meta
    bad.parent.mkdir()
    np.zeros((10, N_CHANS), np.int16).tofile(bad)

    monkeypatch.setattr(ks4, "select_device", lambda *a, **k: "cpu")
    monkeypatch.setattr(ks4, "load_probe", lambda p: {})
    monkeypatch.setattr(ks4, "run_kilosort", lambda *a, **k: (None,) * 9)
    monkeypatch.setattr(ks4, "save_to_phy", lambda *a, results_dir, **k: results_dir.__str__())

    def fake_sort_dir(results_dir):
        import os
        os.makedirs(results_dir, exist_ok=True)
    real_save = ks4.save_sync_edges
    monkeypatch.setattr(ks4, "save_sync_edges", lambda f, d: (fake_sort_dir(d), real_save(f, d))[1])

    with pytest.warns(UserWarning, match="could not save its sync edges"):
        ks4.run_ks4([str(good), str(bad)], npx_probe="custom.json")
    np.testing.assert_array_equal(sync.load_sync_edges(tmp_path / "a" / "run_g0_t0.imec0_kilosort4"),
                                  expected_rising(n, period))
