"""Sync pulses (falknerephys.io.sync): extraction, saving with a sorting, and clock fitting."""
import numpy as np
import pytest

from falknerephys.io import sync
from falknerephys.io.spikeglx import Stream
from falknerephys.timeseries import Clock
from sglx_fixtures import rising, square_bits, write_imec, write_nidq, write_obx


def small_imec(folder, sy, fs=30000.0, **kw):
    """A probe file with 2 AP channels + SY (partial save), so long files stay small."""
    return write_imec(folder, subset="0:1,768", n_samples=len(sy), sy=sy, fs=fs, **kw)


# ---------------------------------------------------------------------------- extraction

def test_rising_edges_ignore_other_bits_and_chunk_borders(tmp_path, monkeypatch):
    n, period = 10_000, 600
    ap = small_imec(tmp_path, square_bits(n, period, bit=6, noise_bits=6))
    monkeypatch.setattr(sync, "CHUNK_SAMPLES", 977)  # edges fall on chunk borders too
    edges = sync.imec_sync_edges(ap)
    np.testing.assert_array_equal(edges, rising(n, period))
    assert edges.dtype == np.int64


def test_high_at_start_is_not_an_edge(tmp_path):
    n, period = 3000, 600
    edges = sync.imec_sync_edges(small_imec(tmp_path, square_bits(n, period, bit=6, phase=300)))
    np.testing.assert_array_equal(edges, rising(n, period, phase=300))


def test_full_np1_file_sync_is_last_column(tmp_path):
    n, period = 2000, 400
    ap = write_imec(tmp_path, n_samples=n, sy=square_bits(n, period, bit=6))
    np.testing.assert_array_equal(sync.imec_sync_edges(ap), rising(n, period))


def test_default_sources(tmp_path):
    assert sync.default_source(Stream.open(write_obx(tmp_path / "o"))) == ("sy", 0, 6)
    nidq = Stream.open(write_nidq(tmp_path / "m", syncNiChanType=0, syncNiChan=3))
    assert sync.default_source(nidq) == ("xd", 0, 3)
    nidq = Stream.open(write_nidq(tmp_path / "a", syncNiChanType=1, syncNiChan=1, syncNiThresh=1.5))
    assert sync.default_source(nidq) == ("xa", 0, 1.5)  # acq channel 1 = first XA (after one MN)
    assert sync.default_source(Stream.open(write_nidq(tmp_path / "x"))) is None


def test_explicit_digital_and_analog_sources(tmp_path):
    n, period = 3000, 500
    xd = square_bits(n, period, bit=7)
    xa = np.where(square_bits(n, period, bit=0) > 0, 20000, 0).astype(np.int16)  # ~3 V pulses
    s = Stream.open(write_obx(tmp_path, xa=xa[:, None], xd=xd))
    np.testing.assert_array_equal(sync.sync_edges(s, "xd0.7"), rising(n, period))
    np.testing.assert_array_equal(sync.sync_edges(s, "xa0@1.5"), rising(n, period))
    with pytest.raises(ValueError, match="Can't read"):
        sync.parse_source("bit7")


# ---------------------------------------------------------------------------- saving with a sorting

def test_save_and_load_with_sorting(tmp_path):
    n, period = 6000, 600
    ap = small_imec(tmp_path, square_bits(n, period, bit=6))
    ks = tmp_path / "run_g0_t0.imec0_kilosort4"
    ks.mkdir()
    assert sync.save_sync_edges(ap, ks) == ks / sync.SYNC_FILE
    np.testing.assert_array_equal(sync.load_sync_edges(ks), rising(n, period))
    assert sorted(p.name for p in ks.iterdir()) == [sync.SYNC_FILE]  # no temp file left behind


def test_no_sy_channel_warns_and_writes_nothing(tmp_path):
    ap = write_imec(tmp_path, subset="0:1", n_samples=1000)
    ks = tmp_path / "ks"
    ks.mkdir()
    with pytest.warns(UserWarning, match="no SY channel"):
        assert sync.save_sync_edges(ap, ks) is None
    assert sync.load_sync_edges(ks) is None


def test_flat_sync_warns_and_writes_nothing(tmp_path):
    ap = small_imec(tmp_path, np.full(1000, 5, np.int16))  # status bits only
    ks = tmp_path / "ks"
    ks.mkdir()
    with pytest.warns(UserWarning, match="No sync pulses"):
        assert sync.save_sync_edges(ap, ks) is None


# ---------------------------------------------------------------------------- fitting

def pulse_samples(fs_true, t0, duration=120.0, period=1.0, drop=()):
    """Sample indices, on a stream whose real rate is ``fs_true`` and whose sample 0 is at
    reference time ``t0``, of 1 Hz pulses at reference times 0.5, 1.5, ..."""
    ref_t = np.arange(0.5, duration, period)
    local = np.round((ref_t - t0) * fs_true).astype(np.int64)
    keep = (local >= 0) & ~np.isin(np.arange(ref_t.size), drop)
    return local[keep]


def test_fit_recovers_rate_and_offset():
    ref_fs = 30000.0
    ref = pulse_samples(ref_fs, 0.0)
    obx = pulse_samples(30303.37, 0.0123, drop=[7, 50])  # real rate differs from the .meta's
    fit = sync.fit_clock(obx, 30303.03, ref, Clock(ref_fs, 0.0))
    assert fit.clock.fs == pytest.approx(30303.37, abs=1e-3)
    assert fit.clock.t0 == pytest.approx(0.0123, abs=1e-5)
    assert fit.n_matched == obx.size and fit.max_resid_s < 1e-4


def test_fit_uses_prior_offset():
    ref = pulse_samples(30000.0, 0.0)
    late = pulse_samples(25000.0, 0.6)  # starts 0.6 s later: nearest-pulse matching alone would be 1 s off
    fit = sync.fit_clock(late, 25000.0, ref, Clock(30000.0, 0.0), prior_offset_s=0.6)
    assert fit.clock.t0 == pytest.approx(0.6, abs=1e-5)


def test_fit_warns_on_large_residuals():
    ref = pulse_samples(30000.0, 0.0)
    jitter = np.random.default_rng(3).normal(0, 0.003 * 25000, ref.size).astype(np.int64)
    noisy = pulse_samples(25000.0, 0.0) + jitter
    with pytest.warns(UserWarning, match="residual"):
        sync.fit_clock(noisy, 25000.0, ref, Clock(30000.0, 0.0))


def test_fit_fails_on_wrong_line():
    ref = pulse_samples(30000.0, 0.0)
    other = np.round(np.cumsum(np.random.default_rng(4).uniform(0.3, 2.0, 100)) * 25000).astype(np.int64)
    with pytest.raises(ValueError, match="matched"):
        sync.fit_clock(other, 25000.0, ref, Clock(30000.0, 0.0))


def test_align_onebox_to_probe_end_to_end(tmp_path):
    """Probe and OneBox files of one gate; the OneBox clock runs fast and starts later."""
    imec_fs, obx_fs_meta, obx_fs_true, obx_t0, dur = 2500.0, 3000.0, 3000.09, 0.0371, 60.0
    t_imec = np.arange(int(dur * imec_fs)) / imec_fs
    # 1 Hz sync (high for the second half of each second) on both, in reference time
    sy_imec = ((t_imec % 1.0) >= 0.5).astype(np.int16) << 6
    t_obx = obx_t0 + np.arange(int((dur - 1) * obx_fs_true)) / obx_fs_true
    sy_obx = ((t_obx % 1.0) >= 0.5).astype(np.int16) << 6
    probe = Stream.open(small_imec(tmp_path / "imec", sy_imec, fs=imec_fs, first_sample=0))
    obx = Stream.open(write_obx(tmp_path, xa=np.zeros((t_obx.size, 1), np.int16), sy=sy_obx, fs=obx_fs_meta,
                                first_sample=int(round(obx_t0 * obx_fs_meta))))
    fit = sync.align_stream(obx, probe)
    assert fit.clock.fs == pytest.approx(obx_fs_true, rel=1e-6)
    assert fit.clock.t0 == pytest.approx(obx_t0, abs=1 / obx_fs_meta)
    # sorted-only probe: the same fit from the edges saved with the sorting
    ks = tmp_path / "imec" / "ks"
    ks.mkdir()
    sync.save_sync_edges(probe.meta_path.with_suffix(".bin"), ks)
    fit2 = sync.align_stream(obx, probe, ref_edges=sync.load_sync_edges(ks))
    assert fit2.clock == fit.clock


def test_run_ks4_saves_sync_and_survives_failure(tmp_path, monkeypatch):
    ks4 = pytest.importorskip("falknerephys.kilosort4")
    n, period = 6000, 600
    good = small_imec(tmp_path / "a", square_bits(n, period, bit=6))
    flat = write_imec(tmp_path / "b", subset="0:1", n_samples=50)  # no SY channel

    monkeypatch.setattr(ks4, "select_device", lambda *a, **k: "cpu")
    monkeypatch.setattr(ks4, "run_kilosort", lambda *a, **k: (None,) * 9)

    def fake_save(*a, results_dir, **k):
        import os
        os.makedirs(results_dir, exist_ok=True)
        return str(results_dir)
    monkeypatch.setattr(ks4, "save_to_phy", fake_save)

    with pytest.warns(UserWarning, match="no SY channel"):
        ks4.run_ks4([str(good), str(flat)])
    np.testing.assert_array_equal(sync.load_sync_edges(tmp_path / "a" / "run_g0_t0.imec0_kilosort4"),
                                  rising(n, period))
    assert sync.load_sync_edges(tmp_path / "b" / "run_g0_t0.imec0_kilosort4") is None
