"""Where run_ks4 writes, and which binaries find_bins_no_ks still counts as unsorted.
Kilosort itself is faked; probes are tiny SpikeGLX-style files."""
import os

import numpy as np
import pytest

import falknerephys.kilosort4 as ks
from test_recording_io import write_probe, write_sorting


def test_out_dir_keeps_probe_index(tmp_path):
    b = tmp_path / "run_g0_t0.imec1.ap.bin"
    assert ks.ks4_out_dir(b) == str(tmp_path / "run_g0_t0.imec1_kilosort4")
    assert ks.ks4_out_dir(tmp_path / "custom.bin") == str(tmp_path / "custom_kilosort4")


def fake_kilosort(monkeypatch):
    """run_kilosort that just leaves a Phy marker in results_dir; returns the dirs it wrote."""
    written = []

    def run(settings, results_dir, **kw):
        os.makedirs(results_dir, exist_ok=True)
        np.save(os.path.join(results_dir, "spike_times.npy"), np.arange(3))
        written.append(results_dir)
        return [None] * 9

    monkeypatch.setattr(ks, "select_device", lambda *a, **k: "cpu")
    monkeypatch.setattr(ks, "load_probe", lambda p: {})
    monkeypatch.setattr(ks, "run_kilosort", run)
    monkeypatch.setattr(ks, "save_to_phy", lambda *a, results_dir, **k: str(results_dir))
    monkeypatch.setattr(ks, "save_sync_edges", lambda f, d: None)
    return written


def test_two_flat_probes_get_separate_sortings(tmp_path, monkeypatch):
    written = fake_kilosort(monkeypatch)
    b0, _ = write_probe(tmp_path, "run_g0_t0.imec0")
    b1, _ = write_probe(tmp_path, "run_g0_t0.imec1")
    ks.run_ks4([str(b0), str(b1)], npx_probe="custom.json")
    assert written == [str(tmp_path / "run_g0_t0.imec0_kilosort4"), str(tmp_path / "run_g0_t0.imec1_kilosort4")]
    assert ks.find_bins_no_ks([str(tmp_path)]) == []


def test_find_bins_no_ks_per_probe(tmp_path):
    b0, _ = write_probe(tmp_path, "run_g0_t0.imec0")
    b1, _ = write_probe(tmp_path, "run_g0_t0.imec1")
    assert ks.find_bins_no_ks([str(tmp_path)]) == [str(b0), str(b1)]
    write_sorting(tmp_path / "run_g0_t0.imec0_kilosort4")
    assert ks.find_bins_no_ks([str(tmp_path)]) == [str(b1)]  # imec0's sorting doesn't hide imec1


def test_old_shared_name_counts_for_the_probe_params_names(tmp_path):
    b0, _ = write_probe(tmp_path, "run_g0_t0.imec0")
    b1, _ = write_probe(tmp_path, "run_g0_t0.imec1")
    write_sorting(tmp_path / "run_g0_t0_kilosort4", dat_path=str(b1))  # last sort overwrote: imec1
    assert ks.find_bins_no_ks([str(tmp_path)]) == [str(b0)]


def test_old_shared_name_without_params_warns_and_resorts(tmp_path):
    b0, _ = write_probe(tmp_path, "run_g0_t0.imec0")
    b1, _ = write_probe(tmp_path, "run_g0_t0.imec1")
    write_sorting(tmp_path / "run_g0_t0_kilosort4")
    with pytest.warns(UserWarning, match="Can't tell which probe"):
        assert ks.find_bins_no_ks([str(tmp_path)]) == [str(b0), str(b1)]


def test_old_name_in_folder_per_probe_still_counts(tmp_path):
    probe_dir = tmp_path / "run_g0_imec0"
    write_probe(probe_dir, "run_g0_t0.imec0")
    write_sorting(probe_dir / "run_g0_t0_kilosort4")
    assert ks.find_bins_no_ks([str(tmp_path)]) == []


def test_crashed_sort_folder_is_not_a_sorting(tmp_path):
    b0, _ = write_probe(tmp_path, "run_g0_t0.imec0")
    (tmp_path / "run_g0_t0.imec0_kilosort4").mkdir()  # no spike_times.npy
    assert ks.find_bins_no_ks([str(tmp_path)]) == [str(b0)]


def test_run_ks4_takes_rate_channels_and_probe_from_meta(tmp_path, monkeypatch):
    seen = []
    fake_kilosort(monkeypatch)
    real_run = ks.run_kilosort
    monkeypatch.setattr(ks, "run_kilosort", lambda settings, probe, **kw: (seen.append((settings, probe)),
                                                                         real_run(settings, **kw))[1])
    b0, _ = write_probe(tmp_path, "run_g0_t0.imec0")
    ks.run_ks4([str(b0)])  # no npx_probe: no dialog, the probe comes from the .meta
    settings, probe = seen[0]
    assert settings["fs"] == 30000.12 and settings["n_chan_bin"] == 385
    assert probe["n_chan"] == 384 and (probe["kcoords"] == 0).all()


def test_run_ks4_checks_every_meta_before_sorting(tmp_path, monkeypatch):
    written = fake_kilosort(monkeypatch)
    b0, _ = write_probe(tmp_path / "a", "run_g0_t0.imec0")
    b1, m1 = write_probe(tmp_path / "b", "run_g0_t0.imec0")
    m1.unlink()
    with pytest.raises(FileNotFoundError, match="No .meta"):
        ks.run_ks4([str(b0), str(b1)])
    with pytest.raises(ValueError, match="nSavedChans"):
        ks.run_ks4([str(b0)], n_chans=384)
    assert written == []
