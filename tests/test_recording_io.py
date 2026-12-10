"""File discovery rules from docs/features/recording-format.md (falknerephys.io.recording)."""
import numpy as np
import pytest

from falknerephys.io.recording import (check_bin, find_sorting, find_sortings, probe_files_for_sorting,
                                       read_meta)
from sglx_fixtures import write_imec

N_CHANS, N_SAMPLES = 385, 100


def write_probe(folder, stem, n_samples=N_SAMPLES, write_bin=True, size_bytes=None):
    """A SpikeGLX NP1 <stem>.ap.bin + .ap.meta pair (385 channels); returns (bin, meta)."""
    bin_path = write_imec(folder, stem=stem, n_samples=n_samples, fs=30000.12,
                          **({} if size_bytes is None else {"fileSizeBytes": size_bytes}))
    if not write_bin:
        bin_path.unlink()
    return bin_path, bin_path.with_suffix(".meta")


def write_sorting(folder, dat_path=None):
    folder.mkdir(parents=True)
    np.save(folder / "spike_times.npy", np.arange(5))
    if dat_path is not None:
        (folder / "params.py").write_text(f"dat_path = '{dat_path}'\nn_channels_dat = {N_CHANS}\n")
    return folder


def test_read_meta_strips_tilde(tmp_path):
    _, meta = write_probe(tmp_path, "run_g0_t0.imec0")
    md = read_meta(meta)
    assert md["imroTbl"].startswith("(0,384)(0 0 0 500 250 1)") and md["imSampRate"] == "30000.12"


def test_folder_per_probe_layout(tmp_path):
    probe_dir = tmp_path / "mouse1_g0" / "mouse1_g0_imec0"
    ap_bin, ap_meta = write_probe(probe_dir, "mouse1_g0_t0.imec0")
    ks = write_sorting(probe_dir / "mouse1_g0_t0_kilosort4")
    assert find_sorting(tmp_path / "mouse1_g0") == ks      # recording root
    assert find_sorting(ks) == ks                          # Phy folder itself
    assert probe_files_for_sorting(ks) == (ap_bin, ap_meta)


def test_any_run_name_and_legacy_kilosort4_subfolder(tmp_path):
    ap_bin, ap_meta = write_probe(tmp_path, "whatever_name_g3_t1.imec0")
    ks = write_sorting(tmp_path / "kilosort4")
    assert find_sorting(tmp_path) == ks
    assert probe_files_for_sorting(ks) == (ap_bin, ap_meta)


def test_sorted_only_recording(tmp_path):
    _, ap_meta = write_probe(tmp_path, "run_g0_t0.imec0", write_bin=False)
    ks = write_sorting(tmp_path / "run_g0_t0_kilosort4")
    assert probe_files_for_sorting(ks) == (None, ap_meta)


def test_no_meta_at_all(tmp_path):
    ks = write_sorting(tmp_path / "phy")
    assert probe_files_for_sorting(ks) == (None, None)


def test_two_probes_flat_picked_by_dat_path_or_name(tmp_path):
    write_probe(tmp_path, "run_g0_t0.imec0")
    b1, m1 = write_probe(tmp_path, "run_g0_t0.imec1")
    ks = write_sorting(tmp_path / "sorted_b", dat_path="D:/moved/elsewhere/run_g0_t0.imec1.ap.bin")
    assert probe_files_for_sorting(ks) == (b1, m1)
    ks_named = write_sorting(tmp_path / "run_g0_t0.imec1_kilosort4")
    assert probe_files_for_sorting(ks_named) == (b1, m1)


def test_two_probes_ambiguous_is_an_error(tmp_path):
    write_probe(tmp_path, "run_g0_t0.imec0")
    write_probe(tmp_path, "run_g0_t0.imec1")
    ks = write_sorting(tmp_path / "run_g0_t0_kilosort4")
    with pytest.raises(ValueError, match="imec0.ap.meta"):
        probe_files_for_sorting(ks)


def test_two_sortings_under_root_is_an_error(tmp_path):
    a = write_sorting(tmp_path / "p0" / "ks")
    b = write_sorting(tmp_path / "p1" / "ks")
    assert find_sortings(tmp_path) == [a, b]
    with pytest.raises(ValueError, match="2 sortings"):
        find_sorting(tmp_path)


def test_no_sorting_is_an_error(tmp_path):
    write_probe(tmp_path, "run_g0_t0.imec0")
    with pytest.raises(FileNotFoundError):
        find_sorting(tmp_path)


def test_orphan_bin_is_an_error(tmp_path):
    ap_bin, ap_meta = write_probe(tmp_path, "run_g0_t0.imec0")
    ap_meta.unlink()
    ks = write_sorting(tmp_path / "ks")
    with pytest.raises(ValueError, match="No .meta"):
        probe_files_for_sorting(ks)


def test_truncated_bin_is_an_error(tmp_path):
    ap_bin, _ = write_probe(tmp_path, "run_g0_t0.imec0", size_bytes=N_SAMPLES * N_CHANS * 2 + 770)
    with pytest.raises(ValueError, match="fileSizeBytes"):
        check_bin(ap_bin)
    ks = write_sorting(tmp_path / "ks")
    with pytest.raises(ValueError, match="fileSizeBytes"):
        probe_files_for_sorting(ks)


def test_check_bin_counts_samples(tmp_path):
    ap_bin, _ = write_probe(tmp_path, "run_g0_t0.imec0")
    assert check_bin(ap_bin) == (N_SAMPLES, N_CHANS)


def test_prep_raw_unitmatch_needs_raw_before_extracting(tmp_path):
    from falknerephys.spikesort import prep_raw_unitmatch
    ok = tmp_path / "day0"
    write_probe(ok, "day0_g0_t0.imec0")
    write_sorting(ok / "day0_g0_t0_kilosort4")
    sorted_only = tmp_path / "day1"
    write_probe(sorted_only, "day1_g0_t0.imec0", write_bin=False)
    write_sorting(sorted_only / "day1_g0_t0_kilosort4")
    with pytest.raises(FileNotFoundError, match="raw .ap.bin"):
        prep_raw_unitmatch([str(ok), str(sorted_only)])
    assert not (ok / "day0_g0_t0_kilosort4" / "RawWaveforms").exists()  # nothing written for day0
