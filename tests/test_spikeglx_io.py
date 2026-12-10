"""SpikeGLX streams (falknerephys.io.spikeglx) and probe geometry (falknerephys.io.probe)."""
import json

import numpy as np
import pytest

from falknerephys.io.spikeglx import Stream, find_streams
from sglx_fixtures import np1_imro, write_imec, write_nidq, write_obx

NP1_UV = 1e6 * 0.6 / 512 / 500        # 2.34375 uV per bit at gain 500
NP2_UV = 1e6 * 0.5 / 8192 / 80        # 0.762939... uV per bit


# ---------------------------------------------------------------------------- imec

def test_np1_ap_groups_and_gains(tmp_path):
    gains = np.full(384, 500)
    gains[5] = 1000
    s = Stream.open(write_imec(tmp_path, imroTbl=np1_imro(gains)))
    assert (s.kind, s.band, s.name, s.units) == ("imec", "ap", "imec0.ap", "uV")
    assert s.groups == {"ap": slice(0, 384), "lf": slice(384, 384), "sy": slice(384, 385)}
    assert s.conversion[0] == pytest.approx(NP1_UV)
    assert s.conversion[5] == pytest.approx(NP1_UV / 2)
    assert np.isnan(s.conversion[384])
    assert s.acq_channels[-1] == 768  # SY's acquisition index


def test_np1_saved_subset_uses_acquisition_index_for_gain(tmp_path):
    """Gains follow the channel's acquisition index, not its file column (neo gets this wrong)."""
    gains = np.full(384, 500)
    gains[[4, 5]] = [50, 3000]
    s = Stream.open(write_imec(tmp_path, subset="4:5,768", imroTbl=np1_imro(gains)))
    assert s.groups == {"ap": slice(0, 2), "lf": slice(2, 2), "sy": slice(2, 3)}
    np.testing.assert_allclose(s.conversion[:2], [1e6 * 0.6 / 512 / 50, 1e6 * 0.6 / 512 / 3000])


def test_np1_lf_band(tmp_path):
    s = Stream.open(write_imec(tmp_path, band="lf", fs=2500.0))
    assert (s.band, s.name) == ("lf", "imec0.lf")
    assert s.groups["lf"] == slice(0, 384)
    assert s.conversion[0] == pytest.approx(1e6 * 0.6 / 512 / 250)


def test_np2_gain_from_meta_or_probe_table(tmp_path):
    s = Stream.open(write_imec(tmp_path / "a", probe="np2_4shank"))
    assert s.conversion[0] == pytest.approx(NP2_UV)  # no imChan0apGain: NP2010's fixed gain 80
    s = Stream.open(write_imec(tmp_path / "b", probe="np2_4shank", imChan0apGain=100))
    assert s.conversion[0] == pytest.approx(1e6 * 0.5 / 8192 / 100)


def test_unknown_probe_gain_is_an_error(tmp_path):
    s = Stream.open(write_imec(tmp_path, probe="np2_4shank", imDatPrb_type=9999, imDatPrb_pn="NPX9"))
    with pytest.raises(ValueError, match="no single gain"):
        s.conversion


def test_ap_values_in_microvolts(tmp_path):
    data = np.zeros((10, 385), np.int16)
    data[:, 0] = 100
    s = Stream.open(write_imec(tmp_path, data=data))
    ts = s.analog(0)
    np.testing.assert_allclose(ts.data, 100 * NP1_UV)
    assert ts.units == "uV" and ts.clock.fs == 30000.0


# ---------------------------------------------------------------------------- DAQs

def test_onebox_volts_not_doubled(tmp_path):
    """V = int16 * obAiRangeMax / obMaxInt (the old reader used the full range: 2x too large)."""
    xa = np.array([[16384, -32768]] * 20, np.int16)
    s = Stream.open(write_obx(tmp_path, xa=xa))
    assert (s.kind, s.name, s.units) == ("obx", "obx0", "V")
    assert s.groups == {"xa": slice(0, 2), "xd": slice(2, 3), "sy": slice(3, 4)}
    ts = s.analog("xa")
    np.testing.assert_allclose(ts.data[0], [2.5, -5.0])
    assert ts.channels == [0, 1]


def test_nidq_gains_per_group(tmp_path):
    s = Stream.open(write_nidq(tmp_path, mn=np.full((10, 1), 1000), xa=np.full((10, 1), 1000)))
    assert s.name == "nidq"
    i2v = 5 / 32768
    np.testing.assert_allclose(s.conversion[:2], [i2v / 200, i2v])
    assert np.isnan(s.conversion[2])
    with pytest.raises(ValueError, match="digital"):
        s.analog(2)


def test_analog_window_keeps_time(tmp_path):
    xa = np.arange(1000, dtype=np.int16)[:, None]
    s = Stream.open(write_obx(tmp_path, xa=xa, fs=1000.0))
    ts = s.analog(0, t_start=0.1, t_end=0.2)
    assert ts.data.shape == (100,)
    assert ts.clock.t0 == pytest.approx(0.1)
    assert ts.data[0] == pytest.approx(100 * 5 / 32768)


def test_digital_word(tmp_path):
    xd = np.array([0, 1, 3, -1], np.int16)
    s = Stream.open(write_obx(tmp_path, xa=np.zeros((4, 1), np.int16), xd=xd))
    np.testing.assert_array_equal(s.digital(0), [0, 1, 3, 65535])


# ---------------------------------------------------------------------------- checks

def test_sorted_only_stream_has_metadata_but_no_data(tmp_path):
    b = write_imec(tmp_path)
    b.unlink()
    s = Stream.open(b.with_suffix(".meta"))
    assert s.bin_path is None and s.conversion[0] == pytest.approx(NP1_UV)
    with pytest.raises(FileNotFoundError):
        s.data()


def test_missing_key_and_bad_counts_are_errors(tmp_path):
    b = write_imec(tmp_path / "a", imAiRangeMax=None)
    with pytest.raises(ValueError, match="imAiRangeMax"):
        Stream.open(b)
    b = write_imec(tmp_path / "b", snsApLfSy="384,0,0")
    with pytest.raises(ValueError, match="nSavedChans"):
        Stream.open(b)


def test_truncated_bin_is_an_error(tmp_path):
    b = write_imec(tmp_path)
    with open(b, "r+b") as f:
        f.truncate(b.stat().st_size - 770)
    with pytest.raises(ValueError, match="fileSizeBytes"):
        Stream.open(b)


def test_find_streams(tmp_path):
    write_imec(tmp_path / "run_g0_imec0")
    write_obx(tmp_path)
    write_nidq(tmp_path)
    assert sorted(find_streams(tmp_path)) == ["imec0.ap", "nidq", "obx0"]
    write_imec(tmp_path / "run_g1_imec0", stem="run_g1_t0.imec0")
    with pytest.raises(ValueError, match="one gate"):
        find_streams(tmp_path)


# ---------------------------------------------------------------------------- probe geometry

def test_np1_geometry(tmp_path):
    from falknerephys.io.probe import channel_positions, ks4_probe
    meta = write_imec(tmp_path).with_suffix(".meta")
    xy, shank = channel_positions(meta)
    assert xy.shape == (384, 2) and (shank == 0).all()
    assert np.all(np.diff(xy[::2, 1]) > 0)  # bank 0 goes up the shank two sites per row
    p = ks4_probe(meta)
    assert p["n_chan"] == 384 and (p["chanMap"] == np.arange(384)).all()


def test_np2_4shank_geometry_and_kilosort_json(tmp_path):
    from falknerephys.io.probe import ks4_probe, write_probe_json
    meta = write_imec(tmp_path, probe="np2_4shank").with_suffix(".meta")
    p = ks4_probe(meta)
    np.testing.assert_array_equal(p["kcoords"], np.repeat(np.arange(4), 96))
    assert len(np.unique(p["xc"][p["kcoords"] == 3])) == 2  # two columns per shank
    assert p["xc"][p["kcoords"] == 3].min() > p["xc"][p["kcoords"] == 0].max()
    out = write_probe_json(meta)
    kilosort_io = pytest.importorskip("kilosort.io")
    loaded = kilosort_io.load_probe(out)
    np.testing.assert_allclose(loaded["yc"], p["yc"])
    assert json.loads(out.read_text())["n_chan"] == 384


def test_partial_save_geometry_matches_saved_channels(tmp_path):
    from falknerephys.io.probe import ks4_probe
    meta = write_imec(tmp_path, subset="0:9,768").with_suffix(".meta")
    assert ks4_probe(meta)["n_chan"] == 10
