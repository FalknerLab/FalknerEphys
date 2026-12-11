"""
Checks on a short real recording: the lab's example clip, ``example0`` (62 s, NP2013 4-shank on a
Quad-base headstage + OneBox, SpikeGLX output as written; sorted with Kilosort4 on 2026-12-10,
which the sorting tests need and skip without).

The clip is not in git (1.4 GB). Tests look for it at ``$FALKNEREPHYS_EXAMPLE_DATA``, else at
``D:\\ephys_demo_data\\example0`` (lab machine), and skip if it isn't there.

Expected values come from the clip's own ``.meta`` files, not from the code under test. This clip
was recorded with sync disabled (``syncSourceIdx=0``: the SY bit is constant), so it can't check
sync fitting; that still needs a clip with sync pulses.
"""
import os
import time
from pathlib import Path

import numpy as np
import pytest

DEFAULT = Path(r"D:\ephys_demo_data\example0")
ROOT = Path(os.environ.get("FALKNEREPHYS_EXAMPLE_DATA", DEFAULT))
pytestmark = pytest.mark.skipif(not (ROOT / "DAE012_Day24_test_g0_imec0").is_dir(),
                                reason=f"example clip not found at {ROOT} (set FALKNEREPHYS_EXAMPLE_DATA)")

AP = "imec0.ap"
OBX = "obx0"


@pytest.fixture(scope="module")
def streams():
    from falknerephys.io.spikeglx import find_streams
    return find_streams(ROOT)


def _sorting():
    from falknerephys.io.recording import find_sortings
    found = find_sortings(ROOT)
    if not found:
        pytest.skip("example clip not sorted")
    return found[0]


def test_discovery_finds_probe_and_onebox_and_maps_any_sorting_to_the_probe(streams):
    from falknerephys.io.recording import check_bin, find_sortings, probe_files_for_sorting
    assert set(streams) == {AP, OBX}
    ap, ob = streams[AP], streams[OBX]
    assert (ap.kind, ob.kind) == ("imec", "obx")
    assert check_bin(ap.bin_path) == (1862300, 385)  # fileSizeBytes / (2 * nSavedChans)
    for ks in find_sortings(ROOT):
        assert probe_files_for_sorting(ks) == (ap.bin_path, ap.meta_path)
    # Duration from the sample count agrees with SpikeGLX's fileTimeSecs.
    for s in (ap, ob):
        assert s.n_samples / s.fs == pytest.approx(float(s.meta["fileTimeSecs"]), abs=1e-3)


def test_gains_match_the_meta(streams):
    ap, ob = streams[AP], streams[OBX]
    # NP2013 on this headstage: imAiRangeMax 0.62 V, imMaxInt 2048, imChan0apGain 100.
    assert ap.units == "uV" and ap.fs == 30000.0
    assert ap.groups["ap"] == slice(0, 384) and ap.groups["sy"] == slice(384, 385)
    np.testing.assert_allclose(ap.conversion[:384], 0.62 / 2048 / 100 * 1e6)
    assert np.isnan(ap.conversion[384])  # SY is a digital word, not a voltage
    # OneBox: obAiRangeMax 5 V over int16, at the OneBox's own rate.
    assert ob.units == "V" and ob.fs == 30303.0
    assert ob.conversion[0] == pytest.approx(5 / 32768)


def test_probe_geometry_and_ks4_map(streams):
    from falknerephys.io.probe import channel_positions, ks4_probe
    pos, shanks = channel_positions(streams[AP].meta_path)
    assert pos.shape == (384, 2) and sorted(set(shanks)) == [0, 1, 2, 3]
    p = ks4_probe(streams[AP].meta_path)
    assert p["n_chan"] == 384 and len(p["chanMap"]) == 384
    assert sorted(set(p["kcoords"])) == [0, 1, 2, 3]


def test_no_sync_pulses_in_this_clip(streams):
    from falknerephys.io.sync import sync_edges
    assert streams[AP].meta["syncSourceIdx"] == "0"
    for s in streams.values():
        edges = sync_edges(s)
        assert edges is None or len(edges) == 0


def test_raw_views_for_the_gui(streams):
    from falknerephys import rawview
    ap, ob = streams[AP], streams[OBX]
    t = time.perf_counter()
    ts = rawview.filter_window(ap, 10.0, 11.0, channels=list(range(32)))
    elapsed = time.perf_counter() - t
    assert ts.data.shape == (30000, 32) and ts.t0 == pytest.approx(10.0)
    assert np.isfinite(ts.data).all()
    noise = np.median(np.abs(ts.data), axis=0) / 0.6745  # robust noise per channel, µV
    assert np.all((noise > 1) & (noise < 200)), noise
    assert elapsed < 10, f"1 s x 32 channels took {elapsed:.1f} s"
    lo, hi = rawview.minmax_columns(ts.data, 800)
    assert lo.shape == hi.shape == (800, 32) and np.all(lo <= hi)
    tt, lo, hi = rawview.envelope(ob, 0, n_bins=100)
    assert len(tt) == 100 and np.all(lo <= hi) and np.abs(hi).max() < 5


def test_gui_api_on_the_clip():
    pytest.importorskip("fastapi", reason="headless install (no gui extra)")
    from fastapi.testclient import TestClient
    from falknerephys.gui.server import create_app
    c = TestClient(create_app(default_path=ROOT))
    info = c.get("/api/recording", params={"path": str(ROOT)}).json()
    assert {s["name"] for s in info["streams"]} == {AP, OBX}
    assert info["probes"][AP]["n_shanks"] == 4
    tr = c.get("/api/traces", params={"path": str(ROOT), "stream": AP, "t_start": 30, "t_end": 30.5,
                                      "channels": ",".join(map(str, range(0, 64, 2))), "width": 500}).json()
    assert len(tr["lo"]) == 32 and len(tr["lo"][0]) == 500


def test_curation_metrics_and_views_on_the_sorting(streams):
    """Read-only: nothing is written into the sorting."""
    from falknerephys import curation
    from falknerephys.io.spikes import load_phy, read_labels
    ks = _sorting()
    before = {p.name: p.stat().st_mtime for p in ks.iterdir()}
    clock, duration, meta, ap_bin = curation.sorting_clock(ks)
    assert clock.fs == 30000.0 and duration == pytest.approx(float(streams[AP].meta["fileTimeSecs"]), abs=1e-3)
    m = curation.unit_metrics(ks, clock, duration)
    clusters = np.load(ks / "spike_clusters.npy")
    assert m["n_spikes"].sum() == len(clusters) and m["cluster_id"].tolist() == np.unique(clusters).tolist()
    assert (m["channel"] >= 0).all() and set(m["shank"].tolist()) <= {0, 1, 2, 3}
    assert np.nanmax(m["isi_viol"]) <= 1 and ((m["presence_ratio"] > 0) & (m["presence_ratio"] <= 1)).all()
    # load_phy's metadata (no cluster_info.tsv: from the templates) agrees with the table
    st = load_phy(str(ks), as_spiketrains=True)
    good = [c for c, lab in read_labels(ks).items() if lab == "good"]
    assert st.unit_ids == [str(c) for c in good]
    if not (ks / "cluster_info.tsv").exists():
        row = {c: i for i, c in enumerate(m["cluster_id"])}
        assert st.info["channel"].tolist() == [int(m["channel"][row[c]]) for c in good]
    # one unit's raw waveforms: the mean's trough is on its peak channel, at the spike time
    from falknerephys.io.spikeglx import Stream
    biggest = int(m["cluster_id"][np.nanargmax(m["amp"])])
    times, idx = curation.unit_spike_times(ks, biggest, clock)
    chans = curation.nearest_channels(ks, int(m["channel"][m["cluster_id"] == biggest][0]), 12)
    w, used = curation.raw_waveforms(Stream.open(meta), np.load(ks / "spike_times.npy")[idx],
                                     np.load(ks / "channel_map.npy")[chans], half_width=41)
    mean = w.mean(axis=0)
    assert len(used) > 0 and abs(int(np.argmin(mean.min(axis=0))) - 41) <= 3
    assert {p.name: p.stat().st_mtime for p in ks.iterdir()} == before


def test_histology_registration_of_the_example():
    """The example's light-sheet stack, registered with brainreg (from the Register tab or
    register.run_registration); read-only. Skips if no registration has finished."""
    from falknerephys import register
    from falknerephys.io.recording import find_histology
    stacks = find_histology(ROOT)
    assert [s.name for s in stacks] == ["DAE012_chan1.tiff"]
    assert register.stack_info(stacks[0])["shape"] == [642, 2560, 2160]
    done = [register.registration_info(register.registration_dir(stacks[0], f)) for f in register.DOWNSAMPLE_FACTORS]
    done = [r for r in done if r["done"]]
    if not done:
        pytest.skip("example stack not registered")
    r = done[0]
    assert r["atlas"] == "allen_mouse_25um" and r["planes"] == ["coronal", "horizontal", "sagittal"]
    assert r["shapes"]["atlas"] == [528, 320, 456]  # the 25 µm Allen atlas's shape
    for space in ("atlas", "sample"):
        s = register.registration_slice(r["out_dir"], space, axis=0)
        assert s["image"].any() and s["boundaries"].mean() > 0.01  # tissue, and region outlines across it


def test_probe_tracks_of_the_example():
    """Automatic shank segmentation of the example's registration (NP2013, 4 shanks), against
    what the stack shows: tracks tilted ~0.27 AP per DV, tips at DV voxels ~242-255, shank 0
    most posterior; and the old manual shank_locations.npz lines within ~150 µm. Read-only."""
    from falknerephys import probe_tracks as pt
    reg = ROOT / "brainreg"
    if not (reg / "boundaries.tiff").is_file():
        pytest.skip("example stack not registered at full resolution")
    before = {p.name: p.stat().st_mtime for p in reg.iterdir()}
    meta = next((ROOT / "DAE012_Day24_test_g0_imec0").glob("*.ap.meta"))
    spec = pt.ProbeSpec.from_meta(meta)
    assert np.allclose(spec.geometry.shank_tips, [[8, -217], [258, -217], [508, -217], [758, -217]])
    assert len(spec.geometry.contact_xy) == 384 and spec.geometry.thickness_um == 24
    tr = pt.segment_registration(reg, spec, save=False)[0]
    assert len(tr.shanks) == 4 and not tr.warnings
    assert 0.2 < tr.direction[0] / tr.direction[1] < 0.33
    tips_dv = tr.tips[:, 1] / 25
    assert np.all((tips_dv > 240) & (tips_dv < 258)), tips_dv
    assert np.all(np.diff(tr.tips[:, 0]) < 0)               # PostToAnt
    assert all(s.n_points > 100 for s in tr.shanks)
    df = pt.channel_locations(tr, atlas="allen_mouse_25um")
    assert len(df) == 384 and (df["region"] != "outside").all()
    if (reg / "shank_locations.npz").is_file():
        legacy = pt.tracks_from_legacy(reg / "shank_locations.npz")
        for a, b in zip(tr.shanks, legacy.shanks):
            assert np.median(np.min(np.linalg.norm(b.points[:, None] - a.points[None], axis=2), axis=1)) < 150
    # one probe, four tracks, before segmenting
    groups = pt.detect_registration(reg)
    assert len(groups) == 1 and groups[0]["n_shanks_est"] == 4
    # manual: a click near the top and at the tip of each shank gives the same tracks
    clicks = np.array([p for s in tr.shanks for p in (s.points[len(s.points) // 5], s.tip)])
    man = pt.fit_manual(clicks, spec, brain_mask=pt.brain_mask())
    for a, b in zip(man.shanks, tr.shanks):
        assert np.linalg.norm(a.tip - b.tip) < 30
        assert np.median(np.min(np.linalg.norm(a.points[:, None] - b.points[None], axis=2), axis=1)) < 120
    assert {p.name: p.stat().st_mtime for p in reg.iterdir()} == before
