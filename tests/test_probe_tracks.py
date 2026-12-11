"""Automatic probe/shank segmentation (probe_tracks) on synthetic volumes with known tracks."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from falknerephys import probe_tracks as pt

VOX = 25.0
SHAPE = (140, 150, 120)       # AP, DV, ML voxels
SURFACE = 20                  # brain starts at this DV voxel
NP2 = pt.ProbeGeometry(np.array([[8, -217], [258, -217], [508, -217], [758, -217]], float),
                       contact_xy=np.array([[8, 0], [258, 15], [508, 720], [758, 1440]], float),
                       contact_shank=np.array([0, 1, 2, 3]), part_number="NP2013", thickness_um=24)
NP1 = pt.ProbeGeometry(np.array([[27, -175]], float), contact_xy=np.array([[27, 0], [27, 300]], float),
                       contact_shank=np.array([0, 0]), part_number="NP1000")


def brain():
    m = np.zeros(SHAPE, bool)
    m[:, SURFACE:, :] = True
    return m


def probe_paths(entry_um, direction, plane, n_shanks=4, pitch=250.0, length_um=2500.0, bend_um=0.0,
                tip_shift_um=None):
    """Shank paths (entry -> tip, µm). Shank k is pitch*k along ``plane``; posterior first by default."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    plane = np.asarray(plane, float)
    plane = plane - (plane @ d) * d
    plane /= np.linalg.norm(plane)
    normal = np.cross(d, plane)
    paths = []
    for k in range(n_shanks):
        L = length_um + (0 if tip_shift_um is None else tip_shift_um[k])
        s = np.linspace(0, L, int(L / 5) + 1)
        u = s / length_um
        off = bend_um * 4 * u * (1 - u)  # bows sideways, most in the middle
        p = (np.asarray(entry_um, float) + (k - (n_shanks - 1) / 2) * pitch * plane
             + np.outer(s, d) + np.outer(off, normal))
        paths.append(p)
    return paths


def render(paths, glow_at=None, seed=0):
    rng = np.random.default_rng(seed)
    vol = rng.normal(150, 20, SHAPE).astype(np.float32)
    tracks = np.zeros(SHAPE, np.float32)
    for p in paths:
        idx = np.round(p / VOX).astype(int)
        ok = np.all((idx >= 0) & (idx < np.array(SHAPE)), axis=1)
        tracks[tuple(idx[ok].T)] = 1.0
    tracks = ndi.gaussian_filter(tracks, 0.6)
    vol += 900 * tracks / tracks.max()
    if glow_at is not None:  # bright surface damage merging the shanks' tops
        g = np.zeros(SHAPE, np.float32)
        g[tuple(np.round(np.asarray(glow_at) / VOX).astype(int))] = 1
        g = ndi.gaussian_filter(g, (3, 2, 3))
        vol += 2500 * g / g.max()
    vol[:, :SURFACE, :] = rng.normal(100, 10, (SHAPE[0], SURFACE, SHAPE[2]))
    return vol


def dist_to_path(track_pts, path):
    return np.min(np.linalg.norm(track_pts[:, None] - path[None, ::4], axis=2), axis=1)


def check(track, paths, tol_um=60.0, tip_tol_um=100.0):
    for s, p in zip(track.shanks, paths):
        assert np.median(dist_to_path(s.points, p)) < tol_um / 2, s.shank
        assert np.percentile(dist_to_path(s.points, p), 95) < tol_um, s.shank
        assert np.linalg.norm(s.tip - p[-1]) < tip_tol_um, (s.shank, s.tip, p[-1])


# A probe tilted in AP (tip posterior), shanks spread in AP, shank 0 most posterior
ENTRY = np.array([55 * VOX, SURFACE * VOX + 25, 60 * VOX])
DIR = np.array([0.27, 1.0, 0.05])
PLANE_PA = np.array([-1.0, 0.0, 0.0])   # shank k toward anterior: shank 0 posterior


def test_np2_straight_tracks_tips_and_order():
    paths = probe_paths(ENTRY, DIR, PLANE_PA)
    tr = pt.segment_probes(render(paths), pt.ProbeSpec(NP2), VOX, brain_mask=brain())[0]
    check(tr, paths)
    assert [s.shank for s in tr.shanks] == [0, 1, 2, 3]
    assert np.all(np.diff(tr.tips[:, 0]) < 0)          # PostToAnt: AP falls from shank 0 to 3
    assert abs(tr.spacing_scale - 1) < 0.1
    assert not tr.warnings
    assert all(abs(s.entry[1] - SURFACE * VOX) < 60 for s in tr.shanks)


def test_shank_order_ant_to_post_flips():
    paths = probe_paths(ENTRY, DIR, PLANE_PA)
    tr = pt.segment_probes(render(paths), pt.ProbeSpec(NP2, shank_order="AntToPost"), VOX, brain_mask=brain())[0]
    check(tr, paths[::-1])
    assert np.all(np.diff(tr.tips[:, 0]) > 0)


def test_np1_single_shank():
    paths = probe_paths(ENTRY, DIR, PLANE_PA, n_shanks=1)
    tr = pt.segment_probes(render(paths), pt.ProbeSpec(NP1), VOX, brain_mask=brain())[0]
    assert len(tr.shanks) == 1
    check(tr, paths)


def test_bent_shanks_followed():
    paths = probe_paths(ENTRY, DIR, PLANE_PA, bend_um=150.0)
    tr = pt.segment_probes(render(paths), pt.ProbeSpec(NP2), VOX, brain_mask=brain())[0]
    check(tr, paths)
    assert all(s.max_bend_um > 60 for s in tr.shanks)


def test_warped_spacing():
    paths = probe_paths(ENTRY, DIR, PLANE_PA, pitch=210.0)
    tr = pt.segment_probes(render(paths), pt.ProbeSpec(NP2), VOX, brain_mask=brain())[0]
    check(tr, paths)
    assert 0.75 < tr.spacing_scale < 0.95


def test_surface_glow_ignored():
    paths = probe_paths(ENTRY, DIR, PLANE_PA)
    glow = ENTRY + np.array([0, 150, 0])
    tr = pt.segment_probes(render(paths, glow_at=glow), pt.ProbeSpec(NP2), VOX, brain_mask=brain())[0]
    check(tr, paths)


def test_staggered_signal_ends_warn():
    paths = probe_paths(ENTRY, DIR, PLANE_PA, tip_shift_um=[0, 0, -600, 0])
    tr = pt.segment_probes(render(paths), pt.ProbeSpec(NP2), VOX, brain_mask=brain())[0]
    check(tr, paths)
    assert any("signal ends" in w for w in tr.warnings)


def test_insertion_depth_sets_tips():
    paths = probe_paths(ENTRY, DIR, PLANE_PA)
    depth = 2000.0
    tr = pt.segment_probes(render(paths), pt.ProbeSpec(NP2, insertion_depth_um=depth), VOX, brain_mask=brain())[0]
    assert tr.tip_method == "insertion_depth"
    d = tr.direction
    for s in tr.shanks:
        assert np.linalg.norm(s.signal_tip - paths[s.shank][-1]) < 100
        assert s.tip @ d < s.signal_tip @ d - 300       # shallower than the signal's end
    t_entry = np.median([s.entry @ d for s in tr.shanks])
    assert np.allclose([s.tip @ d - t_entry for s in tr.shanks], depth, atol=60)


def test_two_probes():
    a = probe_paths(ENTRY + np.array([0, 0, -900]), DIR, PLANE_PA)
    b = probe_paths(ENTRY + np.array([10 * VOX, 0, 900]), DIR, PLANE_PA, n_shanks=1)
    vol = render(a + b)
    tracks = pt.segment_probes(vol, [pt.ProbeSpec(NP2, name="imec0"), pt.ProbeSpec(NP1, name="imec1")], VOX,
                               brain_mask=brain())
    assert [t.name for t in tracks] == ["imec0", "imec1"]   # matched left to right by ML
    check(tracks[0], a)
    check(tracks[1], b)
    # near_um hints swap the matching
    hinted = pt.segment_probes(vol, [pt.ProbeSpec(NP1, name="right", near_um=tuple(b[0][-1])),
                                     pt.ProbeSpec(NP2, name="left", near_um=tuple(a[1][-1]))], VOX, brain_mask=brain())
    check(hinted[0], b)
    check(hinted[1], a)


def test_channel_locations_and_files(tmp_path):
    paths = probe_paths(ENTRY, DIR, PLANE_PA)
    vol = render(paths)
    tr = pt.segment_probes(vol, pt.ProbeSpec(NP2), VOX, brain_mask=brain())[0]
    df = pt.channel_locations(tr, volume=vol)
    assert list(df.columns[:8]) == ["channel", "shank", "x_um", "y_um", "ap_um", "dv_um", "ml_um", "depth_um"]
    pos = df[["ap_um", "dv_um", "ml_um"]].to_numpy()
    for row, p in zip(df.itertuples(), pos):
        s = tr.shanks[row.shank]
        h = row.y_um - NP2.shank_tips[row.shank, 1]        # height above the tip, along the shank
        path = paths[row.shank]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[::-1], axis=0), axis=1))]
        expect = path[::-1][np.searchsorted(arc, h)]
        assert np.linalg.norm(p - expect) < 110, (row.channel, p, expect)
        assert abs(row.depth_um - (np.linalg.norm(np.diff(s.points, axis=0), axis=1).sum()
                                   + np.linalg.norm(s.tip - s.points[-1]) - h)) < 30
    assert (df["signal"] > 500).all()
    pt.save_tracks([tr], tmp_path)
    back = pt.load_tracks(tmp_path)[0]
    assert back.name == tr.name and np.allclose(back.tips, tr.tips, atol=0.01)
    assert np.allclose(back.direction, tr.direction)
    assert pt.write_channel_locations(df, tmp_path).is_file()
    with pytest.raises(ValueError, match="shanks"):
        pt.channel_locations(tr, geometry=NP1)


def test_tracks_from_legacy(tmp_path):
    chan = []
    for k in range(4):
        z = np.linspace(3000, 4000, 96)
        chan.append(np.c_[np.arange(96) + 96 * k, 5000 - 250 * k + 0.27 * z, z, np.full(96, 5500.0)])
    np.savez(tmp_path / "shank_locations.npz", chan_ccf=np.vstack(chan))
    tr = pt.tracks_from_legacy(tmp_path / "shank_locations.npz")
    assert len(tr.shanks) == 4 and tr.tip_method == "legacy"
    assert np.allclose(tr.shanks[1].tip, [5000 - 250 + 0.27 * 4000, 4000, 5500], atol=1)
    assert tr.direction[1] > 0.9


def test_no_signal_raises():
    vol = np.full(SHAPE, 100, np.float32)
    with pytest.raises(ValueError, match="No signal"):
        pt.segment_probes(vol, pt.ProbeSpec(NP2), VOX)


def test_bad_shank_order():
    with pytest.raises(ValueError, match="shank_order"):
        pt.ProbeSpec(NP2, shank_order="Sideways")


# ----------------------------------------------------------------------------- probe count

def test_detect_probes_counts_groups_and_shanks():
    a = probe_paths(ENTRY + np.array([0, 0, -900]), DIR, PLANE_PA)
    b = probe_paths(ENTRY + np.array([10 * VOX, 0, 900]), DIR, PLANE_PA, n_shanks=1)
    groups = pt.detect_probes(render(a + b), VOX, brain_mask=brain())
    assert len(groups) == 2
    assert [g["n_shanks_est"] for g in groups] == [4, 1]          # low ML first
    assert groups[0]["centre_um"][2] < groups[1]["centre_um"][2]
    assert np.linalg.norm(np.array(groups[1]["deepest_um"]) - b[0][-1]) < 100
    assert pt.detect_probes(np.full(SHAPE, 100, np.float32), VOX) == []


def test_probe_count_mismatch_stops():
    paths = probe_paths(ENTRY, DIR, PLANE_PA)
    with pytest.raises(ValueError, match="1 probe-like groups"):
        pt.segment_probes(render(paths), [pt.ProbeSpec(NP2, name="a"), pt.ProbeSpec(NP1, name="b")], VOX,
                          brain_mask=brain())


def test_single_probe_warns_about_a_second_group():
    a = probe_paths(ENTRY + np.array([0, 0, -900]), DIR, PLANE_PA)
    b = probe_paths(ENTRY + np.array([10 * VOX, 0, 900]), DIR, PLANE_PA)
    tr = pt.segment_probes(render(a + b), pt.ProbeSpec(NP2), VOX, brain_mask=brain())[0]
    assert any("probe-like groups" in w for w in tr.warnings)


# ----------------------------------------------------------------------------- manual mode

def _clicks(paths, rng, frac=0.15, noise=10.0):
    """A point near the top and the tip of each shank, as someone would click them."""
    pts, sh = [], []
    for k, p in enumerate(paths):
        pts += [p[int(frac * len(p))] + rng.normal(0, noise, 3), p[-1] + rng.normal(0, noise, 3)]
        sh += [k, k]
    return np.array(pts), sh


def test_manual_clicks_without_shanks_follow_shank_order():
    paths = probe_paths(ENTRY, DIR, PLANE_PA)
    clicks, _ = _clicks(paths, np.random.default_rng(0))
    perm = np.random.default_rng(1).permutation(len(clicks))  # click order doesn't matter
    tr = pt.fit_manual(clicks[perm], pt.ProbeSpec(NP2), brain_mask=brain())
    assert tr.tip_method == "clicks" and tr.settings["mode"] == "manual"
    check(tr, paths, tol_um=50, tip_tol_um=40)  # the track runs on up to the brain surface
    assert all(abs(s.entry[1] - SURFACE * VOX) < 60 for s in tr.shanks)   # entry from the brain mask
    rev = pt.fit_manual(clicks[perm], pt.ProbeSpec(NP2, shank_order="AntToPost"))
    assert np.all(np.diff(rev.tips[:, 0]) > 0)


def test_manual_clicks_with_shanks_and_tips():
    paths = probe_paths(ENTRY, DIR, PLANE_PA, bend_um=100.0)
    rng = np.random.default_rng(2)
    clicks, sh = [], []
    for k, p in enumerate(paths):  # five points along each bent shank
        for f in (0.1, 0.3, 0.5, 0.7, 1.0):
            clicks.append(p[int(f * (len(p) - 1))] + rng.normal(0, 8, 3))
            sh.append(k)
    tips = [i % 5 == 3 for i in range(len(clicks))]  # mark the 4th point of each shank as its tip
    tr = pt.fit_manual(clicks, pt.ProbeSpec(NP2), shanks=sh, tips=tips)
    for s, p in zip(tr.shanks, paths):
        assert np.median(dist_to_path(s.points, p)) < 25
        assert np.linalg.norm(s.tip - p[int(0.7 * (len(p) - 1))]) < 30
    with pytest.raises(ValueError, match="shank numbers"):
        pt.fit_manual(clicks, pt.ProbeSpec(NP2), shanks=[7] * len(clicks))


def test_manual_np1_two_clicks_and_signal_tip():
    paths = probe_paths(ENTRY, DIR, PLANE_PA, n_shanks=1)
    vol = render(paths)
    p = paths[0]
    clicks = [p[50], p[len(p) // 2]]            # never clicked the tip: let the signal give it
    tr = pt.fit_manual(clicks, pt.ProbeSpec(NP1), volume=vol, tip="signal", brain_mask=brain())
    assert np.linalg.norm(tr.shanks[0].tip - p[-1]) < 80
    with pytest.raises(ValueError, match="needs the volume"):
        pt.fit_manual(clicks, pt.ProbeSpec(NP1), tip="signal")


def test_manual_corrects_automatic_track():
    paths = probe_paths(ENTRY, DIR, PLANE_PA)
    auto = pt.segment_probes(render(paths), pt.ProbeSpec(NP2), VOX, brain_mask=brain())[0]
    new_tip = auto.shanks[2].tip + 300 * auto.direction
    tr = pt.fit_manual([new_tip], pt.ProbeSpec(NP2), tips=[True], base=auto, brain_mask=brain())  # shank found by nearness
    assert tr.settings["mode"] == "manual+auto"
    assert np.linalg.norm(tr.shanks[2].tip - new_tip) < 30
    for k in (0, 1, 3):
        assert np.linalg.norm(tr.shanks[k].tip - auto.shanks[k].tip) < 30
        assert np.median(dist_to_path(tr.shanks[k].points, paths[k])) < 30


def test_region_runs():
    import pandas as pd
    df = pd.DataFrame({"shank": [0, 0, 0, 0, 1], "y_um": [0, 15, 30, 45, 0], "depth_um": [400, 385, 370, 355, 400],
                       "region": ["CP", "CP", "LSr", "CP", "LSv"]})
    runs = pt.region_runs(df)
    assert [(r["shank"], r["region"], r["n"]) for r in runs] == [(0, "CP", 2), (0, "LSr", 1), (0, "CP", 1), (1, "LSv", 1)]
    assert runs[0]["depth_from_um"] == 400 and runs[0]["depth_to_um"] == 385


# ----------------------------------------------------------------------------- registration folder

@pytest.fixture
def regdir(tmp_path, monkeypatch):
    """A brainreg folder holding a rendered probe, a recording with that probe's .ap.meta and a sorting of it."""
    import json
    import tifffile
    from sglx_fixtures import write_imec
    paths = probe_paths(ENTRY, DIR, PLANE_PA)
    out = tmp_path / "brainreg"
    out.mkdir()
    tifffile.imwrite(out / "downsampled_standard.tiff", render(paths).astype(np.uint16))
    tifffile.imwrite(out / "boundaries.tiff", np.zeros(SHAPE, np.uint8))
    (out / "brainreg.json").write_text(json.dumps({"atlas": "allen_mouse_25um"}))
    probe_dir = tmp_path / "run_g0_imec0"
    probe_dir.mkdir()
    write_imec(probe_dir, probe="np2_4shank")
    meta = next(probe_dir.glob("*.ap.meta"))
    monkeypatch.setattr(pt, "brain_mask", lambda *a, **k: brain())

    class FakeAtlas:  # regions by depth: above DV 3000 µm "CTX", below "STR"
        def structure_from_coords(self, p, microns=True, as_acronym=True):
            return "CTX" if p[1] < 3000 else "STR"
    monkeypatch.setattr("brainglobe_atlasapi.BrainGlobeAtlas", lambda *a, **k: FakeAtlas())
    return out, meta, paths


def test_segment_registration_files_and_channel_tables(regdir):
    out, meta, paths = regdir
    assert pt.registration_atlas(out) == ("allen_mouse_25um", 25.0)
    assert pt.detect_registration(out)[0]["n_shanks_est"] == 4
    tr = pt.segment_registration(out, [str(meta)])[0]       # a path is enough
    assert tr.name == "imec0" and tr.meta_path == str(meta)
    assert (out / pt.TRACKS_FILE).is_file()
    # channel tables: no sorting yet -> in the registration folder
    t = pt.export_channel_tables(out)[0]
    assert t["path"].endswith("imec0_channel_locations.tsv") and t["n_channels"] == 384
    assert {r["region"] for r in t["regions"]} <= {"CTX", "STR"}
    # with a sorting of that probe, the table goes into its Phy folder
    ks = meta.parent / "run_g0_t0.imec0_kilosort4"
    ks.mkdir()
    np.save(ks / "spike_times.npy", np.zeros(1, np.int64))
    assert pt.sorting_for_meta(meta) == ks
    assert pt.export_channel_tables(out)[0]["path"] == str(ks / pt.CHANNELS_FILE)


def test_clicks_saved_fitted_and_overlaid(regdir):
    out, meta, paths = regdir
    assert np.allclose(pt.plane_point(1, 30, 50, 60, 25), [1250, 750, 1500])
    clicks, sh = _clicks(paths, np.random.default_rng(3), noise=0)
    for c, k in zip(clicks, sh):
        pt.add_click(out, "imec0", c, shank=k if k != 3 else None)
    assert len(pt.load_clicks(out)) == 8
    pt.add_click(out, "imec0", [1, 2, 3])
    assert len(pt.remove_click(out)) == 8
    spec = {"meta": str(meta), "shank_order": "PostToAnt", "insertion_depth_um": ""}
    tr = pt.segment_clicks(out, [spec])[0]
    assert tr.settings["mode"] == "manual"
    for s, p in zip(tr.shanks, paths):
        assert np.median(dist_to_path(s.points, p)) < 30
    # automatic, then clicks correcting it; both kept by probe name
    pt.segment_registration(out, [spec])
    pt.clear_clicks(out, "imec0")
    pt.add_click(out, "imec0", paths[1][-1] + 250 * pt.load_tracks(out)[0].direction, shank=1, tip=True)
    fixed = pt.segment_clicks(out, [spec], refine=True)[0]
    assert fixed.settings["mode"] == "manual+auto" and len(pt.load_tracks(out)) == 1
    # overlay on a coronal plane through shank 1's tip
    tip_vox = fixed.shanks[1].tip / VOX
    ov = pt.slice_overlay(out, 0, round(tip_vox[0]))
    s1 = ov["tracks"][0]["shanks"][1]
    assert s1["tip_near"] and np.allclose(s1["tip"], tip_vox[[1, 2]], atol=0.01)
    assert len(ov["clicks"]) == 1 and ov["clicks"][0]["tip"]
    with pytest.raises(ValueError, match="No clicks"):
        pt.segment_clicks(out, [dict(spec, name="imec9")])


# ----------------------------------------------------------------------------- the Register tab's API

def test_api_probe_tracks(regdir, monkeypatch):
    pytest.importorskip("fastapi", reason="headless install (no gui extra)")
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from falknerephys import register
    from falknerephys.gui.server import create_app
    out, meta, paths = regdir
    monkeypatch.setattr(register, "_atlas", lambda name: SimpleNamespace(
        orientation="asr", annotation=np.ones(SHAPE, np.uint32), resolution=(25, 25, 25)))
    c = TestClient(create_app())
    rec = str(out.parent)
    info = c.get("/api/register/tracks", params={"out_dir": str(out), "path": rec}).json()
    assert info["probes"] == [{"name": "imec0", "meta": str(meta), "part_number": "NP2010", "n_shanks": 4}]
    assert info["tracks"] == [] and info["clicks"] == [] and "PostToAnt" in info["shank_orders"]
    g = c.get("/api/register/detect", params={"out_dir": str(out)}).json()["groups"]
    assert len(g) == 1 and g[0]["n_shanks_est"] == 4
    # clicks: a pixel of a plane -> a 3D point; the top and the tip of each shank, in sagittal planes
    for k, p in enumerate(paths):
        for q in (p[60], p[-1]):
            v = q / VOX
            r = c.post("/api/register/clicks", json={"out_dir": str(out), "action": "add", "probe": "imec0", "axis": 2,
                                                     "index": v[2], "row": v[0], "col": v[1], "shank": k})
            assert r.status_code == 200, r.text
    assert len(r.json()["clicks"]) == 8 and np.allclose(r.json()["clicks"][-1]["point_um"], paths[3][-1], atol=0.01)
    assert len(c.post("/api/register/clicks", json={"out_dir": str(out), "action": "remove"}).json()["clicks"]) == 7
    assert c.post("/api/register/clicks", json={"out_dir": str(out), "action": "jump"}).status_code == 400
    probe = {"meta": str(meta), "name": "imec0", "shank_order": "PostToAnt", "insertion_depth_um": None}
    m = c.post("/api/register/manual", json={"out_dir": str(out), "probes": [probe]}).json()
    assert m["tracks"][0]["mode"] == "manual" and len(m["tracks"][0]["shanks"]) == 4
    # the slice overlay comes with atlas-space planes only
    d = c.get("/api/register/slice", params={"out_dir": str(out), "space": "atlas", "axis": 1, "index": 60}).json()
    assert len(d["overlay"]["tracks"][0]["shanks"]) == 4 and len(d["overlay"]["clicks"]) == 7
    # channel tables
    t = c.post("/api/register/channels", json={"out_dir": str(out)}).json()["tables"][0]
    assert t["probe"] == "imec0" and t["n_channels"] == 384 and t["regions"]
    info = c.get("/api/register/tracks", params={"out_dir": str(out)}).json()
    assert info["tracks"][0]["shanks"][0]["length_um"] > 1000
    # the automatic segmentation is a job
    from falknerephys.gui import tasks
    assert "segment" in tasks.TASKS


def test_cli_register_probes_finds_metas_and_writes_tables(regdir, monkeypatch):
    from falknerephys import register
    out, meta, paths = regdir
    stack = out.parent / "histo.tiff"
    stack.write_bytes(b"")
    monkeypatch.setattr(register, "run_registration", lambda tiff: out)       # brainreg already done
    viewed = []
    monkeypatch.setattr(register, "view_registration", lambda *a, **k: viewed.append(a))
    assert register.register_probes(stack) == out                            # .ap.meta found next to the stack
    assert pt.load_tracks(out)[0].name == "imec0"
    assert (out / f"imec0_{pt.CHANNELS_FILE}").is_file() and viewed
    with pytest.raises(ValueError, match="ap.meta"):
        register.register_probes(stack, ["chanmap.json"], view=False)
