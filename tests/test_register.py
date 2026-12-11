"""Registration helpers behind the GUI's Register tab (register.py, io.recording.find_histology)
and their API, on a synthetic stack and a synthetic brainreg output folder. brainreg itself is
not run here (minutes to hours); test_real_data.py checks a real run on the example, when present."""
import base64
import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from falknerephys import register
from falknerephys.io.recording import find_histology

ATLAS_SHAPE = (6, 8, 10)  # (AP, DV, LR) in the atlas's 'asr' orientation


def _fake_atlas(monkeypatch):
    """An 'asr' atlas whose annotation is two regions split halfway along LR."""
    ann = np.ones(ATLAS_SHAPE, np.uint32)
    ann[:, :, 5:] = 2
    monkeypatch.setattr(register, "_atlas", lambda name: SimpleNamespace(orientation="asr", annotation=ann, resolution=(25, 25, 25)))
    return ann


def _brainreg_dir(path, atlas="allen_mouse_25um"):
    """What brainreg leaves: both spaces' volumes, outlines in sample space, its json."""
    path.mkdir(parents=True)
    rng = np.random.default_rng(0)
    tifffile.imwrite(path / "downsampled_standard.tiff", rng.integers(0, 1000, ATLAS_SHAPE).astype(np.uint16))
    tifffile.imwrite(path / "downsampled.tiff", rng.integers(0, 1000, (5, 7, 9)).astype(np.uint16))
    bnd = np.zeros((5, 7, 9), np.uint8)
    bnd[:, 3, :] = 255
    tifffile.imwrite(path / "boundaries.tiff", bnd)
    (path / "brainreg.json").write_text(json.dumps({"atlas": atlas, "orientation": "sal"}))
    return path


def test_registration_dir_names_each_resolution():
    assert register.registration_dir("D:/x/stack.tiff").name == "brainreg"
    assert register.registration_dir("D:/x/stack.tiff", 0.5).name == "brainreg_ds50"
    assert register.registration_dir("D:/x/stack.tiff", 0.25).name == "brainreg_ds25"
    with pytest.raises(ValueError, match="Downsample"):
        register.registration_dir("D:/x/stack.tiff", 0.3)


def test_downsample_stack_averages_in_plane_and_keeps_z(tmp_path):
    src = np.arange(3 * 40 * 30, dtype=np.uint16).reshape(3, 40, 30)
    tifffile.imwrite(tmp_path / "s.tiff", src, imagej=True)
    scale = register.downsample_stack(tmp_path / "s.tiff", tmp_path / "d.tiff", 0.5)
    out = tifffile.imread(tmp_path / "d.tiff")
    assert out.shape == (3, 20, 15) and out.dtype == np.uint16 and scale == (0.5, 0.5)
    block_mean = src.reshape(3, 20, 2, 15, 2).mean(axis=(2, 4))
    assert np.abs(out.astype(float) - block_mean).max() <= 1  # area average, rounded
    assert not list(tmp_path.glob("*.partial*"))


def test_run_registration_downsamples_then_calls_brainreg_with_new_voxels(tmp_path, monkeypatch):
    stack = tmp_path / "rec" / "histo.tiff"
    stack.parent.mkdir()
    tifffile.imwrite(stack, np.ones((4, 41, 30), np.uint16), imagej=True)
    calls = []
    monkeypatch.setattr(register, "register_brain", lambda *a, **k: calls.append((a, k)))
    out = register.run_registration(stack, vox_dims=(10, 5.91, 5.91), downsample=0.25)
    assert out == stack.parent / "brainreg_ds25"
    (tiff_in, out_dir), kw = calls[0]
    assert tiff_in == str(out / "input_ds25.tiff") and out_dir == str(out)
    assert tifffile.imread(tiff_in).shape == (4, 10, 8)
    assert kw["vox_dims"] == pytest.approx([10, 5.91 * 41 / 10, 5.91 * 30 / 8])  # true scale, not 4x
    prov = json.loads((out / register.PROVENANCE_FILE).read_text())
    assert prov["downsample"] == 0.25 and prov["source_voxel_um"] == [10, 5.91, 5.91] and prov["atlas"] == "allen_mouse_25um"
    # full resolution: brainreg reads the stack itself
    register.run_registration(stack)
    assert calls[1][0] == (str(stack), str(stack.parent / "brainreg"))
    assert calls[1][1]["vox_dims"] == [10, 5.91, 5.91]


def test_find_histology_skips_registration_outputs_and_sortings(tmp_path):
    (tmp_path / "a.tiff").write_bytes(b"")
    (tmp_path / "histology").mkdir()
    (tmp_path / "histology" / "b.TIF").write_bytes(b"")
    for d in ("brainreg_ds50", "run_imec0_kilosort4"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "x.tiff").write_bytes(b"")
    (tmp_path / "run_imec0_kilosort4" / "spike_times.npy").write_bytes(b"")
    (tmp_path / "c.partial.tiff").write_bytes(b"")
    assert find_histology(tmp_path) == [tmp_path / "a.tiff", tmp_path / "histology" / "b.TIF"]
    assert find_histology(tmp_path, max_depth=0) == [tmp_path / "a.tiff"]


def test_registration_info_and_slices(tmp_path, monkeypatch):
    _fake_atlas(monkeypatch)
    assert register.registration_info(tmp_path / "none")["done"] is False
    d = _brainreg_dir(tmp_path / "brainreg")
    info = register.registration_info(d)
    assert info["done"] and info["shapes"] == {"atlas": list(ATLAS_SHAPE), "sample": [5, 7, 9]}
    assert info["planes"] == ["coronal", "horizontal", "sagittal"] and info["atlas"] == "allen_mouse_25um"

    s = register.registration_slice(d, "atlas", axis=0)  # middle coronal plane
    assert s["index"] == 3 and s["n"] == 6 and s["image"].shape == (8, 10)
    assert np.array_equal(s["image"], tifffile.imread(d / "downsampled_standard.tiff")[3])
    assert s["boundaries"][:, 4].all() and s["boundaries"].sum() == 8  # the region border, one pixel wide

    s = register.registration_slice(d, "sample", axis=2, index=1)
    assert s["image"].shape == (5, 7) and s["boundaries"][:, 3].all() and s["boundaries"].sum() == 5
    with pytest.raises(IndexError):
        register.registration_slice(d, "sample", axis=0, index=5)
    with pytest.raises(ValueError):
        register.registration_slice(d, "warped")
    lo, hi = register.intensity_range(d, "atlas", stride=1)
    assert 0 <= lo < hi <= 1000


# ----------------------------------------------------------------------------- API

@pytest.fixture
def client(tmp_path, monkeypatch):
    pytest.importorskip("fastapi", reason="headless install (no gui extra)")
    from fastapi.testclient import TestClient
    from falknerephys.gui.server import create_app
    _fake_atlas(monkeypatch)
    rec = tmp_path / "rec"
    rec.mkdir()
    tifffile.imwrite(rec / "histo.tiff", np.ones((4, 20, 16), np.uint16), imagej=True)
    _brainreg_dir(rec / "brainreg_ds50")
    return TestClient(create_app()), rec


def test_api_register_lists_stacks_and_their_registrations(client):
    c, rec = client
    info = c.get("/api/register", params={"path": str(rec)}).json()
    assert info["factors"] == [1.0, 0.5, 0.25] and info["vox_dims"] == [10, 5.91, 5.91]
    (s,) = info["stacks"]
    assert s["path"] == str(rec / "histo.tiff") and s["shape"] == [4, 20, 16]
    done = {r["downsample"]: r["done"] for r in s["registrations"]}
    assert done == {1.0: False, 0.5: True, 0.25: False}


def test_api_register_slice_is_8bit_with_outlines(client):
    c, rec = client
    out = str(rec / "brainreg_ds50")
    d = c.get("/api/register/slice", params={"out_dir": out, "space": "atlas", "axis": 1, "index": 2}).json()
    assert (d["rows"], d["cols"], d["n"], d["index"]) == (6, 10, 8, 2)
    img = np.frombuffer(base64.b64decode(d["image"]), np.uint8).reshape(6, 10)
    edge = np.frombuffer(base64.b64decode(d["boundaries"]), np.uint8).reshape(6, 10)
    assert img.max() == 255 and img.min() == 0  # scaled between the volume's display limits
    assert edge[:, 4].all() and edge.sum() == 6  # the LR region border, in a horizontal plane
    d = c.get("/api/register/slice", params={"out_dir": out, "space": "atlas", "axis": 2}).json()
    assert not np.frombuffer(base64.b64decode(d["boundaries"]), np.uint8).any()  # one region in a sagittal plane
    r = c.get("/api/register/slice", params={"out_dir": str(rec / "brainreg"), "axis": 0})
    assert r.status_code == 400 and "No finished registration" in r.json()["error"]


def test_api_register_scene_served_once_exported(client):
    c, rec = client
    out = rec / "brainreg_ds50"
    r = c.get("/api/register/scene", params={"out_dir": str(out)})
    assert r.status_code == 400 and "No 3D scene" in r.json()["error"]
    (out / register.SCENE_FILE).write_text("<!DOCTYPE html><title>scene</title>")
    r = c.get("/api/register/scene", params={"out_dir": str(out)})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html") and "scene" in r.text
