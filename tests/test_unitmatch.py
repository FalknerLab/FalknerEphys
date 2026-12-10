"""
Regression tests for the vendored UnitMatch (falknerephys/vendor/unitmatch/VENDORED.md).

(a) Synthetic recovery on an NP2.0 four-shank probe with a different drift per shank.
(c) DeepUnitMatch weights: hash-pinned download and a fixed CPU float64 encoding.
(b) The golden test on real lab data is not here yet; see VENDORED.md.
"""
import json
import os

import numpy as np
import pytest

from falknerephys import unitmatch as um
import falknerephys.vendor.unitmatch as vum

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")

# ----------------------------------------------------------------------------- synthetic data

SHANK_PITCH = 250.0
SHANK_DRIFT_UM = (0.0, 15.0, 30.0, 45.0)  # rigid y shift of session 2, per shank
UNITS_PER_SHANK = 30
SPIKE_WIDTH, PEAK = 82, 20  # as unitmatch.prep_raw_unitmatch extracts (20 samples before the peak)


def np2_four_shank_positions():
    """NP2.0 4-shank layout, 384 channels: 2 columns (x 0/32 um) x 48 rows (15 um) per shank."""
    pos = []
    for shank in range(4):
        for row in range(48):
            for col in range(2):
                pos.append((shank * SHANK_PITCH + col * 32.0, row * 15.0))
    return np.array(pos)


def make_unit(rng):
    """Random but distinctive unit: temporal template, spatial decay length, amplitude."""
    t = np.arange(SPIKE_WIDTH) - PEAK
    w1, w2 = rng.uniform(1.0, 2.5), rng.uniform(3.0, 9.0)
    lag, rep = rng.uniform(4.0, 14.0), rng.uniform(0.15, 0.6)
    temporal = -np.exp(-0.5 * (t / w1) ** 2) + rep * np.exp(-0.5 * ((t - lag) / w2) ** 2)
    if rng.random() < 0.3:  # some units with an early positive bump
        temporal += rng.uniform(0.1, 0.3) * np.exp(-0.5 * ((t + 4) / 1.5) ** 2)
    return {"temporal": temporal / np.abs(temporal).max(), "decay": rng.uniform(18.0, 45.0),
            "amp": rng.uniform(60.0, 220.0)}


def render(unit, xy, pos, rng, amp_scale=1.0, noise=1.5):
    """(spike_width, n_channels, 2) average waveforms (two CV halves) for a unit at xy."""
    d = np.linalg.norm(pos - xy, axis=1)
    spatial = unit["amp"] * amp_scale * np.exp(-d / unit["decay"])
    wave = unit["temporal"][:, None] * spatial[None, :]
    return np.stack([wave + rng.normal(0, noise, wave.shape) for _ in range(2)], axis=-1)


def write_session(fold, waves, cluster_ids, pos):
    ks = os.path.join(fold, "kilosort4")
    os.makedirs(os.path.join(ks, "RawWaveforms"))
    np.save(os.path.join(ks, "channel_positions.npy"), pos)
    np.save(os.path.join(ks, "spike_times.npy"), np.arange(10, dtype=np.uint64))  # marks a Phy folder
    for cid, w in zip(cluster_ids, waves):
        np.save(os.path.join(ks, "RawWaveforms", f"Unit{cid}_RawSpikes.npy"), w)
    with open(os.path.join(ks, "cluster_group.tsv"), "w") as f:
        f.write("cluster_id\tgroup\n")
        for cid in cluster_ids:
            f.write(f"{cid}\tgood\n")


@pytest.fixture(scope="module")
def synthetic_result(tmp_path_factory):
    rng = np.random.default_rng(7)
    pos = np2_four_shank_positions()
    root = tmp_path_factory.mktemp("um_synth")
    f0, f1 = str(root / "day0"), str(root / "day1")

    units, xy, shank_of = [], [], []
    for shank in range(4):
        for _ in range(UNITS_PER_SHANK):
            units.append(make_unit(rng))
            xy.append((shank * SHANK_PITCH + rng.uniform(4, 28), rng.uniform(60, 600)))
            shank_of.append(shank)
    xy, shank_of = np.array(xy), np.array(shank_of)
    n = len(units)

    # session 2: drop ~10% of units, add ~10% new ones, per-shank drift, amplitude change
    keep = rng.random(n) > 0.1
    s0_ids = np.arange(n)
    s1_src = np.flatnonzero(keep)
    new_units = [make_unit(rng) for _ in range(n // 10)]
    new_xy = [(s * SHANK_PITCH + rng.uniform(4, 28), rng.uniform(60, 600)) for s in rng.integers(0, 4, n // 10)]

    waves0 = [render(u, p, pos, rng) for u, p in zip(units, xy)]
    waves1, truth1 = [], []
    for i in s1_src:
        shifted = xy[i] + (0.0, SHANK_DRIFT_UM[shank_of[i]])
        waves1.append(render(units[i], shifted, pos, rng, amp_scale=rng.uniform(0.9, 1.1)))
        truth1.append(i)
    for u, p in zip(new_units, new_xy):
        waves1.append(render(u, np.array(p), pos, rng))
        truth1.append(-1)
    order = rng.permutation(len(waves1))
    waves1 = [waves1[k] for k in order]
    truth1 = np.array(truth1)[order]
    s1_ids = np.arange(len(waves1)) + 1000

    write_session(f0, waves0, s0_ids, pos)
    write_session(f1, waves1, s1_ids, pos)

    res = um.match_sessions([f0, f1], use_dum=False, thresh=0.5, param={"remove_over_merges": False})
    return res, truth1, s0_ids, s1_ids


def test_synthetic_finds_four_shanks(synthetic_result):
    res, *_ = synthetic_result
    assert res["param"]["no_shanks"] == 4


def test_synthetic_recovers_drift_per_shank(synthetic_result):
    res, *_ = synthetic_result
    drift = res["param"]["drift_per_shank"][0]
    assert drift is not None and drift.shape == (4, 3), "per-shank drift correction did not run"
    # drift is the shift added to session 2 (reference minus moved), so it is minus the applied shift
    np.testing.assert_allclose(-drift[:, 2], SHANK_DRIFT_UM, atol=5.0)


def test_synthetic_match_recall_and_false_positives(synthetic_result):
    res, truth1, s0_ids, s1_ids = synthetic_result
    i0, i1, _, _ = um.between_session_matches(res, 0, 1)
    found = set(zip(i0.tolist(), i1.tolist()))
    true = {(int(src), j) for j, src in enumerate(truth1) if src >= 0}
    recall = len(found & true) / len(true)
    n_pairs = len(s0_ids) * len(s1_ids) - len(true)
    fp_rate = len(found - true) / n_pairs
    assert recall >= 0.9, f"recall {recall:.3f}"
    assert fp_rate < 0.001, f"false-positive rate {fp_rate:.5f} ({len(found - true)} pairs)"


def test_outputs_and_provenance(synthetic_result):
    res, *_ = synthetic_result
    out = res["out_dir"]
    prov = json.load(open(os.path.join(out, um.PROVENANCE_FILE)))
    assert prov["code"]["unitmatch_commit"] == vum.UPSTREAM_COMMIT
    assert prov["code"]["patch_set"] == vum.PATCH_SET
    assert prov["code"]["patches"] == vum.patches() and len(prov["code"]["patches"]) >= 1
    assert prov["computed"]["no_shanks"] == 4
    assert len(prov["inputs"]) == 2 and prov["inputs"][0]["unit_label_sha256"]
    prob = np.load(os.path.join(out, "match_prob.npy"))
    assert prob.shape == res["prob"].shape
    rows = open(os.path.join(out, "unit_ids.csv")).read().strip().splitlines()
    assert len(rows) == 1 + prob.shape[0]


# ----------------------------------------------------------------------------- vendoring

def test_vendored_tree_matches_pristine_manifest():
    """Every file listed in PRISTINE.sha256 is present; no stray upstream packages on the path."""
    root = os.path.dirname(vum.__file__)
    listed = [l.split("  ", 1)[1] for l in open(os.path.join(root, "PRISTINE.sha256")).read().splitlines()
              if l and not l.startswith("#")]
    missing = [p for p in listed if not os.path.isfile(os.path.join(root, p))]
    assert not missing
    import importlib.util
    for name in ("UnitMatchPy", "DeepUnitMatch"):
        assert importlib.util.find_spec(name) is None, f"a separate {name} is importable; remove it"


def test_package_import_does_not_load_gui():
    import subprocess
    import sys
    code = "import sys, falknerephys.vendor.unitmatch.UnitMatchPy; print('tkinter' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# ----------------------------------------------------------------------------- DeepUnitMatch

def _model_or_skip(name):
    from falknerephys.vendor.unitmatch import weights
    try:
        return weights.load_model(name)
    except OSError as e:  # offline and not cached
        pytest.skip(f"DeepUnitMatch weights unavailable: {e}")


@pytest.mark.parametrize("name", ["2026-07", "pre-july-2026"])
def test_deepunitmatch_encoding_is_stable(name):
    torch = pytest.importorskip("torch")
    model = _model_or_skip(name)
    x = torch.from_numpy(np.random.default_rng(0).normal(size=(4, 60, 30)))  # float64, (batch, time, channel)
    with torch.no_grad():
        out = model(x).numpy()
    ref = np.load(os.path.join(FIXTURES, f"dum_encoding_{name}.npy"))
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-10)


def test_weights_hash_is_checked(tmp_path, monkeypatch):
    from falknerephys.vendor.unitmatch import weights
    monkeypatch.setenv("FALKNEREPHYS_CACHE", str(tmp_path))
    spec = weights.MODELS[weights.DEFAULT_MODEL]
    bad = weights.cache_dir() / f"deepunitmatch_{weights.DEFAULT_MODEL}_{spec['sha256'][:12]}.pt"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not the model")
    with pytest.raises(RuntimeError, match="SHA-256"):
        weights.model_path(download=False)
