"""
Cross-session unit matching with the vendored UnitMatch / DeepUnitMatch (see
falknerephys/vendor/unitmatch/VENDORED.md).

Every run writes, into ``out_dir``:

- ``unitmatch_provenance.json``: code versions, input hashes, parameters and computed
  values (shank geometry, threshold, drift per shank) needed to reproduce or audit the run
- ``match_prob.npy``: the (n_units, n_units) match probability matrix
- ``unit_ids.csv``: one row per unit with session, cluster id and the liberal /
  intermediate / conservative UnitMatch IDs

UIDs from different vendored versions or patch sets are not comparable: don't change the
vendored version in the middle of a longitudinal cohort.
"""
import datetime
import hashlib
import json
import os
import platform
import subprocess
import warnings
from pathlib import Path

import numpy as np

from falknerephys.io.recording import find_sorting, probe_files_for_sorting, read_meta
import falknerephys.vendor.unitmatch as vum
import falknerephys.vendor.unitmatch.UnitMatchPy.assign_unique_id as aid
import falknerephys.vendor.unitmatch.UnitMatchPy.bayes_functions as bf
import falknerephys.vendor.unitmatch.UnitMatchPy.default_params as default_params
import falknerephys.vendor.unitmatch.UnitMatchPy.overlord as ov
import falknerephys.vendor.unitmatch.UnitMatchPy.utils as util

PROVENANCE_FILE = "unitmatch_provenance.json"
EXTRACTION_FILE = "extraction_params.json"  # written into RawWaveforms/ by spikesort.prep_raw_unitmatch


# --------------------------------------------------------------------------------------- setup

def probe_geometry(channel_pos, param):
    """
    Shank count and spacing, checked across every session.

    Raises if sessions disagree on the shank layout (e.g. an IMRO change between days); warns
    if channel positions differ but the shank layout matches.
    """
    per_session = []
    for cp in channel_pos:
        p = util.get_probe_geometry(cp, dict(param))
        per_session.append((p["no_shanks"], float(p["shank_dist"])))
    if len(set(per_session)) > 1:
        raise ValueError(f"Sessions have different shank layouts (no_shanks, shank_dist): {per_session}. "
                         "Check the IMRO tables before matching.")
    if any(cp.shape != channel_pos[0].shape or not np.array_equal(cp, channel_pos[0]) for cp in channel_pos[1:]):
        warnings.warn("Channel positions differ between sessions (same shank layout); "
                      "units recorded on channels absent from another session cannot match.")
    return util.get_probe_geometry(channel_pos[0], param)


def load_sessions(folds, only_good=True, use_bombcell=False, param=None):
    """
    Load RawWaveforms and good units for each session. Each fold is a Phy folder, or a recording
    folder holding exactly one (``io.recording.find_sorting``).

    Returns (waveform, channel_pos, session_id, session_switch, within_session, good_units,
    param, unit_label_paths).
    """
    param = dict(param or {})
    # Waveforms come from spikesort.prep_raw_unitmatch: 82 samples with 20 before the KS4 peak.
    param.setdefault("waveidx", np.arange(9, 32).astype(int))
    param.setdefault("peak_loc", 21)
    param = default_params.get_default_param(param=param)
    param["waveidx"] = np.asarray(param["waveidx"]).astype(int)

    ks_dirs = [str(find_sorting(f)) for f in folds]
    param["KS_dirs"] = ks_dirs
    wave_paths, unit_label_paths, channel_pos = util.paths_from_KS(ks_dirs)
    if not use_bombcell:
        unit_label_paths = [os.path.join(d, "cluster_group.tsv") for d in ks_dirs]

    param = probe_geometry(channel_pos, param)
    waveform, session_id, session_switch, within_session, good_units, param = util.load_good_waveforms(
        wave_paths, unit_label_paths, param, good_units_only=only_good)
    param["good_units"] = good_units

    finite = np.isfinite(waveform).all(axis=(1, 2, 3))
    if not finite.all():
        print(f"Leaving out {np.sum(~finite)} units with non-finite waveforms")
        waveform, session_id, session_switch, within_session, good_units, param = util.filter_units_by_index(
            waveform, session_id, session_switch, good_units, np.flatnonzero(finite), param)
    return waveform, channel_pos, session_id, session_switch, within_session, good_units, param, unit_label_paths


# --------------------------------------------------------------------------------------- matching

def match_sessions(folds, out_dir=None, use_dum=True, model=None, thresh=None, only_good=True,
                   use_bombcell=False, device="cpu", tmp_dir=None, param=None):
    """
    Match units across sessions and write provenance, probabilities and UIDs to ``out_dir``.

    Parameters
    ----------
    folds : list of str
        Sessions in chronological order: each a Phy folder holding ``RawWaveforms/`` (from
        ``spikesort.prep_raw_unitmatch``), or a recording folder holding exactly one Phy folder.
    out_dir : str, optional
        Where to write results. Default ``<folds[0]>/unitmatch``.
    use_dum : bool
        Score with DeepUnitMatch similarity + centroid distance (upstream's DUM pipeline) instead
        of the classic UnitMatch scores.
    model : str, optional
        DeepUnitMatch weights, a key of ``falknerephys.vendor.unitmatch.weights.MODELS``
        (default ``weights.DEFAULT_MODEL``). Use ``"pre-july-2026"`` to reproduce earlier runs.
    thresh : float, optional
        Match probability threshold. Default 0.5 (upstream's recommendation).

    Returns
    -------
    dict
        ``prob`` (n_units, n_units), ``matches`` (bool, same shape), ``session_id``,
        ``good_units``, ``uids`` (liberal, intermediate, conservative), ``waveform``,
        ``param``, ``out_dir``.
    """
    folds = [str(f) for f in folds]
    thresh = 0.5 if thresh is None else thresh
    out_dir = Path(out_dir) if out_dir is not None else Path(folds[0]) / "unitmatch"
    out_dir.mkdir(parents=True, exist_ok=True)

    param = dict(param or {})
    param["match_threshold"] = thresh
    waveform, channel_pos, session_id, session_switch, within_session, good_units, param, label_paths = \
        load_sessions(folds, only_good=only_good, use_bombcell=use_bombcell, param=param)

    model_info = None
    extra = {}
    if use_dum:
        from falknerephys.vendor.unitmatch import weights
        from falknerephys.vendor.unitmatch.DeepUnitMatch.testing import test
        from falknerephys.vendor.unitmatch.DeepUnitMatch.utils import param_fun

        model = weights.DEFAULT_MODEL if model is None else model
        tmp_dir = tmp_dir or os.path.join(out_dir, "TMP")  # cleared by upstream between runs
        unit_ids = np.concatenate(param["good_units"]).squeeze()
        _, _, kept_idx = param_fun.get_snippets(waveform, channel_pos, session_id, save_path=tmp_dir,
                                                unit_ids=unit_ids, param=param)
        if len(kept_idx) < len(waveform):
            waveform, session_id, session_switch, within_session, good_units, param = util.filter_units_by_index(
                waveform, session_id, session_switch, good_units, kept_idx, param)

        if device != "cpu":
            import torch
            torch.use_deterministic_algorithms(True)
        net = weights.load_model(model, device=device)
        sim_matrix = test.inference(net, os.path.join(tmp_dir, "processed_waveforms"))
        param["score_weights"] = dict(test.DUM_SCORE_WEIGHTS)
        extra = {"to_use": test.DUM_SCORES, "extra_scores": {"similarity": test.dnn_similarity_score(sim_matrix)}}
        model_info = {"name": model, **weights.MODELS[model]}

    clus_info = {"good_units": param["good_units"], "session_switch": session_switch, "session_id": session_id,
                 "original_ids": np.concatenate(param["good_units"])}
    props = ov.extract_parameters(waveform, channel_pos, clus_info, param)
    total_score, candidate_pairs, scores_to_include, predictors = ov.extract_metric_scores(
        props, session_switch, within_session, param, niter=2, **extra)

    prior_match = 1 - (param["n_expected_matches"] / param["n_units"] ** 2)
    priors = np.array((prior_match, 1 - prior_match))
    labels = candidate_pairs.astype(int)
    cond = np.unique(labels)
    kernels = bf.get_parameter_kernels(scores_to_include, labels, cond, param, add_one=1)
    probability = bf.apply_naive_bayes(kernels, priors, predictors, param, cond)
    prob = probability[:, 1].reshape(param["n_units"], param["n_units"])

    util.evaluate_output(prob, param, within_session, session_switch, match_threshold=thresh)
    matches = prob > thresh
    uids = aid.assign_unique_id(prob, param, clus_info)

    _save_outputs(out_dir, prob, session_id, param["good_units"], uids)
    _write_provenance(out_dir, folds, label_paths, param, model_info, device, use_dum, thresh)

    return {"prob": prob, "matches": matches, "session_id": session_id, "good_units": param["good_units"],
            "uids": uids, "waveform": waveform, "param": param, "out_dir": str(out_dir)}


def between_session_matches(result, s0=0, s1=1):
    """
    Matched pairs between two sessions: P > threshold in either direction, as in upstream's
    v3.7.0 demo.

    Returns (inds0, inds1, cluster_ids0, cluster_ids1): unit indices within each session and
    their Kilosort cluster ids.
    """
    sid = result["session_id"]
    either = result["matches"] | result["matches"].T
    i0, i1 = np.nonzero(either[np.ix_(sid == s0, sid == s1)])
    ids0 = np.asarray(result["good_units"][s0]).reshape(-1)
    ids1 = np.asarray(result["good_units"][s1]).reshape(-1)
    return i0, i1, ids0[i0], ids1[i1]


# --------------------------------------------------------------------------------------- outputs

def _save_outputs(out_dir, prob, session_id, good_units, uids):
    np.save(out_dir / "match_prob.npy", prob)
    cluster_ids = np.concatenate([np.asarray(g).reshape(-1) for g in good_units])
    liberal, intermediate, conservative = (np.asarray(u) for u in uids[:3])
    with open(out_dir / "unit_ids.csv", "w", newline="") as f:
        f.write("index,session,cluster_id,uid_liberal,uid_intermediate,uid_conservative\n")
        for i in range(len(cluster_ids)):
            f.write(f"{i},{session_id[i]},{cluster_ids[i]},{liberal[i]},{intermediate[i]},{conservative[i]}\n")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_or_none(path):
    return _sha256(path) if path and os.path.isfile(path) else None


def _read_meta(ks_dir):
    """Key fields of the SpikeGLX .ap.meta the Phy folder was sorted from, if found."""
    try:
        _, meta = probe_files_for_sorting(ks_dir)
    except ValueError as e:  # ambiguous or inconsistent raw files: record why, keep the results
        return {"error": str(e)}
    if meta is None:
        return None
    md = read_meta(meta)
    out = {"path": str(meta)}
    out.update({k: md[k] for k in ("fileSizeBytes", "nSavedChans", "imRoFile", "imDatPrb_type") if k in md})
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def _lab_git_commit():
    try:
        root = Path(__file__).resolve().parents[1]
        out = subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-c", f"safe.directory={root.as_posix()}", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "") if out.returncode == 0 else None
    except Exception:
        return None


def _write_provenance(out_dir, folds, label_paths, param, model_info, device, use_dum, thresh):
    import scipy
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    try:
        import torch
        versions["torch"] = torch.__version__
    except ImportError:
        versions["torch"] = None

    sessions = []
    for fold, ks_dir, label_path in zip(folds, param["KS_dirs"], label_paths):
        extraction = os.path.join(ks_dir, "RawWaveforms", EXTRACTION_FILE)
        sessions.append({
            "folder": fold,
            "ks_dir": ks_dir,
            "spike_times_sha256": _hash_or_none(os.path.join(ks_dir, "spike_times.npy")),
            "unit_label_file": label_path,
            "unit_label_sha256": _hash_or_none(label_path),
            "channel_positions_sha256": _hash_or_none(os.path.join(ks_dir, "channel_positions.npy")),
            "meta": _read_meta(ks_dir),
            "extraction": json.load(open(extraction)) if os.path.isfile(extraction) else None,
        })

    skip = {"good_units", "KS_dirs", "drift_per_shank", "thrs_opt"}
    prov = {
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "code": {
            "unitmatch_upstream": vum.UPSTREAM_URL,
            "unitmatch_tag": vum.UPSTREAM_TAG,
            "unitmatch_commit": vum.UPSTREAM_COMMIT,
            "patch_set": vum.PATCH_SET,
            "patches": vum.patches(),
            "falknerephys_commit": _lab_git_commit(),
            "method": "DeepUnitMatch" if use_dum else "UnitMatch",
            "model": model_info,
            "device": device,
            "versions": versions,
        },
        "inputs": sessions,
        "parameters": {k: _jsonable(v) for k, v in param.items() if k not in skip},
        "computed": {
            "no_shanks": _jsonable(param.get("no_shanks")),
            "shank_dist": _jsonable(param.get("shank_dist")),
            "thrs_opt": _jsonable(param.get("thrs_opt")),
            "match_threshold": thresh,
            "n_expected_matches": _jsonable(param.get("n_expected_matches")),
            "n_units_per_session": [int(np.size(g)) for g in param["good_units"]],
            # [session pair][shank] -> (shank-id dim, x, y) shift applied to the later session, in um
            "drift_per_shank": _jsonable(param.get("drift_per_shank")),
        },
        "outputs": {"match_prob": "match_prob.npy", "unit_ids": "unit_ids.csv"},
    }
    with open(Path(out_dir) / PROVENANCE_FILE, "w") as f:
        json.dump(prov, f, indent=2)
