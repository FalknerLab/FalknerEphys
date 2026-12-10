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
from joblib import Parallel, delayed

from falknerephys.io.recording import find_sorting, probe_files_for_sorting, read_meta
import falknerephys.vendor.unitmatch as vum
import falknerephys.vendor.unitmatch.UnitMatchPy.extract_raw_data as erd
import falknerephys.vendor.unitmatch.UnitMatchPy.assign_unique_id as aid
import falknerephys.vendor.unitmatch.UnitMatchPy.bayes_functions as bf
import falknerephys.vendor.unitmatch.UnitMatchPy.default_params as default_params
import falknerephys.vendor.unitmatch.UnitMatchPy.overlord as ov
import falknerephys.vendor.unitmatch.UnitMatchPy.utils as util

PROVENANCE_FILE = "unitmatch_provenance.json"
EXTRACTION_FILE = "extraction_params.json"  # written into RawWaveforms/ by prep_raw_unitmatch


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
    # Waveforms come from prep_raw_unitmatch: 82 samples with 20 before the KS4 peak.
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
        ``prep_raw_unitmatch``), or a recording folder holding exactly one Phy folder.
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


# --------------------------------------------------------------------------------------- raw waveforms, two-session wrappers

def _write_extraction_params(ks_dir, sample_amount, spike_width, samples_before, only_good):
    with open(os.path.join(ks_dir, 'RawWaveforms', EXTRACTION_FILE), 'w') as f:
        json.dump({'sample_amount': sample_amount, 'spike_width': spike_width, 'samples_before': samples_before,
                   'extract_good_units_only': only_good}, f, indent=2)


def prep_raw_unitmatch(folds, only_good = True):
    """
    Extract average raw waveforms for UnitMatch into ``<phy>/RawWaveforms/`` for each session.

    Each entry of ``folds`` is a Phy folder or a recording folder holding exactly one sorting
    (see ``docs/features/recording-format.md``). The raw ``.ap.bin`` and ``.ap.meta`` are the
    ones next to the Phy folder; any SpikeGLX run name works. All sessions are checked before
    any extraction starts, so a sorted-only session (no ``.ap.bin``) fails up front.
    """
    KS_dirs = []
    data_paths = []
    meta_paths = []
    for f in folds:
        ks_dir = find_sorting(f)
        ap_bin, ap_meta = probe_files_for_sorting(ks_dir)
        if ap_bin is None:
            raise FileNotFoundError(f"UnitMatch needs the raw .ap.bin next to {ks_dir} to extract waveforms, "
                                    f"but there is none (found .meta: {ap_meta})")
        data_paths.append(str(ap_bin))
        meta_paths.append(str(ap_meta))
        KS_dirs.append(str(ks_dir))

    # Set Up Parameters
    sample_amount = 1000  # for both CV, at least 500 per CV
    spike_width = 82  # assuming 30khz sampling, 82 and 61 are common choices, covers the AP and space around needed for processing
    samples_before = 20
    samples_after = spike_width - samples_before
    half_width = np.floor(spike_width / 2).astype(int)
    max_width = np.floor(spike_width / 2).astype(
        int)  # Size of area at start and end of recording to ignore to get only full spikes
    n_channels = 384  # neuropixels default

    n_sessions = len(KS_dirs)  # How many session are being extracted
    spike_ids, spike_times, good_units, all_ids = erd.extract_KS_data(KS_dirs, extract_good_units_only=only_good)

    if only_good:
        for sid in range(n_sessions):
            # Load metadata
            meta_data = erd.read_meta(Path(meta_paths[sid]))
            n_elements = int(meta_data['fileSizeBytes']) / 2
            n_channels_tot = int(meta_data['nSavedChans'])

            # Create memmap to raw data, for that session
            data = np.memmap(data_paths[sid], dtype='int16', shape=(int(n_elements / n_channels_tot), n_channels_tot))

            # Remove spikes which won't have a full waveform recorded
            spike_ids_tmp = np.delete(spike_ids[sid], np.logical_or((spike_times[sid] < max_width),
                                                                    (spike_times[sid] > (data.shape[0] - max_width))))
            spike_times_tmp = np.delete(spike_times[sid], np.logical_or((spike_times[sid] < max_width), (
                        spike_times[sid] > (data.shape[0] - max_width))))

            # Might be slow extracting sample for good units only?
            sample_idx = erd.get_sample_idx(spike_times_tmp, spike_ids_tmp, sample_amount, units=good_units[sid])

            avg_waveforms = Parallel(n_jobs=-1, verbose=10, mmap_mode='r', max_nbytes=None)(
                delayed(erd.extract_a_unit_KS4)(sample_idx[uid], data, samples_before, samples_after, spike_width,
                                                n_channels, sample_amount)
                for uid in range(good_units[sid].shape[0])
            )
            avg_waveforms = np.asarray(avg_waveforms)

            # Save in file named 'RawWaveforms' in the KS Directory
            print(good_units[sid])
            erd.save_avg_waveforms(avg_waveforms, KS_dirs[sid], all_ids, good_units[sid], extract_good_units_only=True)
            _write_extraction_params(KS_dirs[sid], sample_amount, spike_width, samples_before, only_good)

    else:
        for sid in range(n_sessions):
            # Extracting ALL the Units

            n_units = len(np.unique(spike_ids[sid]))

            # Load metadata
            this_path = meta_paths[sid]
            meta_data = erd.read_meta(Path(this_path))

            n_elements = int(meta_data['fileSizeBytes']) / 2
            n_channels_tot = int(meta_data['nSavedChans'])

            # Create memmap to raw data, for that session
            data = np.memmap(data_paths[sid], dtype='int16', shape=(int(n_elements / n_channels_tot), n_channels_tot))

            # Remove spikes which won't have a full waveform recorded
            spike_ids_tmp = np.delete(spike_ids[sid], np.logical_or((spike_times[sid] < max_width),
                                                                    (spike_times[sid] > (data.shape[0] - max_width))))
            spike_times_tmp = np.delete(spike_times[sid], np.logical_or((spike_times[sid] < max_width), (
                        spike_times[sid] > (data.shape[0] - max_width))))

            # Extract sample indices for all units
            sample_idx = erd.get_sample_idx(spike_times_tmp, spike_ids_tmp, sample_amount,
                                            units=np.unique(spike_ids[sid]))

            avg_waveforms = Parallel(n_jobs=-1, verbose=10, mmap_mode='r', max_nbytes=None)(
                delayed(erd.extract_a_unit_KS4)(sample_idx[uid], data, samples_before, samples_after, spike_width,
                                                n_channels, sample_amount)
                for uid in range(n_units)
            )
            avg_waveforms = np.asarray(avg_waveforms)

            # Save in file named 'RawWaveforms' in the KS Directory
            erd.save_avg_waveforms(avg_waveforms, KS_dirs[sid], all_ids, good_units[sid])
            _write_extraction_params(KS_dirs[sid], sample_amount, spike_width, samples_before, only_good)


def load_unitmatch(fold0, fold1, only_good=True, use_bombcell=False):
    """Load RawWaveforms for two sessions. See :func:`falknerephys.unitmatch.load_sessions`."""
    waveform, channel_pos, session_id, session_switch, within_session, good_units, param, _ = load_sessions(
        [fold0, fold1], only_good=only_good, use_bombcell=use_bombcell)
    return channel_pos, waveform, session_id, session_switch, within_session, good_units, param


def run_unitmatch(fold0, fold1, only_good=True, thresh=0.75, use_bombcell=False, use_dum=True, model=None,
                  out_dir=None, device="cpu"):
    """
    Match units between two sessions with the vendored UnitMatch (``use_dum=False``) or
    DeepUnitMatch (default).

    Writes ``unitmatch_provenance.json``, ``match_prob.npy`` and ``unit_ids.csv`` to ``out_dir``
    (default ``<fold0>/unitmatch``). See :func:`falknerephys.unitmatch.match_sessions`.

    Returns
    -------
    (inds0, inds1, cluster_ids0, cluster_ids1, waveforms0, waveforms1)
        Unit indices of matched pairs within each session, their Kilosort cluster ids, and the
        first-half average waveforms of the matched units.
    """
    res = match_sessions([fold0, fold1], out_dir=out_dir, use_dum=use_dum, model=model, thresh=thresh,
                         only_good=only_good, use_bombcell=use_bombcell, device=device)
    i0, i1, ids0, ids1 = between_session_matches(res, 0, 1)
    n0 = int(np.sum(res["session_id"] == 0))
    wf = res["waveform"]
    return i0, i1, ids0, ids1, wf[i0, :, :, 0], wf[n0 + i1, :, :, 0]


def run_deepunitmatch(fold0, fold1, only_good=True, thresh=0.5, use_bombcell=False, device="cpu", model=None,
                      out_dir=None):
    """DeepUnitMatch between two sessions; same as ``run_unitmatch(..., use_dum=True)``."""
    return run_unitmatch(fold0, fold1, only_good=only_good, thresh=thresh, use_bombcell=use_bombcell,
                         use_dum=True, model=model, out_dir=out_dir, device=device)
