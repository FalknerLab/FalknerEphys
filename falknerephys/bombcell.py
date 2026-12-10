"""
Bombcell (unit quality labels) on a Kilosort4/Phy folder. Results go to ``<phy>/bombcell/``.

The ``bombcell`` package (pinned 0.89) is imported only by :func:`run_bombcell`; reading saved
results (:func:`read_results`, :func:`good_units`, :func:`explain_unit`) needs only numpy and
the CSV files Bombcell writes, so it works without the package. Read
``docs/reviews/2026-12-08-bombcell-pinning.md`` before changing how Bombcell is run or its
labels are read.
"""
import csv
import os

import numpy as np

RESULTS_DIR = "bombcell"
METRICS_FILE = "templates._bc_qMetrics.csv"      # one row per template, keyed by phy_clusterID
PARAMS_FILE = "_bc_parameters._bc_qMetrics.csv"  # the parameters the run used (arrays dropped)

# Bombcell 0.89's classification (quality_metrics.get_quality_unit_type), as
# (label it leads to, metric, test, parameter): a unit fails a test when `metric test parameter`
# holds. Listed to explain a label; the label itself is always Bombcell's own (bc_unitType).
CRITERIA = (
    ("NOISE", "nPeaks", ">", "maxNPeaks"),
    ("NOISE", "nTroughs", ">", "maxNTroughs"),
    ("NOISE", "waveformDuration_peakTrough", "<", "minWvDuration"),
    ("NOISE", "waveformDuration_peakTrough", ">", "maxWvDuration"),
    ("NOISE", "waveformBaselineFlatness", ">", "maxWvBaselineFraction"),
    ("NOISE", "scndPeakToTroughRatio", ">", "maxScndPeakToTroughRatio_noise"),
    ("NOISE", "spatialDecaySlope", "<", "minSpatialDecaySlope"),     # linear fit (spDecayLinFit)
    ("NOISE", "spatialDecaySlope", "<", "minSpatialDecaySlopeExp"),  # exponential fit (default)
    ("NOISE", "spatialDecaySlope", ">", "maxSpatialDecaySlopeExp"),
    ("MUA", "percentageSpikesMissing_gaussian", ">", "maxPercSpikesMissing"),
    ("MUA", "nSpikes", "<", "minNumSpikes"),
    ("MUA", "fractionRPVs_estimatedTauR", ">", "maxRPVviolations"),
    ("MUA", "presenceRatio", "<", "minPresenceRatio"),
    ("MUA", "rawAmplitude", "<", "minAmplitude"),
    ("MUA", "signalToNoiseRatio", "<", "minSNR"),
)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def has_results(phy_path):
    """True if Bombcell has been run on this Phy folder (its metrics table exists)."""
    return os.path.isfile(os.path.join(phy_path, RESULTS_DIR, METRICS_FILE))


def read_results(phy_path):
    """
    Saved Bombcell results, keyed by cluster ID (never by row position).

    Returns ``(labels, metrics, params)``: ``{cluster_id: 'GOOD'|'MUA'|'NOISE'|'NON-SOMA'}``
    (empty templates, labeled ``""`` by Bombcell, are left out), ``{cluster_id: {metric: value}}``
    and the run's ``{parameter: value}``. Raises ``FileNotFoundError`` if Bombcell hasn't run.
    """
    folder = os.path.join(phy_path, RESULTS_DIR)
    path = os.path.join(folder, METRICS_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No Bombcell results in {folder} (run Bombcell first)")
    labels, metrics = {}, {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = int(float(row["phy_clusterID"]))
            label = row.get("bc_unitType", "")
            if not label:
                continue
            labels[cid] = label
            metrics[cid] = {k: _num(v) if v != "" else float("nan") for k, v in row.items()
                            if k and k not in ("phy_clusterID", "bc_unitType")}
    params = {}
    ppath = os.path.join(folder, PARAMS_FILE)
    if os.path.isfile(ppath):
        with open(ppath, newline="", encoding="utf-8") as f:
            row = next(csv.DictReader(f), {})
        params = {k: (v == "True" if v in ("True", "False") else _num(v)) for k, v in row.items()}
    return labels, metrics, params


def good_units(phy_path):
    """Cluster IDs Bombcell labels GOOD, from the saved results in ``<phy_path>/bombcell/``."""
    labels, _, _ = read_results(phy_path)
    return np.array(sorted(c for c, lab in labels.items() if lab == "GOOD"), dtype=np.int64)


def explain_unit(metrics, params):
    """
    Each Bombcell 0.89 test for one unit: ``[{label, metric, value, test, threshold, fails}]``.

    ``metrics`` is one unit's ``{metric: value}`` and ``params`` the run's, both from
    :func:`read_results`. ``fails`` is ``None`` when the test didn't apply: the metric is NaN
    (Bombcell 0.89 lets a NaN pass every MUA test, but a NaN peak count makes a unit NOISE),
    the parameter is missing, spatial decay wasn't computed, or raw waveforms weren't extracted
    (amplitude and SNR tests).
    """
    out = []
    for label, metric, test, pname in CRITERIA:
        value, thr = metrics.get(metric, float("nan")), params.get(pname)
        lin = bool(params.get("spDecayLinFit", False))
        if metric == "spatialDecaySlope" and (pname == "minSpatialDecaySlope") != lin:
            continue  # the other fit's test
        skip = (metric == "spatialDecaySlope" and not params.get("computeSpatialDecay", True)) or \
               (metric in ("rawAmplitude", "signalToNoiseRatio") and not params.get("extractRaw", True))
        fails = None
        if isinstance(value, float) and np.isnan(value):
            fails = True if metric == "nPeaks" else None
        elif not skip and isinstance(thr, float) and not np.isnan(thr):
            fails = bool(value > thr if test == ">" else value < thr)
        out.append({"label": label, "metric": metric, "value": value, "test": test, "threshold": thr,
                    "fails": fails})
    return out


def run_bombcell(raw_path, meta_path, phy_path, ks_version=4, do_plots=True):
    """Run Bombcell on a Phy folder with its default parameters; results in ``<phy_path>/bombcell/``."""
    import bombcell
    bc_path = os.path.join(phy_path, 'bombcell')
    param = bombcell.get_default_parameters(phy_path,
                                            raw_file=raw_path,
                                            meta_file=meta_path,
                                            kilosort_version=ks_version)
    param['plotGlobal'] = do_plots
    quality_metrics, param, unit_type, unit_type_string = bombcell.run_bombcell(phy_path, bc_path, param)
    return quality_metrics, param, unit_type, unit_type_string


def run_on_sorting(phy_path, do_plots=False):
    """
    Run Bombcell on a Phy folder, with the ``.ap.bin``/``.ap.meta`` it was sorted from found
    next to it (``io.recording.probe_files_for_sorting``). Refuses to run without the raw
    ``.ap.bin``: Bombcell 0.89 would silently drop its amplitude and SNR tests.
    Returns ``{label: count}``.
    """
    from falknerephys.io.recording import probe_files_for_sorting
    ap_bin, ap_meta = probe_files_for_sorting(phy_path)
    if ap_bin is None:
        raise FileNotFoundError(f"No .ap.bin next to {phy_path}: Bombcell needs the raw data for its "
                                "amplitude and SNR tests")
    *_, unit_type_string = run_bombcell(str(ap_bin), str(ap_meta), str(phy_path), do_plots=do_plots)
    labels, counts = list(unit_type_string), {}
    for lab in labels:
        counts[lab] = counts.get(lab, 0) + 1
    print(f"Bombcell labels: {counts}", flush=True)
    return counts


def compare_bombcell_manual(phy_path, ax=None):
    """Venn diagram of units labelled good by hand (``cluster_group.tsv``) and by Bombcell."""
    import matplotlib.pyplot as plt
    from falknerephys.io.spikes import read_labels
    from falknerephys.plotting import venn2
    if ax is None:
        ax = plt.gca()
    man_good = [c for c, lab in read_labels(phy_path).items() if lab == "good"]
    bc_good = good_units(phy_path)
    man_bc = set(man_good).intersection(set(bc_good))
    n_man, n_bc, n_both = len(man_good) - len(man_bc), len(bc_good) - len(man_bc), len(man_bc)
    venn2(n_man, n_bc, n_both, labels=('Manual', 'Bombcell'), ax=ax)
    return len(man_good), len(bc_good), n_both
