"""
Unit curation helpers ("Phy-lite"): a quality-metric table for every cluster of a Kilosort/Phy
folder, and the few per-unit views needed to judge one unit (waveforms, autocorrelogram,
amplitude over time). Labels are read and written by ``io.spikes`` in Phy's own format, so
Phy, ``load_phy`` and this module all see the same ``cluster_group.tsv``.

Deliberately not Phy: no merging, splitting, feature or similarity views. For those, open the
same folder in Phy (:func:`phy_command`); its saved labels are read here unchanged.

Time is in seconds through :class:`~falknerephys.timeseries.Clock`; the rate comes from the
probe's ``.ap.meta`` when it is found next to the sorting, else from ``params.py``
(:func:`sorting_clock`). numpy (and scipy for raw waveforms) only.
"""
import os
import re

import numpy as np

from falknerephys.io.spikes import cluster_metadata, read_cluster_tsv, read_labels, unwhiten
from falknerephys.timeseries import Clock

ISI_THRESHOLD_S = 0.0015   # refractory window for the ISI-violation metric (Phy's default 1.5 ms)
PRESENCE_BIN_S = 60.0      # presence-ratio bin (Bombcell's presenceRatioBinSize); shorter for short files


def _params_rate(phy_path):
    p = os.path.join(phy_path, "params.py")
    if os.path.isfile(p):
        m = re.search(r"^\s*sample_rate\s*=\s*([0-9.eE+-]+)", open(p, encoding="utf-8", errors="replace").read(), re.M)
        if m:
            return float(m.group(1))
    return None


def sorting_clock(phy_path):
    """
    ``(Clock, duration_s, ap_meta, ap_bin)`` for a sorting: the probe's own clock (sample 0 of
    the ``.ap.bin`` is t = 0, rate ``imSampRate``) and the file's length, from the ``.ap.meta``
    next to the Phy folder (``io.recording.probe_files_for_sorting``). Without a ``.meta``, the
    rate is ``params.py``'s ``sample_rate`` and the duration runs to the last spike.
    ``ap_meta``/``ap_bin`` are ``None`` when not found.
    """
    from falknerephys.io.recording import probe_files_for_sorting, read_meta
    try:
        ap_bin, ap_meta = probe_files_for_sorting(phy_path)
    except ValueError:
        ap_bin = ap_meta = None
    if ap_meta is not None:
        meta = read_meta(ap_meta)
        fs = float(meta["imSampRate"])
        duration = int(meta["fileSizeBytes"]) / (2 * int(meta["nSavedChans"])) / fs
        return Clock(fs), duration, ap_meta, ap_bin
    fs = _params_rate(phy_path)
    if fs is None:
        raise ValueError(f"No .ap.meta next to {phy_path} and no sample_rate in its params.py: pass fs")
    last = np.load(os.path.join(phy_path, "spike_times.npy"), mmap_mode="r").max()
    return Clock(fs), float(last) / fs, None, None


def _load_spikes(phy_path):
    samples = np.load(os.path.join(phy_path, "spike_times.npy")).astype(np.int64).ravel()
    clusters = np.load(os.path.join(phy_path, "spike_clusters.npy")).astype(np.int64).ravel()
    return samples, clusters


def unit_metrics(phy_path, clock=None, duration_s=None, isi_threshold_s=ISI_THRESHOLD_S,
                 presence_bin_s=PRESENCE_BIN_S):
    """
    Basic quality metrics for every cluster in ``spike_clusters.npy``.

    Returns ``{column: array}``, one row per cluster in ID order:

    - ``cluster_id``, ``n_spikes``, ``fr_hz`` (spikes / ``duration_s``)
    - ``isi_viol``: fraction of the unit's inter-spike intervals shorter than ``isi_threshold_s``
    - ``presence_ratio``: fraction of time bins with at least one spike; bins are
      ``presence_bin_s`` long, or a tenth of the recording if that is shorter
    - ``amp``, ``channel``, ``depth``, ``x``, ``shank``, ``template``: :func:`io.spikes.cluster_metadata`
      (``channel``, ``shank``, ``template`` are -1 and the rest NaN without ``templates.npy``)
    - ``ks_contam``: Kilosort's ``ContamPct`` (%), ``ks_label``: Kilosort's own label (``KSLabel``)

    ``clock``/``duration_s`` default to :func:`sorting_clock`.
    """
    if clock is None or duration_s is None:
        c, d, _, _ = sorting_clock(phy_path)
        clock, duration_s = clock or c, duration_s if duration_s is not None else d
    samples, clusters = _load_spikes(phy_path)
    t = clock.to_seconds(samples)
    ids, inverse, counts = np.unique(clusters, return_inverse=True, return_counts=True)

    order = np.lexsort((t, inverse))
    ts, us = t[order], inverse[order]
    same = us[1:] == us[:-1]
    short = same & (np.diff(ts) < isi_threshold_s)
    n_isi = np.bincount(us[1:][same], minlength=len(ids))
    n_viol = np.bincount(us[1:][short], minlength=len(ids))
    isi_viol = np.where(n_isi > 0, n_viol / np.maximum(n_isi, 1), np.nan)

    bin_s = min(presence_bin_s, duration_s / 10) if duration_s > 0 else presence_bin_s
    n_bins = max(1, int(np.ceil(duration_s / bin_s)))
    b = np.clip(((t - clock.t0) / bin_s).astype(np.int64), 0, n_bins - 1)
    occupied = np.zeros((len(ids), n_bins), bool)
    occupied[inverse, b] = True

    out = {"cluster_id": ids, "n_spikes": counts, "fr_hz": counts / duration_s if duration_s > 0 else counts * np.nan,
           "isi_viol": isi_viol, "presence_ratio": occupied.mean(axis=1)}
    meta = cluster_metadata(phy_path, ids)
    for k in ("amp", "channel", "depth", "x", "shank", "template"):
        out[k] = meta[k] if meta is not None else np.full(len(ids), -1 if k in ("channel", "shank", "template") else np.nan)
    for key, fname, col, conv in (("ks_contam", "cluster_ContamPct.tsv", "ContamPct", float),
                                  ("ks_label", "cluster_KSLabel.tsv", "KSLabel", str)):
        tsv = read_cluster_tsv(os.path.join(phy_path, fname))
        by_id = dict(zip((int(float(c)) for c in tsv["cluster_id"]), tsv[col])) if tsv else {}
        default = np.nan if conv is float else ""
        out[key] = np.array([conv(by_id[c]) if c in by_id else default for c in ids])
    return out


def unit_spike_times(phy_path, cluster_id, clock=None):
    """One cluster's spike times in seconds (sorted) and their indices into ``spike_times.npy``."""
    clock = clock or sorting_clock(phy_path)[0]
    samples, clusters = _load_spikes(phy_path)
    idx = np.flatnonzero(clusters == int(cluster_id))
    idx = idx[np.argsort(samples[idx], kind="stable")]
    return clock.to_seconds(samples[idx]), idx


def autocorrelogram(times, bin_s=0.0005, window_s=0.05):
    """
    Autocorrelogram of one spike train (seconds): counts of spike pairs at lags in
    ``(0, window_s]`` in bins of ``bin_s``, the zero-lag self pairs excluded. Symmetric, so
    only positive lags are returned. Returns ``(bin_left_edges_s, counts)``.
    """
    t = np.sort(np.asarray(times, dtype=np.float64))
    n_bins = int(round(window_s / bin_s))
    counts = np.zeros(n_bins, dtype=np.int64)
    for k in range(1, len(t)):
        d = t[k:] - t[:-k]
        d = d[d < n_bins * bin_s]
        if not d.size:
            break
        counts += np.bincount((d / bin_s).astype(np.int64), minlength=n_bins)[:n_bins]
    return np.arange(n_bins) * bin_s, counts


def amplitude_series(phy_path, spike_index, times, max_points=3000):
    """Kilosort's per-spike amplitudes (``amplitudes.npy``) of the given spikes, evenly thinned to
    ``max_points``, with their times. Returns ``(times, amplitudes)``."""
    amps = np.load(os.path.join(phy_path, "amplitudes.npy"), mmap_mode="r").ravel()
    keep = np.unique(np.linspace(0, len(spike_index) - 1, min(len(spike_index), max_points)).astype(np.int64)) \
        if len(spike_index) else np.zeros(0, np.int64)
    return np.asarray(times)[keep], np.asarray(amps[np.asarray(spike_index)[keep]], dtype=np.float64)


def nearest_channels(phy_path, channel, n=12):
    """Indices (into ``channel_map.npy``) of the ``n`` channels nearest file column ``channel``,
    on the same shank, nearest first."""
    chan_map = np.load(os.path.join(phy_path, "channel_map.npy")).ravel()
    pos = np.load(os.path.join(phy_path, "channel_positions.npy"))
    sh_path = os.path.join(phy_path, "channel_shanks.npy")
    shanks = np.load(sh_path).ravel() if os.path.isfile(sh_path) else np.zeros(len(chan_map))
    i = int(np.flatnonzero(chan_map == channel)[0])
    cand = np.flatnonzero(shanks == shanks[i])
    d = np.hypot(*(pos[cand] - pos[i]).T)
    return cand[np.argsort(d, kind="stable")[:n]]


def template_waveforms(phy_path, template, chan_index):
    """A template, unwhitened (:func:`io.spikes.unwhiten`), on the channels ``chan_index``
    (indices into ``channel_map.npy``): ``(n_channels, n_samples)``, arbitrary units."""
    templates = np.load(os.path.join(phy_path, "templates.npy"), mmap_mode="r")
    winv_path = os.path.join(phy_path, "whitening_mat_inv.npy")
    winv = np.load(winv_path) if os.path.isfile(winv_path) else None
    ind_path = os.path.join(phy_path, "templates_ind.npy")
    tind = np.load(ind_path)[template] if os.path.isfile(ind_path) else None
    w = unwhiten(templates[template], winv, tind)
    if tind is not None and w.shape[1] != len(np.load(os.path.join(phy_path, "channel_map.npy"))):
        full = np.zeros((w.shape[0], int(np.max(tind)) + 1))
        full[:, tind] = w
        w = full
    return w[:, chan_index].T


def template_spike_index(n_samples):
    """The template sample a spike time points at: Kilosort4's ``nt0min``, ``int(20 * nt / 61)``
    (20 for its default 61-sample templates)."""
    return int(20 * n_samples / 61)


def raw_waveforms(stream, spike_samples, columns, n_spikes=100, half_width=41, highpass_hz=300.0, pad=300):
    """
    Raw spike waveforms from a probe's ``.ap.bin``: up to ``n_spikes`` spikes taken evenly
    through ``spike_samples``, ``2*half_width`` samples around each on file ``columns``,
    high-pass filtered (zero-phase Butterworth, ``pad`` samples each side absorb edge effects)
    and each channel's median over the snippet removed. In µV. Like Phy's waveform view, not
    Kilosort's preprocessing (no CAR or whitening).

    Returns ``(waveforms, used_samples)``: ``(n, len(columns), 2*half_width)`` and the spikes' samples.
    Sample ``half_width`` of each waveform is the spike time.
    """
    from scipy.signal import butter, sosfiltfilt
    spike_samples = np.asarray(spike_samples, dtype=np.int64)
    lo, hi = half_width + pad, stream.n_samples - half_width - pad
    ok = spike_samples[(spike_samples >= lo) & (spike_samples < hi)]
    if not ok.size:
        return np.zeros((0, len(columns), 2 * half_width)), ok
    pick = ok[np.unique(np.linspace(0, len(ok) - 1, min(len(ok), n_spikes)).astype(np.int64))]
    data = stream.data()
    cols = np.asarray(columns, dtype=np.int64)
    conv = stream.conversion[cols]
    sos = butter(3, highpass_hz, btype="high", fs=stream.fs, output="sos")
    snips = np.stack([data[s - lo:s + lo, cols] for s in pick]).astype(np.float64) * conv
    snips = sosfiltfilt(sos, snips, axis=1)[:, pad:pad + 2 * half_width]
    snips -= np.median(snips, axis=1, keepdims=True)
    return snips.transpose(0, 2, 1), pick


def phy_command(phy_path):
    """The command that opens this sorting in Phy (for merges, splits and the full views)."""
    return f'phy template-gui "{os.path.join(phy_path, "params.py")}"'


def label_counts(labels):
    """``{'good': n, 'mua': n, 'noise': n}`` of a ``{cluster_id: label}`` dict."""
    out = {"good": 0, "mua": 0, "noise": 0}
    for lab in labels.values():
        out[lab] = out.get(lab, 0) + 1
    return out


__all__ = ["sorting_clock", "unit_metrics", "unit_spike_times", "autocorrelogram", "amplitude_series",
           "nearest_channels", "template_waveforms", "template_spike_index", "raw_waveforms", "phy_command", "label_counts",
           "read_labels"]
