"""
Load spike-sorting output (the Phy-format folder Kilosort4 writes) as spike times in seconds,
and read and write its unit labels the way Phy does.

``load_phy`` keeps the curated "good" units, from ``cluster_group.tsv`` or from Bombcell
(``use_bombcell=True``), and converts samples to seconds through a
:class:`~falknerephys.timeseries.Clock`. Light: numpy and ``timeseries`` only; Bombcell is
imported only when its labels are asked for.

Phy's label file, ``cluster_group.tsv``, has two columns, ``cluster_id`` and a label of
``good``, ``mua`` or ``noise``. Kilosort4 writes it with Kilosort's own labels under the header
``KSLabel``; Phy (and :func:`write_labels`) rewrite it under the header ``group``. So the
header tells curated labels from Kilosort's automatic ones (:func:`labels_curated`).
"""
import os

import numpy as np

from falknerephys.timeseries import Clock, SpikeTrains

LABELS = ("good", "mua", "noise")  # Phy's cluster groups
LABEL_FILE = "cluster_group.tsv"


def read_cluster_tsv(path):
    """
    A Phy cluster TSV (``cluster_group.tsv``, ``cluster_info.tsv``, ``cluster_<metric>.tsv``) as
    ``{column_name: array of str}``, columns found by header name, not position.
    Returns ``None`` if the file doesn't exist.
    """
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\r\n").split("\t")
        rows = [line.rstrip("\r\n").split("\t") for line in f if line.strip()]
    cols = {}
    for j, name in enumerate(header):
        cols[name] = np.array([r[j] if j < len(r) else "" for r in rows], dtype=str)
    return cols


def _cluster_ids(col):
    return np.array([int(float(c)) for c in col], dtype=np.int64)  # Bombcell writes ids as floats


def read_labels(phy_path):
    """
    ``{cluster_id: label}`` from ``cluster_group.tsv`` (curated or Kilosort's; see
    :func:`labels_curated`). Clusters missing from the file are unlabeled ("unsorted" in Phy).
    Empty if there is no file.
    """
    t = read_cluster_tsv(os.path.join(phy_path, LABEL_FILE))
    if not t:
        return {}
    label_col = next(c for c in t if c != "cluster_id")
    return {int(i): lab for i, lab in zip(_cluster_ids(t["cluster_id"]), t[label_col]) if lab}


def labels_curated(phy_path):
    """True if ``cluster_group.tsv`` was written by Phy or :func:`write_labels` (header ``group``),
    False if it still holds Kilosort's automatic labels (header ``KSLabel``) or doesn't exist."""
    t = read_cluster_tsv(os.path.join(phy_path, LABEL_FILE))
    return bool(t) and "group" in t


def write_labels(phy_path, labels):
    """
    Set unit labels in ``cluster_group.tsv``, as Phy saves them (``cluster_id<TAB>group``).

    ``labels`` is ``{cluster_id: 'good'|'mua'|'noise'|None}``; ``None`` removes a cluster's label.
    Labels already in the file for other clusters are kept, Kilosort's included (as Phy does
    when it first saves). The file is replaced atomically. Phy, if open on the same folder,
    overwrites this file when it saves; don't curate in both at once.
    Returns the full ``{cluster_id: label}`` written.
    """
    merged = read_labels(phy_path)
    for cid, lab in labels.items():
        if lab is None:
            merged.pop(int(cid), None)
        elif lab not in LABELS:
            raise ValueError(f"Label {lab!r} for cluster {cid}: use one of {', '.join(LABELS)}")
        else:
            merged[int(cid)] = lab
    path = os.path.join(phy_path, LABEL_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("cluster_id\tgroup\n")
        f.writelines(f"{cid}\t{merged[cid]}\n" for cid in sorted(merged))
    os.replace(tmp, path)
    return merged


def cluster_metadata(phy_path, cluster_ids=None):
    """
    Per-cluster amplitude, peak channel, depth and shank from the sorting's own files, for
    when Phy hasn't written ``cluster_info.tsv`` (the same quantities as its columns).

    - ``template``: the template most of the cluster's spikes came from (``spike_templates.npy``;
      equal to the cluster ID unless clusters were merged or split in Phy).
    - ``channel``: the file column (``channel_map.npy``) where that template, unwhitened with
      ``whitening_mat_inv.npy``, has its largest peak-to-peak amplitude (Phy's best channel).
    - ``depth``: y (µm) of that channel (``channel_positions.npy``); ``shank`` from
      ``channel_shanks.npy`` (0 if absent).
    - ``amp``: Kilosort's ``cluster_Amplitude.tsv`` (Phy's ``Amplitude`` column), NaN if absent.

    Returns ``{name: array}`` with ``cluster_id`` first, in the order of ``cluster_ids``
    (default: every cluster in ``spike_clusters.npy``), or ``None`` without ``templates.npy``.
    """
    tpath = os.path.join(phy_path, "templates.npy")
    if not os.path.isfile(tpath):
        return None
    clusters = np.load(os.path.join(phy_path, "spike_clusters.npy")).astype(np.int64).ravel()
    st_path = os.path.join(phy_path, "spike_templates.npy")
    spike_templates = np.load(st_path).astype(np.int64).ravel() if os.path.isfile(st_path) else clusters
    ids = np.unique(clusters) if cluster_ids is None else np.asarray(cluster_ids, dtype=np.int64)

    # dominant template per cluster
    order = np.lexsort((spike_templates, clusters))
    c_s, t_s = clusters[order], spike_templates[order]
    pair_start = np.r_[True, (np.diff(c_s) != 0) | (np.diff(t_s) != 0)]
    pc, pt = c_s[pair_start], t_s[pair_start]
    counts = np.diff(np.r_[np.flatnonzero(pair_start), len(c_s)])
    dominant = {}
    for c, t, n in zip(pc, pt, counts):
        if n > dominant.get(c, (None, -1))[1]:
            dominant[c] = (t, n)

    templates = np.load(tpath, mmap_mode="r")
    winv_path = os.path.join(phy_path, "whitening_mat_inv.npy")
    winv = np.load(winv_path) if os.path.isfile(winv_path) else None
    ind_path = os.path.join(phy_path, "templates_ind.npy")
    tind = np.load(ind_path) if os.path.isfile(ind_path) else None
    chan_map = np.load(os.path.join(phy_path, "channel_map.npy")).ravel()
    pos = np.load(os.path.join(phy_path, "channel_positions.npy"))
    sh_path = os.path.join(phy_path, "channel_shanks.npy")
    shanks = np.load(sh_path).ravel().astype(int) if os.path.isfile(sh_path) else np.zeros(len(chan_map), int)

    peak = np.full(len(ids), -1, dtype=np.int64)
    template = np.full(len(ids), -1, dtype=np.int64)
    for k, cid in enumerate(ids):
        if cid not in dominant:
            continue
        t = dominant[cid][0]
        template[k] = t
        w = unwhiten(templates[t], winv, None if tind is None else tind[t])
        peak[k] = int(np.argmax(np.ptp(w, axis=0)))
    ok = peak >= 0
    amp = np.full(len(ids), np.nan)
    amp_tsv = read_cluster_tsv(os.path.join(phy_path, "cluster_Amplitude.tsv"))
    if amp_tsv:
        by_id = dict(zip(_cluster_ids(amp_tsv["cluster_id"]), amp_tsv["Amplitude"].astype(float)))
        amp = np.array([by_id.get(c, np.nan) for c in ids])
    return {"cluster_id": ids, "template": template,
            "channel": np.where(ok, chan_map[np.maximum(peak, 0)], -1),
            "depth": np.where(ok, pos[np.maximum(peak, 0), 1], np.nan),
            "x": np.where(ok, pos[np.maximum(peak, 0), 0], np.nan),
            "shank": np.where(ok, shanks[np.maximum(peak, 0)], -1), "amp": amp}


def unwhiten(template, whitening_mat_inv=None, channel_index=None):
    """
    One Kilosort template, ``(n_samples, n_template_channels)``, back in data space: times
    ``whitening_mat_inv`` (rows/columns ``channel_index`` when the template covers only some
    channels, as ``templates_ind.npy`` says), as Phy and Bombcell do. Arbitrary units.
    """
    w = np.asarray(template, dtype=np.float64)
    if whitening_mat_inv is None:
        return w
    if channel_index is not None and w.shape[1] != whitening_mat_inv.shape[0]:
        idx = np.asarray(channel_index)
        return w @ whitening_mat_inv[np.ix_(idx, idx)]
    return w @ whitening_mat_inv


def load_phy(phy_path, offset_s=0, ephys_hz=30000, return_table=False, use_bombcell=False, clock=None,
             as_spiketrains=False):
    """
    Load curated 'good' units from a Kilosort/Phy output folder.

    Spike sample indices are converted to seconds with a :class:`~falknerephys.timeseries.Clock`:
    ``t = (sample / ephys_hz) - offset_s`` by default. All spikes are kept, including any
    that fall before the offset (they get negative times); window them afterwards if needed.

    Good units are those labeled ``good`` in ``cluster_group.tsv`` (:func:`read_labels`). Note
    that before anyone curates, that file holds Kilosort's automatic labels
    (:func:`labels_curated` tells which).

    Parameters
    ----------
    phy_path : str
        Directory containing all Phy output files.
    offset_s : float, optional
        Seconds subtracted from every spike time (e.g. ephys start relative to the reference).
    ephys_hz : float, optional
        Recording sampling rate. Ignored if ``clock`` is given.
    return_table : bool, optional
        Legacy output: return ``(unit_dict, cluster_info_rows)``.
    use_bombcell : bool, optional
        Select good units from the ``bombcell/`` subfolder instead of manual Phy labels.
    clock : Clock, optional
        Full ephys clock (e.g. fitted with ``Clock.from_sync`` to correct drift).
        Overrides ``ephys_hz`` and ``offset_s``.
    as_spiketrains : bool, optional
        Return a :class:`~falknerephys.timeseries.SpikeTrains` with per-unit ``info``
        ('amp', 'depth', 'shank', 'channel').

    Unit metadata comes from Phy's ``cluster_info.tsv`` (columns ``Amplitude``, ``depth``, ``sh``,
    ``ch``, found by name), or, if Phy hasn't written one, from :func:`cluster_metadata`
    (the templates and channel positions). It is ``None`` (``info`` empty) only if neither exists.

    Returns
    -------
    SpikeTrains
        If ``as_spiketrains``.
    (unit_dict, cluster_info_rows)
        If ``return_table``; the rows are ``cluster_info.tsv``'s (None without it).
    (unit_dict, amps, depths, shanks, chans)
        Otherwise. ``unit_dict`` is ``{unit_id_str: spike_times_s}``; the metadata arrays
        are aligned with its key order.
    """
    if clock is None:
        clock = Clock(ephys_hz, t0=-offset_s)

    # Load spike data from Phy folder
    spks = np.load(os.path.join(phy_path, 'spike_times.npy'))
    spk_ids = np.load(os.path.join(phy_path, 'spike_clusters.npy'))

    bc_path = os.path.join(phy_path, 'bombcell')
    if use_bombcell and os.path.exists(bc_path):
        from falknerephys.bombcell import good_units as bombcell_good_units  # only when asked for
        keep_clus = bombcell_good_units(phy_path)
    else:
        if use_bombcell:
            print('Did not find the bombcell folder -> reverting to manual labels...')
        # keep the file's order of the units labeled good
        keep_clus = [c for c, lab in read_labels(phy_path).items() if lab == 'good']
    keep_clus = [int(c) for c in keep_clus]

    st = SpikeTrains.from_samples(spks, spk_ids, clock, unit_ids=keep_clus)
    st = SpikeTrains({str(c): st[c] for c in keep_clus}, name=os.path.basename(os.path.normpath(phy_path)))

    info_path = os.path.join(phy_path, 'cluster_info.tsv')
    if return_table:
        good_info = None
        if os.path.isfile(info_path):
            clus_info = np.loadtxt(info_path, delimiter='\t', skiprows=1, dtype=str, ndmin=2)
            row_of = {int(cid): i for i, cid in enumerate(clus_info[:, 0])}
            good_info = clus_info[[row_of[c] for c in keep_clus], :]
        return st.to_dict(), good_info

    amps = depths = shanks = chans = None
    info = read_cluster_tsv(info_path)
    if info is not None:
        row_of = {c: i for i, c in enumerate(_cluster_ids(info['cluster_id']))}
        rows = [row_of[c] for c in keep_clus]
        col = lambda name: info[name][rows].astype(float)
        amps, depths = col('Amplitude'), col('depth')
        shanks, chans = col('sh').astype(int), col('ch').astype(int)
    else:
        meta = cluster_metadata(phy_path, keep_clus)
        if meta is not None:
            amps, depths, shanks, chans = meta['amp'], meta['depth'], meta['shank'], meta['channel']

    if as_spiketrains:
        if amps is not None:
            st.info = {'amp': amps, 'depth': depths, 'shank': shanks, 'channel': chans}
        return st
    return st.to_dict(), amps, depths, shanks, chans
