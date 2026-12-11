"""
First-look analyses of a sorting: unit firing rates and low-dimensional population embeddings.

These are the library functions behind the GUI's Analysis tab, and work the same from scripts::

    units, duration = sorting_units(phy_dir, units="good")
    rates = unit_rates(units, bin_s=0.01, smooth_s=0.1, t_end=duration)   # TimeSeries, Hz
    emb = embed_rates(rates, method="pca", n_components=3)

Times are seconds on the probe's own clock (sample 0 of the ``.ap.bin`` is t = 0,
``curation.sorting_clock``). The embeddings themselves come from ``modeling.act_embed``.
"""
import numpy as np

from falknerephys.timeseries import SpikeTrains

UNIT_SETS = ("good", "good+mua", "all")
KERNELS = ("gaussian", "boxcar", None)
EMBED_METHODS = ("pca", "umap", "tsne")


def sorting_units(phy_path, units="good"):
    """
    A sorting's units as :class:`SpikeTrains` (keys: int cluster IDs) on the probe clock, and the
    recording's duration in seconds.

    ``units``: ``"good"`` (labeled good in ``cluster_group.tsv``, curated or Kilosort's, as
    ``load_phy`` keeps them), ``"good+mua"``, or ``"all"`` (every cluster with spikes, noise
    included). ``info`` holds ``amp``, ``depth``, ``shank``, ``channel`` from the templates
    (``io.spikes.cluster_metadata``) when the sorting has them.
    """
    import os

    from falknerephys.curation import sorting_clock
    from falknerephys.io.spikes import cluster_metadata, read_labels
    if units not in UNIT_SETS:
        raise ValueError(f"units must be one of {UNIT_SETS}, not {units!r}")
    clock, duration, _, _ = sorting_clock(phy_path)
    samples = np.load(os.path.join(phy_path, "spike_times.npy")).astype(np.int64).ravel()
    clusters = np.load(os.path.join(phy_path, "spike_clusters.npy")).astype(np.int64).ravel()
    present = np.unique(clusters)
    if units == "all":
        ids = present.tolist()
    else:
        want = {"good"} if units == "good" else {"good", "mua"}
        labels = read_labels(phy_path)
        ids = [int(c) for c in present if labels.get(int(c)) in want]
    info = {}
    meta = cluster_metadata(phy_path, ids) if ids else None
    if meta is not None:
        info = {k: meta[k] for k in ("amp", "depth", "shank", "channel")}
    st = SpikeTrains.from_samples(samples, clusters, clock, unit_ids=ids, info=info,
                                  name=os.path.basename(os.path.normpath(phy_path)))
    return st, duration


def unit_rates(spiketrains, bin_s=0.01, smooth_s=0.1, kernel="gaussian", t_start=0.0, t_end=None):
    """
    Firing rates (Hz) of every unit on one grid of ``bin_s`` bins, ``[t_start, t_end)``.

    ``kernel``: ``"gaussian"`` (``smooth_s`` spans +/-3 SD), ``"boxcar"`` (``smooth_s`` full width),
    or ``None`` / ``smooth_s=0`` for the binned rate without smoothing. ``t_end`` defaults to
    the last spike. Returns a :class:`TimeSeries` ``(n_bins, n_units)``, channels = unit IDs.
    """
    if bin_s <= 0:
        raise ValueError("bin_s must be > 0")
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}, not {kernel!r}")
    if not spiketrains.n_units:
        raise ValueError("No units to bin")
    if t_end is None:
        t_end = spiketrains.t_span()[1] + bin_s
    if not smooth_s or smooth_s < bin_s:
        kernel = None
    return spiketrains.firing_rate(1.0 / bin_s, t_start, t_end, kernel=kernel, width_s=smooth_s or 0.0)


def normalize_rates(data, how="zscore"):
    """Per-unit (column) normalization of a ``(time, units)`` array: ``"zscore"``, ``"max"``
    (divide by each unit's peak) or ``None``. Constant units become 0."""
    x = np.asarray(data, dtype=np.float64)
    if how is None:
        return x
    if how == "zscore":
        sd = x.std(axis=0)
        return np.divide(x - x.mean(axis=0), sd, out=np.zeros_like(x), where=sd > 0)
    if how == "max":
        mx = x.max(axis=0)
        return np.divide(x, mx, out=np.zeros_like(x), where=mx > 0)
    raise ValueError(f"how must be 'zscore', 'max' or None, not {how!r}")


def embed_rates(rates, method="pca", n_components=3, zscore=True, max_points=None,
                umap_neighbors=15, umap_min_dist=0.1, random_state=42):
    """
    Embed population activity (one point per time bin) with PCA, UMAP or t-SNE
    (``modeling.act_embed``).

    Units that never fire in the window are dropped. With ``zscore``, each unit is z-scored
    first, so high-rate units don't dominate. ``max_points`` keeps that many time bins, evenly
    spaced, for UMAP/t-SNE on long recordings (PCA is cheap, but is thinned the same way).
    t-SNE is limited to 3 components.

    Returns a dict: ``coords`` ``(n_points, n_components)``, ``times`` (s) of those points,
    ``unit_ids`` used, ``method``, and for PCA ``explained_variance_ratio`` and
    ``loadings`` ``(n_components, n_units)``.
    """
    from falknerephys.modeling import act_embed
    if method not in EMBED_METHODS:
        raise ValueError(f"method must be one of {EMBED_METHODS}, not {method!r}")
    x = np.asarray(rates.data, dtype=np.float64)
    t = rates.times
    active = x.std(axis=0) > 0
    if active.sum() < 2:
        raise ValueError("Need at least 2 units with varying rates to embed")
    x = x[:, active]
    ids = [u for u, a in zip(rates.channels, active) if a]
    if max_points and len(x) > max_points:
        keep = np.unique(np.linspace(0, len(x) - 1, int(max_points)).round().astype(int))
        x, t = x[keep], t[keep]
    if zscore:
        x = normalize_rates(x, "zscore")
    n_components = int(max(1, min(n_components, x.shape[1], len(x) - 1, 3 if method == "tsne" else n_components)))
    if len(x) < 5:
        raise ValueError("Too few time bins to embed: use smaller bins or a longer window")
    coords, model = act_embed(x, method=method, n_comp=n_components, umap_nn=min(umap_neighbors, len(x) - 1),
                              umap_mind=umap_min_dist, random_state=random_state)
    out = {"coords": np.asarray(coords), "times": t, "unit_ids": ids, "method": method}
    if method == "pca":
        out["explained_variance_ratio"] = model.explained_variance_ratio_
        out["loadings"] = model.components_
    return out
