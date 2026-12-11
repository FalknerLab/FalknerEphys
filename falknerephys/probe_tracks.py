"""
Probe and shank tracks from registered histology: where each shank went, its tip, and the atlas
position and region of every recorded channel. Plan and decisions: ``docs/features/probe-segmentation.md``.

Coordinates are µm in the atlas volume brainreg writes (``downsampled_standard.tiff``): axis order
(AP, DV, ML) for the Allen atlas ('asr': AP increases posteriorly, DV ventrally), voxel ``i`` at
``i * vox_um``, the convention of brainglobe's ``structure_from_coords(..., microns=True)``.

Model: a probe is a comb of N shanks in one plane (N and spacing from the probe's ``.meta``;
NP1 is N = 1). The comb is fitted first (direction, plane, position, a spacing scale for
warp), then each shank as a smooth curve allowed to leave the comb by a liberal amount, since
shanks bend in tissue. Automatic segmentation finds the points it fits from the image
(:func:`track_points`); manual segmentation will give clicked points to the same fit
(:func:`fit_probe`).

numpy/scipy only at import; the atlas, pandas, sklearn and matplotlib load inside the
functions that need them.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

SHANK_ORDERS = ("PostToAnt", "AntToPost", "LatToMed", "MedToLat")
TRACKS_FILE = "probe_tracks.json"
CHANNELS_FILE = "channel_locations.tsv"
STEP_UM = 10.0  # sampling step along a shank


# ----------------------------------------------------------------------------- geometry and results

@dataclass
class ProbeGeometry:
    """A probe's layout in its own plane: x across the shanks, y up the shank (µm)."""
    shank_tips: np.ndarray            # (n_shanks, 2): x, y of each shank's tip
    contact_xy: np.ndarray = None     # (n, 2) in file-column order; None if only the tracks are wanted
    contact_shank: np.ndarray = None  # (n,)
    part_number: str = ""
    thickness_um: float = None

    def __post_init__(self):
        self.shank_tips = np.atleast_2d(np.asarray(self.shank_tips, dtype=np.float64))
        if self.contact_xy is not None:
            self.contact_xy = np.asarray(self.contact_xy, dtype=np.float64)
            self.contact_shank = np.asarray(self.contact_shank, dtype=np.int64)

    @property
    def n_shanks(self):
        return len(self.shank_tips)

    @property
    def shank_x(self):
        """Each shank's x relative to the shanks' mean (µm)."""
        x = self.shank_tips[:, 0]
        return x - x.mean()

    @property
    def pitch(self):
        """Smallest distance between neighboring shanks (µm); None for one shank."""
        return float(np.diff(np.sort(self.shank_tips[:, 0])).min()) if self.n_shanks > 1 else None

    @classmethod
    def from_meta(cls, meta_path):
        from falknerephys.io.probe import probe_layout
        L = probe_layout(meta_path)
        return cls(L["shank_tips"], L["contact_xy"], L["contact_shank"], L["part_number"], L["thickness_um"])


@dataclass
class ProbeSpec:
    """What is known about one implanted probe before segmenting."""
    geometry: ProbeGeometry
    name: str = "imec0"
    shank_order: str = "PostToAnt"   # which way shank 0 -> N-1 runs in the brain
    insertion_depth_um: float = None  # optional, from the brain surface along the track; else the signal's end
    near_um: tuple = None             # optional rough (AP, DV, ML) µm, to tell probes apart
    meta_path: str = None             # the .ap.meta the geometry came from, kept with the tracks

    def __post_init__(self):
        if self.shank_order not in SHANK_ORDERS:
            raise ValueError(f"shank_order must be one of {SHANK_ORDERS}, not {self.shank_order!r}")

    @classmethod
    def from_meta(cls, meta_path, **kw):
        """Spec from a probe's ``.ap.meta``; ``name`` defaults to its ``imecN`` and is kept with its path."""
        if kw.get("name") is None:
            kw["name"] = probe_name(meta_path)
        return cls(ProbeGeometry.from_meta(meta_path), meta_path=str(meta_path), **kw)

    @classmethod
    def from_dict(cls, d):
        """Spec from JSON-able settings: ``{"meta": path, "name", "shank_order", "insertion_depth_um", "near_um"}``."""
        d = dict(d)
        meta = d.pop("meta")
        depth = d.get("insertion_depth_um")
        d["insertion_depth_um"] = None if depth in (None, "") else float(depth)
        if d.get("near_um") is not None:
            d["near_um"] = tuple(float(v) for v in d["near_um"])
        return cls.from_meta(meta, **{k: v for k, v in d.items() if v is not None or k == "insertion_depth_um"})


def probe_name(meta_path):
    """``run_g0_t0.imec1.ap.meta`` -> ``imec1`` (the file's name up to its band otherwise)."""
    parts = Path(meta_path).name.split(".")
    imec = [p for p in parts if p.startswith("imec")]
    return imec[-1] if imec else parts[0]


@dataclass
class ShankTrack:
    """One shank's track: ``points`` from the brain entry (or top of the signal) down to ``tip``."""
    shank: int
    points: np.ndarray       # (m, 3) µm, every STEP_UM along the curve, entry -> tip
    tip: np.ndarray          # (3,) µm, the tip used (insertion depth if given, else the signal's end)
    signal_tip: np.ndarray   # (3,) µm, where the signal ends along the curve (None if no image was used)
    entry: np.ndarray        # (3,) µm, where the curve enters the brain (top of the signal without a brain mask)
    n_points: int = 0        # track points fitted
    rms_um: float = None     # distance of the track points from the fitted curve
    max_bend_um: float = None  # largest distance of the curve from the comb


@dataclass
class ProbeTrack:
    name: str
    shank_order: str
    shanks: list
    direction: np.ndarray    # unit vector along the probe, into the brain
    plane_axis: np.ndarray   # unit vector from shank 0 toward shank N-1 (perpendicular to direction)
    spacing_scale: float     # fitted shank spacing / the probe's spacing
    geometry: ProbeGeometry = None
    insertion_depth_um: float = None
    tip_method: str = "signal"
    warnings: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    meta_path: str = None    # the probe's .ap.meta, for channel tables

    @property
    def tips(self):
        return np.array([s.tip for s in self.shanks])

    def to_dict(self):
        g = self.geometry
        return {
            "name": self.name, "shank_order": self.shank_order, "tip_method": self.tip_method,
            "insertion_depth_um": self.insertion_depth_um, "direction": self.direction.tolist(),
            "plane_axis": self.plane_axis.tolist(), "spacing_scale": self.spacing_scale,
            "warnings": list(self.warnings), "settings": self.settings, "meta_path": self.meta_path,
            "geometry": None if g is None else {"part_number": g.part_number, "shank_tips": g.shank_tips.tolist(),
                                                "thickness_um": g.thickness_um},
            "shanks": [{"shank": s.shank, "tip": s.tip.tolist(),
                        "signal_tip": None if s.signal_tip is None else s.signal_tip.tolist(),
                        "entry": s.entry.tolist(), "n_points": s.n_points, "rms_um": s.rms_um,
                        "max_bend_um": s.max_bend_um, "points": np.round(s.points, 2).tolist()} for s in self.shanks]}

    @classmethod
    def from_dict(cls, d):
        g = d.get("geometry")
        geom = ProbeGeometry(g["shank_tips"], part_number=g.get("part_number", ""),
                             thickness_um=g.get("thickness_um")) if g else None
        arr = lambda v: None if v is None else np.asarray(v, dtype=np.float64)
        shanks = [ShankTrack(s["shank"], arr(s["points"]), arr(s["tip"]), arr(s.get("signal_tip")),
                             np.asarray(s["entry"]), s.get("n_points", 0), s.get("rms_um"), s.get("max_bend_um"))
                  for s in d["shanks"]]
        return cls(d["name"], d["shank_order"], shanks, np.asarray(d["direction"]), np.asarray(d["plane_axis"]),
                   d["spacing_scale"], geom, d.get("insertion_depth_um"), d.get("tip_method", "signal"),
                   d.get("warnings", []), d.get("settings", {}), d.get("meta_path"))


# ----------------------------------------------------------------------------- image -> track points

def track_mask(volume, min_sig=350, brain_mask=None, min_size=8):
    """Voxels above ``min_sig``, inside ``brain_mask`` if given, without specks under ``min_size`` voxels."""
    m = np.asarray(volume) > min_sig
    if brain_mask is not None:
        m &= brain_mask
    lab, n = ndi.label(m, structure=np.ones((3, 3, 3)))
    if n:
        sizes = np.bincount(lab.ravel())
        keep = sizes >= min_size
        keep[0] = False
        m = keep[lab]
    return m


def main_axis(mask, volume=None, max_voxels=4000):
    """
    The volume axis the tracks run along most: that of the best-supported straight line through
    the masked voxels (RANSAC on a sample of them). Not their principal direction: probes far
    apart, or glow, can spread the signal more across the tracks than along them.
    """
    p = np.argwhere(mask).astype(np.float64)
    if len(p) < 3:
        raise ValueError("Too little signal above the threshold to find tracks: lower min_sig?")
    if len(p) > max_voxels:
        p = p[np.random.default_rng(0).choice(len(p), max_voxels, replace=False)]
    d = _ransac_direction(p, tube_um=2.0, min_sep_um=40.0, n_iter=1500)  # voxel units here
    return int(np.argmax(np.abs(d)))


def track_points(volume, mask, vox_um=25.0, axis=None, min_area=2, max_area_factor=5.0):
    """
    Candidate track points: the intensity-weighted centre of every blob in every slice across
    ``axis`` (default :func:`main_axis`). Blobs much bigger than the typical one (surface glow,
    merged tracks: over ``max_area_factor`` x the median area) and specks under ``min_area``
    voxels are dropped. Returns ``(points (n, 3) µm, mean intensity of each blob (n,))``.
    """
    vol = np.asarray(volume, dtype=np.float32)
    axis = main_axis(mask, vol) if axis is None else int(axis)
    pts, wts, areas = [], [], []
    for i in range(mask.shape[axis]):
        m2 = np.take(mask, i, axis=axis)
        if not m2.any():
            continue
        v2 = np.take(vol, i, axis=axis)
        lab, n = ndi.label(m2, structure=np.ones((3, 3)))
        idx = np.arange(1, n + 1)
        area = ndi.sum(m2, lab, idx)
        mass = ndi.sum(v2, lab, idx)
        cents = np.array(ndi.center_of_mass(v2, lab, idx)).reshape(-1, 2)
        for a, w, c in zip(area, mass, cents):
            p = np.insert(c, axis, i)
            pts.append(p * vox_um)
            wts.append(w / a)
            areas.append(a)
    if not pts:
        return np.zeros((0, 3)), np.zeros(0)
    pts, wts, areas = np.array(pts), np.array(wts), np.array(areas)
    keep = areas >= min_area
    if keep.any():
        keep &= areas <= max_area_factor * np.median(areas[keep])
    return pts[keep], wts[keep]


# ----------------------------------------------------------------------------- fitting

def _perp_basis(d, e=None):
    d = d / np.linalg.norm(d)
    if e is None:
        e = np.cross(d, [0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.cross(d, [1.0, 0.0, 0.0])
    e = e - (e @ d) * d
    e /= np.linalg.norm(e)
    return d, e, np.cross(d, e)


def _weighted_pca_dir(p, w):
    c = np.average(p, axis=0, weights=w)
    cov = ((p - c) * w[:, None]).T @ (p - c) / w.sum()
    return np.linalg.eigh(cov)[1][:, -1], c


def _ransac_direction(p, tube_um=60.0, min_sep_um=1000.0, n_iter=3000, seed=0):
    """
    Direction of the best-supported straight line through the points: lines through random pairs
    at least ``min_sep_um`` apart, scored by the points within ``tube_um`` of them. A shank's track
    gives about one point per slice along its whole length; glow and blobs don't line up like that.
    """
    rng = np.random.default_rng(seed)
    span = np.ptp(p, axis=0).max()
    min_sep = min(min_sep_um, 0.5 * span)
    best, best_v = -1, None
    for _ in range(n_iter):
        i, j = rng.integers(0, len(p), 2)
        v = p[j] - p[i]
        L = np.linalg.norm(v)
        if L < min_sep:
            continue
        v /= L
        r = p - p[i]
        inl = np.linalg.norm(r - np.outer(r @ v, v), axis=1) < tube_um
        if inl.sum() > best:
            best, best_v = inl.sum(), (v, inl)
    if best_v is None:
        return _weighted_pca_dir(p, np.ones(len(p)))[0]
    v, inl = best_v
    return _weighted_pca_dir(p[inl], np.ones(inl.sum()))[0]


def _comb_1d(x, w, xk, pitch, scale_range):
    """Best offset and scale of comb positions ``c + s * xk`` for 1D points (robust to outliers)."""
    best = (np.inf, 0.0, 1.0)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    for s in np.linspace(*scale_range, 36):
        cap = (0.5 * s * pitch) ** 2
        for c in np.arange(lo - s * xk.max(), hi - s * xk.min() + 1, 5.0):
            cost = np.sum(w * np.minimum(np.min((x[:, None] - c - s * xk[None]) ** 2, axis=1), cap))
            if cost < best[0]:
                best = (cost, c, s)
    return best[1], best[2]


def _poly_fit(t, y, w, deg, ridge):
    """Weighted ridge polynomial y(t), t already scaled to about [-1, 1]."""
    A = np.vander(t, deg + 1)
    W = w / w.sum()
    M = A.T @ (A * W[:, None]) + ridge * np.eye(deg + 1)
    return np.linalg.solve(M, A.T @ (W * y))


class _Curve:
    """
    Shank curve: comb line plus polynomial offsets inside the range of its track points; beyond
    that range it runs parallel to the probe (the offset at the end is kept), since a shank's
    unseen part follows the probe rather than the curvature fitted to the part that was seen.
    """

    def __init__(self, base, d, e, n, t0, t1, ce=None, cn=None):
        self.base, self.d, self.e, self.n = base, d, e, n
        self.t0, self.t1 = t0, max(t1, t0 + 1.0)
        self.ce = np.zeros(1) if ce is None else ce
        self.cn = np.zeros(1) if cn is None else cn

    def _u(self, t):
        return 2 * (t - self.t0) / (self.t1 - self.t0) - 1

    def offsets(self, t):
        u = self._u(np.clip(np.atleast_1d(np.asarray(t, dtype=np.float64)), self.t0, self.t1))
        return np.polyval(self.ce, u), np.polyval(self.cn, u)

    def __call__(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        oe, on = self.offsets(t)
        return self.base[None] + t[:, None] * self.d[None] + oe[:, None] * self.e[None] + on[:, None] * self.n[None]


def _comb_update(p, w, labels, d, e, N, xk, scale_range):
    """
    Comb from points with known shanks: the common direction from each shank's points (centred on
    the shank; shanks with 2+ points), then the comb's position, axis and spacing scale from the
    shanks' centres (shanks with 1+ point). Returns ``(d, e, n, origin, s)``.
    """
    dir_k = [k for k in range(N) if (labels == k).sum() >= 2]
    pos_k = [k for k in range(N) if (labels == k).sum() >= 1]
    if not pos_k:
        raise ValueError("No track points close to the probe model: check the threshold and probe type")
    if dir_k:
        r = np.concatenate([p[labels == k] - np.average(p[labels == k], axis=0, weights=w[labels == k]) for k in dir_k])
        rw = np.concatenate([w[labels == k] for k in dir_k])
        d_new = _weighted_pca_dir(r, rw)[0]
        d = d_new if d_new @ d >= 0 else -d_new
    m = np.array([np.average(p[labels == k], axis=0, weights=w[labels == k]) for k in pos_k])
    m_perp = m - np.outer(m @ d, d)
    s = 1.0
    if N > 1 and len(pos_k) >= 2:
        X = np.c_[np.ones(len(pos_k)), xk[pos_k]]
        coef, *_ = np.linalg.lstsq(X, m_perp, rcond=None)
        b = coef[1]
        s = float(np.clip(np.linalg.norm(b), *scale_range))
        e_new = b - (b @ d) * d
        e = e_new / np.linalg.norm(e_new) if np.linalg.norm(e_new) > 0 else e
        origin = coef[0] - (coef[0] @ d) * d
    else:
        e = e - (e @ d) * d
        e /= np.linalg.norm(e)
        origin = m_perp[0] - s * xk[pos_k[0]] * e
    d, e, n = _perp_basis(d, e)
    return d, e, n, origin, s


def fit_probe(points, geometry, weights=None, labels=None, robust=True, scale_range=(0.7, 1.4), max_dev_um=None,
              bend_degree=2, max_bend_um=300.0, ridge=1e-3, iterations=4, trace=None, trace_window_um=75.0,
              seed_fraction=0.4, direction_hint=(0.0, 1.0, 0.0), points_per_degree=6):
    """
    Fit a probe's comb, then each shank's curve, to track points (µm). Points may come from the
    image (:func:`track_points`) or from clicks. Returns a dict with the comb (``direction``,
    ``plane_axis``, ``normal``, ``origin``, ``spacing_scale``), per-shank ``labels`` (-1 =
    rejected) and ``curves`` (callables t -> points), and per-shank quality. Shank order here
    follows ``plane_axis``; :func:`segment_probes` orients it to the requested shank order.

    ``labels``: each point's shank, when known (clicks with their shank, or an automatic track
    being corrected): no point is then reassigned or dropped, and the comb is fitted to the
    shanks' points directly. Otherwise points are assigned to the nearest shank of the comb.

    ``robust`` (image points): start from the best-supported straight line (RANSAC), drop points
    far from every shank (beyond ``max_dev_um``, default 45% of the shank pitch or 150 µm for one
    shank, and beyond 3 robust SDs), and trace each shank (``trace``, default ``robust``): from
    its deepest ``seed_fraction`` of points, point by point in both directions, accepting the
    point nearest a line through its recent points if within ``trace_window_um``, so unevenly
    spaced or bent shanks keep their own points and glow off a shank's path is left out.
    ``robust=False`` (clicks: few points, all meant): start from the points' principal direction
    and keep every point.

    ``direction_hint``: the probe points roughly this way into the brain (default ventral).
    Shanks may bend up to ``max_bend_um`` off the comb, as polynomials of up to ``bend_degree``
    in depth; a shank needs ``points_per_degree`` points per degree (6 for image points; 1 for
    clicks, so two clicks give a straight line through both).
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    w = np.ones(len(p)) if weights is None else np.asarray(weights, dtype=np.float64)
    N, xk, pitch = geometry.n_shanks, geometry.shank_x, geometry.pitch
    hint = np.asarray(direction_hint, dtype=np.float64)
    trace = robust if trace is None else trace

    if labels is not None:
        labels = np.asarray(labels, dtype=int)
        if labels.shape != (len(p),) or (len(p) and (labels.max() >= N or labels.min() < -1)):
            raise ValueError(f"labels must give each point's shank, 0..{N - 1} (or -1 for none)")
        if not any((labels == k).sum() >= 2 for k in range(N)):
            raise ValueError("Need at least two points on one shank to find the probe's direction")
        sel = labels >= 0
        d = _weighted_pca_dir(p[sel], w[sel])[0]
        d = d if d @ hint >= 0 else -d
        d, e, n = _perp_basis(d)
        d, e, n, origin, s = _comb_update(p, w, labels, d, e, N, xk, scale_range)
    else:
        if len(p) < max(2, 2 * N if robust else N + 1):
            raise ValueError(f"Only {len(p)} track points for a {N}-shank probe: no track found")
        max_dev = max_dev_um or ((0.45 * pitch if N > 1 else 150.0) if robust else np.inf)
        d = _ransac_direction(p) if robust else _weighted_pca_dir(p, w)[0]
        if d @ hint < 0:
            d = -d
        q = p - np.outer(p @ d, d)
        if N > 1:  # the comb's axis: spread of the points across the direction, near the best line
            near = np.linalg.norm(q - np.median(q, axis=0), axis=1) < 1.5 * pitch * N
            e0 = _weighted_pca_dir(q[near], w[near])[0] if near.sum() > 3 else _weighted_pca_dir(q, w)[0]
        else:
            e0 = None
        d, e, n = _perp_basis(d, e0)
        if N > 1:
            c, s = _comb_1d(q @ e, w, xk, pitch, scale_range)
            origin = c * e + np.average(q @ n, weights=w) * n
        else:
            s, origin = 1.0, np.average(q, axis=0, weights=w)
        for _ in range(iterations):
            # assign each point to the nearest comb line
            q = p - np.outer(p @ d, d) - origin
            lines = np.outer(s * xk, e)                         # (N, 3) offsets of each line from origin
            dist = np.linalg.norm(q[:, None, :] - lines[None], axis=2)
            labels = np.argmin(dist, axis=1)
            dmin = dist[np.arange(len(p)), labels]
            good = dmin <= max_dev
            if robust and good.sum() > 10:  # drop outliers: beyond 3 robust SDs (at least 50 µm)
                med = np.median(dmin[good])
                mad = 1.4826 * np.median(np.abs(dmin[good] - med))
                good &= dmin <= max(med + 3 * mad, 50.0)
            labels[~good] = -1
            d, e, n, origin, s = _comb_update(p, w, labels, d, e, N, xk, scale_range)
        # let each shank follow its own track: trace it from its deep end (where shanks are
        # cleanest, away from glow at the brain surface) and refit its curve to the points traced
        if trace:
            labels = _trace_shanks(p, d, labels, N, trace_window_um, seed_fraction)

    curves, quality = [], []
    for k in range(N):
        base = origin + s * xk[k] * e
        sel = labels == k
        if not sel.any():
            t_all = p @ d
            curves.append(_Curve(base, d, e, n, t_all.min(), t_all.max()))
            quality.append({"n_points": 0, "rms_um": None, "max_bend_um": 0.0})
            continue
        pk, wk = p[sel], w[sel]
        t = pk @ d
        cur = _Curve(base, d, e, n, t.min(), t.max())
        u = cur._u(t)
        res = pk - base[None] - np.outer(t, d)
        deg = min(bend_degree, max(0, (int(sel.sum()) - 1) // points_per_degree))
        ce = _poly_fit(u, res @ e, wk, deg, ridge)
        cn = _poly_fit(u, res @ n, wk, deg, ridge)
        cur.ce, cur.cn = ce, cn
        oe, on = cur.offsets(np.linspace(cur.t0, cur.t1, 50))
        bend = float(np.max(np.hypot(oe, on)))
        if bend > max_bend_um:  # shrink an implausible bend back toward the comb
            f = max_bend_um / bend
            cur.ce, cur.cn = ce * f, cn * f
            bend = max_bend_um
        rms = float(np.sqrt(np.average(np.sum((cur(t) - pk) ** 2, 1), weights=wk)))
        quality.append({"n_points": int(sel.sum()), "rms_um": rms, "max_bend_um": bend})
        curves.append(cur)
    return {"direction": d, "plane_axis": e, "normal": n, "origin": origin, "spacing_scale": s,
            "labels": labels, "curves": curves, "quality": quality}


def _trace_shanks(p, d, labels, N, window_um, seed_fraction, local_um=750.0):
    """
    Labels from tracing each shank: seeded with the deepest ``seed_fraction`` of its comb points,
    then extended up and down one point at a time. A point claimed by several shanks goes to the
    one whose prediction is nearest; points no shank claims are -1.
    """
    t = p @ d
    claims = np.full((len(p), N), np.inf)
    for k in range(N):
        own = np.flatnonzero(labels == k)
        if len(own) < 3:
            continue
        tk = t[own]
        seed = own[tk >= np.quantile(tk, 1 - seed_fraction)]
        if len(seed) < 3:
            seed = own
        acc_t, acc_p = list(t[seed]), list(p[seed])
        claims[seed, k] = 0.0
        for direction in (-1, 1):  # up (smaller t), then down
            edge = min(acc_t) if direction < 0 else max(acc_t)
            cand = np.flatnonzero((t < edge) if direction < 0 else (t > edge))
            cand = cand[np.argsort(-t[cand] if direction < 0 else t[cand])]
            for i in cand:
                at, ap = np.array(acc_t), np.array(acc_p)
                near = np.abs(at - t[i]) <= local_um
                if near.sum() < 3:
                    near = np.argsort(np.abs(at - t[i]))[:max(3, min(20, len(at)))]
                pts = ap[near]
                c = pts.mean(0)
                v = np.linalg.svd(pts - c, full_matrices=False)[2][0] if len(pts) > 2 else d
                v = v if v @ d >= 0 else -v
                if v @ d < 0.8:  # a local line far off the probe's direction: use the probe's
                    v = d
                pred = c + ((p[i] - c) @ v) * v
                dist = np.linalg.norm(p[i] - pred)
                if dist <= window_um:
                    claims[i, k] = dist
                    acc_t.append(t[i])
                    acc_p.append(p[i])
    out = np.argmin(claims, axis=1)
    out[~np.isfinite(claims.min(axis=1))] = -1
    return out


# ----------------------------------------------------------------------------- tips and entry

def _sample(volume, pts_um, vox_um, radius_vox=1.0, e=None, n=None):
    """Volume values at points (linear), the max over a small cross-section of the shank."""
    vol = np.asarray(volume, dtype=np.float32)
    offs = [np.zeros(3)]
    if e is not None and radius_vox > 0:
        r = radius_vox * vox_um
        offs += [r * v for v in (e, -e, n, -n)]
    vals = [ndi.map_coordinates(vol, ((pts_um + o) / vox_um).T, order=1, mode="constant", cval=0.0) for o in offs]
    return np.max(vals, axis=0)


def _signal_end(profile, t, threshold, start_idx, gap_um):
    """Last sample at or above ``threshold``, going deeper from ``start_idx`` across gaps under ``gap_um``."""
    above = profile >= threshold
    if not above.any():
        return start_idx
    i = start_idx
    if not above[i]:  # the curve's deepest point isn't in signal: walk back up to it
        up = np.flatnonzero(above[:i + 1])
        return int(up[-1]) if len(up) else start_idx
    last, j = i, i
    while j < len(t) - 1:
        j += 1
        if above[j]:
            last = j
        elif t[j] - t[last] > gap_um:
            break
    return last


def _arc_points(curve, t_from, t_to):
    ts = np.arange(t_from, t_to, STEP_UM / 2)
    ts = np.append(ts, t_to)
    pts = curve(ts)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    keep = np.searchsorted(seg, np.arange(0, seg[-1], STEP_UM))
    return np.vstack([pts[np.unique(keep)], pts[-1:]])


def _order_score(tip_pts, order, shape_um):
    """Value that should increase from shank 0 to N-1 for the shank order."""
    ap, ml = tip_pts[:, 0], tip_pts[:, 2]
    lateral = np.abs(ml - shape_um[2] / 2)
    return {"PostToAnt": -ap, "AntToPost": ap, "LatToMed": -lateral, "MedToLat": lateral}[order]


# ----------------------------------------------------------------------------- whole probes

def _detect_groups(points, link_um=400.0, min_points=30, min_fraction=0.05, max_points=5000,
                   direction_hint=(0.0, 1.0, 0.0)):
    """
    Groups of track points that belong together, one per probe: single linkage in the plane
    across the main direction, cut at ``link_um`` (shanks of one probe are closer than that,
    separate probes farther apart); groups under ``min_points`` or ``min_fraction`` of all points
    (specks, stray glow) are dropped. Returns ``(index arrays from low to high ML, direction)``.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial import cKDTree
    d = _ransac_direction(points)  # not PCA: probes far apart would make the spread between them the main axis
    d = d if d @ np.asarray(direction_hint) >= 0 else -d
    q = points - np.outer(points @ d, d)
    sub = np.arange(len(points))
    if len(sub) > max_points:
        sub = np.sort(np.random.default_rng(0).choice(len(points), max_points, replace=False))
    if len(sub) < 2:
        return [np.arange(len(points))], d
    lab_sub = fcluster(linkage(q[sub], "single"), t=link_um, criterion="distance") - 1
    lab = lab_sub[cKDTree(q[sub]).query(q)[1]]  # every point joins its nearest subsampled point's group
    groups = [np.flatnonzero(lab == g) for g in np.unique(lab)]
    groups = [g for g in groups if len(g) >= max(min_points, min_fraction * len(points))]
    return sorted(groups, key=lambda g: points[g, 2].mean()), d


def _estimate_shanks(points, axis):
    """
    Rough shank count of one probe's track points: the most common number of blobs in a slice
    across ``axis`` (the slicing axis of :func:`track_points`). Merged or missing tracks lower it.
    """
    if len(points) == 0:
        return 0
    _, counts = np.unique(np.round(points[:, axis], 3), return_counts=True)
    values, freq = np.unique(counts, return_counts=True)
    return int(values[freq == freq.max()].max())


def detect_probes(volume, vox_um=25.0, min_sig=350.0, brain_mask=None, link_um=400.0, min_points=30):
    """
    How many probes the image shows, before segmenting: groups of track points far apart across
    the insertion direction. Returns one dict per group, from low to high ML: ``n_points``,
    ``centre_um`` and ``deepest_um`` (AP, DV, ML; ``deepest_um`` suits ``ProbeSpec.near_um``) and
    ``n_shanks_est`` (a rough count of separate tracks; bent or merged shanks lower it).
    """
    vol = np.asarray(volume, dtype=np.float32)
    mask = track_mask(vol, min_sig, brain_mask)
    if mask.sum() < 3:
        return []
    axis = main_axis(mask)
    pts, _ = track_points(vol, mask, vox_um, axis)
    if len(pts) < 4:
        return []
    groups, d = _detect_groups(pts, link_um, min_points)
    out = []
    for g in groups:
        pg = pts[g]
        out.append({"n_points": int(len(g)), "centre_um": pg.mean(0).round(1).tolist(),
                    "deepest_um": pg[np.argmax(pg @ d)].round(1).tolist(), "n_shanks_est": _estimate_shanks(pg, axis)})
    return out


def _match_groups(points, groups, specs):
    """Groups in the order of ``specs``: by ``near_um`` hints when every probe has one, else left to right (ML)."""
    if all(s.near_um is not None for s in specs):
        from scipy.optimize import linear_sum_assignment
        # distance from each hint to the group's nearest point
        cost = np.array([[np.min(np.linalg.norm(points[g] - np.asarray(s.near_um), axis=1)) for s in specs]
                         for g in groups])
        gi, si = linear_sum_assignment(cost)
        return [groups[g] for g in gi[np.argsort(si)]]
    return list(groups)  # already from low to high ML


def segment_probes(volume, probes, vox_um=25.0, min_sig=350.0, brain_mask=None, gap_um=150.0, extend_um=1500.0,
                   link_um=400.0, **fit_kw):
    """
    Automatic segmentation: find each probe's shank tracks in a registered volume.

    ``probes``: one :class:`ProbeSpec` per implanted probe (geometry from its ``.meta``, shank
    order, optional insertion depth and, for several probes, an optional ``near_um`` hint;
    otherwise probes are matched left to right by ML). With several probes the track points are
    first split into probe-like groups (:func:`detect_probes`); if their number differs from the
    probes given, this stops with what it found rather than guess. ``brain_mask``: voxels inside
    the brain (removes glow outside it and gives the entry point). Tips are where the signal ends
    along each shank (gaps under ``gap_um`` are bridged), or at ``insertion_depth_um`` from the
    entry when given. Other keywords go to :func:`fit_probe`. Returns a list of :class:`ProbeTrack`.
    """
    vol = np.asarray(volume, dtype=np.float32)  # once: sampling and slicing then copy nothing
    if isinstance(probes, ProbeSpec):
        probes = [probes]
    shape_um = np.array(vol.shape) * vox_um
    mask = track_mask(vol, min_sig, brain_mask)
    where = "inside the brain " if brain_mask is not None else ""
    if mask.sum() < 3:
        raise ValueError(f"No signal above {min_sig} {where}to segment: lower min_sig?")
    axis = main_axis(mask)
    pts, _ = track_points(vol, mask, vox_um, axis)
    wts = np.ones(len(pts))  # one vote per blob: bright glow must not outweigh a faint track
    if len(pts) == 0:
        raise ValueError(f"No signal above {min_sig} {where}to segment: lower min_sig?")
    extra = []
    if len(probes) == 1:
        groups = [np.arange(len(pts))]
        found, _ = _detect_groups(pts, link_um) if len(pts) >= 4 else ([], None)
        found = sorted(found, key=len, reverse=True)
        if len(found) > 1 and len(found[1]) >= 0.3 * len(found[0]):
            groups = [found[0]]
            extra.append(f"the image shows {len(found)} probe-like groups of tracks but one probe was given: "
                         f"fitted the largest; give every probe to fit them all (detect_probes)")
    else:
        groups, _ = _detect_groups(pts, link_um)
        if len(groups) != len(probes):
            summary = "; ".join(f"{len(g)} points around AP/DV/ML {np.round(pts[g].mean(0)).astype(int).tolist()} µm"
                                for g in groups)
            raise ValueError(f"Found {len(groups)} probe-like groups of tracks but {len(probes)} probes were given "
                             f"({summary or 'none'}). Check the probes, min_sig, or segment them one at a time.")
        groups = _match_groups(pts, groups, probes)
    settings = {"mode": "auto", "min_sig": min_sig, "vox_um": vox_um, "gap_um": gap_um, **dict(fit_kw)}
    out = []
    for spec, g in zip(probes, groups):
        fit = fit_probe(pts[g], spec.geometry, wts[g], **fit_kw)
        fit = _orient(fit, pts[g], spec, wts[g], shape_um, fit_kw)
        warnings = list(extra)
        n_est = _estimate_shanks(pts[g], axis)
        if spec.geometry.n_shanks == 1 and n_est > 1:
            warnings.append(f"the tracks look like {n_est} separate shanks, but {spec.name} has one: check the probe")
        out.append(_build_track(fit, pts[g], spec, vol, vox_um, min_sig, brain_mask, gap_um, extend_um, "signal",
                                settings, warnings, min_points_warn=8))
    return out


def _orient(fit, pts, spec, wts, shape_um, fit_kw):
    """Shank 0 -> N-1 as the spec's shank order asks (histology can't tell a probe from its mirror image)."""
    N = spec.geometry.n_shanks
    if N > 1:
        ends = np.array([c(c.t1)[0] for c in fit["curves"]])
        score = _order_score(ends, spec.shank_order, shape_um)
        if np.polyfit(np.arange(N), score, 1)[0] < 0:
            return _flip_fit(pts, spec.geometry, wts, fit_kw)
    return fit


def _build_track(fit, pts, spec, vol, vox_um, min_sig, brain_mask, gap_um, extend_um, tip_mode, settings,
                 warnings, min_points_warn=0, tip_points=None):
    """
    A :class:`ProbeTrack` from a fit: per shank, the signal's end (with a volume), the entry (brain
    mask, else the top of its points) and the tip, by ``tip_mode``: 'signal' (where the signal
    ends), 'clicks' (its deepest point), or the spec's insertion depth when given (overrides both).
    ``tip_points``: {shank: point} tips given outright (a click marked as a tip).
    """
    geom = spec.geometry
    N = geom.n_shanks
    d, e, n = fit["direction"], fit["plane_axis"], fit["normal"]
    labels = fit["labels"]
    tip_points = tip_points or {}
    rows = []
    for k, cur in enumerate(fit["curves"]):
        own = labels == k
        t_pts = pts[own] @ d
        t_deep = float(t_pts.max()) if own.any() else None
        ts = np.arange(cur.t0 - 3000.0, cur.t1 + extend_um, STEP_UM)
        line = cur(ts)
        t_sig = None
        if vol is not None:
            prof = ndi.gaussian_filter1d(_sample(vol, line, vox_um, 1.0, e, n), 1.5)
            # the signal reaches at least the deepest point on this shank (the curve's end can sit a
            # little off a thin track, so the profile alone may stop short of it)
            start = min(int(np.searchsorted(ts, cur.t1 if t_deep is None else t_deep)), len(ts) - 1)
            t_sig = float(ts[max(_signal_end(prof, ts, min_sig, start, gap_um), start)])
        t_entry = None
        if brain_mask is not None:
            stop = t_sig if t_sig is not None else (t_deep if t_deep is not None else cur.t1)
            inside = ndi.map_coordinates(brain_mask.astype(np.float32), (line / vox_um).T, order=0, mode="constant") > 0
            first = np.flatnonzero(inside & (ts <= stop))
            t_entry = float(ts[first[0]]) if len(first) else None
        if t_entry is None:
            t_entry = float(t_pts.min()) if own.any() else None
        rows.append({"k": k, "cur": cur, "q": fit["quality"][k], "t_deep": t_deep, "t_sig": t_sig, "t_entry": t_entry})
    # a shank with nothing of its own sits level with the others (tips are level on the probe)
    for key in ("t_deep", "t_sig", "t_entry"):
        have = [r[key] for r in rows if r[key] is not None]
        for r in rows:
            if r[key] is None and have:
                r[key] = float(np.median(have))
    method = "insertion_depth" if spec.insertion_depth_um is not None else tip_mode
    if method == "signal" and vol is None:
        raise ValueError("tip='signal' needs the volume")
    t_entry_med = float(np.median([r["t_entry"] for r in rows if r["t_entry"] is not None] or [0.0]))
    shanks = []
    for r in rows:
        k, cur, q = r["k"], r["cur"], r["q"]
        if method == "insertion_depth":
            t_tip = t_entry_med + float(spec.insertion_depth_um)
        elif k in tip_points:
            t_tip = float(np.asarray(tip_points[k]) @ d)
        elif method == "signal":
            t_tip = r["t_sig"]
        else:
            t_tip = r["t_deep"] if r["t_deep"] is not None else cur.t1
        te = min(r["t_entry"] if r["t_entry"] is not None else cur.t0, t_tip - STEP_UM)
        if 0 < q["n_points"] < min_points_warn or (min_points_warn and q["n_points"] == 0):
            warnings.append(f"shank {k}: only {q['n_points']} track points; its track may be missing or merged")
        sig = cur(r["t_sig"])[0] if r["t_sig"] is not None else None
        shanks.append(ShankTrack(k, _arc_points(cur, te, t_tip), cur(t_tip)[0], sig, cur(te)[0],
                                 q["n_points"], q["rms_um"], q["max_bend_um"]))
    sig_t = [s.signal_tip @ d for s in shanks if s.signal_tip is not None]
    if N > 1 and len(sig_t) > 1 and np.ptp(sig_t) > 300:
        warnings.append(f"signal ends of the shanks differ by {np.ptp(sig_t):.0f} µm along the probe "
                        f"(tips are level on the probe): check the tips or give an insertion depth")
    if N > 1 and not 0.75 <= fit["spacing_scale"] <= 1.3:
        warnings.append(f"shank spacing is {fit['spacing_scale']:.2f}x the probe's: strong warp or wrong probe type")
    return ProbeTrack(spec.name, spec.shank_order, shanks, d, e, float(fit["spacing_scale"]), geom,
                      spec.insertion_depth_um, method, warnings, dict(settings), spec.meta_path)


def _flip_fit(pts, geom, wts, fit_kw):
    """
    Refit with shank 0 at the other end of the comb: fit the mirrored probe (shank j of the
    mirror is real shank N-1-j at x -> -x), then express the result in the real probe's terms.
    Positions are unchanged; the plane axis and normal, and the offsets along them, change sign.
    """
    N = geom.n_shanks
    mirrored = ProbeGeometry(np.c_[-geom.shank_tips[::-1, 0], geom.shank_tips[::-1, 1]])
    f = fit_probe(pts, mirrored, wts, **fit_kw)
    f["curves"], f["quality"] = f["curves"][::-1], f["quality"][::-1]
    f["labels"] = np.where(f["labels"] >= 0, N - 1 - f["labels"], -1)
    f["plane_axis"], f["normal"] = -f["plane_axis"], -f["normal"]
    for c in f["curves"]:
        c.e, c.n, c.ce, c.cn = -c.e, -c.n, -c.ce, -c.cn
    return f


def _nearest_curve(points, fit, margin_um=500.0):
    """For each point, the shank whose fitted curve passes nearest."""
    t = points @ fit["direction"]
    ts = np.arange(t.min() - margin_um, t.max() + margin_um + STEP_UM, STEP_UM)
    dist = np.array([np.min(np.linalg.norm(points[:, None] - c(ts)[None], axis=2), axis=1) for c in fit["curves"]])
    return np.argmin(dist, axis=0)


def _nearest_shank(points, track):
    """For each point, the shank of ``track`` whose curve passes nearest."""
    dist = np.array([np.min(np.linalg.norm(points[:, None] - np.vstack([s.points, s.tip[None]])[None], axis=2), axis=1)
                     for s in track.shanks])
    return np.argmin(dist, axis=0)


def fit_manual(clicks, spec, shanks=None, tips=None, volume=None, vox_um=25.0, brain_mask=None, base=None,
               tip="clicks", min_sig=350.0, gap_um=150.0, extend_um=1500.0, click_weight=10.0, **fit_kw):
    """
    Manual segmentation: a probe's track from clicked points, each a full 3D point (µm, atlas
    space: a plane plus a position in it, so nothing is paired across views), through the same
    model as the automatic segmentation.

    ``shanks``: each click's shank, or None / -1 where not given (the fit assigns those to the
    nearest shank of the comb; with no shank given at all, the spec's shank order then orients
    the probe). ``tips``: True for clicks that mark a shank's tip. ``base``: an automatic
    :class:`ProbeTrack` to correct: its shanks' points join the clicks (clicks count
    ``click_weight`` times as much; one without a shank goes to the nearest shank), so a few
    clicks can pull a shank onto its track or move a tip. ``tip``: each shank's tip is a click
    marked as its tip, else its deepest point ('clicks'), or where the signal ends ('signal',
    needs ``volume``); the spec's insertion depth overrides both. ``brain_mask`` gives the
    entry points (else the top click). Returns a :class:`ProbeTrack`.
    """
    c = np.asarray(clicks, dtype=np.float64).reshape(-1, 3)
    N = spec.geometry.n_shanks
    lab = np.full(len(c), -1) if shanks is None else np.array([-1 if s is None else int(s) for s in shanks])
    is_tip = np.zeros(len(c), bool) if tips is None else np.asarray(tips, bool)
    if len(lab) != len(c) or len(is_tip) != len(c):
        raise ValueError("shanks and tips need one entry per click")
    if (lab >= N).any():
        raise ValueError(f"{spec.name} has {N} shank(s): shank numbers are 0..{N - 1}")
    fit_kw = {"robust": False, "points_per_degree": 1, **fit_kw}
    vol = None if volume is None else np.asarray(volume, dtype=np.float32)
    shape_um = (np.array(vol.shape) if vol is not None else np.array([528, 320, 456])) * vox_um
    w = np.full(len(c), float(click_weight))
    if base is not None:
        if len(base.shanks) != N:
            raise ValueError(f"The track to correct has {len(base.shanks)} shanks; {spec.name} has {N}")
        if (lab < 0).any():
            lab[lab < 0] = _nearest_shank(c[lab < 0], base)
        bp = [np.vstack([s.points[::5], s.tip[None]]) for s in base.shanks]  # every 50 µm, and the tip
        pts = np.vstack(bp + [c])
        labels = np.concatenate([np.full(len(b), s.shank) for b, s in zip(bp, base.shanks)] + [lab])
        wts = np.concatenate([np.ones(len(pts) - len(c)), w])
        fit = fit_probe(pts, spec.geometry, wts, labels=labels, **fit_kw)
    else:
        pts, wts = c, w
        if (lab >= 0).all():
            fit = fit_probe(pts, spec.geometry, wts, labels=lab, **fit_kw)
        else:
            fit = fit_probe(pts, spec.geometry, wts, **fit_kw)
            if (lab < 0).all():
                fit = _orient(fit, pts, spec, wts, shape_um, fit_kw)
            else:  # some shanks given: the rest go to the nearest shank of a fit to the given ones
                try:
                    f0 = fit_probe(pts, spec.geometry, wts, labels=lab, **fit_kw)
                    near = _nearest_curve(pts, f0)
                except ValueError:  # too few given to fit: the comb's assignment, numbered as the given ones
                    near = fit["labels"]
                    known = lab >= 0
                    if np.mean((N - 1 - near[known]) == lab[known]) > np.mean(near[known] == lab[known]):
                        near = np.where(near >= 0, N - 1 - near, -1)
                fit = fit_probe(pts, spec.geometry, wts, labels=np.where(lab >= 0, lab, near), **fit_kw)
    # clicked tips (the deepest one marked on a shank)
    tip_points = {}
    for k in range(N):
        sel = is_tip & (fit["labels"][-len(c):] == k)
        if sel.any():
            tip_points[k] = c[sel][np.argmax(c[sel] @ fit["direction"])]
    settings = {"mode": "manual" if base is None else "manual+auto", "n_clicks": int(len(c)), "vox_um": vox_um,
                "min_sig": min_sig}
    return _build_track(fit, pts, spec, vol, vox_um, min_sig, brain_mask, gap_um, extend_um, tip, settings, [],
                        tip_points=tip_points)


# ----------------------------------------------------------------------------- channels

def channel_locations(track, geometry=None, atlas=None, volume=None, vox_um=25.0):
    """
    Atlas position of every channel of a recording on this probe: each contact sits up its
    shank's curve from the tip by its height above the tip (arc length), and across the shank
    plane by its x offset from the shank's tip. ``geometry`` (with contacts) is the recording's
    (default: the track's, if it has contacts), so the recorded bank is used. ``atlas`` (a
    brainglobe atlas or its name) adds each channel's region; ``volume`` its signal.

    Returns a pandas DataFrame: channel, shank, x_um, y_um (on the probe), ap_um, dv_um, ml_um,
    depth_um (along the track from the brain entry), and region / signal when asked.
    """
    import pandas as pd
    g = geometry if geometry is not None else track.geometry
    if g is None or g.contact_xy is None:
        raise ValueError("Need the probe's contacts: pass geometry=ProbeGeometry.from_meta(the recording's .ap.meta)")
    if g.n_shanks != len(track.shanks):
        raise ValueError(f"The recording's probe has {g.n_shanks} shanks; the track has {len(track.shanks)}")
    rows = []
    for c, ((x, y), k) in enumerate(zip(g.contact_xy, g.contact_shank)):
        s = track.shanks[k]
        up = np.vstack([s.tip[None], s.points[::-1]])           # tip -> entry
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(up, axis=0), axis=1))]
        h = y - g.shank_tips[k, 1]
        if h <= seg[-1]:
            pos = np.array([np.interp(h, seg, up[:, a]) for a in range(3)])
        else:  # above the entry: continue straight
            v = up[-1] - up[-2] if len(up) > 1 else -track.direction
            pos = up[-1] + (h - seg[-1]) * v / np.linalg.norm(v)
        pos = pos + (x - g.shank_tips[k, 0]) * track.plane_axis
        depth = float(seg[-1] - min(h, seg[-1])) if h <= seg[-1] else -(h - seg[-1])
        rows.append((c, int(k), x, y, *pos, depth))
    df = pd.DataFrame(rows, columns=["channel", "shank", "x_um", "y_um", "ap_um", "dv_um", "ml_um", "depth_um"])
    if atlas is not None:
        if isinstance(atlas, str):
            from brainglobe_atlasapi import BrainGlobeAtlas
            atlas = BrainGlobeAtlas(atlas, check_latest=False)
        regions = []
        for p in df[["ap_um", "dv_um", "ml_um"]].to_numpy():
            try:
                regions.append(atlas.structure_from_coords(p, microns=True, as_acronym=True))
            except (IndexError, KeyError):
                regions.append("outside")
        df["region"] = [r if r else "outside" for r in regions]
    if volume is not None:
        df["signal"] = _sample(volume, df[["ap_um", "dv_um", "ml_um"]].to_numpy(), vox_um, 0)
    return df


def region_runs(df):
    """
    Per shank, from the tip up, the runs of consecutive channels in the same region of a channel
    table with regions: ``[{"shank", "region", "n", "depth_from_um", "depth_to_um"}]`` (depth along the track).
    """
    out = []
    for k, g in df.sort_values(["shank", "y_um"]).groupby("shank", sort=True):
        reg, dep = g["region"].to_list(), g["depth_um"].to_numpy()
        start = 0
        for i in range(1, len(reg) + 1):
            if i == len(reg) or reg[i] != reg[start]:
                out.append({"shank": int(k), "region": reg[start], "n": i - start,
                            "depth_from_um": round(float(dep[start]), 1), "depth_to_um": round(float(dep[i - 1]), 1)})
                start = i
    return out


# ----------------------------------------------------------------------------- files

def save_tracks(tracks, out_dir):
    """Write tracks to ``<out_dir>/probe_tracks.json``; returns the path."""
    path = Path(out_dir) / TRACKS_FILE
    path.write_text(json.dumps({"probes": [t.to_dict() for t in tracks]}, indent=1))
    return path


def load_tracks(path):
    """Tracks from a ``probe_tracks.json`` (or the folder holding it)."""
    path = Path(path)
    if path.is_dir():
        path = path / TRACKS_FILE
    return [ProbeTrack.from_dict(d) for d in json.loads(path.read_text())["probes"]]


def write_channel_locations(df, out_dir, name=CHANNELS_FILE):
    """Write a channel table as TSV (next to the sorting); returns the path."""
    path = Path(out_dir) / name
    df.to_csv(path, sep="\t", index=False, float_format="%.1f")
    return path


def tracks_from_legacy(npz_path, n_shanks=4, name="imec0", shank_order="PostToAnt"):
    """
    A :class:`ProbeTrack` from an old ``shank_locations.npz`` (``register.auto/manual_segment_tracks``):
    a straight line through each shank's saved channel positions (``chan_ccf``, blocks of
    channels per shank), from the shallowest channel to the deepest. The old files' tips left
    out the tip offset, so treat these tips as approximate.
    """
    d = np.load(npz_path)
    chan = d["chan_ccf"]
    if len(chan) == 0:
        raise ValueError(f"{npz_path} has no channel positions")
    per = len(chan) // n_shanks
    shanks, dirs = [], []
    for k in range(n_shanks):
        p = chan[per * k:per * (k + 1), 1:]
        v, c = _weighted_pca_dir(p, np.ones(len(p)))
        v = v if v[1] >= 0 else -v
        t = (p - c) @ v
        top, tip = c + t.min() * v, c + t.max() * v
        pts = np.linspace(top, tip, max(2, int(np.linalg.norm(tip - top) / STEP_UM) + 1))
        shanks.append(ShankTrack(k, pts, tip, tip.copy(), top, len(p), None, None))
        dirs.append(v)
    d0 = np.mean(dirs, axis=0)
    d0 /= np.linalg.norm(d0)
    e = shanks[-1].tip - shanks[0].tip if n_shanks > 1 else np.cross(d0, [0, 0, 1.0])
    _, e, _ = _perp_basis(d0, e)
    return ProbeTrack(name, shank_order, shanks, d0, e, 1.0, None, None, "legacy",
                      ["converted from shank_locations.npz: straight lines through saved channels"], {})


# ----------------------------------------------------------------------------- registration folder

CLICKS_FILE = "probe_clicks.json"


def brain_mask(atlas_name="allen_mouse_25um", dilate_vox=2):
    """Voxels inside the brain in atlas space (annotation > 0), dilated by ``dilate_vox``."""
    from brainglobe_atlasapi import BrainGlobeAtlas
    ann = np.asarray(BrainGlobeAtlas(atlas_name, check_latest=False).annotation)
    m = ann > 0
    return ndi.binary_dilation(m, iterations=dilate_vox) if dilate_vox else m


def registration_atlas(out_dir):
    """``(atlas name, voxel µm)`` of a brainreg output folder (from ``brainreg.json``; default the 25 µm Allen atlas)."""
    path = Path(out_dir) / "brainreg.json"
    meta = json.loads(path.read_text()) if path.is_file() else {}
    name = meta.get("atlas", "allen_mouse_25um")
    tail = name.rsplit("_", 1)[-1]
    vox = float(tail[:-2]) if tail.endswith("um") and tail[:-2].replace(".", "").isdigit() else 25.0
    return name, vox


def _registration_volume(out_dir):
    import tifffile
    path = Path(out_dir) / "downsampled_standard.tiff"
    if not path.is_file():
        raise FileNotFoundError(f"No {path.name} in {out_dir}: has brainreg finished?")
    return tifffile.imread(path)


def _as_specs(probes):
    probes = [probes] if isinstance(probes, (ProbeSpec, dict, str, Path)) else list(probes)
    out = []
    for p in probes:
        if isinstance(p, ProbeSpec):
            out.append(p)
        elif isinstance(p, dict):
            out.append(ProbeSpec.from_dict(p))
        else:
            out.append(ProbeSpec.from_meta(p))
    return out


def update_tracks(out_dir, tracks):
    """Save ``tracks`` into ``<out_dir>/probe_tracks.json``, replacing saved probes of the same name and keeping the rest."""
    path = Path(out_dir) / TRACKS_FILE
    keep = [t for t in (load_tracks(path) if path.is_file() else []) if t.name not in {u.name for u in tracks}]
    return save_tracks(sorted(keep + list(tracks), key=lambda t: t.name), out_dir)


def segment_registration(out_dir, probes, min_sig=350.0, save=True, **kw):
    """
    :func:`segment_probes` on a brainreg output folder (``downsampled_standard.tiff`` in the
    atlas named in ``brainreg.json``), with the atlas's brain mask. ``probes``: specs, ``.ap.meta``
    paths, or dicts for :meth:`ProbeSpec.from_dict`. Saves the tracks into ``probe_tracks.json``
    there when ``save`` (other probes already saved are kept). Returns the tracks.
    """
    atlas_name, vox = registration_atlas(out_dir)
    specs = _as_specs(probes)
    vol = _registration_volume(out_dir)
    print(f"Segmenting {', '.join(s.name for s in specs)} in {out_dir} (min signal {min_sig})...", flush=True)
    tracks = segment_probes(vol, specs, vox_um=vox, min_sig=float(min_sig), brain_mask=brain_mask(atlas_name), **kw)
    for t in tracks:
        t.settings["atlas"] = atlas_name
        print(describe_track(t), flush=True)
    if save:
        print(f"Saved {update_tracks(out_dir, tracks)}", flush=True)
    return tracks


def describe_track(track):
    """A few lines of text about a track (for logs)."""
    lines = [f"{track.name}: {len(track.shanks)} shank(s), tips by {track.tip_method}, spacing x{track.spacing_scale:.2f}"]
    for s in track.shanks:
        lines.append(f"  shank {s.shank}: {s.n_points} points, tip AP/DV/ML {np.round(s.tip).astype(int).tolist()} µm")
    lines += [f"  warning: {w}" for w in track.warnings]
    return "\n".join(lines)


def detect_registration(out_dir, min_sig=350.0):
    """:func:`detect_probes` on a brainreg output folder (with the atlas's brain mask)."""
    atlas_name, vox = registration_atlas(out_dir)
    return detect_probes(_registration_volume(out_dir), vox, float(min_sig), brain_mask(atlas_name))


# ---- manual clicks, saved with the registration

def plane_point(axis, index, row, col, vox_um=25.0):
    """The atlas position (µm) of a pixel of a plane: plane ``index`` across ``axis``, (row, col) in the other two axes' order."""
    v = [float(row), float(col)]
    v.insert(int(axis), float(index))
    return np.array(v) * vox_um


def load_clicks(out_dir):
    """The clicks saved in a registration folder: ``[{"probe", "point_um": [AP, DV, ML], "shank", "tip"}]``."""
    path = Path(out_dir) / CLICKS_FILE
    return json.loads(path.read_text())["clicks"] if path.is_file() else []


def save_clicks(out_dir, clicks):
    path = Path(out_dir) / CLICKS_FILE
    path.write_text(json.dumps({"clicks": list(clicks)}, indent=1))
    return path


def add_click(out_dir, probe, point_um, shank=None, tip=False):
    """Add one clicked point for ``probe`` (its name); ``shank`` None = let the fit decide. Returns all clicks."""
    p = [round(float(v), 2) for v in point_um]
    if len(p) != 3:
        raise ValueError("A click is a 3D point (AP, DV, ML µm)")
    clicks = load_clicks(out_dir)
    clicks.append({"probe": str(probe), "point_um": p, "shank": None if shank in (None, "", -1) else int(shank),
                   "tip": bool(tip)})
    save_clicks(out_dir, clicks)
    return clicks


def remove_click(out_dir, index=-1):
    """Remove one click (default the last). Returns the clicks left."""
    clicks = load_clicks(out_dir)
    if clicks:
        clicks.pop(int(index))
        save_clicks(out_dir, clicks)
    return clicks


def clear_clicks(out_dir, probe=None):
    """Remove every click, or only ``probe``'s. Returns the clicks left."""
    clicks = [c for c in load_clicks(out_dir) if probe is not None and c["probe"] != probe]
    save_clicks(out_dir, clicks)
    return clicks


def segment_clicks(out_dir, probes, refine=False, tip="clicks", min_sig=350.0, save=True):
    """
    Manual segmentation from the clicks saved in a registration folder (:func:`fit_manual`), for
    each probe that has clicks. ``refine``: correct the probe's saved automatic track with them
    instead of fitting the clicks alone. Saves into ``probe_tracks.json`` when ``save``. Returns
    the tracks.
    """
    atlas_name, vox = registration_atlas(out_dir)
    specs = _as_specs(probes)
    clicks = load_clicks(out_dir)
    saved = {t.name: t for t in (load_tracks(out_dir) if (Path(out_dir) / TRACKS_FILE).is_file() else [])}
    vol = _registration_volume(out_dir) if tip == "signal" else None
    mask = brain_mask(atlas_name)
    tracks = []
    for spec in specs:
        mine = [c for c in clicks if c["probe"] == spec.name]
        if not mine:
            continue
        base = None
        if refine:
            if spec.name not in saved:
                raise ValueError(f"No saved track for {spec.name} to correct: find it automatically first")
            base = saved[spec.name]
        t = fit_manual([c["point_um"] for c in mine], spec, shanks=[c.get("shank") for c in mine],
                       tips=[c.get("tip", False) for c in mine], volume=vol, vox_um=vox, brain_mask=mask, base=base,
                       tip=tip, min_sig=float(min_sig))
        t.settings["atlas"] = atlas_name
        tracks.append(t)
    if not tracks:
        raise ValueError("No clicks saved for these probes")
    if save:
        update_tracks(out_dir, tracks)
    return tracks


def slice_overlay(out_dir, axis, index, near_vox=1.0):
    """
    The saved tracks and clicks of a registration folder, for drawing on one atlas-space plane
    (``index`` across ``axis``): positions as (row, col) voxels of that plane, and whether each
    lies within ``near_vox`` of it. Tracks: per probe and shank, the curve (``rc``, ``near`` per
    point) and the tip; clicks: with their index in the saved list.
    """
    _, vox = registration_atlas(out_dir)
    axis, index = int(axis), float(index)
    other = [a for a in range(3) if a != axis]

    def proj(pts_um):
        v = np.atleast_2d(np.asarray(pts_um, dtype=np.float64)) / vox
        return np.round(v[:, other], 2).tolist(), (np.abs(v[:, axis] - index) <= near_vox).tolist()

    out = {"tracks": [], "clicks": []}
    if (Path(out_dir) / TRACKS_FILE).is_file():
        for t in load_tracks(out_dir):
            shanks = []
            for s in t.shanks:
                rc, near = proj(s.points)
                tip_rc, tip_near = proj(s.tip)
                shanks.append({"shank": s.shank, "rc": rc, "near": near, "tip": tip_rc[0], "tip_near": tip_near[0]})
            out["tracks"].append({"name": t.name, "mode": t.settings.get("mode", "auto"), "shanks": shanks})
    for i, c in enumerate(load_clicks(out_dir)):
        rc, near = proj(c["point_um"])
        out["clicks"].append({"i": i, "probe": c["probe"], "shank": c.get("shank"), "tip": c.get("tip", False),
                              "rc": rc[0], "near": near[0]})
    return out


# ---- channel tables

def sorting_for_meta(meta_path):
    """The Phy folder sorted from this ``.ap.meta`` (next to it, as ``run_ks4`` writes it), or None."""
    from falknerephys.io.recording import find_sortings, probe_files_for_sorting
    meta_path = Path(meta_path)
    for ks in find_sortings(meta_path.parent, max_depth=1):
        try:
            if probe_files_for_sorting(ks)[1] == meta_path:
                return ks
        except ValueError:
            continue
    return None


def export_channel_tables(out_dir, names=None, atlas=True):
    """
    Write each saved probe's channel table (:func:`channel_locations` with regions, contacts from
    its ``.ap.meta``): ``channel_locations.tsv`` in the probe's Phy folder if it has been sorted,
    else ``<name>_channel_locations.tsv`` in the registration folder. Returns ``[{"probe", "path",
    "n_channels", "regions"}]`` (regions: :func:`region_runs`).
    """
    atlas_name, vox = registration_atlas(out_dir)
    out = []
    for t in load_tracks(out_dir):
        if names is not None and t.name not in names:
            continue
        if not t.meta_path or not Path(t.meta_path).is_file():
            raise FileNotFoundError(f"{t.name}: its .ap.meta ({t.meta_path}) is needed for the channels")
        df = channel_locations(t, ProbeGeometry.from_meta(t.meta_path), atlas=atlas_name if atlas else None, vox_um=vox)
        ks = sorting_for_meta(t.meta_path)
        path = write_channel_locations(df, ks) if ks else write_channel_locations(df, out_dir, f"{t.name}_{CHANNELS_FILE}")
        out.append({"probe": t.name, "path": str(path), "n_channels": int(len(df)),
                    "regions": region_runs(df) if atlas else []})
    return out


# ----------------------------------------------------------------------------- quality-check figure

def plot_tracks(volume, tracks, vox_um=25.0, channels=None, pad_vox=40, fig=None):
    """
    Three max-intensity projections (coronal, sagittal, horizontal) around the tracks, with each
    shank's curve, its tip (ring) and, if given, channel tables (dots). Returns the figure.
    """
    import matplotlib.pyplot as plt
    vol = np.asarray(volume, dtype=np.float32)
    cols = ['#44AA99', '#88CCEE', '#D0C590', '#CC6677', '#AA4499', '#DDCC77']
    allp = np.vstack([np.vstack([s.points, s.tip[None]]) for t in tracks for s in t.shanks]) / vox_um
    lo = np.maximum(np.floor(allp.min(0)).astype(int) - pad_vox, 0)
    hi = np.minimum(np.ceil(allp.max(0)).astype(int) + pad_vox, np.array(vol.shape) - 1)
    fig = fig or plt.figure(figsize=(15, 5.5))
    names = ["AP", "DV", "ML"]
    views = [("Coronal", 0, (1, 2)), ("Sagittal", 2, (1, 0)), ("Horizontal", 1, (0, 2))]
    for i, (title, pa, (ra, ca)) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1)
        tl = np.clip(np.floor(allp[:, pa].min()).astype(int) - 2, 0, None)
        th = np.ceil(allp[:, pa].max()).astype(int) + 3
        sl = [slice(None)] * 3
        sl[pa] = slice(tl, th)
        mip = vol[tuple(sl)].max(axis=pa)
        if [a for a in range(3) if a != pa] != [ra, ca]:
            mip = mip.T
        ax.imshow(mip, cmap="gray", vmin=np.percentile(mip, 1), vmax=np.percentile(mip, 99.7), interpolation="nearest")
        for t in tracks:
            for s in t.shanks:
                c = cols[s.shank % len(cols)]
                p = s.points / vox_um
                ax.plot(p[:, ca], p[:, ra], "-", color=c, lw=1.2)
                ax.plot(s.tip[ca] / vox_um, s.tip[ra] / vox_um, "o", mfc="none", mec=c, ms=8)
        for df in ([] if channels is None else channels if isinstance(channels, list) else [channels]):
            pts = df[["ap_um", "dv_um", "ml_um"]].to_numpy() / vox_um
            ax.scatter(pts[:, ca], pts[:, ra], s=3, c=[cols[k % len(cols)] for k in df["shank"]], zorder=3)
        ax.set_xlim(lo[ca], hi[ca])
        ax.set_ylim(hi[ra], lo[ra])
        ax.set_xlabel(f"{names[ca]} (voxels)")
        ax.set_ylabel(f"{names[ra]} (voxels)")
        ax.set_title(f"{title} (max over the tracks' {names[pa]} range)", fontsize=10)
    fig.tight_layout()
    return fig
