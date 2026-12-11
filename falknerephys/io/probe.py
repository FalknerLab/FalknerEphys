"""
Probe geometry from a SpikeGLX ``.meta``, through probeinterface (pinned in requirements.txt).

probeinterface builds the probe from its bundled Neuropixels table (``imDatPrb_pn``), selects
the electrodes in ``imroTbl`` and the channels in ``snsSaveChanSubset``. That replaces the old
``io/npx.make_probe_from_imro``, which only handled NP2 4-shank IMRO tables. probeinterface is
imported inside the functions, so importing this module stays light.

Contacts come back in file-column order (the probe's neural channels are the first columns of
an imec ``.bin``), so contact ``i`` is column ``i``.
"""
import json
from pathlib import Path

import numpy as np

from falknerephys.io.spikeglx import Stream


def read_probe(meta_path):
    """The ``probeinterface.Probe`` for an imec stream, checked against the stream's channels."""
    from probeinterface import read_spikeglx
    stream = Stream.open(meta_path)
    if stream.kind != "imec":
        raise ValueError(f"{stream.meta_path.name} is a {stream.kind} stream, not a probe")
    probe = read_spikeglx(stream.meta_path)
    neural = stream.groups[stream.band]
    if probe.get_contact_count() != neural.stop - neural.start:
        raise ValueError(f"{stream.meta_path.name}: probeinterface found {probe.get_contact_count()} contacts, "
                         f"but the file has {neural.stop - neural.start} {stream.band} channels")
    return probe


def channel_positions(meta_path):
    """
    ``(xy, shank)`` per neural channel in file-column order: ``xy`` (n, 2) in µm, ``shank``
    (n,) int (0 for single-shank probes).
    """
    probe = read_probe(meta_path)
    return np.asarray(probe.contact_positions, dtype=np.float64)[:, :2], _shank_ids(probe)


def probe_layout(meta_path):
    """
    The probe's physical layout, for placing it in histology: ``part_number``, ``shank_tips``
    (n_shanks, 2) µm in the probe plane (x across, y up; the tip of each shank, below its lowest
    contact), ``contact_xy`` (n, 2) and ``contact_shank`` (n,) in file-column order (as
    :func:`channel_positions`), and ``thickness_um`` (None if unknown).

    Tips come from probeinterface's ``shank_tips`` annotation; without it, each shank's tip is
    at its contacts' mean x and the bottom of the probe outline.
    """
    probe = read_probe(meta_path)
    xy = np.asarray(probe.contact_positions, dtype=np.float64)[:, :2]
    shank = _shank_ids(probe)
    ann = probe.annotations or {}
    tips = ann.get("shank_tips")
    if tips is not None and len(tips) == shank.max() + 1:
        tips = np.asarray(tips, dtype=np.float64)
    else:
        bottom = float(np.asarray(probe.probe_planar_contour)[:, 1].min()) if probe.probe_planar_contour is not None \
            else float(xy[:, 1].min())
        tips = np.array([[xy[shank == s, 0].mean(), bottom] for s in range(shank.max() + 1)])
    thick = ann.get("shank_thickness_um")
    return {"part_number": ann.get("part_number") or ann.get("model_name") or "", "shank_tips": tips,
            "contact_xy": xy, "contact_shank": shank, "thickness_um": float(thick) if thick is not None else None}


def ks4_probe(meta_path):
    """
    Kilosort4 probe dict (``chanMap``, ``xc``, ``yc``, ``kcoords``, ``n_chan``) for the probe in
    ``meta_path``: the format ``kilosort.io.load_probe`` returns.
    """
    xy, shank = channel_positions(meta_path)
    n = xy.shape[0]
    return {
        "chanMap": np.arange(n, dtype=np.int32),
        "xc": xy[:, 0].astype(np.float32),
        "yc": xy[:, 1].astype(np.float32),
        "kcoords": shank.astype(np.float32),
        "n_chan": n,
    }


def write_probe_json(meta_path, out_path=None):
    """
    Write :func:`ks4_probe` as JSON (the format of ``kilosort.io.save_probe``, which
    ``register.py`` and the CLI's ``-brainreg`` read). Default path: the ``.meta`` with
    ``.json``. Returns the path.
    """
    out_path = Path(out_path) if out_path else Path(meta_path).with_suffix(".json")
    probe = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ks4_probe(meta_path).items()}
    out_path.write_text(json.dumps(probe))
    return out_path


def _shank_ids(probe):
    ids = probe.shank_ids
    if ids is None or len(ids) == 0 or all(s == "" for s in ids):
        return np.zeros(probe.get_contact_count(), dtype=np.int64)
    return np.array([int(s) for s in ids], dtype=np.int64)
