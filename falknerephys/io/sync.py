"""
Extract sync pulse times from SpikeGLX binaries, and keep a probe's with its sorting.

SpikeGLX records one shared sync square wave on every stream. On an imec probe it is bit 6 of
the SY channel, the last saved channel of the ``.ap.bin``. A sorting has no copy of that
channel, so :func:`save_sync_edges` writes the probe's rising edges into the Phy folder as
``SYNC_FILE``, in samples of the ``.ap.bin`` (the same units as ``spike_times.npy``). Later the
spikes can be aligned to DAQ signals with ``timeseries.Clock.from_sync`` even if the raw data
is gone. See ``docs/features/recording-format.md``, section 3.

numpy only (plus ``io.recording``); nothing heavy.
"""
import os
from pathlib import Path

import numpy as np

from falknerephys.io.recording import check_bin, meta_path_for, read_meta

SYNC_FILE = "sync_rising_samples.npy"
IMEC_SYNC_BIT = 6
CHUNK_SAMPLES = 300_000  # samples per read: 10 s at 30 kHz, ~230 MB for 385 channels


def saved_channels(meta):
    """Original (acquisition) indices of the channels saved in the file, in file order."""
    subset = meta.get("snsSaveChanSubset", "all").strip()
    if subset == "all":
        return list(range(int(meta["nSavedChans"])))
    chans = []
    for part in subset.split(","):
        lo, _, hi = part.partition(":")
        chans += range(int(lo), int(hi or lo) + 1)
    return chans


def imec_sync_column(meta):
    """
    Column of the SY channel in an imec ``.bin``, or ``None`` if it wasn't saved.

    The SY channel comes after the AP and LF channels counted in ``snsApLfSy``.
    """
    if meta.get("typeThis", "imec") != "imec":
        raise ValueError(f"Not an imec stream: typeThis={meta.get('typeThis')}")
    n_ap, n_lf, n_sy = (int(x) for x in meta["snsApLfSy"].split(","))
    if n_sy < 1:
        return None
    saved = saved_channels(meta)
    if len(saved) != int(meta["nSavedChans"]):
        raise ValueError(f"snsSaveChanSubset lists {len(saved)} channels but nSavedChans={meta['nSavedChans']}")
    sy = n_ap + n_lf
    return saved.index(sy) if sy in saved else None


def ttl_edges(bin_path, column, bit, n_chans, n_samples, chunk=CHUNK_SAMPLES):
    """
    Rising and falling edges of one bit of one int16 channel, as sample indices.

    Reads the file in chunks, so memory stays bounded for any file length. A bit already high
    at sample 0 is not counted as a rising edge.

    Returns
    -------
    (rising, falling) : int64 arrays
    """
    data = np.memmap(bin_path, dtype=np.int16, mode="r", shape=(n_samples, n_chans))
    rising, falling = [], []
    prev = None
    for start in range(0, n_samples, chunk):
        word = np.asarray(data[start:start + chunk, column])
        level = ((word.view(np.uint16) >> bit) & 1).astype(np.int8)
        first = level[0] if prev is None else prev
        diff = np.diff(level, prepend=first)
        rising.append(np.flatnonzero(diff == 1) + start)
        falling.append(np.flatnonzero(diff == -1) + start)
        prev = level[-1]
    del data
    cat = lambda xs: np.concatenate(xs).astype(np.int64) if xs else np.zeros(0, np.int64)
    return cat(rising), cat(falling)


def imec_sync_edges(ap_bin):
    """
    Rising edges of a probe's sync pulse, in samples of its ``.ap.bin``; ``None`` if the
    file has no SY channel. The ``.bin`` is checked against its ``.meta`` first.
    """
    meta = read_meta(meta_path_for(ap_bin))
    n_samples, n_chans = check_bin(ap_bin, meta)
    column = imec_sync_column(meta)
    if column is None:
        return None
    rising, _ = ttl_edges(ap_bin, column, IMEC_SYNC_BIT, n_chans, n_samples)
    return rising


def save_sync_edges(ap_bin, ks_dir):
    """
    Write the probe's sync rising edges into the Phy folder as ``SYNC_FILE``.

    Returns the path written, or ``None`` (with a warning) if there is no SY channel or no
    pulse on it, in which case nothing is written. Use it after sorting, or to add the file
    to an older sorting while its ``.ap.bin`` is still there.
    """
    import warnings
    edges = imec_sync_edges(ap_bin)
    if edges is None:
        warnings.warn(f"{ap_bin} has no SY channel saved; its spikes can't be aligned to other streams "
                      f"once the raw data is gone.", stacklevel=2)
        return None
    if edges.size == 0:
        warnings.warn(f"No sync pulses on the SY channel of {ap_bin} (bit {IMEC_SYNC_BIT}); "
                      f"was the sync generator connected?", stacklevel=2)
        return None
    out = Path(ks_dir) / SYNC_FILE
    tmp = out.with_name(out.stem + ".tmp.npy")
    np.save(tmp, edges)
    os.replace(tmp, out)  # never leave a half-written file under the real name
    print(f"Saved {edges.size} sync edges to {out}")
    return out


def load_sync_edges(ks_dir):
    """The probe's sync rising edges saved with a sorting (samples), or ``None`` if absent."""
    path = Path(ks_dir) / SYNC_FILE
    return np.load(path) if path.is_file() else None
