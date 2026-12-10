"""
Sync pulses: extract them from SpikeGLX streams, keep a probe's with its sorting, and fit
each stream's :class:`~falknerephys.timeseries.Clock` onto the reference (imec0) timebase.

SpikeGLX records one shared sync square wave on every stream:
- imec probes and OneBox: bit 6 of the SY word (the last saved column);
- NI-DAQ: the line or analog channel named by ``syncNiChanType``/``syncNiChan``/``syncNiThresh``.
Any other line can be given explicitly (e.g. ``"xd0.7"``, ``"xa2@1.5"``; see :func:`parse_source`).

A sorting has no copy of the probe's SY channel, so :func:`save_sync_edges` writes the probe's
rising edges into the Phy folder as ``SYNC_FILE``, in samples of the ``.ap.bin`` (the units of
``spike_times.npy``). Sorted spikes can then be aligned after the raw data is gone.

Fitting (:func:`fit_clock`): edges are matched to the reference's by nearest neighbour,
starting from the file-start offset the two ``.meta`` files imply (``firstSample``), then
refitted. All sync pulses look alike, so a start offset wrong by more than a quarter of the
pulse period would match every pulse to its neighbour; the ``firstSample`` prior keeps it well
inside that. See ``docs/features/recording-format.md``, section 3.

numpy only (plus ``io.recording``, ``io.spikeglx`` and ``timeseries``).
"""
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from falknerephys.io.spikeglx import Stream
from falknerephys.timeseries import Clock

SYNC_FILE = "sync_rising_samples.npy"
DEFAULT_SYNC_BIT = 6  # imec and OneBox SY word
CHUNK_SAMPLES = 300_000  # samples per read: 10 s at 30 kHz, ~230 MB for 385 channels
WARN_RESID_S = 1e-3  # spec: warn above 1 ms
MIN_MATCHED_FRACTION = 0.9


# ----------------------------------------------------------------------------- sources

def parse_source(text):
    """
    ``"xd0.7"`` -> ``("xd", 0, 7)`` (group, word, bit) for a digital line;
    ``"xa2@1.5"`` -> ``("xa", 2, 1.5)`` (group, channel within group, threshold) for an analog one.
    """
    m = re.fullmatch(r"(sy|xd)(\d+)\.(\d+)", text.strip())
    if m:
        return m[1], int(m[2]), int(m[3])
    m = re.fullmatch(r"(xa|ma|mn|ap|lf)(\d+)@([-+0-9.eE]+)", text.strip())
    if m:
        return m[1], int(m[2]), float(m[3])
    raise ValueError(f"Can't read sync source {text!r}: use e.g. 'xd0.7' (word 0, bit 7) or 'xa2@1.5' "
                     f"(analog channel 2, threshold 1.5 V)")


def default_source(stream):
    """The sync line SpikeGLX records for this stream, as a :func:`parse_source` tuple, or ``None``."""
    if stream.kind in ("imec", "obx"):
        sl = stream.groups["sy"]
        return ("sy", 0, DEFAULT_SYNC_BIT) if sl.stop > sl.start else None
    m = stream.meta
    if "syncNiChanType" not in m or "syncNiChan" not in m:
        return None
    chan = int(m["syncNiChan"])
    if int(m["syncNiChanType"]) == 0:  # digital line number across the XD words
        return "xd", chan // 16, chan % 16
    # analog: syncNiChan is an acquisition channel index; find its group and position
    col = int(np.flatnonzero(stream.acq_channels == chan)[0]) if chan in stream.acq_channels else None
    if col is None:
        raise ValueError(f"{stream.name}: sync channel {chan} wasn't saved")
    group = stream.group_of(col)
    return group, col - stream.groups[group].start, float(m.get("syncNiThresh", 1.1))


def sync_edges(stream, source=None, chunk=None):
    """
    Rising edges of a stream's sync line, as sample indices of its file (int64).

    ``source`` is a :func:`parse_source` string or tuple; default :func:`default_source`.
    Returns ``None`` if the stream records no sync line and none was given.
    """
    source = parse_source(source) if isinstance(source, str) else (source or default_source(stream))
    if source is None:
        return None
    group, index, param = source
    sl = stream.groups[group]
    if not 0 <= index < sl.stop - sl.start:
        raise IndexError(f"{stream.name} has {sl.stop - sl.start} '{group}' channel(s), asked for {index}")
    column = sl.start + index
    data = stream.data()
    if group in ("sy", "xd"):
        level = lambda a, b: (np.asarray(data[a:b, column]).view(np.uint16) >> param) & 1
    else:
        conv = stream.conversion[column] * (1e-6 if stream.units == "uV" else 1.0)  # threshold in volts
        level = lambda a, b: np.asarray(data[a:b, column]) * conv > param
    rising, _ = _edges(level, stream.n_samples, chunk or CHUNK_SAMPLES)
    return rising


def _edges(level, n_samples, chunk):
    """Rising/falling edges of a 0/1 signal read in chunks by ``level(start, stop)``. High at 0 is no edge."""
    rising, falling, prev = [], [], None
    for start in range(0, n_samples, chunk):
        lv = np.asarray(level(start, min(n_samples, start + chunk))).astype(np.int8)
        diff = np.diff(lv, prepend=lv[0] if prev is None else prev)
        rising.append(np.flatnonzero(diff == 1) + start)
        falling.append(np.flatnonzero(diff == -1) + start)
        prev = lv[-1]
    cat = lambda xs: np.concatenate(xs).astype(np.int64) if xs else np.zeros(0, np.int64)
    return cat(rising), cat(falling)


# ----------------------------------------------------------------------------- probe edges with a sorting

def imec_sync_edges(ap_bin):
    """Rising edges of a probe's sync pulse (samples of its ``.ap.bin``); ``None`` if no SY channel."""
    return sync_edges(Stream.open(ap_bin))


def save_sync_edges(ap_bin, ks_dir):
    """
    Write the probe's sync rising edges into the Phy folder as ``SYNC_FILE``.

    Returns the path written, or ``None`` (with a warning) if there is no SY channel or no
    pulse on it, in which case nothing is written. Use it after sorting, or to add the file
    to an older sorting while its ``.ap.bin`` is still there.
    """
    edges = imec_sync_edges(ap_bin)
    if edges is None:
        warnings.warn(f"{ap_bin} has no SY channel saved; its spikes can't be aligned to other streams "
                      f"once the raw data is gone.", stacklevel=2)
        return None
    if edges.size == 0:
        warnings.warn(f"No sync pulses on the SY channel of {ap_bin} (bit {DEFAULT_SYNC_BIT}); "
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


# ----------------------------------------------------------------------------- fitting

@dataclass(frozen=True)
class SyncFit:
    """A stream's clock on the reference timebase, and how well its pulses matched."""
    clock: Clock
    n_matched: int
    n_edges: int
    max_resid_s: float


def start_offset(stream, ref_stream):
    """
    Where ``stream``'s first sample falls on ``ref_stream``'s own clock, from the ``.meta``
    files alone (``firstSample``: samples since acquisition start). Approximate, uncorrected for
    drift; used only to seed pulse matching. 0 if either lacks ``firstSample``.
    """
    if "firstSample" not in stream.meta or "firstSample" not in ref_stream.meta:
        return 0.0
    return int(stream.meta["firstSample"]) / stream.fs - int(ref_stream.meta["firstSample"]) / ref_stream.fs


def fit_clock(edges, fs, ref_edges, ref_clock, prior_offset_s=0.0, tol_s=None, warn_resid_s=WARN_RESID_S):
    """
    Fit a stream's :class:`Clock` on the reference timebase from matched sync edges.

    Parameters
    ----------
    edges : array of int
        The stream's sync edges (its own sample indices).
    fs : float
        The stream's nominal rate (``.meta``), used only to seed matching.
    ref_edges : array of int
        The reference's edges of the same pulses (its sample indices).
    ref_clock : Clock
        The reference's clock (``Clock(imec0 fs, 0)`` for the recording's reference).
    prior_offset_s : float
        Approximate reference time of the stream's sample 0 (:func:`start_offset`).
    tol_s : float, optional
        Largest gap for two edges to count as the same pulse; default a quarter of the
        median pulse period.

    Raises ``ValueError`` if fewer than 90% of the stream's pulses inside the reference's span
    find a partner (wrong sync line, or files that don't overlap). Warns if the largest fit
    residual exceeds ``warn_resid_s``.
    """
    edges = np.asarray(edges, dtype=np.int64)
    ref_t = ref_clock.to_seconds(np.asarray(ref_edges, dtype=np.int64))
    if edges.size < 2 or ref_t.size < 2:
        raise ValueError(f"Need at least 2 sync edges on each stream (got {edges.size} and {ref_t.size})")
    tol = tol_s if tol_s is not None else 0.25 * float(np.median(np.diff(ref_t)))

    clock = Clock(fs, prior_offset_s)
    for _ in range(2):  # match on the prior, fit, re-match on the fit, refit
        i, j = _match(clock.to_seconds(edges), ref_t, tol)
        if i.size < 2:
            raise ValueError(f"Only {i.size} sync edges matched within {tol * 1e3:.0f} ms; wrong sync line, "
                             f"or a start offset (prior {prior_offset_s:.3f} s) off by more than that?")
        clock = Clock.from_sync(edges[i], ref_t[j])

    t = clock.to_seconds(edges)
    inside = np.count_nonzero((t >= ref_t[0] - tol) & (t <= ref_t[-1] + tol))
    if i.size < MIN_MATCHED_FRACTION * inside:
        raise ValueError(f"Only {i.size} of {inside} overlapping sync edges matched the reference; "
                         f"wrong sync line or pulses missing?")
    resid = float(np.max(np.abs(clock.to_seconds(edges[i]) - ref_t[j])))
    if resid > warn_resid_s:
        warnings.warn(f"Sync fit residual {resid * 1e3:.2f} ms exceeds {warn_resid_s * 1e3:.2f} ms "
                      f"(drift not linear, or mismatched pulses)", stacklevel=2)
    return SyncFit(clock, int(i.size), int(edges.size), resid)


def align_stream(stream, ref_stream, ref_edges=None, source=None, **kwargs):
    """
    Fit ``stream``'s clock onto ``ref_stream``'s timebase (t = 0 at the reference's first sample).

    ``ref_edges`` defaults to the reference's own sync edges; pass ``load_sync_edges(phy)`` for a
    sorted-only reference probe. ``source`` picks the stream's sync line (:func:`sync_edges`).
    """
    edges = sync_edges(stream, source)
    if edges is None:
        raise ValueError(f"{stream.name} has no sync line recorded; pass source= (e.g. 'xd0.7')")
    if ref_edges is None:
        ref_edges = sync_edges(ref_stream)
        if ref_edges is None:
            raise ValueError(f"Reference {ref_stream.name} has no SY channel; pass ref_edges=")
    return fit_clock(edges, stream.fs, ref_edges, ref_stream.clock,
                     prior_offset_s=start_offset(stream, ref_stream), **kwargs)


def _match(t, ref_t, tol):
    """Indices (i, j) pairing each t[i] with its nearest ref_t[j] within tol, one t per ref_t."""
    k = np.clip(np.searchsorted(ref_t, t), 1, ref_t.size - 1)
    k = np.where(np.abs(ref_t[k - 1] - t) <= np.abs(ref_t[k] - t), k - 1, k)
    d = np.abs(ref_t[k] - t)
    i = np.flatnonzero(d <= tol)
    j = k[i]
    # if two edges claim one reference edge, keep the closer
    order = np.lexsort((d[i], j))
    i, j = i[order], j[order]
    first = np.concatenate([[True], j[1:] != j[:-1]])
    i, j = i[first], j[first]
    order = np.argsort(i)
    return i[order], j[order]
