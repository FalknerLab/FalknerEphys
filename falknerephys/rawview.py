"""
Raw-data views for inspection: a filtered window of probe channels, min/max reduction to a
screen's width, and a whole-file envelope of a DAQ channel.

These are plain library functions (the web GUI calls them; so can a notebook). They read
only what they need from a :class:`~falknerephys.io.spikeglx.Stream`'s memory map, so they
are safe on recordings of tens of GB. For looking at data only: Kilosort4 does its own
preprocessing, which stays the source of truth (``docs/reviews/2026-12-08-spikeinterface-evaluation.md``).
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from falknerephys.timeseries import TimeSeries

MAX_WINDOW_S = 5.0          # longest probe window filter_window reads (all channels: ~1.1 GB/s of float64 at 384 ch)
ENVELOPE_MAX_BYTES = 4e9    # envelope reads the whole file; refuse bigger ones (a probe's .ap.bin)
ENVELOPE_CHUNK = 300_000    # samples per read


def filter_window(stream, t_start, t_end, channels=None, highpass_hz=300.0, order=3, car=True, pad_s=0.05):
    """
    Probe channels between ``t_start`` and ``t_end`` (seconds, the stream's own clock, half-open),
    high-pass filtered (zero-phase Butterworth) and with the common median subtracted.

    All the stream's neural channels are read and filtered so the median is taken across the
    whole probe, as Kilosort's CAR is; ``channels`` (file columns of the neural group, default
    all) only selects what is returned. ``pad_s`` of extra data each side absorbs filter edge
    effects and is trimmed off. Returns a :class:`TimeSeries` in µV with ``channels`` set.
    """
    if stream.kind != "imec":
        raise ValueError(f"{stream.name} is not a probe stream")
    if not t_end > t_start:
        raise ValueError(f"Empty window [{t_start}, {t_end})")
    if t_end - t_start > MAX_WINDOW_S:
        raise ValueError(f"Window of {t_end - t_start:.2f} s is longer than MAX_WINDOW_S={MAX_WINDOW_S} s")
    group = stream.groups[stream.band]
    neural = np.arange(group.start, group.stop)
    channels = neural if channels is None else np.atleast_1d(np.asarray(channels, dtype=np.int64))
    if not np.isin(channels, neural).all():
        raise IndexError(f"channels must be {stream.band} columns {group.start}..{group.stop - 1}")

    padded = stream.analog(stream.band, max(0.0, t_start - pad_s), t_end + pad_s)
    x = padded.data
    if highpass_hz:
        sos = butter(order, highpass_hz, btype="high", fs=stream.fs, output="sos")
        x = sosfiltfilt(sos, x, axis=0) if x.shape[0] > 3 * (2 * order + 1) else x - x.mean(axis=0)
    if car:
        x = x - np.median(x, axis=1, keepdims=True)
    out = TimeSeries(x[:, channels - group.start], padded.clock, name=stream.name,
                     channels=channels.tolist(), units=stream.units)
    return out.window(t_start, t_end)


def minmax_columns(data, n_cols):
    """
    Reduce ``data`` (n_samples, n_channels) to at most ``n_cols`` columns of (min, max) per channel,
    so a trace drawn as one vertical stroke per column keeps every spike peak.

    Returns ``(lo, hi)``, each (n_out, n_channels). With ``n_samples <= n_cols`` both are the data.
    """
    data = np.asarray(data)
    if data.ndim == 1:
        data = data[:, None]
    n = data.shape[0]
    if n_cols < 1:
        raise ValueError("n_cols must be >= 1")
    if n <= n_cols:
        return data.copy(), data.copy()
    edges = np.linspace(0, n, n_cols + 1).astype(np.int64)
    return np.minimum.reduceat(data, edges[:-1], axis=0), np.maximum.reduceat(data, edges[:-1], axis=0)


def envelope(stream, column, n_bins=2000, max_bytes=ENVELOPE_MAX_BYTES, chunk=ENVELOPE_CHUNK):
    """
    Min and max of one analog column in ``n_bins`` equal bins across the whole file.

    Reads the file once, in chunks. Meant for DAQ streams (a OneBox or NI file of a few hundred
    MB); a file over ``max_bytes`` (a probe's ``.ap.bin``) is refused. Returns ``(t, lo, hi)``:
    each bin's start time (seconds, the stream's own clock) and its min and max in the stream's
    units.
    """
    conv = stream.conversion[column]
    if np.isnan(conv):
        raise ValueError(f"{stream.name} column {column} is a digital word, not analog")
    size = 2 * stream.n_chans * stream.n_samples
    if size > max_bytes:
        raise ValueError(f"{stream.name} is {size / 1e9:.1f} GB; envelope reads the whole file "
                         f"(limit {max_bytes / 1e9:.1f} GB)")
    n = stream.n_samples
    n_bins = max(1, min(n_bins, n))
    edges = np.linspace(0, n, n_bins + 1).astype(np.int64)
    lo, hi = np.empty(n_bins), np.empty(n_bins)
    data = stream.data()
    b = 0
    while b < n_bins:  # read whole bins, about `chunk` samples at a time
        b1 = min(n_bins, max(b + 1, int(np.searchsorted(edges, edges[b] + chunk, side="right")) - 1))
        x = np.asarray(data[edges[b]:edges[b1], column], dtype=np.float64)
        starts = edges[b:b1] - edges[b]
        lo[b:b1], hi[b:b1] = np.minimum.reduceat(x, starts), np.maximum.reduceat(x, starts)
        b = b1
    return edges[:-1] / stream.fs, lo * conv, hi * conv
