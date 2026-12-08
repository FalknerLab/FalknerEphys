"""
Time-series abstractions for aligning data streams recorded on different clocks.

Conventions (hard rules)
------------------------
- All times are float64 **seconds** on a shared session/reference timebase.
  Milliseconds are for display only: use :func:`to_ms` at the plotting boundary.
- A :class:`Clock` maps a stream's sample indices to seconds:
  ``t = t0 + sample / fs``. Clock drift is handled by giving ``fs`` the stream's
  *true* rate measured against the reference clock (see :meth:`Clock.from_sync`),
  not its nominal rate.
- Each sample of a :class:`TimeSeries` is stamped at an instant ``t_i``. When values
  summarize an interval (bin counts, bin means), that interval is centered on
  ``t_i``: ``[t_i - 0.5/fs, t_i + 0.5/fs)``.
- Time windows are half-open: ``[t_start, t_end)``.
- Windowing never re-zeroes time; absolute times are preserved so streams stay aligned.
"""
from dataclasses import dataclass, field, replace

import numpy as np

# Tolerance (in samples) for floating-point comparisons when converting times to indices
_EPS = 1e-9


def to_ms(t):
    """Convert seconds to milliseconds. Use only for plotting/display."""
    return np.asarray(t, dtype=np.float64) * 1000.0


def make_grid(fs, t_start, t_end):
    """
    Regularly spaced sample times on ``[t_start, t_end)``.

    Parameters
    ----------
    fs : float
        Sampling rate of the grid in Hz.
    t_start, t_end : float
        Window in seconds.

    Returns
    -------
    np.ndarray
        float64 times in seconds, ``t_start + i / fs``.
    """
    n = int(np.floor((t_end - t_start) * fs - _EPS)) + 1 if t_end > t_start else 0
    return t_start + np.arange(n, dtype=np.float64) / fs


@dataclass(frozen=True)
class Clock:
    """
    Maps sample indices of one stream to seconds on the reference timebase.

    Parameters
    ----------
    fs : float
        Sampling rate in Hz, as measured against the reference clock.
    t0 : float
        Reference time (seconds) of sample 0.
    """
    fs: float
    t0: float = 0.0

    def __post_init__(self):
        if not np.isfinite(self.fs) or self.fs <= 0:
            raise ValueError(f'Sampling rate must be positive and finite, got {self.fs}')

    def to_seconds(self, samples):
        """Sample indices (int or float) -> seconds."""
        return self.t0 + np.asarray(samples, dtype=np.float64) / self.fs

    def to_samples(self, t, mode='floor'):
        """
        Seconds -> sample indices.

        Parameters
        ----------
        mode : {'floor', 'ceil', 'round', 'exact'}
            'round' rounds half up, so sample ``i`` owns times in
            ``[t_i - 0.5/fs, t_i + 0.5/fs)``. 'exact' returns fractional (float) indices.
        """
        idx = (np.asarray(t, dtype=np.float64) - self.t0) * self.fs
        if mode == 'exact':
            return idx
        if mode == 'floor':
            return np.floor(idx + _EPS).astype(np.int64)
        if mode == 'ceil':
            return np.ceil(idx - _EPS).astype(np.int64)
        if mode == 'round':
            return np.floor(idx + 0.5 + _EPS).astype(np.int64)
        raise ValueError(f'Unknown mode {mode!r}')

    def shifted(self, dt):
        """Same clock with all times shifted by ``dt`` seconds."""
        return replace(self, t0=self.t0 + dt)

    @classmethod
    def from_sync(cls, local_samples, ref_times, max_resid_s=None):
        """
        Fit a clock from matched sync events (e.g. shared TTL pulses).

        Least-squares fit of ``ref_times = t0 + local_samples / fs``, which corrects both
        the start offset and any rate drift between this stream and the reference.

        Parameters
        ----------
        local_samples : array-like
            Sample indices of the sync events in this stream.
        ref_times : array-like
            Times (seconds) of the same events on the reference timebase.
        max_resid_s : float, optional
            If given, raise if any residual exceeds this many seconds (e.g. missed pulses).
        """
        x = np.asarray(local_samples, dtype=np.float64)
        y = np.asarray(ref_times, dtype=np.float64)
        if x.shape != y.shape or x.size < 2:
            raise ValueError('Need at least 2 matched sync events of equal length')
        slope, intercept = np.polyfit(x, y, 1)
        clock = cls(fs=1.0 / slope, t0=intercept)
        if max_resid_s is not None:
            resid = np.max(np.abs(clock.to_seconds(x) - y))
            if resid > max_resid_s:
                raise ValueError(f'Sync fit residual {resid:.6g} s exceeds {max_resid_s} s')
        return clock

    @classmethod
    def from_timestamps(cls, times, max_jitter_s=None):
        """
        Fit a clock to per-sample timestamps (seconds) of a nominally regular stream,
        e.g. camera frame times. See :meth:`from_sync` for ``max_jitter_s``.
        """
        times = np.asarray(times, dtype=np.float64)
        return cls.from_sync(np.arange(times.size), times, max_resid_s=max_jitter_s)


@dataclass
class TimeSeries:
    """
    A regularly sampled signal (DAQ channels, pose, firing rates, ...).

    Parameters
    ----------
    data : np.ndarray
        Shape ``(n_samples, ...)``; axis 0 is time.
    clock : Clock
        Maps sample index to seconds.
    name : str
    channels : list, optional
        Labels for axis 1 (e.g. unit ids, body parts).
    units : str
        Physical units of the values (e.g. 'V', 'Hz', 'cm').
    """
    data: np.ndarray
    clock: Clock
    name: str = ''
    channels: list = None
    units: str = ''

    def __post_init__(self):
        self.data = np.asarray(self.data)
        if self.data.ndim == 0:
            raise ValueError('TimeSeries data must have a time axis')
        if self.channels is not None:
            self.channels = list(self.channels)
            if self.data.ndim < 2 or len(self.channels) != self.data.shape[1]:
                raise ValueError('len(channels) must match data.shape[1]')

    @classmethod
    def from_rate(cls, data, fs, t0=0.0, **kwargs):
        """Construct from a nominal sampling rate and start time (seconds)."""
        return cls(data, Clock(fs, t0), **kwargs)

    @property
    def fs(self):
        return self.clock.fs

    @property
    def t0(self):
        return self.clock.t0

    @property
    def n_samples(self):
        return self.data.shape[0]

    @property
    def times(self):
        """Sample times in seconds."""
        return self.clock.to_seconds(np.arange(self.n_samples))

    @property
    def t_end(self):
        """Exclusive end time (seconds): time just after the last sample's interval."""
        return self.t0 + self.n_samples / self.fs

    @property
    def duration(self):
        return self.n_samples / self.fs

    def _with(self, data, clock, **kwargs):
        return replace(self, data=data, clock=clock, **kwargs)

    def window(self, t_start=None, t_end=None):
        """Samples with times in ``[t_start, t_end)``. Absolute times are preserved."""
        i0 = 0 if t_start is None else max(0, int(self.clock.to_samples(t_start, 'ceil')))
        i1 = self.n_samples if t_end is None else min(self.n_samples, int(self.clock.to_samples(t_end, 'ceil')))
        i1 = max(i0, i1)
        return self._with(self.data[i0:i1], self.clock.shifted(i0 / self.fs))

    def shift(self, dt):
        """Shift all times by ``dt`` seconds (e.g. apply a known offset)."""
        return self._with(self.data, self.clock.shifted(dt))

    def sample_at(self, t, method='linear', fill_value=np.nan):
        """
        Values at arbitrary times (seconds).

        Parameters
        ----------
        method : {'linear', 'nearest', 'previous', 'mean'}
            - 'linear': linear interpolation (continuous signals).
            - 'nearest': nearest sample.
            - 'previous': last sample at or before ``t`` (states, labels, digital lines).
            - 'mean': average of source samples in each target interval; requires ``t``
              to be a regular grid. Use when downsampling to avoid aliasing.
        fill_value : scalar
            Value for times outside the series.

        Returns
        -------
        np.ndarray
            Shape ``(len(t), ...)``. Float, except 'nearest'/'previous' keep the dtype
            when no fill is needed.
        """
        t = np.asarray(t, dtype=np.float64)
        n = self.n_samples
        trailing = self.data.shape[1:]
        if method == 'mean':
            return self._bin_mean(t, fill_value)

        if method == 'linear':
            x = self.clock.to_samples(t, 'exact')
            flat = self.data.reshape(n, -1).astype(np.float64)
            out = np.empty((t.size, flat.shape[1]), dtype=np.float64)
            src = np.arange(n, dtype=np.float64)
            for c in range(flat.shape[1]):
                out[:, c] = np.interp(x, src, flat[:, c], left=fill_value, right=fill_value)
            return out.reshape((t.size,) + trailing)

        if method == 'nearest':
            idx = self.clock.to_samples(t, 'round')
        elif method == 'previous':
            idx = self.clock.to_samples(t, 'floor')
        else:
            raise ValueError(f'Unknown method {method!r}')
        valid = (idx >= 0) & (idx < n)
        if np.all(valid):
            return self.data[idx]
        out = np.full((t.size,) + trailing, fill_value, dtype=np.result_type(self.data.dtype, np.float64))
        out[valid] = self.data[idx[valid]]
        return out

    def _bin_mean(self, t, fill_value):
        if t.size < 2:
            raise ValueError("method='mean' needs a regular target grid with >= 2 samples")
        dt = np.diff(t)
        if not np.allclose(dt, dt[0], rtol=1e-6):
            raise ValueError("method='mean' requires a regularly spaced target grid")
        target = Clock(1.0 / dt[0], t[0])
        n_out = t.size
        bin_idx = target.to_samples(self.times, 'round')
        keep = (bin_idx >= 0) & (bin_idx < n_out)
        bin_idx = bin_idx[keep]
        flat = self.data[keep].reshape(bin_idx.size, -1).astype(np.float64)
        sums = np.zeros((n_out, flat.shape[1]))
        np.add.at(sums, bin_idx, flat)
        counts = np.bincount(bin_idx, minlength=n_out).astype(np.float64)
        with np.errstate(invalid='ignore', divide='ignore'):
            out = sums / counts[:, None]
        out[counts == 0] = fill_value
        return out.reshape((n_out,) + self.data.shape[1:])

    def resample(self, fs, t_start=None, t_end=None, method=None, fill_value=np.nan):
        """
        Resample onto a regular grid ``make_grid(fs, t_start, t_end)``.

        Defaults to this series' own span ``[t0, t_end)``. ``method`` defaults to 'mean'
        when downsampling and 'linear' otherwise; see :meth:`sample_at`. With 'linear',
        grid points after the last source sample get ``fill_value``.
        """
        t_start = self.t0 if t_start is None else t_start
        t_end = self.t_end if t_end is None else t_end
        if method is None:
            method = 'mean' if fs < self.fs else 'linear'
        grid = make_grid(fs, t_start, t_end)
        clock = Clock(fs, t_start)
        return self._with(self.sample_at(grid, method=method, fill_value=fill_value), clock)


@dataclass
class SpikeTrains:
    """
    Event times (seconds) for a set of units.

    Parameters
    ----------
    spikes : dict
        ``{unit_id: 1D float64 array of spike times in seconds}``, sorted ascending.
    info : dict, optional
        Per-unit metadata, ``{field: array aligned with unit_ids}`` (e.g. depth, shank).
    name : str
    """
    spikes: dict
    info: dict = field(default_factory=dict)
    name: str = ''

    def __post_init__(self):
        self.spikes = {k: np.sort(np.asarray(v, dtype=np.float64).ravel()) for k, v in self.spikes.items()}
        for k, v in self.info.items():
            if len(v) != len(self.spikes):
                raise ValueError(f'info[{k!r}] has {len(v)} entries for {len(self.spikes)} units')

    @classmethod
    def from_samples(cls, spike_samples, spike_clusters, clock, unit_ids=None, **kwargs):
        """
        Build from Kilosort/Phy-style arrays.

        Parameters
        ----------
        spike_samples : array-like
            Spike sample indices (e.g. ``spike_times.npy``).
        spike_clusters : array-like
            Cluster id per spike (e.g. ``spike_clusters.npy``).
        clock : Clock
            The ephys stream's clock (rate and offset onto the reference timebase).
        unit_ids : iterable, optional
            Units to keep, in order. Defaults to all clusters, sorted.
        """
        samples = np.asarray(spike_samples).ravel()
        clusters = np.asarray(spike_clusters).ravel()
        if unit_ids is None:
            unit_ids = np.unique(clusters)
        order = np.argsort(clusters, kind='stable')
        sorted_clusters = clusters[order]
        times = clock.to_seconds(samples[order])
        spikes = {}
        for u in unit_ids:
            lo = np.searchsorted(sorted_clusters, u, side='left')
            hi = np.searchsorted(sorted_clusters, u, side='right')
            spikes[u] = times[lo:hi]
        return cls(spikes, **kwargs)

    @property
    def unit_ids(self):
        return list(self.spikes.keys())

    @property
    def n_units(self):
        return len(self.spikes)

    def __len__(self):
        return self.n_units

    def __getitem__(self, unit_id):
        return self.spikes[unit_id]

    def __iter__(self):
        return iter(self.spikes)

    def t_span(self):
        """(first spike, last spike) across all units, in seconds."""
        non_empty = [s for s in self.spikes.values() if s.size]
        if not non_empty:
            return (np.nan, np.nan)
        return (min(s[0] for s in non_empty), max(s[-1] for s in non_empty))

    def _map(self, func):
        return replace(self, spikes={u: func(s) for u, s in self.spikes.items()}, info=dict(self.info))

    def window(self, t_start=None, t_end=None):
        """Spikes in ``[t_start, t_end)``. Absolute times are preserved (no re-zeroing)."""
        lo = -np.inf if t_start is None else t_start
        hi = np.inf if t_end is None else t_end
        return self._map(lambda s: s[(s >= lo) & (s < hi)])

    def shift(self, dt):
        """Shift all spike times by ``dt`` seconds."""
        return self._map(lambda s: s + dt)

    def select(self, unit_ids):
        """Subset of units, in the given order (info is subset to match)."""
        unit_ids = list(unit_ids)
        pos = {u: i for i, u in enumerate(self.unit_ids)}
        idx = [pos[u] for u in unit_ids]
        info = {k: np.asarray(v)[idx] for k, v in self.info.items()}
        return replace(self, spikes={u: self.spikes[u] for u in unit_ids}, info=info)

    def bin(self, fs, t_start, t_end):
        """
        Spike counts on the grid ``make_grid(fs, t_start, t_end)``.

        Each count covers the interval centered on its sample time,
        ``[t_i - 0.5/fs, t_i + 0.5/fs)``.

        Returns
        -------
        TimeSeries
            Shape ``(n_bins, n_units)``, channels = unit ids, units = 'count'.
        """
        grid_clock = Clock(fs, t_start)
        n = make_grid(fs, t_start, t_end).size
        counts = np.zeros((n, self.n_units), dtype=np.float64)
        for c, s in enumerate(self.spikes.values()):
            idx = grid_clock.to_samples(s, 'round')
            idx = idx[(idx >= 0) & (idx < n)]
            counts[:, c] = np.bincount(idx, minlength=n)
        return TimeSeries(counts, grid_clock, name=self.name, channels=self.unit_ids, units='count')

    def firing_rate(self, fs, t_start, t_end, kernel='gaussian', width_s=0.25):
        """
        Smoothed firing rate (Hz) on the grid ``make_grid(fs, t_start, t_end)``.

        Spikes are binned at ``fs`` then convolved with a unit-area kernel, so choose
        ``fs`` high enough that ``1/fs`` is small relative to ``width_s``.

        Parameters
        ----------
        kernel : {'gaussian', 'boxcar', None}
            None returns the binned rate (counts * fs) without smoothing.
        width_s : float
            Boxcar: full width. Gaussian: standard deviation is ``width_s / 6``
            (i.e. ``width_s`` spans +/-3 SD).

        Returns
        -------
        TimeSeries
            Shape ``(n_bins, n_units)`` in Hz.
        """
        if kernel is None:
            ts = self.bin(fs, t_start, t_end)
            return replace(ts, data=ts.data * fs, units='Hz')
        kern = _kernel(kernel, width_s, fs)
        # Bin with padding so spikes just outside the window contribute at the edges
        pad = len(kern) // 2
        padded = self.bin(fs, t_start - pad / fs, t_end + pad / fs)
        rate = np.apply_along_axis(np.convolve, 0, padded.data * fs, kern, mode='same')
        n = make_grid(fs, t_start, t_end).size
        return TimeSeries(rate[pad:pad + n], Clock(fs, t_start), name=self.name,
                          channels=self.unit_ids, units='Hz')

    def to_dict(self):
        """Plain ``{unit_id: spike_times_s}`` dict, as returned by ``spikesort.load_phy``."""
        return dict(self.spikes)


def _kernel(kind, width_s, fs):
    if kind == 'boxcar':
        half = int(round(width_s * fs / 2))  # odd length keeps the kernel centered
        k = np.ones(2 * half + 1)
    elif kind == 'gaussian':
        sd = width_s / 6.0 * fs
        if sd <= 0:
            return np.ones(1)
        half = int(np.ceil(3 * sd))
        x = np.arange(-half, half + 1)
        k = np.exp(-0.5 * (x / sd) ** 2)
    else:
        raise ValueError(f'Unknown kernel {kind!r}')
    return k / k.sum()


def overlap(*streams):
    """
    Intersection ``(t_start, t_end)`` of the spans of TimeSeries / SpikeTrains, in seconds.
    """
    starts, ends = [], []
    for s in streams:
        if isinstance(s, TimeSeries):
            starts.append(s.t0)
            ends.append(s.t_end)
        elif isinstance(s, SpikeTrains):
            a, b = s.t_span()
            starts.append(a)
            ends.append(b)
        else:
            raise TypeError(f'Unsupported stream type {type(s).__name__}')
    return max(starts), min(ends)


def align(streams, fs, t_start=None, t_end=None, methods=None, fill_value=np.nan):
    """
    Put several streams on one common time grid.

    Parameters
    ----------
    streams : dict
        ``{name: TimeSeries or SpikeTrains}``.
    fs : float
        Rate of the common grid (Hz).
    t_start, t_end : float, optional
        Window in seconds. Defaults to the overlap of all streams.
    methods : dict, optional
        Per-name resampling method for TimeSeries (see :meth:`TimeSeries.sample_at`),
        or for SpikeTrains: 'count' (default) or 'rate'.
        Other TimeSeries default to 'mean' when downsampling and 'linear' otherwise.

    Returns
    -------
    times : np.ndarray
        Common grid in seconds.
    aligned : dict
        ``{name: TimeSeries}`` all sharing the same clock and length.
    """
    methods = methods or {}
    if t_start is None or t_end is None:
        o_start, o_end = overlap(*streams.values())
        t_start = o_start if t_start is None else t_start
        t_end = o_end if t_end is None else t_end
    times = make_grid(fs, t_start, t_end)
    aligned = {}
    for name, s in streams.items():
        m = methods.get(name)
        if isinstance(s, SpikeTrains):
            ts = s.bin(fs, t_start, t_end)
            if m == 'rate':
                ts = replace(ts, data=ts.data * fs, units='Hz')
            elif m not in (None, 'count'):
                raise ValueError(f"SpikeTrains method must be 'count' or 'rate', got {m!r}")
        else:
            ts = s.resample(fs, t_start, t_end, method=m, fill_value=fill_value)
        aligned[name] = ts
    return times, aligned
