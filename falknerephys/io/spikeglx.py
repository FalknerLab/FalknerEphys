"""
Read SpikeGLX streams (imec probes, OneBox, NI-DAQ) as described by their ``.meta`` files.

One :class:`Stream` per ``.bin``/``.meta`` pair. Everything comes from the ``.meta``: the
calibrated sample rate, which file columns hold which channel group, and each column's
int16 -> physical-unit factor. The ``.bin`` is memory-mapped on demand and may be absent
(a sorted-only probe): everything except reading samples still works.

The conversion rules follow SpikeGLX's own ``readSGLX.py`` (SpikeGLX_Datafile_Tools) and its
metadata guide, not neo's reader, which maps NP1 gains by file position (wrong when only some
channels were saved) and hard-codes the integer range instead of reading it from the ``.meta``:

- imec: ``uV = int16 * 1e6 * imAiRangeMax / imMaxInt / gain``. NP1-style probes take a gain
  per channel from ``imroTbl``; other probes take ``imChan0apGain``/``imChan0lfGain``;
  older NP2.x metadata without those takes the probe's fixed gain from probeinterface's bundled
  probe table; a probe with neither is an error, never a gain of 1.
- OneBox: ``V = int16 * obAiRangeMax / obMaxInt`` for analog (XA) channels.
- NI-DAQ: ``V = int16 * niAiRangeMax / niMaxInt / g``, with ``g`` = ``niMNGain`` (MN),
  ``niMAGain`` (MA) or 1 (XA).
- Digital columns (imec SY, OneBox XD/SY, NI XD) are 16-bit words: no conversion (NaN).

Times: a stream's own :class:`~falknerephys.timeseries.Clock` is ``Clock(fs, 0)``, sample 0
of its file. Putting streams on the reference clock is ``io.sync``'s job.
See ``docs/features/recording-format.md``.
"""
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from falknerephys.io.recording import check_bin, meta_path_for, read_meta
from falknerephys.timeseries import Clock, TimeSeries

# Probe types whose imroTbl carries a per-channel AP and LF gain (readSGLX.py, ChanGainsIM).
NP1_IMRO_TYPES = frozenset({0, 1020, 1030, 1200, 1100, 1120, 1121, 1122, 1123, 1300})

# Per stream type: .meta key of the sample rate, and the channel groups in file order
# (the key holding saved counts, the key holding acquired counts, group names).
_TYPES = {
    "imec": ("imSampRate", "snsApLfSy", "acqApLfSy", ("ap", "lf", "sy")),
    "obx": ("obSampRate", "snsXaDwSy", "acqXaDwSy", ("xa", "xd", "sy")),
    "nidq": ("niSampRate", "snsMnMaXaDw", "acqMnMaXaDw", ("mn", "ma", "xa", "xd")),
}
DIGITAL_GROUPS = frozenset({"sy", "xd"})


@dataclass(frozen=True)
class Stream:
    """
    One SpikeGLX stream: a ``.meta`` and (optionally) its ``.bin``.

    Build with :meth:`open`. Attributes are read from the ``.meta`` once.
    """
    meta_path: Path
    meta: dict = field(repr=False)

    @classmethod
    def open(cls, path):
        """
        Open a stream from its ``.bin`` or ``.meta`` path. Checks the required ``.meta`` keys,
        and the ``.bin`` size against the ``.meta`` when the ``.bin`` is there.
        """
        path = Path(path)
        meta_path = path if path.suffix == ".meta" else meta_path_for(path)
        if not meta_path.is_file():
            raise FileNotFoundError(f"No .meta for {path}")
        stream = cls(meta_path, read_meta(meta_path))
        stream._validate()
        return stream

    # ------------------------------------------------------------------ identity
    @property
    def kind(self):
        """'imec', 'obx' or 'nidq' (``typeThis``)."""
        return self.meta["typeThis"]

    @property
    def bin_path(self):
        """The ``.bin`` path, or ``None`` if it isn't there (sorted-only probe)."""
        p = self.meta_path.with_suffix(".bin")
        return p if p.is_file() else None

    @property
    def band(self):
        """'ap' or 'lf' for an imec stream, else ``None`` (from the file name, checked against the .meta)."""
        if self.kind != "imec":
            return None
        band = self.meta_path.name.split(".")[-2]
        if band not in ("ap", "lf"):
            raise ValueError(f"{self.meta_path.name}: imec stream name should end in .ap.meta or .lf.meta")
        return band

    @property
    def name(self):
        """Stream key, e.g. 'imec0.ap', 'obx0', 'nidq' (device from the file name)."""
        parts = self.meta_path.name.split(".")
        if self.kind == "imec":
            return f"{parts[-3]}.{parts[-2]}"
        if self.kind == "obx":
            return parts[-3]
        return "nidq"

    # ------------------------------------------------------------------ sizes and time
    @property
    def fs(self):
        """Calibrated sample rate (Hz) from the ``.meta``."""
        return float(self.meta[_TYPES[self.kind][0]])

    @property
    def n_chans(self):
        return int(self.meta["nSavedChans"])

    @property
    def n_samples(self):
        return int(self.meta["fileSizeBytes"]) // (2 * self.n_chans)

    @property
    def clock(self):
        """The stream's own clock: sample 0 of the file is t = 0."""
        return Clock(self.fs, 0.0)

    @property
    def units(self):
        return "uV" if self.kind == "imec" else "V"

    # ------------------------------------------------------------------ channels
    @cached_property
    def groups(self):
        """``{group: slice of file columns}`` in file order, e.g. ``{'ap': 0:384, 'lf': 384:384, 'sy': 384:385}``."""
        _, saved_key, _, names = _TYPES[self.kind]
        counts = _ints(self.meta[saved_key])
        if len(counts) != len(names) or sum(counts) != self.n_chans:
            raise ValueError(f"{self.meta_path.name}: {saved_key}={self.meta[saved_key]} doesn't add up to "
                             f"nSavedChans={self.n_chans}")
        out, start = {}, 0
        for name, n in zip(names, counts):
            out[name] = slice(start, start + n)
            start += n
        return out

    @cached_property
    def acq_channels(self):
        """Acquisition channel index of each file column (``snsSaveChanSubset``, or all of them in order)."""
        subset = self.meta.get("snsSaveChanSubset", "all").strip()
        if subset != "all":
            chans = []
            for part in subset.split(","):
                lo, _, hi = part.partition(":")
                chans += range(int(lo), int(hi or lo) + 1)
            chans = np.array(chans, dtype=np.int64)
            if chans.size != self.n_chans:
                raise ValueError(f"{self.meta_path.name}: snsSaveChanSubset lists {chans.size} channels, "
                                 f"nSavedChans={self.n_chans}")
            return chans
        # 'all': the saved groups are the acquired groups, laid out back to back in acquisition order
        _, _, acq_key, names = _TYPES[self.kind]
        acq = _ints(self.meta[acq_key]) if acq_key in self.meta else [g.stop - g.start for g in self.groups.values()]
        starts = np.concatenate([[0], np.cumsum(acq)[:-1]])
        return np.concatenate([starts[i] + np.arange(self.groups[n].stop - self.groups[n].start)
                               for i, n in enumerate(names)]).astype(np.int64)

    def group_of(self, column):
        """Group name of a file column."""
        for name, sl in self.groups.items():
            if sl.start <= column < sl.stop:
                return name
        raise IndexError(f"Column {column} out of range (nSavedChans={self.n_chans})")

    @cached_property
    def conversion(self):
        """Per-column factor from int16 to :attr:`units` (µV for imec, V otherwise); NaN for digital words."""
        conv = np.full(self.n_chans, np.nan)
        if self.kind == "imec":
            ap_gain, lf_gain = self._imec_gains()
            i2v = float(self.meta["imAiRangeMax"]) / self._imec_max_int()
            n_ap = len(ap_gain)
            for g, gains, base in (("ap", ap_gain, 0), ("lf", lf_gain, n_ap)):
                cols = np.arange(self.n_chans)[self.groups[g]]
                conv[cols] = 1e6 * i2v / gains[self.acq_channels[cols] - base]
        elif self.kind == "obx":
            conv[self.groups["xa"]] = float(self.meta["obAiRangeMax"]) / int(self.meta["obMaxInt"])
        else:
            i2v = float(self.meta["niAiRangeMax"]) / int(self.meta.get("niMaxInt", 32768))
            conv[self.groups["mn"]] = i2v / float(self.meta["niMNGain"])
            conv[self.groups["ma"]] = i2v / float(self.meta["niMAGain"])
            conv[self.groups["xa"]] = i2v
        return conv

    def _imec_max_int(self):
        if "imMaxInt" in self.meta:
            return int(self.meta["imMaxInt"])
        if self._probe_type() in NP1_IMRO_TYPES:
            return 512  # NP1 metadata from before imMaxInt was written
        raise ValueError(f"{self.meta_path.name}: no imMaxInt for probe type {self._probe_type()}")

    def _probe_type(self):
        return int(self.meta.get("imDatPrb_type", 0))

    def _imec_gains(self):
        """(AP gain, LF gain) per acquired channel, as readSGLX.ChanGainsIM."""
        n_ap, n_lf = _ints(self.meta["acqApLfSy"])[:2]
        ptype = self._probe_type()
        if ptype in NP1_IMRO_TYPES:
            entries = _imro_entries(self.meta["imroTbl"])[1:]
            if len(entries) < n_ap:
                raise ValueError(f"{self.meta_path.name}: imroTbl has {len(entries)} channels, expected {n_ap}")
            ap = np.array([float(e.split()[3]) for e in entries[:n_ap]])
            lf = np.array([float(e.split()[4]) for e in entries[:n_lf]]) if n_lf else np.zeros(0)
            return ap, lf
        if "imChan0apGain" in self.meta:
            ap = float(self.meta["imChan0apGain"])
            lf = float(self.meta.get("imChan0lfGain", "nan"))
        elif ptype == 1110:  # UHD active: gains in the imroTbl header
            header = _imro_entries(self.meta["imroTbl"])[0].split(",")
            ap, lf = float(header[3]), float(header[4])
        else:  # fixed-gain probes (NP2.x) in metadata from before imChan0apGain: the probe table's gain
            ap, lf = _table_gain(self.meta, self.meta_path.name), np.nan
        return np.full(n_ap, ap), np.full(n_lf, lf)

    # ------------------------------------------------------------------ data
    def data(self):
        """The raw int16 samples, memory-mapped, shape ``(n_samples, n_chans)``."""
        if self.bin_path is None:
            raise FileNotFoundError(f"No .bin for {self.meta_path} (sorted-only?)")
        return np.memmap(self.bin_path, dtype=np.int16, mode="r", shape=(self.n_samples, self.n_chans))

    def analog(self, columns, t_start=None, t_end=None, name=None):
        """
        Analog columns converted to :attr:`units`, as a :class:`TimeSeries` on the stream's own clock.

        ``columns`` is a column index, a list of them, or a group name ('xa', 'ap', ...).
        ``t_start``/``t_end`` (seconds, own clock, half-open) limit how much is read.
        """
        cols = np.arange(self.n_chans)[self.groups[columns]] if isinstance(columns, str) else np.atleast_1d(columns)
        conv = self.conversion[cols]
        if np.isnan(conv).any():
            raise ValueError(f"Columns {cols[np.isnan(conv)].tolist()} are digital words; use digital()")
        i0, i1 = self._sample_range(t_start, t_end)
        values = np.asarray(self.data()[i0:i1, cols], dtype=np.float64) * conv
        if np.ndim(columns) == 0 and not isinstance(columns, str):
            values = values[:, 0]
            channels = None
        else:
            channels = cols.tolist()
        return TimeSeries(values, self.clock.shifted(i0 / self.fs), name=name or self.name,
                          channels=channels, units=self.units)

    def digital(self, word=0, group=None):
        """
        One digital word (16 lines) as a uint16 array over the whole file.

        ``group`` defaults to the stream's digital group: 'sy' for imec, 'xd' for OneBox/NI.
        """
        group = group or ("sy" if self.kind == "imec" else "xd")
        sl = self.groups[group]
        if not 0 <= word < sl.stop - sl.start:
            raise IndexError(f"{self.name} has {sl.stop - sl.start} {group} word(s), asked for word {word}")
        return np.asarray(self.data()[:, sl.start + word]).view(np.uint16)

    def _sample_range(self, t_start, t_end):
        i0 = 0 if t_start is None else max(0, int(self.clock.to_samples(t_start, mode="ceil")))
        i1 = self.n_samples if t_end is None else min(self.n_samples, int(self.clock.to_samples(t_end, mode="ceil")))
        return i0, max(i0, i1)

    # ------------------------------------------------------------------ checks
    def _validate(self):
        missing = [k for k in ("typeThis", "nSavedChans", "fileSizeBytes") if k not in self.meta]
        if missing:
            raise ValueError(f"{self.meta_path}: .meta lacks {', '.join(missing)}")
        if self.kind not in _TYPES:
            raise ValueError(f"{self.meta_path}: unknown typeThis={self.kind}")
        rate_key, saved_key = _TYPES[self.kind][:2]
        need = [rate_key, saved_key] + (["imroTbl", "imAiRangeMax", "acqApLfSy"] if self.kind == "imec" else [])
        missing = [k for k in need if k not in self.meta]
        if missing:
            raise ValueError(f"{self.meta_path}: .meta lacks {', '.join(missing)}")
        self.groups  # noqa: B018 - parses and checks the channel counts
        if self.bin_path is not None:
            check_bin(self.bin_path, self.meta)


def _table_gain(meta, label):
    """
    The single AP gain listed for this probe in probeinterface's bundled Neuropixels table
    (SpikeGLX's ProbeTable). Raises if the probe isn't listed or its gain is configurable.
    """
    import json
    import probeinterface
    table = json.loads((Path(probeinterface.__file__).parent / "resources" /
                        "neuropixels_probe_features.json").read_text())
    pn = meta.get("imDatPrb_pn") or table["z_imro_format_type_to_part_number"].get(meta.get("imDatPrb_type", ""))
    gains = table["neuropixels_probes"].get(pn, {}).get("ap_gain_list", "").split(",")
    if len(gains) != 1 or not gains[0]:
        raise ValueError(f"{label}: no imChan0apGain in the .meta, and the probe table has no single gain "
                         f"for probe {pn!r} (type {meta.get('imDatPrb_type')})")
    return float(gains[0])


def _ints(text):
    return [int(x) for x in text.split(",")]


def _imro_entries(imro):
    """'(hdr)(e1)(e2)...' -> ['hdr', 'e1', 'e2', ...]."""
    return [e.lstrip("(") for e in imro.split(")") if e.strip("( ")]


def find_streams(root, max_depth=2):
    """
    Every SpikeGLX stream (``.meta``) at ``root`` or up to ``max_depth`` folder levels below,
    keyed by :attr:`Stream.name`. Two streams with the same name (e.g. two gates) are an error.
    """
    root = Path(root)
    metas, level = sorted(root.glob("*.meta")), [root]
    for _ in range(max_depth):
        level = [d for p in level for d in sorted(p.iterdir()) if d.is_dir()]
        metas += [m for d in level for m in sorted(d.glob("*.meta"))]
    streams = {}
    for m in metas:
        s = Stream.open(m)
        if s.name in streams:
            raise ValueError(f"Two {s.name} streams under {root}: {streams[s.name].meta_path} and {m}. "
                             f"A recording holds one gate and one trigger.")
        streams[s.name] = s
    return streams
