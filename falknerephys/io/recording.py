"""
Find and check the files of a recording, following ``docs/features/recording-format.md``.

A recording is a folder holding SpikeGLX output as written (``<stem>.imec<N>.ap.bin`` +
``.ap.meta``), optionally with a Phy folder (Kilosort output) next to the ``.ap.bin`` it sorted.
A *sorted-only* recording keeps the Phy folder and the ``.ap.meta`` but not the ``.ap.bin``.

Discovery never relies on a fixed run name (``_g0_t0``) or sorting folder name: the ``.meta``
files and the Phy marker file (``spike_times.npy``) identify what is what, and anything
ambiguous is an error listing the candidates.

Light on purpose: standard library only, so importing it pulls in no sorting stack.
"""
import re
from pathlib import Path, PureWindowsPath

PHY_MARKER = "spike_times.npy"
MAX_DEPTH = 2  # how far below a recording root to look


def read_meta(meta_path):
    """
    Parse a SpikeGLX ``.meta`` file into ``{key: value}`` strings.

    SpikeGLX prefixes some keys with ``~`` (e.g. ``~imroTbl``); the ``~`` is dropped.
    """
    out = {}
    with open(meta_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            key, sep, value = line.strip().partition("=")
            if sep:
                out[key.lstrip("~")] = value
    return out


def check_bin(bin_path, meta=None):
    """
    Check a ``.bin`` against its ``.meta`` and return ``(n_samples, n_saved_chans)``.

    Raises ``ValueError`` if the file size differs from ``fileSizeBytes`` or is not a whole
    number of int16 samples across ``nSavedChans`` channels (a truncated or mismatched file).
    """
    bin_path = Path(bin_path)
    meta = read_meta(meta_path_for(bin_path)) if meta is None else meta
    n_chans = int(meta["nSavedChans"])
    expected = int(meta["fileSizeBytes"])
    actual = bin_path.stat().st_size
    if actual != expected:
        raise ValueError(f"{bin_path}: size {actual} bytes, but its .meta says fileSizeBytes={expected}")
    frame = 2 * n_chans
    if actual % frame:
        raise ValueError(f"{bin_path}: size {actual} is not a whole number of {n_chans}-channel int16 samples")
    return actual // frame, n_chans


def meta_path_for(bin_path):
    """``x.ap.bin`` -> ``x.ap.meta`` (same folder)."""
    return Path(bin_path).with_suffix(".meta")


def is_sorting(path):
    """True if ``path`` is a Phy folder (holds ``spike_times.npy``)."""
    return (Path(path) / PHY_MARKER).is_file()


def find_sortings(root, max_depth=MAX_DEPTH):
    """All Phy folders at ``root`` or up to ``max_depth`` folder levels below it, sorted."""
    root = Path(root)
    if is_sorting(root):
        return [root]
    found, level = [], [root]
    for _ in range(max_depth):
        level = [d for p in level for d in sorted(p.iterdir()) if d.is_dir()]
        found += [d for d in level if is_sorting(d)]
        level = [d for d in level if not is_sorting(d)]  # don't look inside a sorting
    return sorted(found)


HISTOLOGY_SUFFIXES = (".tif", ".tiff")
REGISTRATION_MARKERS = ("brainreg.json", "falknerephys_register.json")  # files in a registration's output folder


def _is_registration_output(d):
    # by marker file, or by register.registration_dir's names (a run in progress has no marker yet)
    return any((d / m).is_file() for m in REGISTRATION_MARKERS) or re.fullmatch(r"brainreg(_ds\d+)?", d.name)


def find_histology(root, max_depth=1):
    """
    Histology stacks (``.tif``/``.tiff``) in a recording folder or up to ``max_depth`` levels
    below it, sorted. Never inside a Phy folder or a registration's output folder.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Not a folder: {root}")
    found, level = [], [root]
    for depth in range(max_depth + 1):
        found += [f for d in level for f in sorted(d.iterdir())
                  if f.is_file() and f.suffix.lower() in HISTOLOGY_SUFFIXES and not f.name.endswith(".partial.tiff")]
        if depth < max_depth:
            level = [d for p in level for d in sorted(p.iterdir())
                     if d.is_dir() and not is_sorting(d) and not _is_registration_output(d)]
    return sorted(found)


def find_sorting(path):
    """
    Resolve ``path`` to exactly one Phy folder.

    ``path`` may be the Phy folder itself or a recording root holding exactly one sorting.
    Raises ``FileNotFoundError`` if there is none and ``ValueError`` (listing them) if there
    are several: then pass the Phy folder you mean.
    """
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Not a folder: {path}")
    found = find_sortings(path)
    if not found:
        raise FileNotFoundError(f"No Phy folder ({PHY_MARKER}) in {path} or {MAX_DEPTH} levels below it")
    if len(found) > 1:
        listing = "\n  ".join(str(f) for f in found)
        raise ValueError(f"{len(found)} sortings under {path}; pass the one you mean:\n  {listing}")
    return found[0]


def _dat_path_names(ks_dir):
    """
    File names of the binaries Kilosort sorted, from ``params.py`` ``dat_path`` (if any).

    Read as text, not evaluated: a Windows path written with backslashes (``'C:\\Users...'``)
    isn't a valid Python literal. ``dat_path`` may be one quoted path or a list of them.
    """
    params = Path(ks_dir) / "params.py"
    if not params.is_file():
        return set()
    for line in params.read_text(encoding="utf-8", errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "dat_path":
            return {PureWindowsPath(v).name for v in re.findall(r"""['"]([^'"]+)['"]""", value)}
    return set()


def probe_files_for_sorting(ks_dir):
    """
    Find the ``.ap.bin`` and ``.ap.meta`` a Phy folder was sorted from.

    They are looked for next to the Phy folder (in its parent), where ``kilosort4.run_ks4``
    writes it. When that folder holds several probes' ``.ap.meta`` files, the one named in
    ``params.py``'s ``dat_path``, or whose stem the Phy folder's name starts with, is chosen.

    Returns ``(ap_bin, ap_meta)``. ``ap_bin`` is ``None`` for a sorted-only recording (raw
    data not kept). Both are ``None`` if no ``.ap.meta`` is there at all. Raises ``ValueError``
    if the match is ambiguous, or if the ``.ap.bin`` has no ``.meta`` or fails :func:`check_bin`.
    """
    ks_dir = Path(ks_dir)
    parent = ks_dir.parent
    metas = sorted(parent.glob("*.ap.meta"))
    bins = sorted(parent.glob("*.ap.bin"))
    orphans = [b for b in bins if not meta_path_for(b).is_file()]
    if orphans:
        raise ValueError(f"No .meta next to {', '.join(str(b) for b in orphans)}")

    if len(metas) > 1:
        names = _dat_path_names(ks_dir)
        by_dat = [m for m in metas if m.with_suffix(".bin").name in names]
        by_name = [m for m in metas if ks_dir.name.startswith(m.name[:-len(".ap.meta")])]
        for picked in (by_dat, by_name):
            if len(picked) == 1:
                metas = picked
                break
    if len(metas) > 1:
        listing = "\n  ".join(str(m) for m in metas)
        raise ValueError(f"Can't tell which probe {ks_dir} was sorted from; candidates:\n  {listing}")
    if not metas:
        return None, None

    ap_meta = metas[0]
    ap_bin = ap_meta.with_suffix(".bin")
    if not ap_bin.is_file():
        return None, ap_meta
    check_bin(ap_bin, read_meta(ap_meta))
    return ap_bin, ap_meta
