"""Small but realistic SpikeGLX .bin/.meta pairs for tests (not real recordings).

Field names and formats follow SpikeGLX's metadata guide. Values that set the scaling are
the real ones for each probe type, so expected conversions can be checked by hand:
NP1 AP: 1e6 * 0.6 / 512 / 500 = 2.34375 uV per bit; NP2: 1e6 * 0.5 / 8192 / 80 = 0.762939... uV.
"""
from pathlib import Path

import numpy as np


def _write(folder, name, data, fields):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = np.ascontiguousarray(data, dtype=np.int16)
    bin_path = folder / f"{name}.bin"
    data.tofile(bin_path)
    fields = {"nSavedChans": data.shape[1], "fileSizeBytes": data.nbytes, "firstSample": 0, **fields}
    lines = [f"{'~' if k in ('imroTbl', 'snsGeomMap', 'snsChanMap', 'snsShankMap') else ''}{k}={v}"
             for k, v in fields.items() if v is not None]
    (folder / f"{name}.meta").write_text("\n".join(lines) + "\n")
    return bin_path


def np1_imro(ap_gains=None, lf_gain=250):
    """NP1 (type 0) imroTbl: (chan bank ref apgain lfgain apfilt) for 384 channels in bank 0."""
    ap_gains = np.full(384, 500) if ap_gains is None else ap_gains
    return "(0,384)" + "".join(f"({c} 0 0 {ap_gains[c]} {lf_gain} 1)" for c in range(384))


def np2_4shank_imro():
    """NP2.0 4-shank (type 24) imroTbl: (chan shank bank ref electrode), 96 channels per shank."""
    return "(24,384)" + "".join(f"({c} {c // 96} 0 0 {c % 96})" for c in range(384))


def write_imec(folder, stem="run_g0_t0.imec0", band="ap", n_samples=100, data=None, probe="np1",
               subset="all", sy=None, fs=30000.0, first_sample=0, **extra):
    """
    An imec .bin/.meta. ``probe``: 'np1' (type 0, gains in imroTbl) or 'np2_4shank'
    (type 24, NP2010). ``subset``: 'all' or an snsSaveChanSubset string; with a subset, the
    AP channels saved are the ones it lists below 384 (plus SY if 768 is listed).
    ``sy``: values for the SY column (default zeros); ``data`` overrides all columns.
    """
    if subset == "all":
        n_neural = 384
        has_sy = True
    else:
        acq = [int(x) for part in subset.split(",") for x in
               (range(int(part.split(":")[0]), int(part.split(":")[-1]) + 1))]
        n_neural = sum(a < 768 for a in acq)
        has_sy = 768 in acq
    n_chans = n_neural + has_sy
    if data is None:
        data = np.random.default_rng(0).integers(-200, 200, (n_samples, n_chans), dtype=np.int16)
        if has_sy:
            data[:, -1] = 0 if sy is None else sy
    if probe == "np1":
        fields = {"imDatPrb_type": 0, "imDatPrb_pn": "NP1000", "imAiRangeMax": 0.6, "imMaxInt": 512,
                  "imroTbl": np1_imro(), "acqApLfSy": "384,384,1"}
    else:
        fields = {"imDatPrb_type": 24, "imDatPrb_pn": "NP2010", "imAiRangeMax": 0.5, "imMaxInt": 8192,
                  "imroTbl": np2_4shank_imro(), "acqApLfSy": "384,0,1"}
    sns = f"{n_neural},0,{int(has_sy)}" if band == "ap" else f"0,{n_neural},{int(has_sy)}"
    fields.update({"typeThis": "imec", "imSampRate": fs, "snsApLfSy": sns, "snsSaveChanSubset": subset,
                   "firstSample": first_sample})
    fields.update(extra)
    return _write(folder, f"{stem}.{band}", data, fields)


def write_obx(folder, stem="run_g0_t0.obx0", xa=None, xd=None, sy=None, n_samples=100, fs=30303.03,
              first_sample=0, **extra):
    """A OneBox .bin/.meta with analog XA columns, one XD word and one SY word."""
    xa = np.zeros((n_samples, 2), np.int16) if xa is None else np.asarray(xa).reshape(len(xa), -1)
    n = xa.shape[0]
    xd = np.zeros(n, np.int16) if xd is None else xd
    sy = np.zeros(n, np.int16) if sy is None else sy
    data = np.column_stack([xa, xd, sy])
    k = xa.shape[1]
    fields = {"typeThis": "obx", "obSampRate": fs, "snsXaDwSy": f"{k},1,1", "acqXaDwSy": f"{k},1,1",
              "snsSaveChanSubset": "all", "obAiRangeMax": 5, "obAiRangeMin": -5, "obMaxInt": 32768,
              "firstSample": first_sample, **extra}
    return _write(folder, f"{stem}.obx", data, fields)


def write_nidq(folder, stem="run_g0_t0", mn=None, xa=None, xd=None, n_samples=100, fs=25000.0, **extra):
    """An NI-DAQ .bin/.meta: MN, XA analog columns and one XD word (no MA)."""
    mn = np.zeros((n_samples, 1), np.int16) if mn is None else np.asarray(mn).reshape(len(mn), -1)
    n = mn.shape[0]
    xa = np.zeros((n, 1), np.int16) if xa is None else np.asarray(xa).reshape(n, -1)
    xd = np.zeros(n, np.int16) if xd is None else xd
    data = np.column_stack([mn, xa, xd])
    counts = f"{mn.shape[1]},0,{xa.shape[1]},1"
    fields = {"typeThis": "nidq", "niSampRate": fs, "snsMnMaXaDw": counts, "acqMnMaXaDw": counts,
              "snsSaveChanSubset": "all", "niAiRangeMax": 5, "niMaxInt": 32768, "niMNGain": 200,
              "niMAGain": 1, **extra}
    return _write(folder, f"{stem}.nidq", data, fields)


def square_bits(n, period, bit, phase=0, noise_bits=0):
    """int16 word whose ``bit`` is a square wave of ``period`` samples (+ random lower bits)."""
    level = (((np.arange(n) + phase) // (period // 2)) % 2).astype(np.int16)
    word = level << bit
    if noise_bits:
        word = word | np.random.default_rng(1).integers(0, 2 ** noise_bits, n).astype(np.int16)
    return word.astype(np.int16)


def rising(n, period, phase=0):
    level = ((np.arange(n) + phase) // (period // 2)) % 2
    return np.flatnonzero(np.diff(level) == 1) + 1
