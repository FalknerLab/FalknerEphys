# Spec: recording folder format for import

Status: **draft** (2026-12-09). Defines what a recording must look like on disk before `falknerephys` imports it. Decisions are logged at the bottom; change the spec by adding a log line, not by silently rewriting it.

## Principles

1. **SpikeGLX output is the format.** No conversion, renaming or restructuring step is needed before import. Whatever SpikeGLX/OneBox writes is valid as-is. CatGT/TPrime outputs are not inputs.
2. **Raw files are read-only.** Import never modifies, moves or renames a `.bin` or `.meta`. Raw binaries are memory-mapped, not copied or cached.
3. **No derived files in the recording folder.** Import writes nothing. The only things added to a recording root are the outputs of explicit processing steps (sorting, and what downstream tools write inside the sorting's folder).
4. **The `.meta` file is the source of truth** for sampling rate, channel count, gains, probe layout and stream type. Filenames are used only to pair files; anything a filename implies is checked against the `.meta`.
5. **Probe data, raw or sorted, is the only requirement.** DAQ and behavior are optional add-ons, and raw data and sorting are each optional as long as the other is there (section 1). A missing add-on never breaks import of the rest.
6. **Infer, don't configure.** A recording with no extra files must import. A small optional manifest exists only for facts that cannot be read from the files (what a DAQ channel means, which behavior file goes with which camera).
7. **Fail loudly.** Ambiguity (two candidate files for one role) or an inconsistency (file size vs `.meta`) is an error with the paths involved, never a silent guess.

## 1. Minimum recording

A recording is **one folder** (the *recording root*). For each probe it holds, anywhere up to two levels down, **one of**:

| Kind | Files per probe | Use |
|---|---|---|
| **Raw** | `<stem>.imec<N>.ap.bin` + `<stem>.imec<N>.ap.meta` | sorting, waveforms, everything |
| **Sorted-only** | a Phy folder (section 6) + the `.ap.meta` next to it; no `.ap.bin` | spikes, aligned to DAQ; no raw waveforms |

`<stem>` is SpikeGLX's `<run>_g<G>_t<T>`. The `.ap.meta` is a few KB and must always be kept: it carries the calibrated sample rate and probe geometry. Standard SpikeGLX layouts, flat or with "folder per probe", both qualify:

```
<run>_g0/                              # recording root
  <run>_g0_t0.obx0.obx.bin   (.meta)   # optional: OneBox
  <run>_g0_t0.nidq.bin       (.meta)   # optional: NI-DAQ
  <run>_g0_imec0/
    <run>_g0_t0.imec0.ap.meta          # REQUIRED for every probe
    <run>_g0_t0.imec0.ap.bin           # raw; may be absent if sorted
    <run>_g0_t0.imec0.lf.bin (.meta)   # optional: LF band (NP1.0)
    <run>_g0_t0.imec0_kilosort4/       # optional Phy folder; required if no .ap.bin
  <name>.tiff                          # optional: histology stack(s) for registration (section 6b)
  <run>_g0_imec1/ ...                  # optional: more probes
  recording.yaml                       # optional manifest (section 4)
  behavior/                            # optional (section 5)
```

Rules:
- **One gate and one trigger per recording.** If the root holds more than one `g<G>_t<T>` stem, import fails and lists them. (A gate is a separate start/stop of saving within one SpikeGLX run, so `_g0` and `_g1` are separate files with separate starts; triggers `_t0, _t1` split one gate into several files. KS4 cannot sort across them.)
- **Each probe is its own stream**, keyed `imec0`, `imec1`, …. `.lf` is optional.
- **Pairing:** every `.bin` must have a `.meta` with the same name in the same folder. An orphan `.bin` is an error. A `.meta` without its `.bin` is fine (sorted-only).
- **Required `.meta` keys** (checked on import): `typeThis`, `nSavedChans`, `fileSizeBytes`, the stream's sample-rate key (`imSampRate` / `obSampRate` / `niSampRate`), and for probes `imroTbl` plus a geometry map (`snsGeomMap` or `snsShankMap`). When the `.bin` is present, its size must equal `fileSizeBytes` and be a whole number of `nSavedChans × 2`-byte samples; otherwise it is reported as truncated.
- The `.meta` sample rate (calibrated, e.g. 30000.12 Hz) is used; the nominal 30000 Hz is never assumed.

## 2. Streams and types

Every stream becomes a `timeseries` type, in seconds, on one clock.

| Stream | Files (`typeThis`) | Imports as |
|---|---|---|
| Probe AP / LF | `.imec<N>.ap/lf` (`imec`) | memmapped raw + `Clock`; probe geometry from `.meta` |
| OneBox | `.obx<N>.obx` (`obx`) | analog (XA) channels → `TimeSeries` in volts; digital (XD) words → TTL edge times |
| NI-DAQ | `.nidq` (`nidq`) | same as OneBox |
| Sync | SY channel of each imec/obx stream, or a DAQ channel | edge times used to fit `Clock`s; not a user-facing stream |
| Behavior | anything in `behavior/` | `TimeSeries` via a reader + a clock link (section 5) |
| Sorting | Phy folders (section 6) | `SpikeTrains` via `io.spikes.load_phy` |

Voltage conversion follows SpikeGLX's definition, `V = int16 × AiRangeMax / MaxInt / gain` (implemented in `io/spikeglx.py`, after SpikeGLX's `readSGLX.py`): per-channel gains from `imroTbl` for NP1-style probes, `imChan0apGain` otherwise, the probe table's fixed gain for older NP2 metadata, and an error for an unknown probe. Probe geometry comes from the `.meta` through probeinterface (`io/probe.py`).
Sync lines: imec and OneBox record the sync pulse in bit 6 of their SY word; NI-DAQ uses `syncNiChanType`/`syncNiChan`/`syncNiThresh`. Any other line can be named explicitly (`xd0.7`, `xa2@1.5`).

## 3. Time base

- **The reference clock is `imec0`'s AP stream.** t = 0 s is the first sample saved in that file. All other streams, spike times and behavior are expressed in seconds on this clock.
- Other streams are mapped onto it with `Clock.from_sync`, fitted on the shared sync square wave (SpikeGLX's sync pulse, recorded on every imec SY channel and on a OneBox/NI channel). This corrects both offset and rate drift. `io/sync.align_stream` does it: pulses are matched to the reference's by nearest neighbour, seeded by the start offset the two `.meta` files imply (`firstSample`), so a pulse is never matched to its neighbour; then refitted. It fails if fewer than 90% of overlapping pulses match.
- **Sorted-only probes** have no SY channel to read, so `kilosort4.run_ks4` saves the probe's sync pulse times into the Phy folder after each sort, while the raw data is still there: `sync_rising_samples.npy`, the rising edges of bit 6 of the SY channel as int64 sample indices of the `.ap.bin` (the same units as `spike_times.npy`). That file is what aligns sorted spikes to the DAQ later. For an older sorting, add it with `io.sync.save_sync_edges(ap_bin, phy_folder)` before deleting the raw data. If the `.ap.bin` has no SY channel, or no pulses on it, nothing is written and a warning says so.
- If a stream has no usable sync edges, it imports on its own clock (`t0 = 0`, its `.meta` rate) and is flagged `aligned=False` with a warning. It is never silently treated as aligned.
- Fit residuals are reported; above a tolerance (default 1 ms) import warns.

## 4. Optional manifest: `recording.yaml`

Only for what the files cannot say. Every field is optional; the file itself is optional. Unknown keys are an error (to catch typos).

```yaml
subject: M123                  # free text, carried into provenance
notes: "first day post-implant"

daq:                           # name DAQ channels; unnamed ones import as xa0, xa1, xd0.3, ...
  obx0:
    xa0: lick_sensor
    xa1: laser_command
    xd0.0: camera_frames       # digital word 0, bit 0
  sync: obx0/xd0.7             # only if not SpikeGLX's default sync channel

behavior:                      # link each behavior file to a clock (section 5)
  - file: behavior/top_cam.analysis.h5
    reader: sleap
    frames: obx0/xd0.0         # TTL edges = frame times, OR
  # - file: behavior/arena.csv
  #   reader: csv
  #   timestamps: behavior/arena_times.npy   # seconds on the reference clock
```

## 5. Behavior (optional)

- Lives in `behavior/` (any files, any format). Import ignores it unless the manifest lists it.
- Each listed file needs a **reader** (named, e.g. `sleap`, `csv`; readers are small separate functions, not part of the core loader) and **one clock link**:
  - `frames:` a DAQ TTL channel whose edges are the frame times (preferred, fitted with `Clock.from_timestamps`), or
  - `timestamps:` a file of per-frame times already in seconds on the reference clock.
- Frame-count mismatch between the file and the TTL edges is an error (dropped frames must be resolved explicitly).
- No behavior format, frame rate (e.g. 40 Hz) or camera count is assumed anywhere in the core format.

## 6. Sorting output (optional unless sorted-only)

Implemented in `falknerephys/io/recording.py` (`find_sorting`, `probe_files_for_sorting`).

- A sorting is a **Phy folder**: any folder holding `spike_times.npy`. Its name doesn't matter.
- It sits **next to the `.ap.bin`/`.ap.meta` it sorted** (in the same folder). `kilosort4.run_ks4` names it `<stem>.imec<N>_kilosort4/` (the `.bin` name minus `.ap.bin`), so probes saved in one folder never share a name. Sortings made before 2026-12-09 are named `<stem>_kilosort4/` and are still found by the rules below.
- `kilosort4.find_bins_no_ks` counts a `.bin` as sorted only if a Phy folder next to it maps back to it by these rules, so one probe's sorting never hides another's. A folder with no `spike_times.npy` (a crashed sort) doesn't count.
- Functions that take a sorting accept either the Phy folder or a recording root holding exactly one; several is an error listing them.
- **Which probe it belongs to:** the `.ap.meta` in its parent folder. If that folder holds several probes, the one named in the Phy folder's `params.py` (`dat_path`, file name only, so moved data still resolves), or else the one whose stem the Phy folder's name starts with. Otherwise an error.
- More than one sorting per probe is allowed (e.g. reruns); then the path must be given explicitly.
- Downstream products (`bombcell/`, `RawWaveforms/`, UnitMatch outputs) live inside their Phy folder, and are never required to import the recording.

## 6b. Histology (optional)

Implemented in `falknerephys/io/recording.py` (`find_histology`) and `register.py`.

- A histology stack is any `.tif`/`.tiff` in the recording folder or one level below it (e.g. `histology/`), never inside a Phy folder or a registration's output folder. Its name doesn't matter.
- One 3D (z, y, x) stack per channel, as `register.make_tiff_stack` writes. Its voxel sizes and orientation are not in the file: they are given when registering (lab light-sheet default: 10 x 5.91 x 5.91 µm, `sal`).
- Registration writes `brainreg/` next to the stack (`brainreg_ds50/`, `brainreg_ds25/` when downsampled in-plane first): brainreg's own files plus `falknerephys_register.json` (what was run). Like a sorting, it is a product of a step, never required to import the recording.

## 7. What import returns (sketch)

```python
rec = load_recording("D:/data/M123_day1_g0")     # lazy: parses .meta, reads nothing large
rec.probes["imec0"].ap        # memmapped raw (None if sorted-only), with .clock, .geometry
rec.daq["lick_sensor"]        # TimeSeries (volts), on the reference clock
rec.events["camera_frames"]   # TTL edge times (s)
rec.behavior["top_cam"]       # TimeSeries, only if in the manifest
rec.sortings["imec0"]         # Phy path(s); rec.spikes("imec0") -> SpikeTrains
rec.check()                   # runs every validation rule above, returns a report
```

## Open questions

None at the moment.

## Decision log

- 2026-12-09: Draft created. SpikeGLX layout as-is; `.meta` as source of truth; only probe data required; `imec0` AP as reference clock; optional `recording.yaml` (YAML because PyYAML is already a dependency and the old GUI used `metadata.yml`); behavior and sorting are opt-in add-ons.
- 2026-12-09: Sorted-only recordings allowed (Phy folder + `.ap.meta`, no `.ap.bin`), with the probe's sync edges saved in the Phy folder so they can still be aligned to DAQ signals. No CatGT/TPrime inputs. No derived files in the recording folder (import writes nothing). One gate and one trigger per recording kept. Sorting discovery rules implemented in `io/recording.py`; `prep_raw_unitmatch` and `unitmatch.load_sessions` now use them instead of the fixed `<fold>/<fold>_g0_t0.imec0.ap.bin` and `<fold>/kilosort4/` names.
- 2026-12-09: Sync edges for sorted-only alignment implemented: `io/sync.py` (`save_sync_edges`, `load_sync_edges`), called by `run_ks4` after each sort. File `sync_rising_samples.npy` in the Phy folder: rising edges only (one per pulse is enough for `Clock.from_sync`), raw sample indices (no conversion, so nothing depends on a rate). A failure to save it warns but doesn't stop a batch of sorts.
- 2026-12-09: Sorting folders named `<stem>.imec<N>_kilosort4/` (option 1 of four considered: full name with a dot; underscore variant; requiring folder-per-probe; one `kilosort4/` folder with per-probe subfolders). Keeps the name unique per probe in any layout and matches the `.bin`'s own name; old `<stem>_kilosort4/` sortings are still found. `find_bins_no_ks` now checks per probe. A flat two-probe folder sorted under the old name holds only the probe sorted last (named in its `params.py`); the other probe is re-sorted.
- 2026-12-09: SpikeInterface and neo dropped. Reading (`io/spikeglx.py`), geometry (`io/probe.py`, probeinterface) and clock fitting (`io/sync.py`) implemented against this spec; `run_ks4` takes `fs`, `n_chan_bin` and the probe from each `.meta`.
- 2026-12-11: Histology stacks (section 6b) added as an optional item, found by `io.recording.find_histology`; registration output lives next to the stack.
