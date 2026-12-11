# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`falknerephys` is the Falkner Lab's Python package for analyzing chronic silicon-probe (Neuropixels and White Matter wireless) recordings from mice: spike sorting, curation, cross-session unit tracking, histology/probe registration to Allen CCFv3, and neural decoding/encoding models. It is analysis code for scientists, not a service: there is no test suite, linter config, or CI.

## Environment & commands

```bash
python tools/setup_env.py   # creates (or updates) env "FalknerEphys" from environment.yml, with the right torch build
conda activate FalknerEphys
```

- Python must be 3.12 (setup.py `>=3.12,<3.13`). Dependencies come from `requirements.txt`, which setup.py reads directly (comment lines skipped). Add new dependencies there, inside the ranges in `docs/reviews/2026-12-09-dependency-audit.md`: notably numpy `<2.5` (brainglobe-atlasapi 3.1) and pandas `<3` (UnitMatch upstream). Optional parts are extras: `pip install -e .[gui]` (the browser GUI: fastapi, uvicorn), `.[analysis]` (pynapple, planned), `.[all]`. Never put GUI packages in `requirements.txt`: plain `pip install -e .` is the headless install and must stay free of the web stack. `environment.yml` installs `.[gui]`. SpikeInterface and neo are not dependencies (dropped 2026-12-09); `probeinterface==0.5.0` is, for probe geometry only.
- `environment.yml` sets `PYTHONUTF8=1` (Bombcell 0.89 crashes on import under cp1252 when output is piped) and `QT_API=pyqt6`.
- One env does everything, sorting included (decided 2026-12-09; no separate `ks4-sort` env). `tools/setup_env.py` runs `conda env create`/`update` on `environment.yml`, passing pip a torch constraint (`PIP_CONSTRAINT`, `PIP_EXTRA_INDEX_URL`). The build is `torch==2.14.1+cu126` (or `+cu130` for RTX 50xx) on a machine with a usable NVIDIA GPU, else `+cpu`: one torch version lab-wide. Plain `conda env create` still works but gives whatever torch pip picks (CPU-only on Windows). `tools/install_ks4_torch.py` fixes torch in an existing env (`--dry-run`, `--verify`); both scripts share its build rules (`plan_build`).
- Console entry point `falknerephys` maps to `falknerephys/cli.py:main`:
  - `falknerephys -kilosort [bin_path chanmap.json]` (no args opens folder/file dialogs for batch runs)
  - `falknerephys -bombcell ap.bin ap.meta kilosort_dir`
  - `falknerephys -brainreg histology.tiff [probe.ap.meta ...] [-notrace True] [-minsig 350]` (registers, finds probe tracks, writes channel tables, opens brainrender; probes default to every `.ap.meta` by the stack)
  - `falknerephys -unitmatch ks_dir0 ks_dir1`
  - `falknerephys -gui [recording_folder] [-port 8765]` starts the browser GUI on localhost (needs the `gui` extra; without it, it exits with the install command).
  - With no flags, it prints `resources/version.txt`.
- Demos: `from falknerephys.demos import wm_import_demo; wm_import_demo.run_demo()` uses bundled data in `demos/wm/`. This is a **legacy** White Matter example. That recording system is no longer used in the lab, so don't treat it as the typical data layout (see below).
- Tests (pytest) live in `tests/`. They currently cover `timeseries.py`, `rawview.py` and the web GUI's API and jobs, curation (`test_curation.py`: labels, metrics, Bombcell results by cluster ID), the GUI/library split (`test_gui_split.py`), `io.spikes.load_phy` (against a synthetic Phy folder), `unitmatch.py`, `analysis.py` (`test_analysis.py`), the registration helpers (`test_register.py`, synthetic brainreg folder; brainreg itself not run), probe/shank segmentation and its GUI API (`test_probe_tracks.py`, synthetic volumes), and Kilosort4 device selection plus the torch installer and `setup_env.py` (with simulated GPUs and conda). Run with `python -m pytest tests` or a single test with `python -m pytest tests/test_timeseries.py::test_align_mixed_streams_shared_clock`. For untested modules, check changes by running them on synthetic data. `tests/test_real_data.py` runs on the real example clip (below) and skips where it isn't present. `modeling.py` has simulators (`circ_random_walk`, `generate_spikes_from_behavior`, `simulate_decomp`).
- Run Python from the `FalknerEphys` conda env (activate it, or call `<conda_root>/envs/FalknerEphys/python`). The base env lacks kilosort and other dependencies.

## Architecture

`docs/architecture.md` is the living schematic of the repo: package layout, internal import graph, on-disk data flow, the target platform, and a migration tracker. **Update it in the same commit** whenever you add, remove or move a module or function between modules, change imports between `falknerephys` modules, change what a stage reads or writes on disk, or complete a migration step. Add a dated line to its change log.

The pipeline is a set of flat modules under `falknerephys/`. Each stage hands off to the next through files on disk, mostly in Phy format.

1. **Raw I/O** (`io/`)
   - `io/recording.py`: finds and checks a recording's files per the spec (pairing, sortings, which probe a sorting came from).
   - `io/spikeglx.py`: the SpikeGLX reader. A `Stream` per `.bin`/`.meta` (imec, OneBox, NI-DAQ) gives the calibrated rate, channel groups, per-column int16 to µV/V conversion (SpikeGLX's `readSGLX.py` rules), a memmap, `analog()` as a `TimeSeries` and digital words. numpy only.
   - `io/probe.py`: probe geometry and the Kilosort channel map from the `.meta`, through probeinterface (its only importer).
   - `io/sync.py`: sync edges from any stream, saved with each sorting; `align_stream`/`fit_clock` put a stream's `Clock` on the imec0 timebase.
   - `io/whitematter.py`: White Matter DAQ `.tdms` files, converted to `.h5` and `.yaml` start times.
   - Kilosort channel maps for standard probes live in `io/probe_chan_maps/`.
2. **Spike sorting and curation** (`kilosort4.py`, `bombcell.py`, `unitmatch.py`)
   - `kilosort4.py` is the Kilosort interface. `run_ks4` wraps Kilosort4 and writes `<stem>.imec<N>_kilosort4/` next to each `.ap.bin` (`ks4_out_dir`; before 2026-12-09 the `.imec<N>` was dropped, so flat two-probe folders clashed). `find_bins_no_ks` skips bins that already have a sorting, judged per probe by `is_sorted` (old names count). Only this module imports `kilosort`; other modules import `kilosort4` inside functions so `load_phy` stays light.
   - `run_ks4` picks its device with `select_device`: the CUDA GPU with the most free memory. With no usable GPU it sorts on the CPU, so CPU-only lab machines work as they are, but it warns with the cause (e.g. NVIDIA GPU but CPU-only torch) and the fix. `require_gpu=True` (CLI `-gpu`) raises instead. Never let it fall back to the CPU silently, as Kilosort does on its own.
   - After each sort `run_ks4` saves the probe's sync pulse times into the Phy folder (`sync_rising_samples.npy`, via `io/sync.py`), so spikes can be aligned to DAQ signals after the raw `.ap.bin` is deleted.
   - `bombcell.py`: `run_bombcell` writes a `bombcell/` subfolder inside the Phy dir (`run_on_sorting` finds the raw data and refuses without it); `read_results`/`good_units` read its CSVs by cluster ID, never row position, without importing bombcell; `explain_unit`; `compare_bombcell_manual`. The `bombcell` package is imported only to run it.
   - `curation.py`: "Phy-lite" for the GUI's Curation tab: `unit_metrics`, autocorrelogram, amplitude over time, template and raw waveforms. Not a Phy rewrite: merges and splits stay in Phy (see `docs/features/web-gui.md`, "Curation tab").
   - `unitmatch.py`: `run_unitmatch` / `run_deepunitmatch` track units across two sessions; they wrap `match_sessions` (any number of sessions), which writes `unitmatch_provenance.json`, `match_prob.npy` and `unit_ids.csv`. `prep_raw_unitmatch` and `match_sessions` take Phy folders (or a recording folder holding exactly one) and find the raw `.ap.bin`/`.ap.meta` next to the Phy folder with `io/recording.py`, any run name.
3. **Loading spikes** (`io/spikes.py`)
   - `load_phy` is the central loader. It keeps only "good" units, taken from `cluster_group.tsv` or from Bombcell when `use_bombcell=True`, and converts samples to seconds through a `Clock`. You can pass `ephys_hz`/`offset_s`, or a fitted `clock=`.
   - Labels live in Phy's `cluster_group.tsv` (`read_labels`, `write_labels`). Kilosort4 pre-fills it with its own labels under the header `KSLabel`; Phy and `write_labels` use `group`, which is how `labels_curated` tells them apart. So `load_phy` on an uncurated sorting returns Kilosort's "good" units.
   - `as_spiketrains=True` returns a `SpikeTrains` with per-unit `info` (amp, depth, shank, channel). The default legacy return is `(unit_dict, amps, depths, shanks, chans)`, where `unit_dict` is `{unit_id_str: spike_times_s}`.
4. **Rate conversion**
   - `SpikeTrains.bin` and `SpikeTrains.firing_rate` produce a `(time × units)` `TimeSeries`. Its `.data` is the input to modeling.
   - The old spike-binning helpers (`get_time_win`, `bin_spikes`, `square_fr`, `gaus_fr`, `resample_spikes`, `spikes_to_timeseries`) have been retired. Don't reintroduce them.
5. **Modeling** (`modeling.py`)
   - GLMs (`run_rc_glm`, `make_design_matrix`).
   - `run_reg_decoder`: a generic sklearn decoder with KFold / StratifiedKFold / StratifiedGroupKFold CV, parallelized via joblib through `_fit_eval_fold`.
   - Also: shuffle controls, embeddings (PCA/UMAP/TSNE, `act_embed`), Bayesian position decoding, Granger causality, functional connectivity, and mutual information.
   - `analysis.py`: first-look views behind the GUI's Analysis tab: `sorting_units` (a label set on the probe clock), `unit_rates`, `embed_rates` (wraps `act_embed`).
6. **Registration** (`register.py`)
   - Builds a tiff stack from light-sheet histology, registers it with brainreg, segments shank tracks, and maps channels to Allen CCF coordinates and regions.
   - Visualization uses brainrender.
   - For the GUI's Register tab: `run_registration` (optionally downsampling the stack 0.5 or 0.25 in y and x first; output `brainreg/`, `brainreg_ds50/` or `brainreg_ds25/` next to the stack, with `falknerephys_register.json`), `registration_info`, `registration_slice` (2D checks), `export_scene_html` (self-contained k3d page) and `view_registration` (brainrender or napari window). Heavy packages are imported inside functions. Stacks are found with `io.recording.find_histology`. Probe and shank tracks are `probe_tracks.py` (plan and decisions: `docs/features/probe-segmentation.md`): `segment_registration(brainreg_dir, [ap_meta, ...])` fits each probe as a comb of shanks from its `.meta` (NP1 or NP2, via `io.probe.probe_layout`) with curved shanks, tips at the signal's end or an insertion depth, and a per-probe shank order (default `PostToAnt`); `detect_probes` counts probes first; `fit_manual` / `segment_clicks` fit clicked 3D points (alone or correcting an automatic track); `export_channel_tables` writes each channel's atlas position and region (`channel_locations.tsv` in the probe's Phy folder). Tracks and clicks are saved in the registration folder (`probe_tracks.json`, `probe_clicks.json`). The Register tab's "Probe tracks" card drives all of it. The old `register.auto/manual_segment_tracks` are gone.
7. **Plotting and GUI**
   - `plotting.py` holds matplotlib helpers; `fempl_style` is the lab style.
   - `rawview.py`: raw-data views for inspection (`filter_window`, `minmax_columns`, `envelope`), used by the GUI.
   - `gui/` is the browser GUI (FastAPI server + plain HTML/JS in `gui/static/`, one tab per pipeline stage), and it is optional. Read `docs/features/web-gui.md` before doing GUI work, and keep it updated as decisions are made.
   - **Front end / back end split (hard rule).** Front end (`gui/static/`, presentation only) -> JSON over HTTP (`/api/...`) -> server (`gui/*.py`, thin) -> public library functions. Dependencies point down only:
     - No library module imports `falknerephys.gui`, fastapi, uvicorn, starlette or pydantic. Only `cli.py` reaches `gui/`, inside `main()`.
     - The server calls only public library names. A new GUI feature starts as a plain library function, then gets one endpoint or one `gui/tasks.py` line. Long steps run as subprocess jobs.
     - JS does no analysis, reads no files, and calls only `/api/` through its one `api()` helper.
     - `tests/test_gui_split.py` checks all of this, including that the core and the CLI import with fastapi/uvicorn blocked (headless install).

### Multi-rate time alignment (core concern)

Aligning time series recorded at different sampling rates onto a common timebase is a core function of this repo, not an incidental detail. Each stream has its own clock:

| Stream | Typical rate |
|---|---|
| Neuropixels ephys | 30000 Hz (`load_phy` default) |
| Behavior (SLEAP pose) and derived rate time series | 40 Hz |
| DAQ / sync signals | system-specific (e.g. ~30303 Hz in `split_trials_from_daq`) |
| Legacy White Matter ephys | 25000 Hz |

**`falknerephys/timeseries.py` is the canonical alignment layer and a foundational dependency.**
- Other modules (`io/*`, `trials`, `modeling`, `plotting`, the future GUI backend) build on it.
- It depends on nothing else in the package (numpy only), so it never imports from other package modules.
- Domain functions stay in their own modules and use timeseries types internally. For example, `load_phy` stays in `io/spikes.py` but builds its output with `Clock` / `SpikeTrains`. Don't move domain logic into `timeseries.py`, and don't duplicate alignment math elsewhere.
- `Clock(fs, t0)` maps sample index to seconds, `t = t0 + i/fs`. Correct drift by fitting the true rate with `Clock.from_sync` (shared TTLs) or `Clock.from_timestamps` (frame times).
- `TimeSeries` holds regularly sampled data with time on axis 0. It supports `window`, `shift`, `sample_at` (linear/nearest/previous/mean) and `resample`. Downsampling defaults to the bin mean, to avoid aliasing.
- `SpikeTrains` holds per-unit spike times in seconds. `from_samples(spike_times.npy, spike_clusters.npy, clock)` builds it from Kilosort/Phy output. It supports `window`, `bin` and `firing_rate`, and both return a `TimeSeries`.
- `align({name: stream}, fs, t_start, t_end)` puts every stream on one shared grid, and `to_ms` is for plotting only.
- Conventions:
  - Windows are half-open, `[t_start, t_end)`.
  - Windowing never re-zeroes time.
  - A sample whose value summarizes an interval (a bin count or bin mean) covers `[t_i - 0.5/fs, t_i + 0.5/fs)`.

Code not yet migrated to the timeseries types:
- `trials.split_trials_from_daq` takes a rate matrix and raw DAQ with separate `spike_hz`/`daq_hz` arguments.
- `io/whitematter` (legacy) derives the ephys offset from YAML start times.

When writing or changing code that combines streams:
- Keep spike times in **seconds** as the canonical unit.
- Make every rate an explicit argument; don't rely on a hard-coded default.
- Account for both the start offset and the rate (and drift, where relevant) between clocks.

When designing new pipelines, treat alignment as a first-class, reusable component rather than per-script glue.

### Example data

- **Current example: `example0`**, a 62 s clip of a real recording (since 2026-12-10, replacing a 32 min, 44.5 GB one): NP2013 4-shank `.ap.bin`/`.ap.meta` (1.4 GB, Quad-base headstage, `imMaxInt` 2048) + OneBox `obx0`, SpikeGLX output as written, unsorted. Not in git. On the lab machine at `D:\ephys_demo_data\example0`; elsewhere set `FALKNEREPHYS_EXAMPLE_DATA`. `tests/test_real_data.py` uses it, taking expected values from its `.meta`.
  - It was recorded with sync disabled (`syncSourceIdx=0`), so it can't test sync alignment. Sorted with Kilosort4 on 2026-12-10 (labels not curated); `test_real_data.py` checks curation on it read-only.
  - Histology: `DAE012_chan1.tiff` (642 x 2560 x 2160 light-sheet stack, 10 x 5.91 x 5.91 µm, orientation `sal`), registered with brainreg at full resolution into `brainreg/` (2026-12-11); `test_real_data.py` checks the registration and the automatic probe tracks read-only. `brainreg/shank_locations.npz` is an old manual segmentation (read with `probe_tracks.tracks_from_legacy`).
- The White Matter demo (`demos/wm/`, `io/whitematter.py`) is legacy but still a reference for multi-stream design: DAQ `.h5`, SLEAP `.h5`, and Phy output in one folder. It is not representative of current lab data.

### Recording format

`docs/features/recording-format.md` is the spec for what a recording looks like on disk before import: SpikeGLX output as written, raw or sorted-only (Phy folder + `.ap.meta`), with optional DAQ, behavior and `recording.yaml`; import writes no files into the recording folder. Read it before changing file discovery or loaders. `io/recording.py` implements its discovery rules; find files through it, never by a fixed run name (`_g0_t0`) or sorting folder name.

### Vendored code

`falknerephys/vendor/unitmatch/` holds UnitMatch v3.7.0 (`b1444a1`) plus numbered lab patches, rebuilt by `tools/vendor_unitmatch.py`; `VENDORED.md` there is the record. Never hand-edit `vendor/unitmatch/UnitMatchPy/` or `DeepUnitMatch/`: add a `patches/NNN-*.diff` and re-run the script. DeepUnitMatch weights are not in git; `vendor/unitmatch/weights.py` downloads them by pinned commit and SHA-256. Import only via `falknerephys.vendor.unitmatch...`; there must be no separate `UnitMatchPy` install in the env.

### Platform direction (SpikeInterface evaluation)

`docs/reviews/2026-12-08-spikeinterface-evaluation.md` records the decision on whether to build on SpikeInterface (SI), with an update (2026-12-09) at the top. Read it before adding SI, neo or probeinterface imports, or before touching `io/spikes.py`, `bombcell.py`, `io/spikeglx.py` or quality metrics. In short:
- FalknerEphys stays the foundation, with `timeseries.py` as its core. **SI and neo are not used** (2026-12-09): SpikeGLX reading, gains, discovery and sync are lab-owned (`io/`), and probe geometry comes from pinned probeinterface in `io/probe.py` only. Don't add SI or neo to `requirements.txt`; if SI tools are ever wanted, use a separate env or an optional `bridge/spikeinterface.py` built on `io/spikeglx` streams.
- Gains follow SpikeGLX's `readSGLX.py`, never a guessed default: an unknown probe type is an error. Check any reader change against short real recordings of each probe type.
- KS4's own preprocessing (filtering, CAR, whitening, drift correction) is the source of truth. SI preprocessing is for inspection only, never KS4 input.
- Keep the real `bombcell` package for unit labels and UnitMatch for cross-day tracking. Don't substitute SI's `bombcell_label_units`, `export_to_phy`, UnitRefine or its KS4 wrapper.
- The doc lists known bugs with line numbers (as of 2026-12-08) and an ordered migration plan.

### Analysis-library direction (pynapple evaluation)

`docs/reviews/2026-12-08-pynapple-evaluation.md` records the decision on pynapple. Read it before adding pynapple imports, or before changing time semantics in `timeseries.py` or analyses in `modeling.py`. In short:
- `timeseries.py` stays the time layer: `Clock`, drift fits, half-open windows, the shared grid. Don't replace its types with pynapple's `Tsd`/`TsGroup`/`IntervalSet`.
- pynapple is used only as an analysis library through one pinned bridge module (planned: `falknerephys/bridge/pynapple.py`, optional `analysis` extra), never imported elsewhere.
- The bridge always sorts and validates timestamps and passes an explicit epoch starting at `t_start - 0.5/fs`. pynapple silently misaligns data for unsorted timestamps, and its bin edges drift at bin sizes that aren't whole nanoseconds (e.g. 1/30000 s).
- Adopt through the bridge, with `range`, `fs`, `rates` and epochs passed explicitly: tuning curves, Skaggs information, CCGs, spike PETHs, Butterworth filtering. Own: the Bayesian decoder, shuffles, 40 Hz PETHs and event-triggered averages, and an `Epochs` type.

### Pinning the external engines (Kilosort4, Bombcell, UnitMatch)

Read the matching review before changing `run_ks4`, `run_bombcell` or `run_unitmatch`/`run_deepunitmatch`, before bumping any of these engines, or before editing `falknerephys/vendor/unitmatch/`:
- `docs/reviews/2026-12-08-kilosort4-pinning.md`
- `docs/reviews/2026-12-08-bombcell-pinning.md`
- `docs/reviews/2026-12-08-unitmatch-pinning.md`

In short:
- **Kilosort4.**
  - Pin by commit, `0e07514`, in a separate locked env with CUDA torch. Never use 4.1.5–4.1.7: their swarmsplitter bug skips the refractory veto on cluster splits.
  - The `FalknerEphys` env currently has `torch 2.13.0+cpu`.
  - Read `fs`/`n_chan_bin` from `.meta` (done: `run_ks4` takes them, and the probe, from each file's `.meta`, checked before any sorting), and read results from the Phy folder, not from `run_kilosort`'s return value.
- **Bombcell.**
  - Pin `0.89` by hash; post-0.89 defaults change labels.
  - Freeze every parameter and pass a deep copy, because `run_bombcell` mutates it.
  - Fail if raw extraction didn't run. Read labels by cluster ID.
  - NaN metrics pass every MUA test in 0.89.
- **UnitMatch.**
  - Done (2026-12-09): re-vendored v3.7.0 with patches 001–008 (`vendor/unitmatch/VENDORED.md`), including the shank-detection fix (patch 002) and `weights_only=True` loading. Matches from before this on 4-shank probes used shank 0's drift for every shank: re-run them.
  - Still open: the golden real-data regression test.
- **All three.**
  - Write a provenance JSON next to every run.
  - Never change a pin in the middle of a cohort.

## Gotchas

- Bundled package files (probe maps, resources, demo data) must be found through paths built from `__file__` (see `kilosort4.PROBE_MAP_DIR`), never relative to the CWD. They also need listing in `MANIFEST.in` to ship in a non-editable install.
- `load_phy` reads unit metadata from `cluster_info.tsv` by column name (Phy writes it after curation; Bombcell's extra columns move Phy's). Without it, the metadata comes from the templates (`io.spikes.cluster_metadata`); it is `None` (empty `info`) only if there are no templates either.
