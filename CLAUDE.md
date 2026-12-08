# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`falknerephys` is the Falkner Lab's Python package for analyzing chronic silicon-probe (Neuropixels and White Matter wireless) recordings from mice: spike sorting, curation, cross-session unit tracking, histology/probe registration to Allen CCFv3, and neural decoding/encoding models. It is analysis code for scientists, not a service: there is no test suite, linter config, or CI.

## Environment & commands

```bash
conda env create --file environment.yml   # creates env "FalknerEphys", installs package with `pip install -e .`
conda activate FalknerEphys
```

- Python must be `<3.13` (setup.py). Dependencies come from `requirements.txt`, which setup.py reads directly. Add new dependencies there.
- For GPU Kilosort, replace torch: `pip uninstall torch` then `pip3 install torch --index-url https://download.pytorch.org/whl/cu118`.
- Console entry point `falknerephys` maps to `falknerephys/cli.py:main`:
  - `falknerephys -kilosort [bin_path chanmap.json]` (no args opens folder/file dialogs for batch runs)
  - `falknerephys -bombcell ap.bin ap.meta kilosort_dir`
  - `falknerephys -brainreg histology.tiff [chanmap.json] [-notrace True] [-minsig 350]`
  - `falknerephys -unitmatch ks_dir0 ks_dir1`
  - With no flags, it prints `resources/version.txt`.
- Demos: `from falknerephys.demos import wm_import_demo; wm_import_demo.run_demo()` uses bundled data in `demos/wm/`. This is a **legacy** White Matter example. That recording system is no longer used in the lab, so don't treat it as the typical data layout (see below).
- Tests (pytest) live in `tests/`. They currently cover `timeseries.py` and `spikesort.load_phy`, the latter against a synthetic Phy folder. Run with `python -m pytest tests` or a single test with `python -m pytest tests/test_timeseries.py::test_align_mixed_streams_shared_clock`. For untested modules, check changes by running them on synthetic data. `modeling.py` has simulators (`circ_random_walk`, `generate_spikes_from_behavior`, `simulate_decomp`).
- Run Python from the `FalknerEphys` conda env (activate it, or call `<conda_root>/envs/FalknerEphys/python`). The base env lacks kilosort and other dependencies.

## Architecture

The pipeline is a set of flat modules under `falknerephys/`. Each stage hands off to the next through files on disk, mostly in Phy format.

1. **Raw I/O** (`io/`)
   - `io/npx.py`: Neuropixels SpikeGLX/OneBox binaries, `.meta` parsing, and building probe maps from IMRO files.
   - `io/whitematter.py`: White Matter DAQ `.tdms` files, converted to `.h5` and `.yaml` start times.
   - Kilosort channel maps for standard probes live in `io/probe_chan_maps/`.
2. **Spike sorting and curation** (`spikesort.py`)
   - `run_ks4` wraps Kilosort4 and writes `<bin_name>_kilosort4/` next to each `.ap.bin`. `find_bins_no_ks` skips bins that already have output.
   - `run_bombcell` writes a `bombcell/` subfolder inside the Phy dir.
   - `run_unitmatch` / `run_deepunitmatch` track units across two sessions. `prep_raw_unitmatch` expects SpikeGLX naming: `<fold>/<fold>_g0_t0.imec0.ap.bin` with a `kilosort4/` subfolder.
3. **Loading spikes**
   - `spikesort.load_phy` is the central loader. It keeps only "good" units, taken from `cluster_group.tsv` or from Bombcell when `use_bombcell=True`, and converts samples to seconds through a `Clock`. You can pass `ephys_hz`/`offset_s`, or a fitted `clock=`.
   - `as_spiketrains=True` returns a `SpikeTrains` with per-unit `info` (amp, depth, shank, channel). The default legacy return is `(unit_dict, amps, depths, shanks, chans)`, where `unit_dict` is `{unit_id_str: spike_times_s}`.
4. **Rate conversion**
   - `SpikeTrains.bin` and `SpikeTrains.firing_rate` produce a `(time × units)` `TimeSeries`. Its `.data` is the input to modeling.
   - The old spikesort helpers (`get_time_win`, `bin_spikes`, `square_fr`, `gaus_fr`, `resample_spikes`, `spikes_to_timeseries`) have been retired. Don't reintroduce them.
5. **Modeling** (`modeling.py`)
   - GLMs (`run_rc_glm`, `make_design_matrix`).
   - `run_reg_decoder`: a generic sklearn decoder with KFold / StratifiedKFold / StratifiedGroupKFold CV, parallelized via joblib through `_fit_eval_fold`.
   - Also: shuffle controls, embeddings (PCA/UMAP/TSNE), Bayesian position decoding, Granger causality, functional connectivity, and mutual information.
6. **Registration** (`register.py`)
   - Builds a tiff stack from light-sheet histology, registers it with brainreg, segments shank tracks, and maps channels to Allen CCF coordinates and regions.
   - Visualization uses brainrender.
7. **Plotting and GUI**
   - `plotting.py` holds matplotlib helpers; `fempl_style` is the lab style.
   - `gui.py` is an early-stage PyQt5 skeleton that is slated to be **replaced** by a browser-based (HTML + JS) UI. The library and API stay pure Python, and the web UI only calls into them. Read `docs/features/web-gui.md` before doing GUI work, and keep it updated as decisions are made.

### Multi-rate time alignment (core concern)

Aligning time series recorded at different sampling rates onto a common timebase is a core function of this repo, not an incidental detail. Each stream has its own clock:

| Stream | Typical rate |
|---|---|
| Neuropixels ephys | 30000 Hz (`load_phy` default) |
| Behavior (SLEAP pose) and derived rate time series | 40 Hz |
| DAQ / sync signals | system-specific (e.g. ~30303 Hz in `split_trials_from_daq`) |
| Legacy White Matter ephys | 25000 Hz |

**`falknerephys/timeseries.py` is the canonical alignment layer and a foundational dependency.**
- Other modules (`spikesort`, `io/*`, `modeling`, `plotting`, the future GUI backend) build on it.
- It depends on nothing else in the package (numpy only), so it never imports from `spikesort` or other modules.
- Domain functions stay in their own modules and use timeseries types internally. For example, `load_phy` stays in `spikesort.py` but can build its output with `Clock` / `SpikeTrains`. Don't move domain logic into `timeseries.py`, and don't duplicate alignment math elsewhere.
- `Clock(fs, t0)` maps sample index to seconds, `t = t0 + i/fs`. Correct drift by fitting the true rate with `Clock.from_sync` (shared TTLs) or `Clock.from_timestamps` (frame times).
- `TimeSeries` holds regularly sampled data with time on axis 0. It supports `window`, `shift`, `sample_at` (linear/nearest/previous/mean) and `resample`. Downsampling defaults to the bin mean, to avoid aliasing.
- `SpikeTrains` holds per-unit spike times in seconds. `from_samples(spike_times.npy, spike_clusters.npy, clock)` builds it from Kilosort/Phy output. It supports `window`, `bin` and `firing_rate`, and both return a `TimeSeries`.
- `align({name: stream}, fs, t_start, t_end)` puts every stream on one shared grid, and `to_ms` is for plotting only.
- Conventions:
  - Windows are half-open, `[t_start, t_end)`.
  - Windowing never re-zeroes time.
  - A sample whose value summarizes an interval (a bin count or bin mean) covers `[t_i - 0.5/fs, t_i + 0.5/fs)`.

Code not yet migrated to the timeseries types:
- `spikesort.split_trials_from_daq` takes a rate matrix and raw DAQ with separate `spike_hz`/`daq_hz` arguments.
- `io/whitematter` (legacy) derives the ephys offset from YAML start times.

When writing or changing code that combines streams:
- Keep spike times in **seconds** as the canonical unit.
- Make every rate an explicit argument; don't rely on a hard-coded default.
- Account for both the start offset and the rate (and drift, where relevant) between clocks.

When designing new pipelines, treat alignment as a first-class, reusable component rather than per-script glue.

### Example data

The White Matter demo (`demos/wm/`, `io/whitematter.py`) is useful as a reference for multi-stream design: DAQ `.h5`, SLEAP `.h5`, and Phy output in one folder. It is not representative of current lab data, which is Neuropixels via SpikeGLX/OneBox. A better, current example is still needed.

### Vendored code

`UnitMatchPy/` (including `DeepUnitMatch/` and `TkinterTheme/`) is a vendored copy of the external UnitMatch project. Its imports were rewritten to `falknerephys.UnitMatchPy...`. Treat it as third-party code and keep changes there minimal.

## Gotchas

- Bundled package files (probe maps, resources, demo data) must be found through paths built from `__file__` (see `spikesort.PROBE_MAP_DIR`), never relative to the CWD. They also need listing in `MANIFEST.in` to ship in a non-editable install.
- `load_phy` reads unit metadata from fixed column indices of `cluster_info.tsv`, which Phy writes after manual curation. If the file is missing, the metadata comes back as `None` (or an empty `info`).
