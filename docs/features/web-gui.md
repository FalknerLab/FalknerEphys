# Feature: Web GUI for processing & analyzing ephys data

Living context file for developing the FalknerEphys GUI. Update it as decisions are made. Record decisions in the log at the bottom rather than rewriting history.

## Goal

A graphical interface for running the FalknerEphys pipeline (sorting, curation, unit matching, registration, alignment, modeling) and viewing the results, without writing scripts.

## Hard constraints (from the user)

- **UI in the browser, logic in Python.** The interface is HTML + JavaScript in a web browser. The library and its API stay entirely Python.
- **No analysis logic in JS.** JS handles presentation and interaction only. Computation, file I/O, and alignment happen in Python.
- **The GUI is a client of the library.** It calls the same public Python functions that scripts and the CLI use. If the GUI needs something the library can't do, add it to the library as a plain Python function first, then expose it.
- **`falknerephys/gui.py` (PyQt5) is a skeleton to be replaced.** It is not a base to extend.

## Current state

`falknerephys/gui.py` is an early PyQt5 skeleton:
- `EphysApp` and `EphysWindowManager` switch between windows using string signals (`'open:daq'`, `'close:daq'`).
- `EphysMenuWindow` has buttons for Load Daq, Load Ephys, and Demo. Only Load Daq does anything: it prints TDMS metadata.
- `EphysController` finds Phy files plus a `metadata.yml` under a data folder (`find_files`, `find_file_recur`) and loads and saves the YAML.
- Widgets: `SlideInputer`, `MplCanvas`, `PlotWidget` (embedded matplotlib).
- Several docstrings were copied from another lab project ("Ptect/Peetector").

Worth carrying forward: the idea of a session/data-folder controller, and file discovery (`find_files`). The rest is Qt-specific.

## Library surface the GUI will drive

| Area | Functions | Notes for GUI |
|---|---|---|
| Spike sorting | `kilosort4.run_ks4` | Long-running (minutes to hours). Uses a GPU when usable, else the CPU with a warning; the UI should surface that warning (it names the cause and fix). Opens tk file dialogs when args are `None`. |
| Curation | `spikesort.run_bombcell`, `compare_bombcell_manual` | Writes `bombcell/` into the Phy dir. |
| Unit matching | `spikesort.prep_raw_unitmatch`, `run_unitmatch`, `run_deepunitmatch` | Two sessions in; long-running. |
| Loading | `spikesort.load_phy` | `as_spiketrains=True` returns `SpikeTrains` (seconds) with unit metadata. |
| Alignment / rates | `timeseries.Clock`/`TimeSeries`/`SpikeTrains`/`align`; `spikesort.split_trials_from_daq` (not yet migrated) | Core concern: see CLAUDE.md "Multi-rate time alignment". |
| Modeling | `modeling.run_reg_decoder`, `run_rc_glm`, `act_embed`, `bayesian_decode`, … | CPU-heavy (joblib). |
| Registration | `register.register_probes` and helpers | Long-running; brainrender/napari visualization is desktop-native. |
| Raw I/O | `io/recording.py`, `io/spikeglx.py` (streams), `io/probe.py` (geometry), `io/sync.py` (alignment) | Current lab system is Neuropixels; layout in `recording-format.md`. `run_ks4` no longer opens a channel-map dialog (probe from `.meta`). |

## Design considerations

These are known issues to resolve, not decisions yet:

- **Interactive dialogs inside library functions.** `run_ks4` calls `tkfilebrowser` dialogs when arguments are `None`, and `gui.get_data_dialog` uses Qt. A browser GUI can't trigger those. Library functions need a fully non-interactive path. File and folder picking moves to the UI, which browses the server-side filesystem.
- **Server runs where the data lives.** Paths are paths on the analysis machine, not uploads. The data (`.ap.bin` files) is large, so the browser should never receive raw data.
- **Long-running jobs.** Kilosort, UnitMatch, brainreg, and decoders all need:
  - a background job runner
  - progress and log streaming to the browser
  - cancellation
  - results persisted to disk next to the data, as the CLI does now
- **Visualizing large data.** Downsample or aggregate in Python before sending anything to the browser: rasters, rate heatmaps, waveforms, DAQ traces.
- **Multi-rate alignment in the UI.** Viewing spikes, behavior, and DAQ on one shared time axis is a central use case. The backend should return data already aligned to a common timebase in seconds, with each stream's rate and offset explicit.
- **3D anatomy (brainrender/napari).** These are desktop viewers. Decide whether to keep launching them natively or to render in-browser later.
- **Example data.** The White Matter demo is legacy and atypical. The GUI needs a representative Neuropixels example dataset for development and testing.

## Open decisions

- Web stack, both backend and frontend:
  - backend: FastAPI vs Flask vs a Python-driven UI framework
  - frontend: plain JS vs a framework
- Job execution model (threads, processes, or a task queue) and how progress is reported.
- Where the GUI code lives (e.g. `falknerephys/gui/` with `server/` and `static/`) and how it launches (e.g. a `falknerephys -gui` CLI flag).
- Plotting approach in the browser.
- Session/project model: what defines a "recording session" and its metadata file.

## Prerequisites done

- `falknerephys/timeseries.py` (`Clock`, `TimeSeries`, `SpikeTrains`, `align`): the backend should use this to serve aligned data, everything in seconds, converted with `to_ms` only at the plotting boundary.

## Decision log

- 2026-12-08: The UI will be HTML + JS in the browser, replacing the PyQt5 `gui.py`. The library and API remain pure Python.
