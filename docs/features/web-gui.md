# Feature: Web GUI for processing & analyzing ephys data

Living context file for developing the FalknerEphys GUI. Update it as decisions are made. Record decisions in the log at the bottom rather than rewriting history.

## Goal

A graphical interface for running the FalknerEphys pipeline (sorting, curation, unit matching, registration, alignment, modeling) and viewing the results, without writing scripts.

## Hard constraints (from the user)

- **UI in the browser, logic in Python.** The interface is HTML + JavaScript in a web browser. The library and its API stay entirely Python.
- **No analysis logic in JS.** JS handles presentation and interaction only. Computation, file I/O, and alignment happen in Python.
- **The GUI is a client of the library.** It calls the same public Python functions that scripts and the CLI use. If the GUI needs something the library can't do, add it to the library as a plain Python function first, then expose it.
- **One tab per pipeline stage.** Spike sorting is one component of the platform, so it has its own tab; later stages (curation, unit matching, analysis) get theirs.

## Current state (2026-12-09)

`falknerephys/gui/` replaces the PyQt5 `gui.py` (deleted). Start it with `falknerephys -gui [recording_folder] [-port 8765]`; it serves on `127.0.0.1` only and opens the browser.

- `server.py`: FastAPI app (`create_app`, `serve`). JSON endpoints, each a thin call into the library:
  - `GET /api/recording?path=`: streams (`io.spikeglx.find_streams`), probe geometry (`io.probe.channel_positions`), existing sortings (`io.recording`).
  - `GET /api/traces?path&stream&t_start&t_end&channels&width`: `rawview.filter_window` (300 Hz high-pass + CAR across the whole probe), reduced by `rawview.minmax_columns` to the canvas width. At most 96 channels and 5 s per request; a 1 s, 32-channel window of the 44 GB example takes about 0.5 s.
  - `GET /api/envelope?path&stream&column`: `rawview.envelope`, min/max in 2000 bins over the whole file, cached in memory. Refuses files over 4 GB (a probe's `.ap.bin`).
  - `GET /api/sorting?path=`: per probe `.ap.bin`, its `ks4_out_dir`, `is_sorted`, and `select_device`'s choice and warning. Imports torch/kilosort, so only when the tab opens.
  - `POST /api/jobs`, `GET /api/jobs/{id}?since=n`, `POST /api/jobs/{id}/cancel`: background jobs.
- `jobs.py`: each job is its own process, `python -m falknerephys.gui.tasks <task> '<json kwargs>'`, so a crash or cancel can't take the server down. Output (stdout + stderr, progress bars split on `\r`) is kept per job (last 5000 lines); the page polls it every second. Jobs are in memory: they don't survive a server restart, and stopping the server terminates them.
- `tasks.py`: the whitelist of what a job may run (`kilosort` -> `kilosort4.run_ks4`). To expose a new step: library function first, then one line here.
- `static/`: `index.html`, `app.js`, `style.css`. Plain JS, no build step, no CDN (works offline); system fonts.
- Tabs: **Recording** (stream list; probe map, click to pick 32 channels; filtered traces with window/start/scale; DAQ analog channel over the whole session, click to jump) and **Spike sorting** (per probe: input, output folder, batch size, drift blocks, device, GPU warning, Run/Cancel, live log; re-sorting needs a second click). Curation, Unit matching and Analysis tabs are placeholders.
- Tests: `tests/test_gui.py` (rawview on synthetic SpikeGLX files, the API through FastAPI's TestClient, job run/fail/cancel).
- Checked by hand on `D:\ephys_demo_data\example0` (NP2013 4-shank, 32 min, 44.5 GB, plus OneBox). A Kilosort run from the GUI was not done on it (CPU-only machine); the job path was checked with a failing run.

## Library surface the GUI will drive

| Area | Functions | Notes for GUI |
|---|---|---|
| Spike sorting | `kilosort4.run_ks4` | Long-running (minutes to hours). Uses a GPU when usable, else the CPU with a warning; the UI should surface that warning (it names the cause and fix). Opens tk file dialogs when args are `None`. |
| Curation | `bombcell.run_bombcell`, `compare_bombcell_manual` | Writes `bombcell/` into the Phy dir. |
| Unit matching | `unitmatch.prep_raw_unitmatch`, `run_unitmatch`, `run_deepunitmatch` | Two sessions in; long-running. |
| Loading | `io.spikes.load_phy` | `as_spiketrains=True` returns `SpikeTrains` (seconds) with unit metadata. |
| Alignment / rates | `timeseries.Clock`/`TimeSeries`/`SpikeTrains`/`align`; `trials.split_trials_from_daq` (not yet migrated) | Core concern: see CLAUDE.md "Multi-rate time alignment". |
| Modeling | `modeling.run_reg_decoder`, `run_rc_glm`, `act_embed`, `bayesian_decode`, … | CPU-heavy (joblib). |
| Registration | `register.register_probes` and helpers | Long-running; brainrender/napari visualization is desktop-native. |
| Raw I/O | `io/recording.py`, `io/spikeglx.py` (streams), `io/probe.py` (geometry), `io/sync.py` (alignment) | Current lab system is Neuropixels; layout in `recording-format.md`. `run_ks4` no longer opens a channel-map dialog (probe from `.meta`). |

## Design considerations

These are known issues to resolve, not decisions yet:

- **Interactive dialogs inside library functions.** `run_ks4` calls a `tkfilebrowser` dialog when called with no paths. The GUI always passes paths, so it never hits that; the dialog path can go once the CLI no longer needs it. Folder picking is a typed path for now; a server-side folder browser is open.
- **Server runs where the data lives.** Paths are paths on the analysis machine, not uploads. The data (`.ap.bin` files) is large, so the browser should never receive raw data.
- **Long-running jobs.** Kilosort, UnitMatch, brainreg, and decoders all need:
  - a background job runner
  - progress and log streaming to the browser
  - cancellation
  - results persisted to disk next to the data, as the CLI does now
- **Visualizing large data.** Downsample or aggregate in Python before sending anything to the browser: rasters, rate heatmaps, waveforms, DAQ traces.
- **Multi-rate alignment in the UI.** Viewing spikes, behavior, and DAQ on one shared time axis is a central use case. The backend should return data already aligned to a common timebase in seconds, with each stream's rate and offset explicit.
- **3D anatomy (brainrender/napari).** These are desktop viewers. Decide whether to keep launching them natively or to render in-browser later.
- **Example data.** `D:\ephys_demo_data\example0` (lab machine; NP2013 4-shank + OneBox, 32 min, 44.5 GB) is the current example. A short clip of a real recording is still wanted for fast checks and a real-data test.

## Open decisions

- Server-side folder browser instead of typing a path.
- Job persistence across server restarts (a job file next to the output?), and a queue for sorting several recordings.
- Whether `run_ks4` should write its log next to the Phy folder, so a GUI run leaves the same record as a CLI run.
- Session/project model: what defines a "recording session" and its metadata file.

## Prerequisites done

- `falknerephys/timeseries.py` (`Clock`, `TimeSeries`, `SpikeTrains`, `align`): the backend should use this to serve aligned data, everything in seconds, converted with `to_ms` only at the plotting boundary.

## Decision log

- 2026-12-08: The UI will be HTML + JS in the browser, replacing the PyQt5 `gui.py`. The library and API remain pure Python.
- 2026-12-09: Previewed as an artifact with a real snippet of `example0`, then built. Stack: FastAPI + uvicorn (core requirements; one env), plain JS + canvas/SVG, no frontend framework or build. Jobs are subprocesses with polled logs. Code in `falknerephys/gui/`, started by `falknerephys -gui`. One tab per pipeline stage; spike sorting is its own tab. PyQt5 `gui.py` deleted.
