# Feature: Web GUI for processing & analyzing ephys data

Living context file for developing the FalknerEphys GUI. Update it as decisions are made. Record decisions in the log at the bottom rather than rewriting history.

## Goal

A graphical interface for running the FalknerEphys pipeline (sorting, curation, unit matching, registration, alignment, modeling) and viewing the results, without writing scripts.

## Hard constraints (from the user)

- **UI in the browser, logic in Python.** The interface is HTML + JavaScript in a web browser. The library and its API stay entirely Python.
- **No analysis logic in JS.** JS handles presentation and interaction only. Computation, file I/O, and alignment happen in Python.
- **The GUI is a client of the library.** It calls the same public Python functions that scripts and the CLI use. If the GUI needs something the library can't do, add it to the library as a plain Python function first, then expose it.
- **One tab per pipeline stage.** Spike sorting is one component of the platform, so it has its own tab; later stages (curation, unit matching, analysis) get theirs.
- **Clean front end / back end split, and a headless install** (2026-12-10). See the next section.

## Front end / back end split

Three layers. Each talks only to the one next to it, and dependencies point one way: down.

```
 front end   gui/static/ (HTML, JS, CSS)        presentation only; no Python, no analysis
     |   HTTP + JSON, every request to /api/... on the same server, through one api() helper
 server      gui/server.py, jobs.py, tasks.py    thin: validates input, calls the library,
     |                                            reshapes results (reduces data) for the browser
     |   public Python functions only (no _private names); long steps as subprocess jobs
 library     everything else in falknerephys/     pure Python; works without the GUI
```

Rules:
- **The library never imports the GUI.** No module outside `gui/` imports `falknerephys.gui`, fastapi, uvicorn, starlette or pydantic. The one exception is `cli.py`, which starts the GUI from inside `main()` for `-gui`.
- **The server calls only public library functions.** If the GUI needs something new, it becomes a plain library function first (usable from scripts and the CLI), then one endpoint or one `tasks.py` line exposes it.
- **The front end only renders.** It gets every number from `/api/...`, loads nothing from other hosts, and holds no file paths beyond what the user types.
- **Headless install.** The GUI server's packages are the `gui` extra in `setup.py` (`fastapi`, `uvicorn`), not `requirements.txt`. `pip install falknerephys` (or `pip install -e .`) gives the full library and CLI with no web stack; `falknerephys -gui` then exits with a message naming the missing packages and the install command. `pip install -e .[gui]` adds the GUI; the lab env (`environment.yml`) installs it.
- **Enforced by `tests/test_gui_split.py`**: reads the source for forbidden imports, private names and outside URLs, and runs the core imports and `falknerephys -gui` in a subprocess where fastapi/uvicorn can't be imported. GUI API tests skip on a headless install.

Not yet headless in the wider sense: core requirements still include desktop viewers for registration (`brainreg[napari]` brings PyQt6, `brainrender`) and `tkfilebrowser` for `run_ks4`'s dialog path. They are imported only inside the functions that use them, so a machine without a display runs everything else, but pip still installs them. Moving them to a `register` extra is part of architecture step 2.

## Current state (2026-12-09)

`falknerephys/gui/` replaces the PyQt5 `gui.py` (deleted). Start it with `falknerephys -gui [recording_folder] [-port 8765]`; it serves on `127.0.0.1` only and opens the browser.

- `server.py`: FastAPI app (`create_app`, `serve`). JSON endpoints, each a thin call into the library:
  - `GET /api/recording?path=`: streams (`io.spikeglx.find_streams`), probe geometry (`io.probe.channel_positions`), existing sortings (`io.recording`).
  - `GET /api/traces?path&stream&t_start&t_end&channels&width`: `rawview.filter_window` (300 Hz high-pass + CAR across the whole probe), reduced by `rawview.minmax_columns` to the canvas width. At most 96 channels and 5 s per request; a 1 s, 32-channel window took about 0.5 s on the 44 GB recording.
  - `GET /api/envelope?path&stream&column`: `rawview.envelope`, min/max in 2000 bins over the whole file, cached in memory. Refuses files over 4 GB (a probe's `.ap.bin`).
  - `GET /api/sorting?path=`: per probe `.ap.bin`, its `ks4_out_dir`, `is_sorted`, and `select_device`'s choice and warning. Imports torch/kilosort, so only when the tab opens.
  - `POST /api/jobs`, `GET /api/jobs/{id}?since=n`, `POST /api/jobs/{id}/cancel`: background jobs.
- `jobs.py`: each job is its own process, `python -m falknerephys.gui.tasks <task> '<json kwargs>'`, so a crash or cancel can't take the server down. Output (stdout + stderr, progress bars split on `\r`) is kept per job (last 5000 lines); the page polls it every second. Jobs are in memory: they don't survive a server restart, and stopping the server terminates them.
- `tasks.py`: the whitelist of what a job may run (`kilosort` -> `kilosort4.run_ks4`). To expose a new step: library function first, then one line here.
- `static/`: `index.html`, `app.js`, `style.css`. Plain JS, no build step, no CDN (works offline); system fonts.
- Tabs: **Recording** (stream list; probe map, click to pick 32 channels; filtered traces with window/start/scale; DAQ analog channel over the whole session, click to jump) and **Spike sorting** (per probe: input, output folder, batch size, drift blocks, device, GPU warning, Run/Cancel, live log; re-sorting needs a second click). Curation, Unit matching and Analysis tabs are placeholders.
- Tests: `tests/test_gui.py` (rawview on synthetic SpikeGLX files, the API through FastAPI's TestClient, job run/fail/cancel), `tests/test_gui_split.py` (the split above), and `tests/test_real_data.py` (rawview and the API on the real example clip, when present).
- Checked by hand on the full 32 min, 44.5 GB version of `example0` (NP2013 4-shank plus OneBox), since replaced by a 62 s clip (see Example data). A Kilosort run from the GUI was not done on it (CPU-only machine); the job path was checked with a failing run.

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
- **Example data.** `D:\ephys_demo_data\example0` (lab machine) is now a 62 s clip of a real recording: NP2013 4-shank `.ap.bin` (1.4 GB) + OneBox, SpikeGLX output as written, unsorted. It replaced the 32 min, 44.5 GB recording on 2026-12-10. `tests/test_real_data.py` uses it (path from `$FALKNEREPHYS_EXAMPLE_DATA`, else that default; skipped if absent). It was recorded with sync disabled, so it can't check sync alignment, and there is no sorting of it yet.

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
- 2026-12-10: The front end / back end split is a hard rule, and the GUI is optional: fastapi and uvicorn moved from core requirements to the `gui` extra, so a headless install has no web stack. The lab env installs `.[gui]`. `falknerephys -gui` explains how to add it when missing. Enforced by `tests/test_gui_split.py`.
- 2026-12-10: `example0` replaced by a 62 s real clip (same folder), small enough for tests: `tests/test_real_data.py`.
