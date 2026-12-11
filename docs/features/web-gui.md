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
  - `GET /api/curation?sorting=`: one row per cluster (`curation.unit_metrics`), its label (`io.spikes.read_labels`), Bombcell's label if it ran (`bombcell.read_results`), whether labels are curated, whether the raw `.ap.bin` is there, the Phy command. Metrics cached per sorting until its files change; about 0.5 s for example0's 246 units.
  - `GET /api/curation/unit?sorting&cluster`: 12 nearest channels' template and (with the `.ap.bin`) 100 raw spikes' mean plus 20 of them, autocorrelogram (±50 ms, 0.5 ms bins), up to 3000 amplitudes over time, Bombcell's tests (`bombcell.explain_unit`). 25–150 ms per unit.
  - `POST /api/curation/labels {sorting, labels: {id: label|null}}`: `io.spikes.write_labels`.
  - `GET /api/analysis/rates?sorting&units&bin_ms&smooth_ms&kernel&norm&width`: `analysis.sorting_units` + `unit_rates`, resampled (bin means) to the screen's width, normalized per unit (`analysis.normalize_rates`), units ordered by shank then depth.
  - `GET /api/analysis/embed?sorting&units&method&n_components&bin_ms&smooth_ms&kernel&zscore`: `analysis.embed_rates` (PCA/UMAP/t-SNE through `modeling.act_embed`), at most 4000 time bins.
  - `GET /api/register?path=`: histology stacks in the recording (`io.recording.find_histology`, `register.stack_info`) and, per stack, the brainreg folder at each downsampling factor (`register.registration_dir`, `registration_info`), with running jobs.
  - `GET /api/register/slice?out_dir&space&axis&index`: one plane (`register.registration_slice`) as 8-bit gray scaled between the volume's 0.5 and 99.8 percentiles (`register.intensity_range`, cached), plus the outline mask, both base64.
  - `GET /api/register/scene?out_dir=`: the exported 3D page (`scene.html`), shown in an iframe.
  - `POST /api/jobs`, `GET /api/jobs/{id}?since=n`, `POST /api/jobs/{id}/cancel`: background jobs.
- `jobs.py`: each job is its own process, `python -m falknerephys.gui.tasks <task> '<json kwargs>'`, so a crash or cancel can't take the server down. Output (stdout + stderr, progress bars split on `\r`) is kept per job (last 5000 lines); the page polls it every second. Jobs are in memory: they don't survive a server restart, and stopping the server terminates them.
- `tasks.py`: the whitelist of what a job may run (`kilosort` -> `kilosort4.run_ks4`, `bombcell` -> `bombcell.run_on_sorting`, `brainreg` -> `register.run_registration`, `scene_html` -> `register.export_scene_html`, `view_registration` -> `register.view_registration`). To expose a new step: library function first, then one line here.
- `static/`: `index.html`, `app.js`, `style.css`. Plain JS, no build step, no CDN (works offline); system fonts.
- Tabs: **Recording** (stream list; probe map, click to pick 32 channels; filtered traces with window/start/scale; DAQ analog channel over the whole session, click to jump) and **Spike sorting** (per probe: input, output folder, batch size, drift blocks, device, GPU warning, Run/Cancel, live log; re-sorting needs a second click). **Curation** (below). **Register** (below). **Analysis** (below, proof of concept). Unit matching is a placeholder.
- Tests: `tests/test_gui.py` (rawview on synthetic SpikeGLX files, the API through FastAPI's TestClient, job run/fail/cancel), `tests/test_gui_split.py` (the split above), and `tests/test_real_data.py` (rawview and the API on the real example clip, when present).
- Checked by hand on the full 32 min, 44.5 GB version of `example0` (NP2013 4-shank plus OneBox), since replaced by a 62 s clip (see Example data). A Kilosort run from the GUI was not done on it (CPU-only machine); the job path was checked with a failing run.

## Curation tab ("Phy-lite", 2026-12-10)

Scope, decided with the user: **not a Phy rewrite.** The tab does what most units need, labeling with a few metrics and views, and leaves the rest to Phy, which works on the same folder.

- **In:** a sortable unit table (shank, depth, spikes, rate, Kilosort amplitude, ISI violations < 1.5 ms, presence ratio, Kilosort's ContamPct and label, Bombcell's label, our label), filters (by label, Bombcell GOOD, "good ≠ Bombcell GOOD"), and for the selected unit: waveforms on its 12 nearest channels laid out as on the probe (raw spikes, their mean, the Kilosort template aligned and scaled to it), autocorrelogram, amplitude over time, and Bombcell's tests with values and thresholds. Label buttons Good / MUA / Noise / Clear, keys G/M/N and ↑/↓ (j/k), optional jump to the next unit. "Run Bombcell" as a job (needs the `.ap.bin`).
- **Out (use Phy):** merges, splits, feature/PC view, similarity view, cross-correlograms, trace view, undo history. The tab shows the `phy template-gui params.py` command. Phy isn't installed in the lab env.
- **Labels are Phy's own file.** `cluster_group.tsv`, `cluster_id<TAB>group`, values `good`/`mua`/`noise` (no row = unsorted), written at once on every click (atomic replace). Kilosort4 pre-fills this file with its own labels under the header `KSLabel`; the first save rewrites it under `group`, keeping Kilosort's labels for units not yet touched, as Phy does. The header is how `labels_curated` (and the tab) tell curated from automatic labels. `load_phy` keeps the `good` rows, so it reads labels from Phy and this tab the same way. Don't curate a sorting in Phy and here at once: the last writer wins.
- **No `cluster_info.tsv`.** Only Phy writes it. Without it, `load_phy` now takes amplitude (Kilosort's `cluster_Amplitude.tsv`, the same value as Phy's `Amplitude` column), peak channel, depth (y of the peak channel) and shank from the templates (`io.spikes.cluster_metadata`), so units curated here still come with metadata.
- **Bombcell results are read from its CSVs by cluster ID**, without importing bombcell. The label shown is always Bombcell's own (`bc_unitType`); `explain_unit` lists 0.89's tests (from `get_quality_unit_type`) to say why. A NaN metric shows as n/a: 0.89 passes it (except a NaN peak count, which is NOISE). NON-SOMA rules aren't listed. On example0, the listed tests reproduce all 245 non-somatic labels.
- **Raw waveforms** are high-pass filtered (300 Hz, zero phase) snippets with each channel's median removed, like Phy's waveform view, not Kilosort's preprocessing. Spike time is sample 41 of the raw window and template sample `int(20*nt/61)` (Kilosort4's `nt0min`), so the two are drawn on one time axis.
- Not done: bulk actions (e.g. "label all Bombcell GOOD as good"), per-unit notes, a "reviewed" flag separate from the label, Bombcell parameters from a lab file (pinning step B2).

## Analysis tab (proof of concept, 2026-12-10)

Analyses are grouped in **families**, one button each on the left of the tab; a family can open a row of sub-buttons (its methods). Two families so far, on one sorting and one unit set (labeled good, good + MUA, or all clusters; labels from `cluster_group.tsv`, curated or Kilosort's):

- **Firing rates**: every unit binned (default 10 ms) and smoothed (Gaussian, boxcar or none; default 100 ms), shown as a units x time heatmap (z-score per unit, fraction of peak, or Hz), units by shank then depth with shank boundaries, and the population mean rate below. A sanity view of sorted activity, not an analysis result.
- **Population**: dimensionality reduction of the population's smoothed rates, one point per time bin (default 100 ms bins, 200 ms smoothing, each unit z-scored first). Sub-buttons **PCA**, **UMAP**, **t-SNE** (2 or 3 components; t-SNE at most 3). Pairwise scatters colored by time; PCA adds variance explained. On example0 (63 good units, 621 bins): PCA < 1 s once loaded, UMAP ~8 s, t-SNE ~1 s; the first call loads `modeling` (umap/numba), ~20 s.

Library: `analysis.py` (`sorting_units`, `unit_rates`, `normalize_rates`, `embed_rates`), which uses `timeseries.SpikeTrains.firing_rate` for rates and `modeling.act_embed` for embeddings. Times are seconds on the probe clock (`curation.sorting_clock`).

Not done: behavior or DAQ on the same time axis (coloring the embedding by behavior, as `act_embed`'s plots did), a time window, saving results, running long embeddings as jobs (requests are synchronous; capped at 30 M rate cells and 4000 embedded points), clicking a point to find its time.

## Register tab (2026-12-11)

Registers a recording's histology stack to the Allen CCF with brainreg, shows the result, and finds the probes' shank tracks and each channel's region (since 2026-12-11, "Probe tracks" below). Placed before Analysis.

- **Input.** Stacks are any `.tif`/`.tiff` in the recording folder or one level below (`io.recording.find_histology`; spec: `recording-format.md` section 6b). Voxel sizes (z, y, x) default to 10 x 5.91 x 5.91 µm and orientation `sal` (the lab's light-sheet stacks; confirmed for `example0`), atlas `allen_mouse_25um`, all editable.
- **Downsampling option** (none, 0.5 or 0.25, in y and x only; z is already 10 µm). `register.downsample_stack` shrinks each plane by area averaging and keeps the result as `input_ds50.tiff` / `input_ds25.tiff` in the output folder; brainreg then gets the downsampled stack's true voxel sizes. Each factor has its own output folder (`brainreg`, `brainreg_ds50`, `brainreg_ds25` next to the stack), so results at different resolutions never overwrite each other. `falknerephys_register.json` records the source, factor, voxel sizes, orientation, atlas and brainreg version.
- **Run** is a `brainreg` job (live log, cancel). brainreg skips a folder that already has `downsampled_standard.tiff`, so a finished result shows "Registered"; to redo it, delete the folder.
- **2D check (in the browser).** Three orthogonal planes (coronal, horizontal, sagittal, named from the atlas orientation) with a slider each, of either the sample warped into the atlas (outlines from the atlas annotation) or the atlas warped onto the sample (brainreg's `boundaries.tiff`). Python cuts and scales the plane; JS only draws it (outline toggle, brightness). The main "did it work?" view: fast, offline, no OpenGL.
- **3D in the browser.** "Build 3D view" is a `scene_html` job: brainrender draws the atlas and the registered signal above "Min signal" (every 2nd voxel) offscreen and exports a k3d page (`scene.html` in the output folder). k3d's default "full" snapshot inlines its JavaScript, so the page works offline; it is served by `/api/register/scene` into an iframe. It is a file of the data, not part of `gui/static/`.
- **Desktop viewers.** "Open in brainrender" / "Open in napari" are `view_registration` jobs that open a window on the machine running the server (always this machine: the server listens on localhost). napari opens brainreg's folder through brainglobe-napari-io. The job lasts until the window closes; Cancel closes it. `view_registration` sets `QT_API=pyqt6` if unset, since PyQt5 is still installed in the env and napari needs Qt 6.
- **Checked on `example0`.** The example's histology is `DAE012_chan1.tiff` (642 x 2560 x 2160 uint16, 7.1 GB), registered at full resolution from the tab (brainreg ~3 min); outlines line up with the tissue in all three planes in both spaces, and its 3D page loads in the tab. The tab was first tried on a wrong stack of the same size (`DAE012_chan0.tiff`, since removed), which gives the timings: x0.25 ~1 min to downsample + 2 min 16 s in brainreg; x0.5 2 min 41 s; full resolution 3 min 11 s, peaking at 9.8 GB of RAM while brainreg loads the stack (32 GB machine). The 3D page (2.7 MB) took ~35 s; brainrender and napari windows opened from the tab.
- **Layout** (user's request, 2026-12-11): row 1 the brainreg box; row 2 "Check the registration" and "3D view" side by side (half and half; stacked under 1100 px); row 3 "Probe tracks", full width, with Automatic / Manual tabs (Automatic by default). Probe tracks shows little by default: per probe one line (shanks, how tips were set, depth range, warnings), with per-shank numbers and the job log folded away.
- **Probe tracks** (library `probe_tracks`, plan `probe-segmentation.md`). One row per probe of the recording (imec AP streams): use, shank order (default PostToAnt), optional insertion depth (blank = tips where the signal ends), and a track group column that appears only when Count probes finds several groups.
  - *Count probes* (`/api/register/detect`, `detect_registration`): probe-like groups of tracks with a rough shank count and deepest point; picking a group for a probe passes that point as its `near_um`.
  - *Find tracks* is a `segment` job (`segment_registration`), saving `probe_tracks.json` in the registration folder (other probes kept).
  - *Manual*: with "click on the slices" on (atlas space only), each click on any of the three planes is sent as (axis, plane, row, col) and saved by the server as a 3D point in `probe_clicks.json` (`/api/register/clicks`: add, remove last, clear a probe's), with the chosen probe, shank (or auto) and a "tip" flag. *Fit points* (`/api/register/manual`, `segment_clicks`) fits the clicks alone, or corrects the saved automatic track ("correct the automatic track").
  - The slices show the saved tracks (faint projection, bright where they cross the plane, tips as rings) and clicks (crosses; tips circled), from `slice_overlay` in the slice response; "zoom to the tracks" shows only the region around them, which is also what makes clicking precise at 25 µm voxels.
  - *Save channel tables* (`/api/register/channels`, `export_channel_tables`): writes `channel_locations.tsv` into the probe's Phy folder (else `<probe>_channel_locations.tsv` in the registration folder) and lists each shank's regions from the tip up.
  - The 3D page and desktop viewers draw saved tracks, their tips and every recorded channel (from the probe's `.ap.meta`, `register._add_tracks`); after Find tracks or Fit points the tab rebuilds the 3D page itself. The page opens side-on (along ML, dorsal up, slightly from above), without a grid, on the dark panel color (`register.export_scene_html` makes the k3d snapshot itself, since brainrender's `Scene.export` uses a fresh plotter with a white background and default camera).
  - Checked on `example0` in the browser: Count probes (1 group, ~4 shanks), Find tracks (job, ~12 s), a click marked as shank 1's tip refitting only that shank, clearing and re-running, channel tables (LSr, LSv, STR, ADP per shank).
- Not done: choosing the channel for multi-channel histology, deleting/redoing a registration from the tab, the `register` extra, channel dots on the slices.

## Library surface the GUI will drive

| Area | Functions | Notes for GUI |
|---|---|---|
| Spike sorting | `kilosort4.run_ks4` | Long-running (minutes to hours). Uses a GPU when usable, else the CPU with a warning; the UI should surface that warning (it names the cause and fix). Opens tk file dialogs when args are `None`. |
| Curation | `io.spikes.read_labels`/`write_labels`/`labels_curated`, `curation.*`, `bombcell.run_on_sorting`, `read_results`, `explain_unit`, `compare_bombcell_manual` | Labels in Phy's `cluster_group.tsv`; Bombcell writes `bombcell/` and `cluster_*.tsv` into the Phy dir. |
| Unit matching | `unitmatch.prep_raw_unitmatch`, `run_unitmatch`, `run_deepunitmatch` | Two sessions in; long-running. |
| Loading | `io.spikes.load_phy` | `as_spiketrains=True` returns `SpikeTrains` (seconds) with unit metadata. |
| Alignment / rates | `timeseries.Clock`/`TimeSeries`/`SpikeTrains`/`align`; `trials.split_trials_from_daq` (not yet migrated) | Core concern: see CLAUDE.md "Multi-rate time alignment". |
| Analysis / modeling | `analysis.sorting_units`/`unit_rates`/`embed_rates` (Analysis tab); `modeling.run_reg_decoder`, `run_rc_glm`, `act_embed`, `bayesian_decode`, … | CPU-heavy (joblib). |
| Registration | `register.run_registration`, `registration_info`, `registration_slice`, `export_scene_html`, `view_registration` (Register tab); `register_probes` (CLI) | brainreg as a job; 2D checks served as planes; 3D as an exported k3d page or a desktop window. |
| Probe tracks | `probe_tracks.segment_registration`, `detect_registration`, `add_click`/`remove_click`/`clear_clicks`, `plane_point`, `segment_clicks`, `slice_overlay`, `export_channel_tables` (Register tab) | Automatic as a job; clicks and manual fits are quick calls; tracks and clicks saved in the registration folder. |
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
- **3D anatomy (brainrender/napari).** Decided 2026-12-11 (Register tab): both. 2D planes and an exported k3d page in the browser; brainrender and napari windows launched as jobs on the server's machine for full interaction (and, later, manual segmentation).
- **Example data.** `D:\ephys_demo_data\example0` (lab machine) is now a 62 s clip of a real recording: NP2013 4-shank `.ap.bin` (1.4 GB) + OneBox, SpikeGLX output as written, unsorted. It replaced the 32 min, 44.5 GB recording on 2026-12-10. `tests/test_real_data.py` uses it (path from `$FALKNEREPHYS_EXAMPLE_DATA`, else that default; skipped if absent). It was recorded with sync disabled, so it can't check sync alignment. The user sorted it with Kilosort4 on 2026-12-10 (`DAE012_Day24_test_g0_imec0/DAE012_Day24_test_g0_t0.imec0_kilosort4/`, 246 clusters, Kilosort's labels only); Bombcell 0.89 on a copy gave 24 GOOD, 208 MUA, 13 NOISE, 1 NON-SOMA. Its light-sheet histology, `DAE012_chan1.tiff` (10 x 5.91 x 5.91 µm, `sal`), was registered at full resolution on 2026-12-11 (`brainreg/` next to it).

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
- 2026-12-10: Curation tab built as "Phy-lite", not a Phy rewrite: labels and a few metrics/views here, merges and splits in Phy on the same folder. Labels go to Phy's own `cluster_group.tsv` on every click; Kilosort's pre-filled labels are told apart by the file's header. Bombcell can be run as a job and its label explained per unit. Details in "Curation tab" above.
- 2026-12-10: Analysis tab started as a proof of concept: analyses grouped in families of (nestable) buttons. Two families: Firing rates (binned + smoothed heatmap) and Population (PCA, UMAP, t-SNE via `modeling.act_embed`). New library module `analysis.py`. Requests run synchronously, not as jobs, with caps on size.
- 2026-12-11: Register tab (before Analysis): brainreg as a job with an optional 0.5 / 0.25 in-plane downsampling first, 2D plane checks in the browser in atlas and sample space, a 3D brainrender scene exported as a self-contained k3d page in an iframe, and brainrender/napari windows launched on the server's machine. Minimal changes to `register.py` (lazy imports, brainreg failures now raise); segmentation left for a later overhaul. Details in "Register tab" above.
- 2026-12-11: Probe tracks in the Register tab: per-probe settings, Count probes, automatic tracks as a job, manual clicks saved server-side as 3D points (no pairing across views) and fitted alone or as corrections, overlays and zoom on the slices, channel tables with regions. Old `register.auto/manual_segment_tracks` removed.
- 2026-12-11: Register tab re-laid out (2D check and 3D view side by side, Probe tracks below with Automatic/Manual tabs and less detail shown); the 3D view adds channel locations and is rebuilt after each segmentation.
