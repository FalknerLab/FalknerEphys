# FalknerEphys architecture schematic

Living map of the repo: what the modules are, how they depend on each other, how data moves between them on disk, and how far the platform migration has progressed.

> **Keep this file current.** Update it in the same commit as any change that:
> - adds, removes, renames or splits a module, or moves a function between modules;
> - adds or removes an import between `falknerephys` modules, or a top-level third-party import;
> - changes what a pipeline stage reads or writes on disk;
> - completes (or reverses) any item in the [migration tracker](#migration-tracker).
>
> Then add a dated line to the [change log](#change-log). Line counts are approximate and only need refreshing when they change materially.

Sources: the code as of 2026-12-08 (commit `d8a7518`), and the target design in [`reviews/2026-12-08-spikeinterface-evaluation.md`](reviews/2026-12-08-spikeinterface-evaluation.md), section "Proposed platform and migration path", and the analysis-library decision in [`reviews/2026-12-08-pynapple-evaluation.md`](reviews/2026-12-08-pynapple-evaluation.md). The pinning plans for the external engines are in [`reviews/2026-12-08-kilosort4-pinning.md`](reviews/2026-12-08-kilosort4-pinning.md), [`reviews/2026-12-08-bombcell-pinning.md`](reviews/2026-12-08-bombcell-pinning.md) and [`reviews/2026-12-08-unitmatch-pinning.md`](reviews/2026-12-08-unitmatch-pinning.md). GUI plans live in [`features/web-gui.md`](features/web-gui.md).

Legend: `[lab]` lab-owned code, `[ext]` external tool, `[pi]` probeinterface (pinned, probe geometry only), `[pyn]` pynapple (pinned bridge only), `[vendored]` third-party code copied into the repo, `(raw)` raw data on disk.

---

## 1. Current state

### 1.1 Package layout

```
falknerephys/
  __init__.py            (empty)
  cli.py           98    console entry point `falknerephys` -> main(); `-gui` starts the web GUI
  timeseries.py   533    [lab] Clock, TimeSeries, SpikeTrains, align, make_grid, overlap, to_ms   (numpy only)
  kilosort4.py    252    [lab glue] Kilosort4 interface: run_ks4 (fs, n_chan_bin and probe from .meta),
                         select_device (GPU auto-pick,
                         CPU fallback with a warning), ks4_out_dir, is_sorted, find_bins_no_ks,
                         PROBE_MAP_DIR
  bombcell.py     163    [lab glue] run_bombcell, run_on_sorting (raw found next to the sorting; refuses without),
                         read_results / good_units (saved CSVs, by cluster ID, no bombcell import),
                         explain_unit (0.89's tests per unit), compare_bombcell_manual
  curation.py     232    [lab] "Phy-lite": sorting_clock, unit_metrics (n, rate, ISI violations, presence,
                         KS contam/label, peak channel/depth/shank), unit views (autocorrelogram,
                         amplitude_series, template_waveforms, raw_waveforms, nearest_channels), phy_command
  trials.py        31    [lab, legacy] split_trials_from_daq (to be rewritten on io/sync + timeseries)
  analysis.py     150    [lab] first-look population analyses (GUI Analysis tab): sorting_units, unit_rates,
                         normalize_rates, embed_rates (PCA/UMAP/t-SNE via modeling.act_embed)
  modeling.py     640    [lab] decoders, GLM, embeddings, Bayesian decoder, Granger,
                         functional connectivity, mutual information, simulators
  register.py     581    [lab] tiff stack, brainreg, brainrender views (with saved probe tracks), register_probes (CLI);
                         for the GUI's Register tab: run_registration (optional in-plane downsample_stack first,
                         registration_dir per factor, provenance JSON), registration_info, registration_slice,
                         intensity_range, export_scene_html (k3d page), view_registration (brainrender/napari);
                         heavy imports inside functions
  probe_tracks.py 1285   [lab] probe/shank segmentation (replaced register's auto/manual_segment_tracks):
                         ProbeGeometry/ProbeSpec (NP1/NP2 layout from .meta), track_mask, track_points,
                         fit_probe (comb fit + per-shank tracing + curves; labelled or not), detect_probes
                         (probe count), segment_probes (automatic: one or more probes, shank order, tips at
                         signal end or insertion depth), fit_manual (clicked 3D points, or corrections to
                         an automatic track), channel_locations + region_runs, save/load/update_tracks,
                         tracks_from_legacy; registration folder: segment_registration, detect_registration,
                         clicks (add/remove/clear_clicks, plane_point, segment_clicks), slice_overlay,
                         export_channel_tables (into the probe's Phy folder); plot_tracks; numpy/scipy at import
  plotting.py     326    [lab] matplotlib helpers, fempl_style
  rawview.py     101    [lab] raw-data views for inspection: filter_window (high-pass + CAR of a probe window),
                         minmax_columns (reduce to screen width), envelope (whole-file DAQ min/max)
  gui/                   [lab] web GUI, optional (`gui` extra); the library never imports it (see features/web-gui.md)
    server.py     546    FastAPI JSON API over the library + static page; serve()
    jobs.py       102    JobManager: pipeline steps as subprocesses, log kept per job, cancel
    tasks.py       64    job process entry point; whitelist of library calls (kilosort, bombcell, brainreg,
                         scene_html, segment, view_registration)
    static/              index.html, app.js, style.css (presentation only, no analysis)
  io/
    recording.py  182    [lab] find/check recording files per features/recording-format.md:
                         read_meta, check_bin, find_sorting(s), probe_files_for_sorting, find_histology (stdlib only)
    spikes.py     268    [lab] load_phy: Phy-format folder -> SpikeTrains (numpy + timeseries only);
                         Phy's label file: read_labels, write_labels, labels_curated; read_cluster_tsv
                         (by header); cluster_metadata (peak channel/depth/shank from templates); unwhiten
    spikeglx.py   326    [lab] SpikeGLX reader (numpy only): Stream per .bin/.meta (imec, OneBox, NI-DAQ),
                         channel groups, per-column int16 -> uV/V from .meta (readSGLX rules),
                         memmap, analog() -> TimeSeries, digital words; find_streams
    probe.py      101    [lab] geometry via pinned probeinterface: read_probe, channel_positions,
                         ks4_probe, write_probe_json (replaces io/npx.make_probe_from_imro),
                         probe_layout (shank tips, contacts, thickness for probe_tracks)
    sync.py       255    [lab] sync edges for any stream (imec/OneBox SY bit 6, NI per .meta, or explicit
                         line), save/load_sync_edges in the Phy folder, fit_clock / align_stream:
                         pulse matching seeded by firstSample, linear Clock fit, residual warning
    whitematter.py 107   [lab, legacy] White Matter .tdms -> .h5 / .yaml
    probe_chan_maps/     KS channel maps (.mat) for standard probes
  demos/
    wm_import_demo.py    legacy White Matter demo (data in demos/wm/)
    glm_demo.py          GLM on the WM demo data
  resources/version.txt
  unitmatch.py            UnitMatch/DeepUnitMatch: match_sessions, provenance, prep_raw_unitmatch (raw
                          waveform extraction), load_unitmatch, run_unitmatch, run_deepunitmatch
  vendor/unitmatch/       [vendored] UnitMatch v3.7.0 + lab patches (weights downloaded)
tests/
  test_timeseries.py     timeseries.py
  test_load_phy.py       io.spikes.load_phy on a synthetic Phy folder; checks it imports nothing heavy
  test_unitmatch.py      unitmatch.py: synthetic drift recovery, DeepUnitMatch output
  test_kilosort4_device.py  kilosort4.select_device and tools/install_ks4_torch.py, simulated GPUs
  test_kilosort4_outputs.py run_ks4 output naming and find_bins_no_ks per probe (Kilosort faked)
  test_recording_io.py   io/recording.py discovery rules; prep_raw_unitmatch on a sorted-only session
  test_sync_io.py        io/sync.py edges, sources, clock fit, OneBox->probe alignment; run_ks4 saving edges
  test_spikeglx_io.py    io/spikeglx.py groups and gains (NP1, NP1 partial save, NP2, OneBox, NI); io/probe.py
  test_gui.py            rawview.py, the GUI's JSON API (FastAPI TestClient) and job runner
  test_curation.py       io.spikes labels/metadata, curation.py, bombcell result reading, the Curation tab's API
  test_gui_split.py      GUI/library boundary: no library -> gui imports, public names only, headless imports
  test_probe_tracks.py   probe_tracks.py on synthetic volumes: NP1, NP2, bends, warp, glow, staggered tips,
                         insertion depth, shank order, two probes, probe count, manual clicks and
                         corrections, channel tables, files, legacy reader, the Register tab's track API, CLI
  test_real_data.py      io/, rawview, the GUI API, curation, registration and probe tracks (read-only)
                         on the real example clip (skipped if absent)
  sglx_fixtures.py       (helper) small realistic SpikeGLX .bin/.meta writers
tools/
  vendor_unitmatch.py    rebuilds vendor/unitmatch/ from upstream + patches
  install_ks4_torch.py   installs the torch 2.14.1 CUDA build (cu126/cu130) matching the GPU and driver
  setup_env.py           one-command env create/update from environment.yml, with that torch build (CPU if no GPU)
docs/
  architecture.md        this file
  features/web-gui.md    web GUI plan and decision log
  features/recording-format.md  spec: on-disk recording layout accepted by import (draft)
  reviews/               dated reviews (SpikeInterface, pynapple; KS4, Bombcell, UnitMatch pinning)
```

### 1.2 Internal import graph

Arrows point from importer to imported. Only `falknerephys` modules are shown.

```
                 cli.py ----(lazy, inside main)----> register.py, kilosort4.py, bombcell.py, gui/
                   +--(lazy)--> unitmatch.py --> vendor/unitmatch/ [vnd] (top level)
                                             --> io/recording.py

 gui/server.py --> rawview.py --> timeseries.py
               --> io/spikeglx.py, io/recording.py; io/probe.py and kilosort4.py lazily (per endpoint)
 gui/server.py --(lazy, per endpoint)--> curation.py, bombcell.py (results only), io/spikes.py, analysis.py, register.py, probe_tracks.py
 analysis.py --> timeseries.py; curation.py, io/spikes.py, modeling.py lazily
 gui/tasks.py --(lazy, in the job process)--> kilosort4.py, bombcell.py, register.py, probe_tracks.py

 io/whitematter.py ---> io/spikes.py ---------------------------> timeseries.py  <-- modeling.py
   (load_phy)                                                          ^
 demos/wm_import_demo --> io/whitematter, io/spikes, plotting          |
 demos/glm_demo --------> demos/wm_import_demo, modeling --------------+

 io/spikes.py --(lazy, use_bombcell only)-------------> bombcell.py --(lazy)--> io/spikes.py, io/recording.py, plotting.py
 curation.py --> io/spikes.py, timeseries.py; io/recording.py lazily
 kilosort4.py --(top-level)---------------------------> io/sync.py, io/recording.py, io/spikeglx.py, io/probe.py
 io/sync.py, io/probe.py --> io/spikeglx.py --> io/recording.py, timeseries.py
 probe_tracks.py --(lazy)-------------------------------> io/probe.py (from_meta), io/recording.py (sorting_for_meta)
 register.py --(lazy)-----------------------------------> probe_tracks.py (tracks in 3D views, register_probes), io/spikeglx.py

 trials.py, io/recording.py: import nothing from the package
 timeseries.py:       imports nothing from the package (numpy only)  <- must stay this way
```

The GUI sits on top: `gui/` imports the library, never the reverse (only `cli.py` reaches `gui/`, lazily, for `-gui`). `tests/test_gui_split.py` enforces this.

Structural problems visible in this graph (tracked below):
- (Fixed 2026-12-09: `load_phy` used to live in `spikesort.py`, which imported vendored UnitMatch at module level; it is now in `io/spikes.py` and imports nothing heavy.)

### 1.3 Third-party dependencies by module

| Module | Heavy / notable imports |
| --- | --- |
| `timeseries.py` | numpy |
| `kilosort4.py` | kilosort, torch (top level); tkfilebrowser (inside `run_ks4`, dialog paths only) |
| `io/spikes.py` | numpy only (`bombcell.py` inside `load_phy` when `use_bombcell=True`) |
| `bombcell.py` | bombcell, matplotlib (inside functions) |
| `unitmatch.py` | vendored UnitMatch, joblib (top level); torch for DeepUnitMatch |
| `modeling.py` | scikit-learn, scipy, statsmodels, umap-learn, joblib, matplotlib |
| `register.py` | brainrender, brainglobe_atlasapi, opencv (`cv2`), tifffile, networkx, joblib, napari (all but tifffile inside functions) |
| `io/spikeglx.py`, `io/sync.py` | numpy; probeinterface's probe table only for old NP2 metadata (inside a function) |
| `io/probe.py` | probeinterface (inside functions) |
| `probe_tracks.py` | numpy, scipy (top level); pandas, brainglobe_atlasapi, tifffile, matplotlib (inside functions) |
| `io/whitematter.py` | nptdms, h5py, PyYAML |
| `rawview.py` | numpy, scipy.signal |
| `gui/` | fastapi, uvicorn, pydantic (server; the `gui` extra, absent on a headless install); torch and kilosort only when the Spike sorting tab asks for device/sorting status |

`requirements.txt` carries the version ranges from [`reviews/2026-12-09-dependency-audit.md`](reviews/2026-12-09-dependency-audit.md) (Python 3.12, numpy `>=2.3,<2.5`, pandas `<3`, kilosort at `0e07514`, bombcell 0.89). The planned pynapple dependency is the `setup.py` extra `analysis`; the web GUI's (fastapi, uvicorn) are the `gui` extra (2026-12-10), so `pip install falknerephys` is headless. The lab env installs `.[gui]`, so one env still does everything. PyQt5 was dropped with `gui.py` (napari brings PyQt6). SpikeInterface and neo are not dependencies (dropped 2026-12-09); `probeinterface==0.5.0` is a core requirement. The heavy stacks are still core requirements until the imports are decoupled (step 2).

### 1.4 Data flow on disk (current)

```
(raw) <run>/<run>_g0_t0.imec0.ap.bin + .ap.meta          (raw) DAQ / OneBox / camera / SLEAP .h5
        |                                                        |
        |  kilosort4.run_ks4  (fs, n_chan_bin, probe from .meta; |  io/spikeglx.Stream.analog -> TimeSeries
        |   writes sync_rising_samples.npy into the Phy folder)  |  io/sync.align_stream -> Clock on imec0
        |                                                        |  trials.split_trials_from_daq (legacy)
        v                                                        |   (spike_hz / daq_hz args, not yet
<stem>.imecN_kilosort4/ Phy folder:                              |    on timeseries types)
  spike_times.npy, spike_clusters.npy, cluster_group.tsv,        |
  cluster_info.tsv (after Phy curation), templates, ...          |
        |                                                        |
        |  manual labels: Phy, or io.spikes.write_labels (GUI    |
        |   Curation tab) -> cluster_group.tsv (cluster_id,group)|
        |  bombcell.run_bombcell  -> <phy>/bombcell/ + cluster_*.tsv
        |   (read back by bombcell.read_results, by cluster ID)  |
        |  unitmatch.run_unitmatch / run_deepunitmatch           |
        |   (take a Phy folder or a recording root; raw .ap.bin  |
        |    found next to the Phy folder via io/recording)      |
        v                                                        |
io.spikes.load_phy(phy, clock=Clock(...), as_spiketrains=True)   |
        |                                                        |
        v                                                        v
timeseries: SpikeTrains --bin/firing_rate--> TimeSeries ---- align() ----> common grid (s)
        |
        +--> modeling (decoders, GLM, MI, ...)
        +--> plotting

(raw) light-sheet histology tiffs --register.make_tiff_stack--> brainreg --> probe_tracks --> channel -> CCF region
histology stack in the recording folder (io.recording.find_histology)
   --register.run_registration [downsample_stack x0.5/x0.25 in y,x]--> brainreg
   --> <stack folder>/brainreg[_ds50|_ds25]/ (brainreg's tiffs + brainreg.json + falknerephys_register.json)
   --> registration_slice (2D check), export_scene_html (scene.html), view_registration (desktop)
   --probe_tracks.segment_registration(brainreg dir, ProbeSpec.from_meta(.ap.meta))-->
       <brainreg dir>/probe_tracks.json (shank curves, tips, entries, settings)
   --probe_tracks.add_click (GUI clicks)--> <brainreg dir>/probe_clicks.json --segment_clicks--> probe_tracks.json
   --probe_tracks.export_channel_tables--> <probe's Phy folder>/channel_locations.tsv
       (else <brainreg dir>/<probe>_channel_locations.tsv; per channel AP/DV/ML µm, depth along the track, region)
```

### 1.5 CLI surface (`cli.py`)

| Flag | Calls |
| --- | --- |
| `-kilosort [bin chanmap.json] [-gpu]` | `kilosort4.run_ks4` (file dialogs if no args; GPU if usable, else CPU with a warning; `-gpu` fails instead) |
| `-bombcell ap.bin ap.meta ks_dir` | `bombcell.run_bombcell` |
| `-brainreg tiff [probe.ap.meta ...] [-notrace] [-minsig]` | `register.register_probes`: brainreg, automatic probe tracks (probes default to every `.ap.meta` by the stack), channel tables, brainrender |
| `-unitmatch ks_dir0 ks_dir1` | `unitmatch.prep_raw_unitmatch`, `run_unitmatch` |
| `-gui [folder] [-port N]` | `gui.serve` (needs the `gui` extra; exits with the install command if missing) |
| (none) | prints `resources/version.txt` |

---

## 2. Target state

From the SpikeInterface review, as revised 2026-12-09 (see the update at the top of the review): `timeseries.py` is the core, and SpikeGLX reading is lab-owned. SpikeInterface and neo are not used; probeinterface (pinned) supplies probe geometry. External engines (KS4, Bombcell, UnitMatch, DREDge) are called directly at pinned versions.

```
Every stream converges on the lab-owned timeseries layer

(raw) SpikeGLX AP/LF .bin + .meta          (raw) NIDQ / OneBox / camera / SLEAP
        |                                          |
[lab] io/spikeglx.py + io/recording.py  ---> [lab] io/sync.py: imec, OneBox, NIDQ
      reader, gains, discovery (spec)               edges, pulse matching, Clock fit
[pi]  io/probe.py: pinned probeinterface           |
      geometry -> KS4 channel map                  |
[ext] Kilosort4 preprocessing                      |
      filter, CAR, whitening, drift; logged        |
        |                                          |
[ext] Kilosort4 sorting, run_kilosort called       |
      directly, pinned; DREDge drift cross-check   |
        |                                          |
[ext] Bombcell (unit labels) + UnitMatch           |
      (cross-day unit IDs)                         |
        |                                          |
        v                                          v
[lab] timeseries: Clock, SpikeTrains, TimeSeries, align()
      the platform's core: every stream in seconds on one clock
        |                     |                      |
[lab] modeling          [lab] register          [lab] web GUI
      decoders, GLMs, MI      brainreg, CCF          calls the Python API only
        |
[pyn] bridge/pynapple.py (the only pynapple import)
      tuning curves, Skaggs info, CCGs, spike PETHs
```

Rules the target layout enforces:
- `timeseries.py` imports nothing from the package.
- Nothing imports `spikeinterface` or `neo`. `falknerephys/io/probe.py` is the only module that imports `probeinterface` (and `io/spikeglx.py` reads its bundled probe table for old NP2 metadata).
- KS4's own preprocessing is the source of truth. If SpikeInterface tools are ever wanted for inspection (`phase_shift`, bad-channel detection, DREDge), they go in an optional `bridge/spikeinterface.py` that builds recordings from `io/spikeglx` streams with `read_binary`, never feeding KS4.
- Unit labels come from the real `bombcell` package; cross-day tracking from UnitMatch. Not SI's `bombcell_label_units`, `export_to_phy`, UnitRefine or KS4 wrapper.
- Heavy stacks are optional extras (`sort`, `register`, `gui`), imported inside the functions that need them, so `timeseries` + `load_phy` install light.
- The GUI is a client: front end (HTML/JS) -> JSON API (`gui/`) -> public library functions. The library never imports `gui/` or a web package, and a headless install (no `gui` extra) has the whole library and CLI.
- Summary quality metrics are lab-owned and matched to Bombcell's definitions.
- `timeseries.py` stays the time layer; pynapple types never replace `Clock`/`TimeSeries`/`SpikeTrains`.
- `falknerephys/bridge/pynapple.py` is the only module that imports `pynapple`. It sorts and validates timestamps and passes an explicit epoch starting at `t_start - 0.5/fs`.
- The Bayesian decoder, shuffle nulls, 40 Hz PETHs and event-triggered averages are lab-owned, not taken from pynapple.
- Each external engine is pinned to an exact, recorded code identity, not a loose version: Kilosort4 by git commit (`0e07514`; never 4.1.5–4.1.7) in its own locked CUDA env; Bombcell by hashed wheel (`0.89` now, a commit later); UnitMatch as one vendored upstream snapshot plus numbered lab patches, recorded in `falknerephys/vendor/unitmatch/VENDORED.md`.
- Every engine run writes a provenance sidecar next to its output (`ks_provenance.json`, `bombcell_provenance.json`, `unitmatch_provenance.json`): versions, hardware, full parameters, input hashes.
- Wrappers read engine results from disk (the Phy folder, the Bombcell parquet by cluster ID), never from return values or row positions, and fail loudly instead of degrading (CPU fallback, missing raw data).
- A pin never changes in the middle of a cohort; a pin bump means re-running the cohort.

Planned new or changed modules (not yet created):

| Module | Role |
| --- | --- |
| `io/sync.py` (built 2026-12-09) | Still todo: piecewise fit if residuals show non-linear drift; camera frame TTLs (behavior); one check against TPrime on a real recording. |
| `load_recording` (in `io/recording.py`) | Spec section 7: one call that opens every stream, reads `recording.yaml`, and puts everything on the imec0 clock. |
| metrics module (name TBD) | Hill ISI contamination, Llobet contamination, presence ratio, SNR, amplitude cutoff, firing range, matched to Bombcell. |
| `bridge/pynapple.py` | Pinned pynapple bridge (optional `analysis` extra): `to_tsgroup`, `to_tsd`, `from_pynapple`, plus one wrapper per adopted analysis with explicit `range`/`fs`/`rates`/epochs. |
| `Epochs` in `timeseries.py` | Sorted half-open intervals: union, intersect, difference, drop short epochs. Or use `nap.IntervalSet` through the bridge (decision pending). |

---

## 3. Migration tracker

Steps from the review, in order. Status: `todo`, `in progress`, `done`. Mark items done here when the change lands, with the commit or date.

| # | Step | Status | Notes |
| --- | --- | --- | --- |
| 1 | Fix confirmed bugs, with a regression test each | todo | Checklist below |
| 2 | Decouple imports; split `requirements.txt` into extras (`sort`, `register`, `gui`) | in progress | 2026-12-09: Kilosort code split into `kilosort4.py`; `spikesort.py` split into `bombcell.py`, `unitmatch.py`, `io/spikes.py`, `trials.py`, so `load_phy` no longer imports vendored UnitMatch (tested). 2026-12-10: `gui` extra done (headless install; boundary tested). Still todo: `sort` and `register` extras, unused/missing requirements |
| 3 | ~~Add `io/spikeglx.py` SI adapter~~ Own SpikeGLX reader + probeinterface geometry; gain + geometry test per probe type | in progress | 2026-12-09: revised: no SI/neo. `io/spikeglx.py` (gains per readSGLX), `io/probe.py` (probeinterface 0.5.0), tests on synthetic metas. 2026-12-10: NP2013 (Quad-base headstage, `imMaxInt` 2048) and OneBox gains and geometry checked on the real `example0` clip (`tests/test_real_data.py`). Still todo: real clips of the other lab probe types and NI-DAQ |
| 4 | Build sync as a lab module; validate against TPrime | in progress | 2026-12-09: `io/sync.py` edges for all stream types, matching and `Clock` fit, synthetic tests. Still todo: TPrime check on a real recording (`example0` was recorded with sync disabled, so it can't be used) |
| 5 | Leave preprocessing to KS4; log every KS4 setting with output | todo | SI `phase_shift` / bad channels for inspection only |
| 6 | Rewrite `run_ks4` to call `run_kilosort` directly: `fs` from `imSampRate`, per-probe output folder, KS4 version recorded; DREDge LF cross-check | in progress | 2026-12-09: `fs`, `n_chan_bin` and probe from `.meta`; per-probe folder `<stem>.imecN_kilosort4/`. Still todo: KS4 version/provenance, DREDge |
| 7 | Own summary metrics, matched to Bombcell | in progress | 2026-12-10: `curation.unit_metrics` (n spikes, rate, ISI violations < 1.5 ms, presence ratio with Bombcell's 60 s bins), for the GUI's Curation tab; not yet matched to Bombcell's definitions (Hill contamination, amplitude cutoff, SNR) |
| 8 | Validate once with hybrid ground truth (separate env, SI `generation`) | todo | SI only in that throwaway env, never in `requirements.txt` |

Analysis-library steps, from the pynapple review:

| # | Step | Status | Notes |
| --- | --- | --- | --- |
| P1 | Freeze time conventions as a spec in `timeseries.py`'s docstring; boundary-case tests (spike on window end, touching epochs, stream starting mid-bin) | todo | |
| P2 | Add `Epochs` to `timeseries.py`, or decide on `nap.IntervalSet` via the bridge | todo | |
| P3 | Build `bridge/pynapple.py` as an optional `analysis` extra; pin pynapple; round-trip and binning-match tests | todo | |
| P4 | Replace `modeling.bayesian_decode` with a log-domain matrix-product decoder, tested against `nap.decode_bayes` | todo | Overlaps step 1's Bayesian decoder item |
| P5 | Move tuning curves, Skaggs info, CCGs and spike PETHs onto pynapple via the bridge | todo | |
| P6 | Report pynapple's unsorted-timestamp and bin-drift bugs upstream; re-run bridge tests before each pin bump | todo | |

External-engine pinning steps, from the Kilosort4, Bombcell and UnitMatch reviews:

| # | Step | Status | Notes |
| --- | --- | --- | --- |
| K1 | ~~Separate~~ locked sorting env: CUDA torch from an explicit index, Kilosort at `0e07514`, hashed lock file | in progress | 2026-12-09: decided on one env, not a separate `ks4-sort` (the sorting set resolves inside the analysis set). `tools/setup_env.py` builds it in one command with torch 2.14.1 `+cu126`/`+cu130`/`+cpu` chosen per machine; `tools/install_ks4_torch.py` fixes an existing env. Still todo: hashed lock file (freezes the env per cohort) and a run on a GPU machine |
| K2 | Harden `run_ks4`: refuse CPU, full explicit settings, `fs`/`n_chan_bin` from `.meta`, refuse overwrite, write `ks_provenance.json` | in progress | 2026-12-09: device chosen explicitly by `select_device`. Decided against the review's "refuse CPU": CPU-only lab machines must work, so it falls back to the CPU with a warning giving the cause and fix; `require_gpu=True` / CLI `-gpu` refuses. Rest todo. Overlaps step 6 |
| K3 | KS4 regression test on a GPU machine (OSF snippet + lab NP2.0 4-shank snippet), tolerances 2.5% spikes / 5% units | todo | Lab snippet candidate: `example0` (62 s NP2013 4-shank, 2026-12-10) |
| K4 | Re-sort (or re-curate for over-splits) every session sorted with KS 4.1.5–4.1.7 | todo | |
| B1 | Pin `bombcell==0.89` by hash; add `psutil` to `requirements.txt` | in progress | 2026-12-09: version pin and `psutil` added; hash pin still needs a lock file (`install_requires` can't carry hashes) |
| B2 | Versioned `bombcell_params.yaml`; wrapper checks version, fails if raw extraction didn't run, reads labels by cluster ID, writes `bombcell_provenance.json` | in progress | 2026-12-10: labels read by cluster ID (`read_results`); `run_on_sorting` refuses to run without the `.ap.bin`. Still todo: params file, version check, checking the returned `extractRaw`, provenance |
| B3 | Bombcell regression test: exact labels on a fixture KS4 folder, plus synthetic edge cases | todo | Then evaluate a post-0.89 commit pin |
| U1 | Fix shank detection; re-run 4-shank matches | fix done (patch 002), re-runs todo | Earlier 4-shank matches used shank 0's drift everywhere |
| U2 | `VENDORED.md`; delete stray LSpaper `UnitMatchPy` | done | Written for the v3.7.0 snapshot (U3) instead of the old mixed one |
| U3 | Re-vendor from v3.7.0 as one snapshot with `patches/*.diff` | done | `falknerephys/vendor/unitmatch/`, `tools/vendor_unitmatch.py`; old `falknerephys/UnitMatchPy/` removed |
| U4 | Weights: download by SHA-256 and load with `weights_only=True`, or list them in `MANIFEST.in` | done | `vendor/unitmatch/weights.py`; both models pinned |
| U5 | UnitMatch tests: synthetic per-shank drift recovery, golden real-data test, DeepUnitMatch output test | partly done | `tests/test_unitmatch.py` has (a) and (c); golden real-data test (b) needs a lab fixture |

Done before the review (for context): `timeseries.py` added; `load_phy` rebuilt on `Clock`/`SpikeTrains`; old spike-binning helpers retired (commits `73e6cad`, `d8a7518`).

### Step 1 checklist (confirmed bugs)

- [x] OneBox voltage conversion 2× too large (`io/npx.py` `read_onebox_bin`): replaced by `io/spikeglx`, regression test `test_onebox_volts_not_doubled` (2026-12-09)
- [x] Bombcell "good" units selected by array position, not cluster ID (`bombcell.good_units`, used by `io.spikes.load_phy`): now read from `templates._bc_qMetrics.csv` by `phy_clusterID` (2026-12-10, `test_bombcell_results_by_cluster_id`)
- [x] `cluster_info.tsv` read by fixed column index; parse by header (`io.spikes.load_phy`): by name since 2026-12-10; Bombcell's `bc_unitType` column shifted Phy's columns (`test_load_phy_reads_cluster_info_by_column_name`)
- [ ] Decoder scores default to best fold (`selection='max'`); shuffled KFold on time series leaks (`modeling.run_reg_decoder`)
- [ ] UnitMatch glue: ~~strict `<` drops first unit~~ (fixed: `unitmatch.between_session_matches`); ~~output path mismatch with `run_ks4`~~ (fixed 2026-12-09: `io/recording` finds the sorting and raw files); waveform read/write path mismatch (`unitmatch.prep_raw_unitmatch`), to verify
- [x] UnitMatch always detects one shank (fixed by vendored patch 002): `get_probe_geometry` reads the column of ones that `paths_from_KS` prepends (`unitmatch.run_unitmatch`; tracked as U1)
- [x] IMRO probe maps assume NP2.0 4-shank (`io/npx.make_probe_from_imro`): replaced by `io/probe` (probeinterface), NP1 and NP2 4-shank tests (2026-12-09)
- [ ] Bayesian decoder: Poisson likelihood on z-scored rates; underflow without max-subtraction (`modeling.bayesian_decode`)
- [ ] CCG connectivity: 50 units hard-coded; view mutated in place (`modeling.functional_connectivity`)
- [ ] CLI: `-brainreg` without `-minsig` crashes; `-notrace False` is truthy (`cli.py`)
- [ ] `make_tiff_stack` swaps its arguments (`register.py`)

The review also lists unverified findings (in `spikesort`, `io/npx`, `io/whitematter`, `modeling`, `register`); verify each before fixing.

---

## Change log

- 2026-12-08: File created from the code at `d8a7518` and the SpikeInterface review's migration plan.
- 2026-12-08: Added the pynapple review's decision: `[pyn]` bridge in the target state, planned `bridge/pynapple.py` and `Epochs`, and migration steps P1–P6.
- 2026-12-08: Added the Kilosort4, Bombcell and UnitMatch pinning reviews: pinning and provenance rules in the target state, steps K1–K4, B1–B3, U1–U5, and the UnitMatch shank-detection bug in the step 1 checklist.
- 2026-12-09: Applied the dependency audit: pinned ranges in `requirements.txt`, Python 3.12 only, `si`/`analysis`/`gui` extras in `setup.py`; removed `matplotloom`, `morphapi`, `kilosort[gui]`; added `psutil`, `opencv-python-headless`, `brainglobe-atlasapi`.
- 2026-12-09: Split the Kilosort interface out of `spikesort.py` into `kilosort4.py` (`run_ks4`, `find_bins_no_ks`, `PROBE_MAP_DIR`), unchanged in behavior. `spikesort` keeps deprecated lazy aliases; `cli` and `io/npx` import `kilosort4` lazily; tkfilebrowser is imported only on the dialog paths. Step 2 now in progress.
- 2026-12-09: GPU handling for Kilosort4: `kilosort4.select_device` picks the CUDA GPU with the most free memory and checks the torch build has kernels for it; with no usable GPU it sorts on the CPU and warns with the reason and fix (`require_gpu=True` / CLI `-gpu` raises instead). Added `tools/install_ks4_torch.py` and `tests/test_kilosort4_device.py`. K1 and K2 in progress.
- 2026-12-09: One env for analysis and sorting (no separate `ks4-sort`). Added `tools/setup_env.py` (create/update from `environment.yml` with the per-machine torch build via pip constraint) and `tests/test_setup_env.py`; README and `environment.yml` point at it.
- 2026-12-09: Added `features/recording-format.md`, the draft spec for the on-disk recording layout import will accept: SpikeGLX output as-is, `.meta` as source of truth, only probe `.ap.bin` + `.ap.meta` required, `imec0` AP as reference clock, optional `recording.yaml`, DAQ/behavior/sorting as opt-in add-ons.
- 2026-12-09: Added `io/recording.py` (stdlib only): `read_meta`, `check_bin`, `find_sorting(s)`, `probe_files_for_sorting`, implementing the sorting-discovery rules of `features/recording-format.md`. `spikesort.prep_raw_unitmatch` and `unitmatch.load_sessions`/`match_sessions` now take a Phy folder or a recording root and find the `.ap.bin`/`.ap.meta` next to the Phy folder, instead of fixed `<fold>/<fold>_g0_t0.imec0.ap.bin` and `<fold>/kilosort4/` names (`ks_subdir` argument removed); `prep_raw_unitmatch` checks every session before extracting. Spec updated: sorted-only recordings, no CatGT/TPrime, no derived files in the recording folder. Added `tests/test_recording_io.py`.
- 2026-12-09: Added `io/sync.py`: imec SY-channel sync edge extraction (bit 6, chunked reads) and `save_sync_edges`/`load_sync_edges`. `kilosort4.run_ks4` now writes `sync_rising_samples.npy` into each Phy folder after sorting (warns, doesn't stop the batch, if it can't), so sorted-only recordings can still be aligned to DAQ signals. `kilosort4` now imports `io/sync` at top level. Added `tests/test_sync_io.py`. The planned sync module is started there (DAQ/NIDQ/OneBox edges and the pulse-matching fit still to do).
- 2026-12-09: `run_ks4` output renamed `<stem>.imec<N>_kilosort4/` (`kilosort4.ks4_out_dir`), keeping the probe index so two probes in one folder no longer overwrite each other's sorting. `find_bins_no_ks` now uses `kilosort4.is_sorted`, which maps each Phy folder back to its probe through `io/recording` (old names still count; crashed sorts don't). `io/recording` reads `params.py` `dat_path` as text, so backslash paths work. `kilosort4` now also imports `io/recording`. Added `tests/test_kilosort4_outputs.py`.
- 2026-12-09: Dropped SpikeInterface and neo (the `si` extra is gone); `probeinterface==0.5.0` is now core. Added `io/spikeglx.py` (own SpikeGLX reader: streams, channel groups, gains per SpikeGLX's readSGLX rules, not neo's) and `io/probe.py` (geometry and KS4 channel map via probeinterface). `io/sync.py` now handles every stream type and fits clocks (`fit_clock`, `align_stream`). `run_ks4` reads `fs`, `n_chan_bin` and the probe from each `.meta`, checked for every file before sorting; the channel-map dialog is gone. Removed `io/npx.py` (OneBox 2x gain and NP1 IMRO bugs). Steps 3 and 4 in progress; tests `test_spikeglx_io.py`, `sglx_fixtures.py`.
- 2026-12-09: Split up and removed `spikesort.py`. `bombcell.py`: `run_bombcell`, `compare_bombcell_manual`, `good_units` (the Bombcell lookup `load_phy` did inline). `unitmatch.py` gains `prep_raw_unitmatch`, `load_unitmatch`, `run_unitmatch`, `run_deepunitmatch`. `io/spikes.py`: `load_phy` (numpy + timeseries only; Bombcell imported only for `use_bombcell=True`), so loading spikes no longer imports vendored UnitMatch, joblib or matplotlib (tested). `trials.py`: `split_trials_from_daq`, unchanged. The deprecated `spikesort.run_ks4` aliases are gone; import from `kilosort4`.
- 2026-12-09: Replaced the PyQt5 `gui.py` with a browser GUI, `gui/` (FastAPI server, JSON API, static HTML+JS, subprocess job runner) started by `falknerephys -gui [folder]`. Tabs: Recording (streams, filtered traces by probe map, DAQ envelope) and Spike sorting (Kilosort4 as a background job with live log and cancel). New `rawview.py` for the views it serves. fastapi/uvicorn now core requirements (the `gui` extra is gone); PyQt5 removed. `cli` imports bombcell/unitmatch lazily now. Added `tests/test_gui.py`.
- 2026-12-10: Made the front end / back end split explicit and the GUI optional. fastapi and uvicorn moved from `requirements.txt` to the `gui` extra (`environment.yml` installs `.[gui]`), so `pip install falknerephys` is headless. `gui.missing_dependencies`; `falknerephys -gui` on a headless install exits with the install command. Added `tests/test_gui_split.py` (no library module imports `gui/` or a web package; the GUI uses public names only; the front end calls only `/api/`; core imports and `-gui` work with fastapi blocked). GUI API tests skip without fastapi.
- 2026-12-10: `example0` is now a 62 s real clip (NP2013 4-shank + OneBox, 1.4 GB, sync disabled), replacing the 44.5 GB recording. Added `tests/test_real_data.py` (discovery, gains and geometry from its `.meta`, raw views, GUI API), skipped where the clip isn't present (`$FALKNEREPHYS_EXAMPLE_DATA`).
- 2026-12-10: Curation ("Phy-lite") in the GUI. New `curation.py` (unit metrics, autocorrelogram, amplitude over time, template and raw waveforms). `io/spikes.py` gains Phy's label file I/O (`read_labels`, `write_labels` in Phy's `cluster_id<TAB>group` format, `labels_curated` from the header), `read_cluster_tsv`, `cluster_metadata`, `unwhiten`; `load_phy` now reads `cluster_info.tsv` by column name and, without one, takes unit metadata from the templates (was `None`). `bombcell.py` reads saved results by cluster ID without importing bombcell (`read_results`, `good_units` fixed, `explain_unit`), and `run_on_sorting` finds the raw data and refuses without it. GUI: Curation tab, `/api/curation`, `/api/curation/unit`, `POST /api/curation/labels`, `bombcell` job. Two step-1 bugs fixed. Tests `test_curation.py`; `test_real_data.py` no longer assumes the clip is unsorted.
- 2026-12-10: Analysis tab (proof of concept) in the GUI. New `analysis.py` (`sorting_units` by label set, `unit_rates`, `normalize_rates`, `embed_rates`), imports `timeseries` and lazily `curation`, `io/spikes`, `modeling`. `modeling.act_embed`: t-SNE honours `n_comp` (max 3) with a perplexity capped for short inputs, `random_state` argument, an error for unknown methods, and UMAP keeps its 0.5 layout on umap-learn >= 0.6. GUI: `/api/analysis/rates`, `/api/analysis/embed`. Tests `test_analysis.py`.
- 2026-12-11: Register tab in the GUI (brainreg + brainglobe views). `register.py`: heavy imports (brainrender, sklearn, opencv, networkx, matplotlib, joblib) moved inside functions; `register_brain` runs brainreg as an argument list with this interpreter and `check=True` (a failed brainreg used to pass silently); new `run_registration` (optional in-plane `downsample_stack` by 0.5 or 0.25 first, output `brainreg`/`brainreg_ds50`/`brainreg_ds25` via `registration_dir`, `falknerephys_register.json`), `stack_info`, `registration_info`, `registration_slice`, `intensity_range`, `export_scene_html`, `view_registration`. Segmentation untouched. `io/recording.find_histology`. GUI: `/api/register`, `/api/register/slice`, `/api/register/scene`; jobs `brainreg`, `scene_html`, `view_registration`. Tests `test_register.py`; registered `example0`'s stack at x0.25 and x0.5.
- 2026-12-11: New `probe_tracks.py`, the automatic shank segmentation rewrite (plan: `features/probe-segmentation.md`): a comb of N shanks from the probe's `.meta` (`io/probe.probe_layout`, new), RANSAC start, per-shank tracing from the deep end, curved shanks, tips at the signal's end or an insertion depth, shank order per probe, several probes; `probe_tracks.json` and `channel_locations.tsv` in the brainreg folder. `register.py`'s old segmentation is untouched (not yet removed); manual mode and the GUI come later. Tests `test_probe_tracks.py` and a real-data check on `example0`.
- 2026-12-11: Probe tracks finished: manual mode (`fit_manual`, clicks saved as 3D points in `probe_clicks.json`), probe counting (`detect_probes`), registration-folder functions for the GUI (`segment_clicks`, `slice_overlay`, `export_channel_tables`, `update_tracks`) and the Register tab's Probe tracks card (`/api/register/tracks|detect|clicks|manual|channels`, job `segment`). Removed `register.auto_segment_tracks`, `manual_segment_tracks`, `show_shank_tracks`; `register_probes` and the CLI `-brainreg` now take `.ap.meta` files and use `probe_tracks`; the 3D views draw saved tracks.
- 2026-12-11: Register tab layout (2D check | 3D view, Probe tracks below with Automatic/Manual tabs). `register.export_scene_html` writes the k3d snapshot itself (side-on camera, no grid, dark background) and the 3D scene draws channel locations with the tracks.
