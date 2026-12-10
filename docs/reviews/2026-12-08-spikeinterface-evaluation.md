# SpikeInterface vs. In-House: Evaluation for the Falkner Lab Ephys Platform

Review date: 2026-12-08. Living copy: the Claude Doc this file was exported from. This file is a snapshot for repo context; line numbers refer to the code as it stood on that date.

## Update 2026-12-09: SpikeInterface and neo dropped

After the recording format spec (`docs/features/recording-format.md`) was written, the pinned SI adapter planned below (migration step 3) no longer paid for itself, so SI and neo were removed from the requirements:

- **File discovery, `.meta` parsing and validation are lab-owned** (`io/recording.py`), following the spec. Neo's model conflicts with it: its own folder scan, gates and triggers as segments, no notion of a sorted-only probe, and start times from `firstSample` with no sync.
- **Gains are lab-owned** (`io/spikeglx.py`), following SpikeGLX's own `readSGLX.py`. Reading neo 0.14.6 for this showed it maps NP1 gains by file column (wrong when only some channels are saved) and hard-codes 512/32768 instead of `imMaxInt`/`niMaxInt`.
- **Probe geometry comes from `probeinterface` alone** (pinned `0.5.0`, core requirement, `io/probe.py`), as the table below already allowed.
- **Sync is lab-owned** (`io/sync.py`), as planned.
- SI stays out of `requirements.txt`. If its inspection tools (`phase_shift`, bad-channel detection, DREDge) or hybrid ground truth (step 8) are wanted, use it in a separate env, or add an optional `bridge/spikeinterface.py` that builds recordings from `io/spikeglx` streams with `read_binary`. It never feeds KS4.

The rest of this review stands as written.

## Recommendation

**Do not make SpikeInterface the foundation of the lab platform. Keep FalknerEphys as the foundation, and use SI at most as a pinned I/O layer behind a thin lab interface.** The lab's own value sits in four places SI does not cover: multi-stream time alignment, histology registration, cross-day tracking and decoding. In the parts SI does cover, its analysis numbers diverge from the references the lab trusts: Bombcell, IBL and Allen.

**Decision (2026-12-08): KS4's own preprocessing (filtering, CAR, whitening, drift correction) is the source of truth.** SI preprocessing is used for inspection only, never as KS4 input.

This review read the code of both libraries, with four parallel reviewers plus spot checks of the main findings. The SI code is commit `c737710` (v0.107 dev, 8 Dec 2026).

- **FalknerEphys is about half glue code and half asset.** `spikesort.py` and `io/npx.py` duplicate SI less robustly. The bugs include a 2× OneBox voltage error, Bombcell unit IDs selected by position, and Phy metadata read by column index. `timeseries.py`, `register.py` and `modeling.py` are unique to the lab. `modeling.py` has decoder-scoring bugs to fix before anything is published from it.
- **SI's useful core is narrow:** readers via neo and probeinterface, lazy IBL-style preprocessing, DREDge motion estimation, and SortingAnalyzer caching. That is roughly a quarter of its 150,000 lines.
- **SI's coupling risk is real but manageable if contained.** Breaking changes land almost every minor release, neo and probeinterface are pulled from unpinned git main, and 2–3 people maintain both SI core and the neo SpikeGLX reader. Pin it, and confine imports to one adapter module.
- **Distrust these SI parts specifically:** `bombcell_label_units`, `sliding_rp_violation`, `amplitude_cutoff`, `export_to_phy` (index bug) and UnitRefine (arbitrary code from downloaded models). Also distrust the KS4 wrapper, which re-implements KS4's orchestration instead of calling `run_kilosort`.
- **Worth reimplementing in-house** (small, auditable maths, about 2 weeks in total): quality metrics matched to Bombcell, and sync and drift fitting. **Not worth reimplementing:** KS4 and its preprocessing, DREDge, Bombcell's decision tree, UnitMatch.

## FalknerEphys today

FalknerEphys has about 3,700 lines of the lab's own code, plus 9,000 vendored lines of UnitMatchPy. Most of the spike-sorting half is thin glue around Kilosort4 (KS4), Bombcell and UnitMatch, and it reimplements, less robustly, what SpikeInterface (SI) already does. The analysis half is the valuable part: `timeseries.py` (alignment), `register.py` (alignment of probe tracks to the Allen Common Coordinate Framework, CCF) and `modeling.py`. Nothing in SI replaces those three.

### What each part covers

| Module | Lines | What it does | Overlap with SI |
| --- | --- | --- | --- |
| `spikesort.py` | 574 | `run_ks4` wrapper (only `n_chan_bin=385`, `batch_size`, `nblocks=5`, `do_CAR`; everything else is KS4 defaults), Bombcell call, `load_phy`, UnitMatch glue, DAQ trial splitting | High: `run_sorter('kilosort4')`, `read_phy`/`read_kilosort` |
| `io/npx.py` | 119 | OneBox analog reader, `.meta` lookup, probe map from IMRO | High: `read_spikeglx`, `probeinterface.read_imro` |
| `timeseries.py` | 533 | `Clock` (sample to seconds, drift fit from sync), `TimeSeries`, `SpikeTrains`, `align()` across streams | None. SI has per-recording time vectors only |
| `modeling.py` | 635 | Decoders, GLM relative contribution, Bayesian position decoder, Granger, CCG connectivity, mutual information | None |
| `register.py` | 432 | brainreg on light-sheet histology, shank tracing, channel to CCF mapping | None |
| `UnitMatchPy/` (vendored) | ~9,000 + 21.7 MB weights | Cross-session unit matching | None. SI has no cross-day tracking |

No preprocessing happens in-house. Filtering, common average referencing (CAR), whitening and drift correction all happen inside KS4. Nothing detects bad channels, reads the imec sync channel, or uses `imSampRate` from the `.meta`: KS4 runs at its 30 kHz default.

### Correctness problems found

The first four were confirmed by reading the code; the rest come from the reviewer pass, with line numbers.

- **OneBox voltage conversion is 2× too large for a symmetric range.** `npx.py:27-29` uses `(max_v - min_v) / max_int`, while SpikeGLX defines V = i × AiRangeMax / MaxInt. It also parses one sample at a time in a Python loop over the whole file read into memory.
- **Bombcell "good" units are selected by array position, not cluster ID.** `spikesort.py:152` takes `np.where(unit_type_string == 'GOOD')[0]`. That is only correct while cluster IDs are contiguous `0..N-1`, so it breaks after any Phy merge or split.
- **Unit metadata comes from fixed `cluster_info.tsv` column indices** (`spikesort.py:175-178`: 1, 5, 6, 10). Phy builds those columns from whatever `cluster_*.tsv` files exist, so adding a Bombcell or custom label column silently shifts depth and shank.
- **Decoder scores report the best test fold by default.** `modeling.py:205-213` uses `selection='max'`, which is an optimistic bias. `shuffle=True` KFold on autocorrelated time series also leaks between folds (`modeling.py:141-148`).
- **UnitMatch glue:** a strict `<` drops matches to session 2's first unit (`spikesort.py:394`, `534`). Its output path differs from the one `run_ks4` writes (`<stem>_kilosort4/` vs `<fold>/kilosort4`), so `-kilosort` then `-unitmatch` does not chain. Waveforms are written to `TMP/processed_waveforms` but read from `processed_waveforms` (`415` vs `446`).
- **IMRO probe maps assume the NP2.0 4-shank layout** (`npx.py:89-95`). An NP1 IMRO is silently mis-mapped, with bank read as shank.
- **Bayesian decoder:** a Poisson likelihood on z-scored rates, and `exp(sum(log))` without max-subtraction, which underflows to an argmax of 0 (`modeling.py:366-440`).
- **CCG connectivity:** 50 units are hard-coded and a view is mutated in place (`modeling.py:469-479`).
- **CLI and registration:** `-brainreg` without `-minsig` crashes (`cli.py:16`). `make_tiff_stack` swaps its arguments (`register.py:28-30`).

Other findings from the reviewer pass, not yet verified:

- `spikesort.py:32`: `np.loadtxt(path, delimiter='\n')` with float dtype fails on a `.txt` list of bin paths.
- `spikesort.py:72`: output dir `name.split('.')[0]` collides for imec0/imec1 bins in the same folder.
- `spikesort.py:77-78`: `run_kilosort` return unpacking and the extra `save_to_phy` call depend on the (unpinned) KS4 version.
- `spikesort.py:568-571`: `split_trials_from_daq(do_split=True)` has a shape mismatch and skips the last trial.
- `npx.py:34-36`: the 6-byte frame is hard-coded, so `num_chans` other than 3 is silently wrong.
- `npx.py:15, 117`: `.meta` parsed with `np.loadtxt(delimiter='=')`; `firstSample` ignored.
- `whitematter.py:45`: `int(out_len_s * fs)` fails with the default `out_len_s=None`.
- `modeling.py:51, 71`: `run_rc_glm` uses a shuffled split, ignores `cv`, and `1 - r2_part/r2_full` is meaningless when `r2_full <= 0`.
- `modeling.py:116`: `'acc'` metric hard-codes 4 classes. `modeling.py:258`: uses `num_perm` instead of `num_shufs`. `modeling.py:352`: `simulate_decomp` unpacks 4 values from a 2-value return.
- `modeling.py:533`: Gaussian kernel hollow placed at array center, not `idx`.
- `modeling.py:574, 592, 618`: `mutual_info_change` double-digitizes; max values fall outside histogram bins.
- `register.py:95`: `subprocess.run(str)` without shell only works on Windows. `register.py:125, 160, 187-207`: 4 shanks hard-coded. `register.py:232, 217, 239`: `show_bounds`/`show_lines` read keys never saved.
- `cli.py:50`: `-notrace False` is still truthy.

### Strengths worth keeping

- **`timeseries.py` is the asset.** It depends on numpy only and is covered by 24 of the 30 tests. Its conventions are explicit: half-open windows, seconds everywhere, bin-mean downsampling, and a drift-fitting `Clock.from_sync`. The closest outside equivalent is [pynapple](https://github.com/pynapple-org/pynapple), which has no drift-fitting clock.
- **Registration and modeling are lab-specific science.** They need fixes, not replacement.

### Dependency and packaging state

- **24 unpinned requirements.** Importing `spikesort` (even just for `load_phy`) pulls in kilosort, torch and UnitMatchPy at module level (`spikesort.py:6-17`).
- **Unused or missing dependencies.** `matplotloom` and `morphapi` are never imported. `opencv` and `brainglobe_atlasapi` are imported but not listed.
- **The DeepUnitMatch weights are not in `MANIFEST.in`.** A non-editable install probably breaks the default `use_dum=True` path.

## How SpikeInterface is built

SI's recording layer is a clean, lazy design that you can use on its own. Above that layer the package is not cleanly layered. Core and extractors import analysis modules, every object carries its whole provenance chain, and breaking changes land in nearly every minor release.

```
SpikeInterface layers import each other in both directions

+--------------------------------------------------------------------+
| Analysis: postprocessing, metrics, curation, exporters, widgets    |<--+
|  Optional extras: scikit-learn, numba, pandas, networkx, matplotlib|   |
|  curation adds skops + huggingface_hub; widgets add figpack        |   |
+--------------------------------------------------------------------+   |
          | builds on                                                    | Upward imports:
+--------------------------------------------------------------------+   | core registry names
| Processing: preprocessing, sortingcomponents, sorters              |   | postprocessing and
|  Optional extras: scipy, numba, hdbscan, torch, cuda-python        |   | metrics; read_phy
|  KS4 wrapper calls Kilosort4 internals; others run in Docker       |   | imports
+--------------------------------------------------------------------+   | postprocessing
          | builds on                                                    |
+--------------------------------------------------------------------+   |
| Core + extractors: recordings, executor, SortingAnalyzer           |---+
|  Required: numpy, zarr 3, pydantic, threadpoolctl, tqdm, packaging |
|  neo and probeinterface installed from git main, no commit pinned  |
+--------------------------------------------------------------------+
```

- **Lazy recording chain.** Each preprocessing step is a new `BaseRecording` wrapping its parent. `get_traces` recurses down 3–8 wrapper objects to the neo reader, applying each step on the fly (`preprocessing/basepreprocessor.py:21-30`). Nothing is written to disk until `save()`.
- **Provenance is the constructor kwargs.** `to_dict()` records class path, kwargs and SI version only (`core/base.py:476-605`). It records no neo or probeinterface version, git hash or data checksum. A version check exists (`base.py:964`) but is never called.
- **The parallel executor re-instantiates the whole chain in every worker** via pickle → `to_dict` → `from_dict` (`core/job_tools.py:561-670`), re-parsing the SpikeGLX folder each time. User-set properties such as brain area are dropped across that boundary (`base.py:584`). Calling `multiprocessing.set_start_method(force=True)` (`job_tools.py:552`) changes the start method for the host process globally.
- **The SortingAnalyzer is the analysis hub,** 5,700 lines across two files. Its extension registry is a global list, and core's built-in map names the `postprocessing` and `metrics` modules (`core/sortinganalyzer.py:3787-3809`). It cannot be separated from sparsity, templates and the node pipeline.
- **Two required dependencies are barely used by core.** `zarr>=3` is imported in the base class of every recording only for a type alias (`core/time_series.py:7, 19`); its real use is the zarr save backend. `pydantic` is used only by the curation schema and the DARTsort wrapper.
- **SpikeGLX reading belongs to neo,** maintained by the same 2–3 core developers. Gates and triggers become separate segments, which KS4 refuses. `t_start` comes from each stream's own `firstSample`, with no sync-edge alignment between imec and NIDQ, so TPrime (or your `Clock`) is still needed.
- **`run_sorter('kilosort4', read_spikeglx(...))` copies the whole AP `.bin`** to `recording.dat`. No neo extractor declares itself binary-compatible.

### Bugs in core worth knowing

| Finding | Where | Impact |
| --- | --- | --- |
| `get_probes() == 1` compares a list to an int and is always False | `core/sparsity.py:840` | Multi-probe sparsity path for every recording; overlapping-probe shifting is wrong (hard-coded 300 µm) |
| `shift_times`/`set_times` on a preprocessed recording write to the child, but times are read from the parent | `preprocessing/basepreprocessor.py:41-59`, `core/time_series.py:248-300` | Time shifts are silently lost, or mutate the parent's array (about 75% confidence) |
| `astype` on save wraps without warning | `core/time_series_tools.py:152, 217, 741` | Float data saved as int16 can overflow silently |
| Old provenance JSONs have `load_sync_channel` stripped | `extractors/neoextractors/spikeglx.py:112-118` | A reload silently loses the sync channel |
| Pickle and arbitrary class paths are loaded from analyzer folders | `core/loading.py:91`, `core/base.py:955` | Opening a shared analyzer folder can execute code |

### Size, tests and maintenance

| Measure | Value |
| --- | --- |
| Python lines, all subpackages | about 150,000 (core 40k, sortingcomponents 19k, extractors 15k, preprocessing 15k) |
| Required dependencies | 8, two from unpinned git main |
| Deprecation mentions in source | 87 in 34 files; 26 still promise removal "in 0.106.0" |
| Release cadence | 0.103 Jul 2025, 0.104 Mar 2026, 0.105 Sep 2026, 0.106 Nov 2026 |
| Recent breaking changes | `return_scaled` → `return_in_uV`, `qualitymetrics` → `metrics`, probe rework, zarr v3 |
| CI | Linux, Windows and macOS on Python 3.11 and 3.14; per-PR tests only of changed modules; weekly KS4 version matrix; cross-version load tests |
| SpikeGLX test data in SI | one NP1.0 dataset plus one OneBox dataset; no NP2.0 4-shank or multi-gate case |
| Core team | 3 current core developers, 4 further maintainers; realistic bus factor 2–3 |

## Pros and cons of depending on SpikeInterface

As an I/O layer behind a pinned version and a thin lab wrapper, SI saves real work. As the foundation the lab's platform is built on, it costs more than it gives. The parts of the platform that are specific to this lab (alignment, registration, cross-day tracking, modeling) are not in SI at all, and its analysis layer disagrees with the tools the lab already trusts.

### What SI gives you

| Benefit | Why it matters here |
| --- | --- |
| Correct SpikeGLX readers via neo, for NP1.0, NP2.0, OneBox and NIDQ, with per-channel gains from the IMRO | Fixes the 2× OneBox voltage error and the NP1 IMRO mis-mapping in `io/npx.py` without lab code |
| `probeinterface` geometry for every NP probe type | Replaces `make_probe_from_imro`. Small, focused, same maintainers |
| Lazy, chunked preprocessing: `phase_shift`, per-shank CMR, IBL bad-channel detection and interpolation, destriping | `phase_shift` is something KS4 does not do; the rest lets you inspect exactly what KS4 is fed |
| DREDge motion estimation, including from LFP | An independent check of KS4's drift (`read_kilosort4_motion`), at sub-second resolution |
| SortingAnalyzer caching of templates, noise, correlograms and spike locations | One object for QC figures, instead of ad hoc waveform extraction |
| Hybrid ground-truth generation | Lets you measure how KS4 plus Bombcell perform on your own probes and noise |
| CI on three operating systems, a weekly KS4 version matrix, cross-version load tests, MIT license | Better engineering hygiene than most lab code |

### What it costs

| Cost | Evidence |
| --- | --- |
| Breaking API changes nearly every minor release | Four releases from Jul 2025 to Nov 2026, each with renames or removals. 26 deprecation messages already overdue for removal |
| Unreproducible dependency graph | `neo` and `probeinterface` are installed from git main with no commit. Provenance JSON records neither version |
| Its analysis numbers disagree with the tools the lab already uses | `sliding_rp_violation` is no longer the IBL formula. `amplitude_cutoff` is not Allen's estimator. `bombcell_label_units` uses different thresholds and NaN rules from Bombcell 0.89 |
| The KS4 wrapper is a second implementation of KS4's orchestration | It calls KS4 internals instead of `run_kilosort`, with version branches. It copies the AP `.bin` and does not guard against double drift correction |
| Security of shared folders | Analyzer folders load pickles and import arbitrary class paths. UnitRefine trusts every type in downloaded models |
| Footprint | About 150,000 lines and 8 required dependencies, of which this lab would use perhaps a quarter |
| Bus factor | 2–3 people maintain both SI core and the neo SpikeGLX reader |
| Gaps where the lab's work actually is | No behavior/DAQ alignment, no cross-day unit matching, no histology registration, no decoding |

### Is the rest of SI bloat?

Mostly yes, for this lab. Sorting itself is solved by KS4. SI adds orchestration, quality control and alternatives around it. Of the alternatives, about 20 sorter wrappers are dead or irrelevant to Neuropixels, the internal sorters are research pipelines, and the benchmark module is for sorter developers. What remains useful is a narrow band: readers, the IBL-style preprocessing chain, DREDge, and analyzer caching. Because extras are optional, unused modules cost install size and API churn rather than runtime coupling. The exception is that `read_phy` and the analyzer registry pull in `postprocessing`.

## Module-by-module review of SpikeInterface

SI 0.107 has about 150,000 lines across 13 subpackages. For a lab running Neuropixels, SpikeGLX and KS4, roughly a quarter of it does real work. That quarter is the lazy recording core, the Neuropixels/IBL preprocessing chain, DREDge motion estimation, and the SortingAnalyzer caching. The rest is wrappers for dead sorters, benchmark tooling, and metric re-derivations that disagree with the tools you already run.

The review was read-only, against commit `c737710` (8 Dec 2026). Paths are relative to `src/spikeinterface/`. Trust is High (faithful to the published method, simple), Medium (correct in the main but with deviations or silent defaults), or Low (do not use for decisions).

### Preprocessing and motion

| Component | Origin | Trust | Verdict for this lab |
| --- | --- | --- | --- |
| `phase_shift` (ADC multiplexing) | IBL / SpikeGLX demux | High | KS4 does not do this. Inspection only, per the KS4 decision. |
| `bandpass_filter` / `highpass_filter` | scipy Butterworth, SOS, `sosfiltfilt` | High | Default order 5, zero-phase (effective order 10), margin 5 cutoff periods. No clipping on the int cast. |
| `common_reference` | Median CMR, global/local | High | On NP2.0 4-shank, pass `groups` by shank. The group branch truncates instead of rounding (`common_reference.py:322`). |
| `detect_bad_channels` | IBL `detect_bad_channels` port | Medium | Use per shank only. It does not split shanks before the 11-channel median filter, its edge handling differs from IBL, and its PSD threshold is AP-band only. |
| `highpass_spatial_filter` | IBL `kfilt` destriping | Medium | Usable on default maps. The AGC epsilons are applied in the original channel order after depth sorting (`highpass_spatial_filter.py:210, 228`): wrong for custom IMRO orderings. |
| `interpolate_bad_channels` | IBL kernel weights (not true kriging) | High | Fine. |
| `whiten` | ZCA, KS-like | Medium | Prefer KS4's own whitening. Covariance comes from random chunks with `seed=None`, so it is not reproducible by default. |
| `correct_lsb`, `deepinterpolation`, `zero_channel_pad` | Misc | n/a | Not needed for SpikeGLX. |
| `silence_periods`, `remove_artifacts` | Generic | Medium | Use for opto or stim artifacts. |
| `dredge_ap` / `dredge_lfp` | Copy of upstream DREDge (Windolf, Boussard, Varol) | Medium-high | Use as a cross-check of KS4 drift (`read_kilosort4_motion`). LFP-based registration gives sub-second motion KS4 lacks. **Do not reimplement.** |
| `iterative_template`, `decentralized`, `medicine` | KS2.5 datashift port, pre-DREDge method, external wrapper | Medium | Superseded. Skip. |
| `interpolate_motion` | KS-style kriging | Medium | Fine, but `remove_channels` permanently drops any channel that ever leaves the probe extent. |

### Sorters

- **The KS4 wrapper (Medium trust) does not call `run_kilosort`.** It re-sequences KS4 internals itself (`set_files`, `compute_preprocessing`, `compute_drift_correction`, ...; `sorters/external/kilosort4.py:156, 345-441`), with version branches for 4.0.16 to 4.1.x. It can silently diverge from the KS4 you validated.
- **Nothing guards against double drift correction.** `do_correction=True` is the default (`kilosort4.py:29`), and nothing checks whether the input was already motion-corrected by SI.
- **`skip_kilosort_preprocessing=True` sets the whitening matrix to identity.** KS4's detection thresholds then sit in the wrong units, unless you pass unit-variance whitened data.
- **Containers pip-install SI at run time from unpinned image tags.** That is a reproducibility hole.
- **About 20 external sorters are wrapped. Only KS4 matters here.** Dead or superseded upstream: klusta, yass, ironclust, hdsort, combinato, mountainsort4, pykilosort, KS1 to KS3, SpykingCircus 1 and Tridesclous 1. Waveclus targets tetrodes. HerdingSpikes and MountainSort5 are low-activity.
- **The internal sorters (SpykingCircus2, Tridesclous2, Lupin) are research pipelines (Low-medium trust).** SC2 interpolates motion on whitened traces, and TDC2's whitening is unseeded. Use them only as a second opinion.

### Postprocessing, metrics and curation

| Component | What SI computes | Trust | Verdict |
| --- | --- | --- | --- |
| SortingAnalyzer core extensions (`random_spikes`, `templates`, `noise_levels`) | Cached templates, MAD noise with a forced seed | High | The most useful part of the package. |
| `isi_violations` | Hill 2011 / Allen rate ratio, default 1.5 ms | High (as a port) | Reimplement. It is a rate ratio that can exceed 1, not a contamination fraction. Bombcell uses 2 ms. |
| `rp_contamination` | Llobet 2022 | High | Keep, or reimplement in 15 lines. |
| `sliding_rp_violation` | IBL slidingRP, modified | Medium | **Does not match IBL or Bombcell.** The expected-violation formula was changed (`metrics/quality/misc_metrics.py:1809-1825`). |
| `amplitude_cutoff` | "Adapted from" Allen | Low-medium | Different estimator from Allen's. It smooths an integer histogram, returns NaN below 500 spikes, and differs from Bombcell's Gaussian fit. |
| `presence_ratio` | 60 s bins | High / Medium | With `periods`, the gaps become zero bins and deflate the ratio. |
| `snr` | Template peak / MAD | High | Not Bombcell's raw-baseline SNR. |
| `drift` | Median position per 60 s bin | Medium | NaN below about 1.7 Hz. Depends on `spike_locations`, whose default centre-of-mass compresses drift. |
| Isolation distance, L-ratio, d′, nearest neighbour | Schmitzer-Torbert / Hill / Chung | Medium | Formulas are right. They run on SI's own subsampled PCA (not KS4 `pc_features`), and spikes outside a neighbour's sparsity are padded with zeros (`postprocessing/principal_component.py:292`), which inflates isolation. |
| Template metrics | Bombcell-style re-derivation | Medium | Peak threshold 0.3 vs Bombcell's 0.2. |
| `bombcell_label_units` | Port of the decision tree only, on SI's metrics | Low | **Will not reproduce your Bombcell labels.** Thresholds differ (30 vs 40 µV min amplitude, 0.5 vs 0.3 baseline flatness). Missing metrics are silently dropped, and NaN passes the MUA stage. Keep the real `bombcell` package. |
| `compare_two_sorters` / multi-comparison | Spike-time agreement plus Hungarian assignment | High | Same recording only. Useless for cross-day tracking. |
| `compare_templates` | Cosine/L1 template similarity | Low | No drift model. Ignores its `unit_ids` subsets. UnitMatch is far better. |
| Auto-merge presets | Lussac/Llobet CCG, SLAy | Medium | Candidate lists only. KS4 already merges. |
| UnitRefine / model-based curation | sklearn models from HuggingFace via skops | Low | **Avoid.** `unitrefine_curation.py:59, 81` hard-codes `trust_model=True`, which trusts every type in the file (`model_based_curation.py:471-473`). That makes a HuggingFace download equivalent to unpickling arbitrary code. The model revision is not pinned. |
| Curation schema (pydantic) | Labels, merges, splits | High | Worth adopting as the lab's interchange format. |
| `export_to_phy` | SI-derived Phy folder | Low | **Not needed: KS4 already writes Phy.** It is also buggy: after dropping empty units, `spike_templates.npy` keeps the original unit indices (`exporters/to_phy.py:110-119, 177-182`). |
| Widgets (matplotlib) | Unit summary, drift, correlograms | Medium | Handy for QC. The figpack/sortingview web backends are bloat. |
| `generation` (hybrid, drifting) | Template injection into real noise | Medium | Worth having: hybrid ground truth on your own NP noise to validate KS4 plus Bombcell. |
| `benchmark` | Sorter-developer studies | n/a | Bloat for a lab. |

## What to own, adopt or keep external

Own the small, well-specified mathematics where SI's version deviates from the reference or hides defaults: quality metrics and sync. Adopt SI only for readers and probe geometry. Keep the large algorithmic engines (KS4 including its preprocessing, DREDge, Bombcell, UnitMatch) external, and call them directly.

The effort figures are approximate. Each is one developer's days, including a test against the reference implementation.

| Component | Decision | Reference to test against | Effort |
| --- | --- | --- | --- |
| SpikeGLX `.meta` parsing, memmap reader, gains (NP1, NP2, OneBox, NIDQ) | **Adopt** SI/neo `read_spikeglx` pinned to a commit, or own about 200 lines based on SpikeGLX's `readSGLX.py`. Either way, add a gain test per probe type | SpikeGLX `DemoReadSGLXData` / `readSGLX.py` | 1–2 days (adopt plus test) or 3–4 (own) |
| Probe geometry from IMRO | **Adopt** `probeinterface` alone. It works without SI | `probeinterface.read_spikeglx` | 0.5 day |
| Imec/NIDQ/camera sync: TTL edge extraction, pulse matching, piecewise drift fit | **Own**. Extend `Clock.from_sync`; neither SI nor neo aligns streams | TPrime output on the same recording | 3–5 days |
| `phase_shift`, per-shank median CMR, Butterworth `sosfiltfilt` | **Leave to KS4.** KS4 does its own filtering and CAR. It skips the ADC phase shift, which is a known small cost | IBL `ibldsp.voltage` (`fshift`, `destripe`) | 0 |
| Bad-channel detection and interpolation | **Optional QC.** Run IBL's detector per shank only to fill KS4's `bad_channels` list | `ibldsp.voltage.detect_bad_channels` | 0.5 day |
| Destriping (`kfilt`) | Use IBL's `ibldsp` directly if wanted, not SI's port | `ibldsp.voltage.kfilt` | 0.5 day |
| Whitening | **Leave to KS4.** No reason to own a second one | n/a | 0 |
| Drift estimation | **Keep external**: KS4 for sorting, DREDge (`dredge` package or SI) as a cross-check | DREDge paper code | 1 day to wire up |
| Spike sorting | **Keep external**: call `kilosort.run_kilosort` directly with pinned version and full settings logged | KS4 | 1 day (fix `run_ks4`) |
| Unit labels | **Keep the real `bombcell` package** as the single source of truth | Bombcell 0.89 | 0 |
| Summary metrics for papers: Hill ISI contamination, Llobet contamination, presence ratio, SNR, amplitude cutoff, firing range | **Own**, about 10–30 lines each, matched to Bombcell's definitions so numbers agree | Bombcell `quality_metrics.py`, Llobet 2022, Hill 2011 | 3–4 days |
| Isolation distance, L-ratio, d′ | **Own** on KS4 `pc_features` if you need them at all | Schmitzer-Torbert 2005 | 1–2 days |
| Template, waveform and correlogram cache | **Own a minimal one** (templates from KS4 output plus raw memmap, CCGs) or adopt SortingAnalyzer read-only | KS4 `templates.npy`, Phy | 3–5 days |
| Cross-day unit tracking | **Keep UnitMatch** (vendored), fix the glue bugs | UnitMatch | 2 days |
| Hybrid ground-truth validation | **Borrow** SI's `generation` in a separate validation environment, not the production one | SI hybrid tools | 2 days, one-off |

Do not reimplement: KS4, DREDge, UnitMatch's probabilistic model, Bombcell's decision tree, or any template-matching or clustering engine. These are research-grade algorithms with their own validation papers; a lab rewrite would be less trustworthy than the original.

## Proposed platform and migration path

The platform keeps `timeseries.py` as its core and confines SpikeInterface to one adapter module. External tools (KS4, Bombcell, UnitMatch, DREDge) are called directly at pinned versions. If SI churns or stalls, only the adapter changes.

```
Every stream converges on the lab-owned timeseries layer
[lab] = lab-owned, [SI] = SpikeInterface pinned, [ext] = external tool pinned, (raw) = raw data

(raw) SpikeGLX AP/LF .bin + .meta          (raw) NIDQ / OneBox / camera / SLEAP
        |                                          |
[SI]  io adapter (the only SI import)  ---->  [lab] sync: imec + NIDQ TTL edges,
      pinned read_spikeglx + probeinterface         pulse matching, drift fit
        |                                          |
[ext] Kilosort4 preprocessing                      |
      filter, CAR, whitening, drift; logged        |
        |                                          |
[ext] Kilosort4 sorting, called directly           |
      run_kilosort, pinned; DREDge drift check     |
        |                                          |
[ext] Bombcell + UnitMatch                         |
      unit labels; cross-day unit IDs              |
        |                                          |
        v                                          v
[lab] timeseries: Clock, SpikeTrains, TimeSeries, align()
      the platform's core: every stream in seconds on one clock
        |                     |                      |
[lab] modeling          [lab] register          [lab] web GUI
      decoders, GLMs, MI      brainreg, CCF          calls the Python API only
```

Raw data is read through a pinned SI adapter, preprocessed and sorted by KS4, and curated by external tools, and every stream lands on the shared `Clock` before analysis.

### Migration steps

1. **Fix the confirmed bugs first** (about 1 week). The OneBox gain, Bombcell unit-ID selection, header-based `cluster_info.tsv` parsing, decoder `selection='mean'` with blocked CV, the UnitMatch path and index bugs, and the CLI crashes. Add a regression test for each.
2. **Decouple imports** (1–2 days). Move kilosort, torch and UnitMatchPy imports inside the functions that need them, so `load_phy` and `timeseries` install without the sorting stack. Split `requirements.txt` into extras: `sort`, `register`, `gui`.
3. **Add the SI adapter** (2–3 days). Create `falknerephys/io/spikeglx.py` as the only file that imports `spikeinterface` or `neo`. Pin `spikeinterface`, `neo` and `probeinterface` to exact versions, and record their versions in a run manifest. Add a gain and geometry test per probe type against SpikeGLX's own reader.
4. **Build sync as a lab module** (3–5 days). Extract TTL edges from the imec sync channel, NIDQ and camera. Match the pulses, fit `Clock` piecewise, and validate against TPrime.
5. **Leave preprocessing to KS4** (1 day). Run KS4 on the raw SpikeGLX `.bin` with its own filtering, CAR, whitening and drift correction, and log every KS4 setting with the output. Use SI's `phase_shift` and per-shank bad-channel detection only as inspection tools, not as KS4 inputs. KS4 does not correct the Neuropixels ADC sample offsets; that is a small, known cost of this choice.
6. **Rewrite `run_ks4` to call `run_kilosort` directly** with `fs` from `imSampRate`, a per-probe output folder, and the KS4 version recorded. Use DREDge on the LF band as a drift cross-check where drift matters.
7. **Own the summary metrics** (3–4 days), matched to Bombcell's definitions so reported numbers agree with labels. Keep Bombcell itself as the labeler.
8. **Validate once with hybrid ground truth** (2 days). In a separate environment, inject known templates into your own Neuropixels noise with SI's `generation` module, and measure the KS4 plus Bombcell pipeline.

Re-evaluate at each SI minor release, by running the adapter tests against the new version before bumping the pin. If SI's analysis layer converges with Bombcell and IBL, adopting the SortingAnalyzer becomes a reasonable next step.

## Sources

- [SpikeInterface](https://github.com/SpikeInterface/spikeinterface), commit `c737710`, cloned 8 Dec 2026; `pyproject.toml`, `doc/releases/`, `.github/workflows/`
- [python-neo](https://github.com/NeuralEnsemble/python-neo) `rawio/spikeglxrawio.py` (0.14.5, installed locally)
- [Bombcell](https://github.com/Julie-Fabre/bombcell) 0.89, installed in the FalknerEphys environment
- FalknerEphys at the state of 2026-12-08
