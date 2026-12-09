# Bombcell: Evaluation and Pinning Plan

Review date: 2026-12-08. Living copy: the Claude Doc this file was exported from. This file is a snapshot for repo context; line numbers refer to the installed Bombcell 0.89 package (PyPI) unless marked HEAD (git `main`, `753559e`, 2026-10-19). Companion reviews: [`2026-12-08-kilosort4-pinning.md`](2026-12-08-kilosort4-pinning.md), [`2026-12-08-unitmatch-pinning.md`](2026-12-08-unitmatch-pinning.md).

## Recommendation

**Keep Bombcell, but pin it hard, freeze every parameter in a lab file, and wrap it so it fails loudly.** The metrics are standard and mostly well implemented. The risks are in how it is packaged and how it fails:

- **The version number alone doesn't identify the code.** PyPI 0.89, the version installed in the lab env, has no git tag. Its code matches commits `2f549c1` / `4f59870`. PyPI is now at 0.94, ahead of git `main` (0.93).
- **Labels change between versions.** After 0.89 the default refractory-violation method changed from Hill to `ibl_sliding`, with a 1–10 ms refractory sweep. Expect GOOD↔MUA changes on upgrade.
- **Several failure modes are silent.** In 0.89:
  - **NaN metrics never demote a unit to MUA.** A metric that couldn't be computed passes every MUA criterion.
  - **The amplitude and SNR checks switch off silently** if the raw `.bin` is not found.
  - **The saved parameter file is incomplete.** It drops the refractory periods actually used, and records values that the run itself changed.
- **Bus factor of about 1.** Julie Fabre wrote about 407 of the last 476 commits. The Python package has no tests of classification.

**What to do:**

- Pin `bombcell==0.89` with a hash now, since that is the version the lab has been using.
- Move to a commit pin after a regression comparison.
- Pass a frozen copy of the parameters to every run.
- Write a provenance sidecar per run.
- Make the wrapper refuse to run without raw data.

## How it is built

Line numbers below refer to the installed 0.89 package.

```text
get_default_parameters(ks_dir, raw_file, meta_file)   -> flat param dict
        |
run_bombcell(ks_dir, save_path, param)                 helper_functions.py:1111
   |-- load_ephys_data        Phy/KS4 folder: spike_times, spike_clusters,
   |                          templates x whitening_mat_inv, amplitudes,
   |                          pc_features, channel_positions, channel_map
   |-- extract raw waveforms  memmap .ap.bin (nSavedChans from .meta),
   |                          100 spikes/unit, detrend only (no high-pass)
   |-- get_all_quality_metrics   per-unit loop                   :739
   |-- get_quality_unit_type     decision tree        quality_metrics.py:2286
   `-- save_results
         |-- into ks_dir:     cluster_bc_unitType.tsv + cluster_<metric>.tsv  (overwrites)
         `-- into save_path:  templates._bc_qMetrics.parquet/.csv,
                              _bc_parameters._bc_qMetrics.parquet, raw waveforms
```

- **Inputs.**
  - Bombcell reads the KS/Phy folder directly. Phy merges in `spike_clusters.npy` are handled by averaging templates.
  - It uses `spike_times_corrected.npy` if present, otherwise `spike_times.npy`.
- **Waveform-shape metrics come from KS templates**, not raw data. Raw data is used only for raw amplitude and SNR.
- **Sampling rate.** `ephys_sample_rate` is always the parameter value (default 30000), never read from `.meta`. The gain is read from `.meta`.
- **Labels are keyed by `cluster_id`** over the full `arange(n_templates)`. Since 0.80, empty templates get NaN metric rows and the label `""`.
- **The parameter dict is mutated in place.** `run_bombcell` changes `extractRaw`, `raw_data_file`, `computeSpatialDecay` and others, so pass a copy.
- **`import bombcell` also imports the GUI module**, which prints on import.

## Dependencies

| Kind | Packages | Note |
| --- | --- | --- |
| Declared, needed | numpy, scipy, pandas, joblib, numba (>=0.58.1), pyarrow, tqdm | numba is imported at module load |
| Declared, optional in practice | matplotlib, ipywidgets, upsetplot-bombcell, mtscomp, cachecache | ipywidgets, mtscomp and upsetplot are wrapped in try/except; cachecache is imported unconditionally |
| **Undeclared** | **psutil** | imported unconditionally (`ephys_properties.py:6`). It works only because something else installed it |
| GUI only | datoviz | imported in `gui_sandbox.py`, which `__init__` doesn't load |

- **Python.** Requires-Python is `>=3.8`, but the classifiers stop at 3.11. The lab runs it on 3.12.
- **No GPU and no torch**, so Bombcell can live in the analysis environment rather than the sorting one.
- **Heavy for a headless step.** ipywidgets, matplotlib and pyarrow come in, and `plotGlobal=True` by default draws summary figures. Set `plotGlobal=False` in pipelines.
- **Lab action:** add `psutil` to `requirements.txt` explicitly.

## Correctness of metrics and classification

### Metrics (0.89 defaults)

| Metric | How it is computed | Default cut | Trust |
| --- | --- | --- | --- |
| Peaks / troughs | `scipy.find_peaks` on the template, prominence ≥ 0.2·max | ≤2 peaks, ≤1 trough | Medium: heuristic port of MATLAB |
| Waveform duration | trough-to-peak on the template | 100–1150 µs | High |
| Baseline flatness | max of first 10 samples / max | ≤0.3 | High |
| Spatial decay | exponential fit over 10 nearest channels | 0.01–0.1 per µm | Medium. `curve_fit` errors are not caught |
| % spikes missing | Gaussian fitted to the amplitude histogram, with a lower cut | ≤20% | Medium. Uses KS template amplitudes |
| Refractory violations | Hill et al. 2011 quadratic, τR = 2 ms, τC = 0.1 ms | ≤0.1 | High for the formula. τC is below KS4's 0.25 ms duplicate window, so contamination is slightly low |
| Presence ratio | 60 s bins; a bin counts if it has ≥5% of the 90th-percentile bin count | ≥0.7 | Medium: non-standard threshold |
| Spike count | within the kept time window | ≥300 | High |
| Raw amplitude | peak-to-peak µV of the mean of 100 raw spikes | ≥40 µV | Medium. NP2 data is wideband and only detrended |
| SNR | peak of mean raw waveform / MAD of the baseline of that **same average** | ≥5 | **Low**: noise measured on an average shrinks with √n, so SNR depends on how many spikes are extracted |
| Isolation distance, L-ratio, drift | — | off by default | Unused |

### Decision tree

1. **NOISE** if any waveform criterion fails, or the peak count is NaN.
2. **MUA** if the unit isn't NOISE and fails % missing, spike count, refractory violations or presence ratio. Amplitude and SNR count only if raw waveforms were extracted.
3. **GOOD** otherwise.
4. The non-somatic rule then relabels non-noise units as NON-SOMA.

### Problems, in order of impact

1. **NaN passes every MUA criterion.** All tests are `>` or `<`, which are False for NaN (`quality_metrics.py:2348-2353`). A failed fit for % missing, or a NaN presence ratio, never demotes a unit.
2. **Units with fewer than 50 spikes become NOISE, not MUA.** Their metrics are all set to NaN (`helper_functions.py:836`), and NaN peak count means NOISE. That matters if NOISE is used to mean "artifact".
3. **The amplitude and SNR criteria depend on finding the raw file.** Without the `.bin` (or with `.cbin` and no decompression), `extractRaw` is set to False and those criteria are dropped with only a warning. Old cached waveforms are reused unless `reextractRaw=True`.
4. **The saved parameters can't reproduce the run.** The parquet writer skips every numpy array (`save_utils.py:229`), including `tauR_values`, and stores values after `run_bombcell` changed them.
5. **The opt-in `ibl_sliding` method returns NaN** when contamination is above 35%. NaN then passes the refractory test, so a badly contaminated unit can be labelled GOOD. Fixed after 0.89. Don't enable it on 0.89.
6. **Gain on newer SpikeGLX files.** For NP1, 0.89 raises an error if `imChan0apGain` is missing. For NP2, the gain is hard-coded to 80. Fixed after 0.89. Check against lab `.meta` files, since it shifts the 40 µV cut.
7. **The linear spatial-decay test has the opposite sign from MATLAB.** It is off by default in 0.89, but HEAD's back-compat defaults switch it on.
8. **Uncaught `RuntimeError` from `curve_fit`** in % missing and spatial decay can abort a whole run.
9. **Smaller issues:**
   - Per-metric TSVs write `cluster_id` as a float.
   - The raw waveform window is off by one sample.
   - Isolation distance uses one neighbour too many.
   - A recording shorter than 2 minutes gives an empty presence ratio.

### Determinism

There is no random number use: raw spikes are taken at evenly spaced indices, and joblib returns results in order. With the same inputs, parameters and scipy version, labels are reproducible. They are **not** reproducible across raw-data availability, `nRawSpikesToExtract`, or scipy versions.

## Release history and Python–MATLAB parity

### Versioning

- **MATLAB** uses semantic-version tags, v1.0.1 (2023-10) to v1.7.2 (2025-02).
- **Python** is versioned 0.xx. Combined tags such as `v1.7.3/v0.70` pair a MATLAB release with a Python one. **There are no tags after v0.70** (2025-12-01).
- **PyPI has about 60 Python releases since 2024-11**, often several a day (0.73–0.78 all on 2026-02-26). The version is bumped on nearly every commit.
- **PyPI and git disagree.** PyPI is at 0.94 (2026-10-19), while `main` says 0.93. PyPI 0.89 matches the code tree of `2f549c1` / `4f59870`, not a tag.

### Behaviour changes

| When | Change | Effect on labels |
| --- | --- | --- |
| 0.57–0.62 (`a4eb6e3`) | Raw waveform taken on the template peak channel | Raw amplitude changes |
| 0.80 (`fc57ad8`) | NaN rows and `""` labels for empty templates | Row count and positions change; join by ID |
| 0.84 (`fc3788d`) | `rpv_method="hill"` added | Same formula, essentially the same labels |
| v0.44 → 0.89 | Numeric thresholds unchanged | None |
| **After 0.89** | Default `rpv_method` becomes `ibl_sliding`; τR becomes a 1–10 ms sweep; τC read from KS4 `ops.npy` (0.25 ms); new `tauR_reject`, `keepUncertainRPVUnits`; gain read from IMRO/meta | **GOOD↔MUA changes expected** |

### Parity with MATLAB

Python 0.89 is not equivalent to MATLAB:

- MATLAB already defaults to `ibl_sliding` (`qualityParamValues.m:80`); Python 0.89 uses Hill.
- The linear spatial-decay test has the opposite sign.

Don't compare labels across the two without aligning these settings.

### Maintenance and tests

- Julie Fabre wrote about 407 of the last 476 commits; the next contributors have 30 and 22.
- 0.89 ships no tests. HEAD has one test of the SpikeInterface pipeline, and nothing that checks classification.

## Action plan

### 1. Pin

- **Now:** `bombcell==0.89` from PyPI, with the wheel's SHA-256, installed with `--require-hashes`. Note in the lock file that 0.89 corresponds to the code tree of git `2f549c1` / `4f59870`, since there is no tag.
- **Later:** pin a commit rather than a PyPI number, because PyPI and `main` drift:

```text
bombcell @ git+https://github.com/Julie-Fabre/bombcell@<sha>#subdirectory=py_bombcell
```

Choose a post-0.89 commit only after the comparison in step 4, because its refractory method changes labels.

- Add `psutil` to `requirements.txt`.

### 2. Freeze the parameters

- Generate `get_default_parameters(...)` once and save **every** key in a versioned `bombcell_params.yaml` in the lab repo. Override at least:
  - all classification thresholds
  - `rpv_method`, `tauR_values`, `tauC`
  - `nRawSpikesToExtract`, `detrendWaveform`, `computeTimeChunks`, `presenceRatioBinSize`
  - `ephys_sample_rate` (from `imSampRate`), `gain_to_uV` (from `.meta`)
  - `extractRaw=True`, `decompress_data`, `reextractRaw=True`, `plotGlobal=False`
- Pass a `copy.deepcopy` to `run_bombcell`, since it changes the dict.

### 3. Wrap it (`spikesort.run_bombcell`)

- **Check the version** (`bombcell.__version__` or the commit) against the pin, and refuse to run on a mismatch.
- **Fail if raw extraction didn't run.** Check the returned `extractRaw` rather than accepting the silent fallback.
- **Write to a separate `save_path`.** Use `saveAsTSV=False` if the Phy folder must not be modified.
- **Read labels from `templates._bc_qMetrics.parquet` by cluster ID**, never by row position. Drop `""` rows.
- **Optionally close the NaN gap:** relabel any unit with a NaN MUA-criterion metric as MUA, and document the rule.
- **Write `bombcell_provenance.json`:**

| Group | Fields |
| --- | --- |
| Software | Bombcell version and wheel hash or commit; numpy, scipy, numba versions; Kilosort version of the input |
| Parameters | the dict as passed **and** as returned, with arrays converted to lists |
| Inputs | paths and sizes of `.bin` / `.meta`; hashes of `spike_times.npy` and `spike_clusters.npy` |
| Outcome | whether raw extraction ran; label counts; timestamp |

### 4. Regression test (pytest)

- **Fixture:** a few minutes of a real KS4 output folder from one probe. It needs `spike_times`, `spike_clusters`, `templates`, `whitening_mat_inv`, `amplitudes`, `channel_positions`, `channel_map` and `pc_features`, plus a short `.ap.bin` and `.meta`.
- **Expected:** `{cluster_id: label}` and the key metrics. Assert that labels are equal exactly and metrics with `allclose`. With no GPU and no random numbers, exact labels are a fair requirement.
- **Synthetic edge cases:** an empty cluster, a cluster with fewer than 50 spikes, a heavily contaminated cluster (more than 35% violations), and a Phy-merged cluster ID.

### 5. Upgrade procedure

1. Diff `default_parameters.py`, `quality_metrics.py`, `helper_functions.py` and `loading_utils.py` between the pin and the candidate.
2. Map new or renamed keys into the lab parameter file, keeping the old values.
3. Re-run 3–5 reference sessions (NP1 and NP2): once with the lab parameters, once with the new defaults.
4. Report a label confusion matrix per session and per-metric differences. Require a sign-off for any GOOD↔MUA or GOOD↔NOISE change.
5. Update the fixture and the pin in one commit. As with Kilosort, don't change the pin in the middle of a cohort.
