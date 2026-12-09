# Kilosort4: Evaluation and Pinning Plan

Review date: 2026-12-08. Living copy: the Claude Doc this file was exported from. This file is a snapshot for repo context; line numbers refer to Kilosort 4.1.7 and upstream `main` at `0e07514` as they stood on that date. Companion reviews: [`2026-12-08-bombcell-pinning.md`](2026-12-08-bombcell-pinning.md), [`2026-12-08-unitmatch-pinning.md`](2026-12-08-unitmatch-pinning.md).

## Recommendation

**Pin Kilosort4 to commit `0e07514` on `main`, not to the 4.1.7 release, and run it in a dedicated, locked, CUDA-enabled conda environment.** Two problems in the lab's current install change results today. Fix them before sorting anything else.

- **The lab environment cannot use the GPU.** `FalknerEphys` has `torch 2.13.0+cpu`. `run_kilosort` silently falls back to CPU when CUDA is unavailable (`run_kilosort.py:219-227`), and Kilosort's own docs call CPU sorting "testing purposes only".
- **Releases 4.1.5 to 4.1.7 contain a clustering bug.** In `swarmsplitter.check_CCG`, the guard `len(st2 == 0)` is always true, so the refractory-period veto on cluster splits never runs. Units can be over-split on modularity and bimodality alone. The installed 4.1.7 has it (`swarmsplitter.py:57`). The fix (`549ec32`, merged as `0e07514` on 1 Sep 2026) is on `main` but in no tagged release.
- **Expect seed-level, not bitwise, reproducibility.** Seeds are fixed, but GPU reductions are not deterministic. Kilosort's own regression test tolerates 2.5% spike-count and 5% unit-count differences.
- **Record provenance yourself.** `ops.npy` saves the full settings and probe, but not the Kilosort, torch or CUDA version, or the GPU model. Those appear only in `kilosort4.log`, which is overwritten on every rerun.
- **On NP2.0 4-shank probes, drift is estimated jointly across shanks.** Templates are placed per shank, but the depth bins pool all shanks. If shanks drift differently, sort them separately.

Reviewed against the full repository at `0e07514` (25 Sep 2026) and the installed 4.1.7 package, which matches the v4.1.7 tag file for file.

## How Kilosort4 is built

One function, `run_kilosort`, runs five stages on a raw binary file and writes a Phy folder. It merges your settings over `DEFAULT_SETTINGS` and raises an error on any unknown key, so explicit settings are safe to pass.

1. **Preprocessing** (`compute_preprocessing`). Selects the `chanMap` channels, subtracts each channel's mean and the median across channels (CAR). Then a 3rd-order Butterworth high-pass at 300 Hz, run forward and backward in the FFT domain, and local whitening from a covariance taken on every 25th batch (`io.py:990-1026`, `preprocessing.py:96-136`).
2. **Drift correction** (`datashift.run`). Detects spikes with universal templates, builds amplitude × depth fingerprints per batch, and aligns them, rigidly or in `nblocks` blocks. The correction is applied as an interpolation matrix folded into the whitening matrix.
3. **Spike detection** (`detect_spikes`). Universal templates, then a first clustering pass, then learned templates and template matching.
4. **Clustering** (`cluster_spikes`). A graph built on faiss exact k-nearest neighbours, k-means++ initialisation, then a hierarchical tree split by `swarmsplitter` (where the 4.1.5–4.1.7 bug lives), then CCG-based merging.
5. **Export** (`save_sorting`, `save_to_phy`, `save_ops`).

### Entry point and settings

`run_kilosort(settings, probe=..., filename=..., results_dir=..., do_CAR=True, device=None, bad_channels=None, shank_idx=None, ...)` returns 9 values: `ops, st, clu, tF, Wall, similar_templates, is_ref, est_contam_rate, kept_spikes`. `n_chan_bin` is required.

| Setting | Default | Note |
| --- | --- | --- |
| `fs` | 30000 | Not read from the `.meta`; pass `imSampRate` |
| `batch_size` | 60000 | 2 s at 30 kHz |
| `nblocks` | 1 (rigid) | Docs suggest 5 for single-shank Neuropixels |
| `Th_universal` / `Th_learned` | 9 / 8 | In whitened units |
| `nt` | 61 | Must be odd |
| `highpass_cutoff` | 300 Hz |  |
| `whitening_range` | 32 channels |  |
| `cluster_downsampling` / `max_cluster_subset` | 20 / 25000 | Changed three times since 4.0 |
| `cluster_init_seed` | 5 | Configurable since `09311fa` |
| `duplicate_spike_ms` | 0.25 | Replaced `duplicate_spike_bins` |

### Probe and outputs

- **Probe** is a dict with `chanMap`, `xc`, `yc`, `kcoords` (shank) and `n_chan`, loaded from `.json`, `.mat` or `.prb`. Avoid `.prb`: it is loaded with `exec` (`io.py:63`).
- **Phy files.** `spike_times` (absolute samples), `spike_clusters`, `templates`, `amplitudes`, `pc_features`, whitening matrices and `channel_shanks`. TSVs `cluster_KSLabel`, `cluster_ContamPct`, `cluster_Amplitude`, and `cluster_group.tsv`, a copy of KSLabel.
- **Run record.** `params.py`, `ops.npy` (a pickled dict of settings, probe, device and runtimes), `kilosort4.log`, and drift diagnostic PNGs.
- **Duplicate spikes are removed only at export** (`io.py:358`). The `st` and `clu` arrays returned in Python still contain them; apply `kept_spikes`.
- **With `shank_idx=[...]`, each shank saves to its own `shank_k/` folder,** but only the last shank's arrays are returned (`run_kilosort.py:182-196`). Read results from disk, not from the return value.

## Dependencies and environment

Kilosort's declared dependencies are light, but torch decides whether it runs on the GPU at all, and pip will happily install the CPU build. The lab's current combination (Python 3.12, numpy 2.5, torch 2.13) is untested upstream.

| Package | Declared | Lab env (`FalknerEphys`) |
| --- | --- | --- |
| Python | `>=3.9` | 3.12.13 |
| torch | `>=2.1.0` | **2.13.0+cpu** (no CUDA) |
| numpy | `>=1.20` | 2.5.2 |
| scipy, scikit-learn, numba, tqdm, psutil, matplotlib | unpinned | scipy 1.18.0, numba 0.67.0 |
| faiss-cpu | unpinned | 1.15.0 |
| `[gui]` extra | pyqtgraph >=0.13, qtpy, PyQt6 (or PyQt5 if already present) | installed via `kilosort[gui]` |

- **CUDA torch must be installed by hand.** The README says `pip uninstall torch`, then install from the cu118 index, or cu124/cu128 for newer GPUs such as RTX 50xx. A block in `setup.py:33-40` that was meant to stop pip pulling torch removes `"torch>=1.6"`, which is not in the list, so it does nothing.
- **Upstream's own environment files disagree.** `environment.yml` pins Python 3.9, numpy below 2 and CUDA 11.8, while the README suggests Python 3.11, and the numpy cap was removed in `76cac5a`.
- **CI is thin.** It tests Python 3.9 and 3.10, on CPU only, and only on pull requests.
- **Hardware guidance** (`docs/hardware.rst`): 8 GB of GPU memory minimum, 12 GB or more recommended. 32–64 GB of RAM for recordings under 3 h; recordings over 6 h may need 128 GB or more.
- **The GUI extra pulls in PyQt.** Leave it out of the sorting environment unless someone sorts interactively; it conflicts easily with other Qt users such as napari.

## Correctness and robustness

### A known bug in the installed release

In 4.1.7, `kilosort/swarmsplitter.py:57` reads:

```python
if len(st1) == 0 or len(st2 == 0) or T == 0:
```

`len(st2 == 0)` is the length of a boolean array, so it is truthy whenever `st2` is non-empty, and `check_CCG` returns `(False, False)` early. Its caller, `refractoriness` (`swarmsplitter.py:64-70`), uses that result to say "never split" when the two halves of a candidate split are cross-refractory, i.e. are really one neuron. As a result, **the refractory-period veto on cluster splits never runs**: a single unit can be split on waveform modularity and bimodality alone, giving over-split units. Merging is not affected; it uses the separate `CCG.check_CCG`. The bug came in with `74811f0` (2026-01-15, "Added empty spike check"), first released in 4.1.5, so **every sort run with 4.1.5, 4.1.6 or 4.1.7 is affected**. 4.1.4 does not have it. The fix is commit `549ec32`, merged as `0e07514` (PR #1043, 2026-09-01). It is on `main` but in no release.

### Determinism

- Kilosort never calls `torch.use_deterministic_algorithms`. GPU reductions (atomics in scatter/index_add, cuBLAS) are non-deterministic, so **two runs on the same data and GPU give slightly different output**.
- Upstream's regression test accepts up to **2.5% difference in spike count and 5% in unit count** (`tests/test_full_pipeline.py:66-67`). That is the noise floor the lab should expect, not bit-identical output.
- `cluster_init_seed` (default 5) fixes the k-means++ initialization but does not remove GPU non-determinism.

### Provenance gaps

- `ops.npy` stores the settings and the probe, but **not** the Kilosort version, the torch or CUDA version, or the GPU model.
- Those appear only in `kilosort4.log`, which is opened with `mode='w'` (`run_kilosort.py:451`), so re-running in the same folder overwrites the only record.
- The lab wrapper must write its own provenance file (see the action plan).

### Input-handling hazards

- `n_chan_bin` and `fs` must match the `.meta` file (`nSavedChans`, `imSampRate`). A wrong value doesn't raise an error; it gives garbage spikes. Read both from `.meta`, never type them.
- Multi-shank probes need `kcoords` set to the shank index. Otherwise templates can be placed across shanks.
- With `tmin` set, `spike_times.npy` is shifted back to the original sample 0 (`io.py:348`, `+ imin`), but the `st` array that `run_kilosort` returns is **not** shifted. Read results from the Phy folder, not the return value, and record the crop in provenance.
- Unknown keys in `settings` raise an error (since 4.0.19). This is good: typos fail loudly.

### Results-changing defaults over time

| Change | Commit / release | Effect |
| --- | --- | --- |
| k-means++ fix for more than 2^24 spikes | `68592a5`, 4.0.39 | Long recordings sorted before this used a wrong initialization |
| `cluster_downsampling` / `max_cluster_subset` defaults | 4.1.0 and again 4.1.3 | Different clustering subsets, so different units |
| Configurable `cluster_init_seed` | `09311fa` | Seed now recorded in settings |
| Merging accounts for feature shifts | `adb799f` | Different merges |
| Template-placement `yup` tolerance | `d947208`, 4.1.6 | Different template positions |
| Refractory split veto restored | `0e07514`, unreleased | Fewer over-split units |

The lesson: a minor-version bump can change which units come out. Pin to one exact commit for a whole cohort.

## Release history, API stability and maintenance

| Line | Releases | Span |
| --- | --- | --- |
| 4.0.x | 4.0 to 4.0.39 | 2024-03-03 to 2025-06-27 |
| 4.1.x | 4.1.0 (2025-07-17), 4.1.1 (08-26), 4.1.2 (11-04), 4.1.3 (12-30), 4.1.4 (2026-01-14), 4.1.5 (01-15), 4.1.6 (03-03), 4.1.7 (2026-03-04) | about 8 months |
| `main` after 4.1.7 | `0e07514` and others, including the refractory-veto fix | unreleased, 9 months and counting |

**API stability is good.**

- `run_kilosort(settings, probe, ...)` has returned the same 9-tuple throughout 4.x.
- The settings dict is validated against `DEFAULT_SETTINGS`. Renames are rare, and they raise an error rather than being silently ignored. One example is `duplicate_spike_bins` becoming `duplicate_spike_ms`.
- The Phy output format has not changed.

**Maintenance is the risk, not the API.**

- **Bus factor of about 1.** Over the last two years, Jacob Pennington wrote 161 commits, Kyle Ressmeyer 7 and Marius Pachitariu 3.
- **Releases happen in bursts.** 4.1.4 and 4.1.5 came one day apart, and 4.1.6 and 4.1.7 one day apart. Fixes then sit on `main` for months, as the swarmsplitter fix does now.
- **The full tests need data from OSF.** They download `ZFM-02370_mini` and run with `pytest --runslow --download both [--gpu]`. CI runs only the fast, CPU-only subset, so GPU behaviour is checked by hand before release, if at all.

What this means for the lab: treat Kilosort as a stable *interface* whose *results* change between minor versions. Pin by commit, and re-validate on every bump.

## Action plan

### 1. Fix the environment (now)

- **Give sorting its own locked environment**, for example `ks4-sort` on Python 3.11, separate from the analysis environment. Kilosort, torch and CUDA move on a different schedule from everything else.
- **Pin Kilosort by commit:**

```text
kilosort @ git+https://github.com/MouseLand/Kilosort@0e07514c16fc1162f6470ecbad25be9c7e256306
```

Use that commit, which includes the swarmsplitter fix. If policy forbids unreleased code, use `kilosort==4.1.4`, the last release without the bug, and **never 4.1.5 to 4.1.7**.

- **Install CUDA torch from an explicit index**, for example `--index-url https://download.pytorch.org/whl/cu124` (or cu128 for RTX 50xx), with an exact version.
- **Lock everything with hashes** using `uv pip compile --generate-hashes` or `conda-lock`, and commit the lock file.
- The lab env currently has `torch 2.13.0+cpu`. Any sort it ran was on the CPU.

### 2. Harden the wrapper (`run_ks4`)

- **Refuse to run on CPU** unless `allow_cpu=True` is passed. Check `torch.cuda.is_available()` before starting.
- **Pass the full settings**: start from `DEFAULT_SETTINGS`, override explicitly, and save the merged dict. Don't rely on defaults that change between versions.
- **Read `fs` from `imSampRate` and `n_chan_bin` from `nSavedChans`** in the `.meta` file.
- **Build the probe from the IMRO table**, with `kcoords` set to the shank index.
- **Pass an explicit `results_dir` and refuse to overwrite** an existing one.
- **Read results from the Phy folder**, not from the returned tuple.
- **Write `ks_provenance.json`** next to the output, and copy `kilosort4.log` to a timestamped name. Provenance should record:

| Group | Fields |
| --- | --- |
| Software | Kilosort version and commit, torch, `torch.version.cuda`, cuDNN, numpy, scipy, faiss, numba, Python, OS |
| Hardware | GPU name, driver version, GPU memory |
| Inputs | merged settings, probe dict, IMRO hash, SHA-256 of `.bin` and `.meta`, `n_chan_bin`, `fs`, `tmin`/`tmax` |
| Outputs | number of spikes kept, number of units, wall time |

### 3. Regression test

- **Two datasets**: upstream's `ZFM-02370_mini` from OSF, plus a 5–10 minute NP2.0 four-shank snippet from lab data.
- **Reference outputs keyed by** (Kilosort commit, torch version, CUDA version, GPU model).
- **Run each twice** on the same setup first, to measure the noise floor.
- **Pass if** the spike count is within 2.5%, the unit count within 5%, and at least 90% of the spikes of matched units fall within 0.4 ms of the reference.
- It runs on a GPU machine, by hand or on a schedule. It can't run in hosted CI.

### 4. Upgrade procedure

1. Read `git log <pin>..<candidate>` and the diff of `kilosort/parameters.py`. Note any results-changing commits.
2. Build a fresh locked environment with the candidate.
3. Run the regression set, plus two or three full sessions. Compare unit yield and Bombcell labels against the current pin.
4. Bump the pin and the provenance schema version in one commit.
5. **Never upgrade in the middle of a dataset.** A cohort is sorted with one pin. If the pin changes, re-sort the whole cohort.

### 5. Re-sort affected data

List every sort whose provenance (or log) shows 4.1.5, 4.1.6 or 4.1.7. Re-sort them with the new pin. If that isn't possible yet, at least look in Phy for over-split units: pairs with similar waveforms on nearby channels whose cross-correlogram has a refractory dip, and merge them.
