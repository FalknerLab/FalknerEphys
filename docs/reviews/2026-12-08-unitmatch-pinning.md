# UnitMatch: Evaluation and Pinning Plan

Review date: 2026-12-08. Living copy: the Claude Doc this file was exported from. This file is a snapshot for repo context; line numbers refer to the vendored copy in `falknerephys/UnitMatchPy/` unless marked upstream (HEAD `b1444a1`, 2026-12-04). Companion reviews: [`2026-12-08-kilosort4-pinning.md`](2026-12-08-kilosort4-pinning.md), [`2026-12-08-bombcell-pinning.md`](2026-12-08-bombcell-pinning.md).

## Recommendation (vendor or pin)

**Keep vendoring UnitMatch, but re-vendor it as one coherent, documented snapshot with a short list of lab patches.** Don't switch to a pip pin.

**Why not pip:**

- PyPI 3.7.0 now ships DeepUnitMatch, so the original reason for vendoring is gone. But upstream pins `numpy<2` and the lab runs numpy 2.5.2.
- The lab needs local patches for bugs upstream hasn't fixed, including one that switches off multi-shank drift correction.
- A git submodule doesn't fit either, because of those patches and the import rewrites.

**What's wrong with the current vendored copy:**

- **It mixes two upstream commits.** Core `UnitMatchPy/` is `74d684c` (2026-06-11, PyPI 3.4.1), but `DeepUnitMatch/` is `de9a5c3` (2026-06-24). The lab's vendoring commit `8ec6593` names only the first.
- **Multi-shank drift correction is effectively off.** This affects upstream and the lab's call in `spikesort.run_unitmatch`; details below.
- **It carries an upstream bug in the match threshold** (`get_threshold`), fixed upstream in `3427703`.
- **The bundled weights are upstream's previous model** (SHA-256 `c6e186a2…`). Upstream's current default uses a new architecture that the vendored code can't load.
- **`MANIFEST.in` doesn't ship the weights**, so a non-editable install loses DeepUnitMatch.

**Licence:** UnitMatch is CC BY-NC-SA 4.0: attribution, share-alike on modified files, non-commercial. Fine for lab use, but record it with the vendored copy.

## How it is built

```text
per session (KS dir + raw .bin)
  extract_raw_data      1000 spikes at evenly spaced indices, 61 samples (KS4),
                        Gaussian smooth (sigma 1) + baseline subtract,
                        median of 1st half and of 2nd half  -> RawWaveforms/Unit{id}_RawSpikes.npy
        |
  param_functions       max site, spatial decay, amplitude, centroid,
                        per-timepoint centroid trajectory
        |
  overlord.extract_metric_scores
        drift-invariant: amplitude, spatial decay, waveform corr + MSE
        drift-dependent (2 passes): centroid distance, trajectory angle/distance
        drift correction: median centroid offset of candidate pairs, per shank
        |
  bayes_functions       threshold = crossing of same-unit (a unit's own two halves)
                        vs different-unit score histograms; Naive Bayes posterior
        |
  assign_unique_id      P(i,j) and P(j,i) both > 0.5  -> liberal / intermediate /
                        conservative group IDs
```

- **The labels come from the data itself.** The "same unit" class is each unit's first versus second half, so no external ground truth is needed.
- **No high-pass filter, no CAR and no drift registration on the raw snippets.** The data is a raw int16 memmap. With NP2 wideband `.ap.bin`, slow signal leaks in, and only the per-snippet baseline subtraction counters it.
- **Only pairs closer than 100 µm are compared** (`max_dist`).
- **Spike times stay in samples.** The sampling rate matters only for the ISI veto that upstream added after the vendored version.

**DeepUnitMatch** is an alternative similarity score:

- A spatio-temporal CNN on 30 channels × 60 timepoints, in float64, trained as an autoencoder and then with a contrastive loss on the two halves.
- Inference compares embeddings by cosine similarity. The result can feed the same Naive Bayes stage.
- Upstream says it was trained on 18 mice with NP2.0, but only in a commit message.
- It expects 384 channels and a 2-column layout. NP1 staggered geometry is rejected, or allowed but "not validated".

**Side effects:**

- `extract_raw_data` uses `os.chdir`, which is not thread-safe and leaves the working directory changed if it fails partway.
- `UnitMatchPy/__init__.py` imports the Tkinter GUI unconditionally, so every import pulls in tkinter and matplotlib.

## Dependencies (torch, weights)

| Kind | Packages | Note |
| --- | --- | --- |
| Needed by core UnitMatchPy | numpy, scipy, pandas, matplotlib, h5py, scikit-learn, tqdm | upstream pins **`numpy<2`**, `scipy<2`, `pandas<3` |
| Needed by DeepUnitMatch | torch `>=2.1,<3` | mandatory in pyproject even for core-only use |
| Training only | tensorboard, psutil | mandatory in pyproject |
| Notebooks only | mtscomp (for `.cbin`), joblib |  |
| Not imported by the library | seaborn, matplotlib_venn, statsmodels, mat73 | dead weight |

- **Python:** `>=3.9,<3.13`.
- **numpy conflict.** The lab env has numpy 2.5.2. The vendored code runs under it only because of a lab patch (`bb4e984`) to an indexing line that numpy 2 broke. Other numpy-2 issues may surface; the regression tests below are what will catch them.
- **torch** is needed only for DeepUnitMatch. On CPU, float64 inference is deterministic. On GPU, set `torch.use_deterministic_algorithms(True)`.

### Weights

| File | Size | SHA-256 | Status |
| --- | --- | --- | --- |
| Vendored `DeepUnitMatch/utils/model` | 21,746,148 B | `c6e186a25f65a719d897e027540ebbc9af9cfc5f714228465b428bf2590d5af3` | Upstream's model from `963f131` (2025-05-27); now called `model_PreJuly2026` upstream |
| Upstream HEAD `model` | 22,149,339 B | `a389658c…6208e` | New architecture (`pos_bias` keys); can't be loaded by the vendored code |

- **Loading is unsafe by default.** Upstream calls `torch.load(..., weights_only=False)`, which can run arbitrary pickle code. Both shipped checkpoints contain only tensors and an `OrderedDict`, so they load with `weights_only=True`; the lab should always use it.
- **The weights are a plain git blob, not LFS.** They are not listed in `MANIFEST.in`, so non-editable installs (the LSpaper env, for one) don't have them.
- **A stray copy is installed in the LSpaper env.** `site-packages/UnitMatchPy` there has no dist-info and contains only `DeepUnitMatch/` plus the same model. It would shadow `import UnitMatchPy` as a broken namespace package, so delete it.

## Correctness

### 1. Multi-shank drift correction is effectively off (high impact; upstream and vendored)

`paths_from_KS` inserts a column of ones in front of the channel positions:

```python
pos_tmp = np.insert(pos_tmp, 0, np.ones(pos_tmp.shape[0]), axis = 1)   # utils.py:679 (vendored)
```

`get_probe_geometry` then finds shanks from `np.unique(channel_pos[:,0])`, which is that column of ones (`utils.py:721`).

- **So it always finds one shank,** with `shank_dist` = 0.9 × 100 = 90 µm.
- **On an NP2.0 four-shank probe, drift is estimated only from units with centroid x between 0 and 90 µm (shank 0), and applied to all units.** Shanks that moved differently are not corrected, and that lowers match recall on the other shanks.
- **Every upstream demo calls it this way, and so does the lab** (`spikesort.py:326`, `get_probe_geometry(channel_pos[0], param)`).
- **Fix:** pass `channel_pos[0][:, 1:]`, or patch `get_probe_geometry` to use column 1. Upstream hasn't fixed it.

### 2. Match threshold computed wrongly (high; vendored only)

The vendored `get_threshold` normalises the different-unit histogram by the sum of score values instead of the number of pairs. That distorts the curve and moves the threshold. Upstream fixed it in `3427703` (2026-10-05, "Fix translation error Matlab UM → UMPy").

### 3. Other bugs

| Bug | Where | Impact | Fixed upstream? |
| --- | --- | --- | --- |
| `wave_duration_tmp.sum != 0` compares a method to 0, so it is always True; a bare `except` then hides index errors in the trajectory loop | `param_functions.py:397` (vendored) | Medium: wrong trajectories for some units, silently | No (the lab's `[0][0]` patch fixes only the numpy-2 crash) |
| `pair.astype(np.int16)` | `assign_unique_id.py:91` (vendored) | Medium: wrong IDs above 32,767 pooled units (about 30 sessions × 1k units) | No |
| NaN predictors snap silently to bin 0 in the Naive Bayes step | `bayes_functions.py` | Medium | No |
| Probe geometry taken from session 0 only | `get_probe_geometry(channel_pos[0])` | Medium: an IMRO change between days goes unnoticed | No |
| `tmp.astype(np.float32)` result discarded, so the Gaussian filter runs on int16 | `extract_raw_data.extract_a_unit` | Low (the KS4 path is correct) | No |
| `torch.load(weights_only=False)` | DeepUnitMatch | Security | No |

### 4. Assumptions to check against lab data

- **Only "good" units are matched:** from `cluster_group.tsv`, or Bombcell GOOD / NON-SOMA GOOD. Their unit labels therefore depend on the Bombcell pin.
- **DeepUnitMatch expects 384 channels and an NP2-style two-column layout.** Core UnitMatch doesn't.
- **Raw snippets are not filtered.** Snippets from wideband NP2 data include LFP. Matching quality on lab data is unverified until the golden test below exists.

### Determinism

- **Core UnitMatch has no randomness:** spikes are taken at evenly spaced indices. Differences across machines come only from floating-point order in BLAS and joblib.
- **DeepUnitMatch inference is deterministic on CPU** in float64.

## Release history and packaging

### Tags and PyPI disagree

- **Git tags:** v1.0.0 and v1.1.0 (2023-10-13), v1.2 (2023-10-30), v2.0 (2024-07-12), v3.7.0 (2026-12-04).
- **PyPI:** 42 releases, from 1.0 (2024-05-01) to 3.7.0 (2026-12-04). 2.2 is yanked. The 2026 releases are 3.3.0 (Feb), 3.3.1 (Apr), 3.4.0/3.4.1 (06-11), 3.5.0 (07-20), 3.6.0/3.6.1 (08-25) and 3.7.0 (12-04).
- **Most PyPI versions have no tag.** For example, 3.4.1 can be matched to commit `74d684c` only by timestamp: committed 18:41 UTC, uploaded 18:42 UTC.

### Packaging changes

| Version | Change |
| --- | --- |
| 3.4.1 (`74d684c`) | Ships `UnitMatchPy` only; DeepUnitMatch not installable. This is why the lab vendored it |
| after 3.4.1 | ISI over-merge veto for same-session pairs (`0e9913d`, plus speedups `c73c56a`, `3f77dcf`) |
| July 2026 (`4cd9e46`) | New default DeepUnitMatch model with a new architecture; old one kept as `model_PreJuly2026` |
| 2026-10 | Threshold fix `3427703`; per-session-pair score alignment before drift `e4816b7`; multi-shank edge cases `014f240`; clear error for unsupported layouts `9500b2c` |
| 3.7.0 (`0c885e5`) | `DeepUnitMatch` installed as a second top-level package (a generic name, so collision-prone); `run.py` removed; GUI overhaul; new `extract_metric_scores` arguments |

### Maintenance and tests

- **Bus factor of about 1.** Since 2024-12, Enny van Beest wrote 278 commits, Suyash Agarwal 45 (DeepUnitMatch), Célian Bimbard 41, Julie Fabre 8.
- **Tests:** one file with three tests of chunked-metric equivalence. There are no end-to-end or regression tests and no fixture data, so upstream changes to matching behaviour are not checked by tests.
- **API:** the core pipeline functions are stable in name, but their arguments and threshold logic changed in 2026. Expect to adapt `spikesort.run_unitmatch` on each re-vendor.

## Action plan (vendoring, weights, regression tests)

### 1. Fix the shank bug in the lab's call site (now)

In `spikesort.run_unitmatch`, pass the real x/y columns to `get_probe_geometry`, for example `channel_pos[0][:, 1:]`, and check that `param['no_shanks'] == 4` on an NP2.0 four-shank session. Any cross-day matching already run on four-shank probes used shank 0's drift for every shank. Re-run it after the fix.

### 2. Record what is vendored now

- **Write `falknerephys/UnitMatchPy/VENDORED.md`** stating:
  - core is `74d684c` (3.4.1) and DeepUnitMatch is `de9a5c3`
  - the model's SHA-256 (`c6e186a2…`)
  - the import-rewrite rule
  - every local patch, starting with `bb4e984`
  - the CC BY-NC-SA 4.0 terms
- **Delete the stray `UnitMatchPy` folder** from the LSpaper env's `site-packages`.

### 3. Re-vendor as one snapshot

- **Source:** tag v3.7.0 (`0c885e5`).
- **Copy only** `UnitMatchPy/UnitMatchPy` and the DeepUnitMatch `utils`, `testing` and `train` packages. Leave out `ExtraModels`, `BaselineModels`, `PaperAnalyses` and `run.py`.
- **Keep the pristine files' SHA-256 values in `VENDORED.md`.** Keep each lab change as a numbered `patches/NNN-*.diff` with a one-line reason, so a future re-vendor is "copy, then apply patches".
- **Lab patches** (offer the first three upstream):
  1. shank geometry column
  2. `int16` → `int64` for unit indices
  3. `.sum` comparison and the bare `except` in the trajectory code
  4. assign the `astype` result
  5. lazy GUI import in `__init__`
  6. `torch.load(..., weights_only=True)`
  7. the numpy-2 fix

### 4. Weights

- **Stop committing weight blobs.** Download on first use from a raw URL pinned to a commit, into a user cache. Verify the SHA-256 before loading, and load with `weights_only=True`.
- **Record both hashes:** the old model (`c6e186a2…`) for reproducing past results, and the new one (`a389658c…`).
- If the weights stay bundled for now, add them to `MANIFEST.in` so non-editable installs work.

### 5. Provenance per run (`unitmatch_provenance.json`)

| Group | Fields |
| --- | --- |
| Code | vendored commit, patch-set version, model SHA-256, numpy/scipy/torch versions, device |
| Inputs | per session: KS dir, hashes of `spike_times.npy` and the unit-label file (`cluster_group.tsv` or the Bombcell parquet), `.meta` `fileSizeBytes` and `nSavedChans`, IMRO / `channel_positions` hash |
| Parameters | full `param` dict, `sample_amount`, `spike_width`, `samples_before` |
| Computed | `no_shanks`, `shank_dist`, `thrs_opt`, `n_expected_matches`, per-session-pair drift per shank |

Save the probability matrix and the UIDs next to this file.

### 6. Regression tests (`tests/`)

- **(a) Synthetic recovery test.**
  - Build N units with known templates on an NP2.0 four-shank geometry.
  - Make session 2 from session 1, plus a different rigid shift per shank (e.g. 0, 15, 30, 45 µm), noise and amplitude scaling. Drop some units and add new ones.
  - Assert: `no_shanks == 4`, each recovered shank drift within 5 µm, match recall ≥ 0.9, and the false-positive rate below a fixed limit.
  - This test fails on the current code, which is the point.
- **(b) Golden test on real data.** Two halves of one short recording (a known-identity positive control), plus two short sessions on consecutive days. Freeze the `RawWaveforms` as a small fixture, and compare the UID table and probability matrix to a stored copy within tolerance.
- **(c) DeepUnitMatch.** Load the weights by hash, encode a fixture input on CPU in float64, and compare to a stored output (atol 1e-10).

### 7. Upgrade procedure

1. Diff the new upstream tag against the pristine hashes in `VENDORED.md`.
2. Copy the new files and apply the patch series. Drop patches upstream has taken.
3. Run (a)–(c). (a) and (c) must pass unchanged. (b) is expected to move: review the change in match counts and drifts, and sign it off.
4. Update `VENDORED.md`, the weight hashes and the golden fixture in one commit.
5. Don't change the vendored version in the middle of a longitudinal cohort. UIDs from different versions are not comparable.
