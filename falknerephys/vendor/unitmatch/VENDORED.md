# Vendored UnitMatch

| | |
| --- | --- |
| Upstream | https://github.com/EnnyvanBeest/UnitMatch |
| Version | tag `v3.7.0` (PyPI 3.7.0, 2026-12-04) |
| Commit | `b1444a17840ce7485ec650dd75e14210af57be76`. The tag points at this merge commit, one after the release commit `0c885e5`; the package files are identical in both |
| Patch set | `lab-1` (`PATCH_SET` in `__init__.py`), patches `001`–`008` below |
| Licence | CC BY-NC-SA 4.0: attribution, non-commercial, share-alike on modified files. Upstream `LICENSE` is kept here. The lab's patches to these files fall under the same licence |
| Review | [`docs/reviews/2026-12-08-unitmatch-pinning.md`](../../../docs/reviews/2026-12-08-unitmatch-pinning.md) |

This replaces the earlier copy in `falknerephys/UnitMatchPy/`, which mixed core `74d684c` (3.4.1) with DeepUnitMatch `de9a5c3` and committed 21.7 MB of weights. Its one lab fix (`bb4e984`, numpy-2 indexing) is superseded by patch 004.

## Layout

```text
falknerephys/vendor/unitmatch/
  __init__.py, weights.py, VENDORED.md, patches/   lab-owned, kept by the vendor script
  UnitMatchPy/          upstream UnitMatchPy/UnitMatchPy (incl. GUI + TkinterTheme)
  DeepUnitMatch/        upstream DeepUnitMatch/{__init__.py, utils, testing, train}
  LICENSE               upstream licence
  PRISTINE.sha256       SHA-256 of every copied file exactly as upstream ships it
```

**Not copied:** the weight files `model` and `model_PreJuly2026`, `DeepUnitMatch/preprocess`, `ExtraModels`, `BaselineModels`, `PaperAnalyses`, the demo notebooks and the MATLAB code.

**Generated, never hand-edited:** `UnitMatchPy/`, `DeepUnitMatch/`, `LICENSE` and `PRISTINE.sha256` are rebuilt by `tools/vendor_unitmatch.py`. Any change to them goes in a new numbered patch.

## Import rewrite rule

Upstream ships two top-level packages. Every line that starts (after indentation) with `from`/`import` followed by `UnitMatchPy` or `DeepUnitMatch` is prefixed with `falknerephys.vendor.unitmatch.`. Nothing else is rewritten. Patch 001 removes upstream's `sys.path` hacks, which would otherwise make a bare `import UnitMatchPy` resolve to this copy.

## Lab patches (`patches/`, applied in order)

| # | Patch | Reason | Offer upstream? |
| --- | --- | --- | --- |
| 001 | `remove-syspath-hacks` | Supports the import rewrite (see above) | No |
| 002 | `shank-geometry-column` | `get_probe_geometry` read the column of ones that `paths_from_KS` prepends, so it always found 1 shank and multi-shank drift correction was off. Uses the x column (`[:, -2]`) | **Yes** |
| 003 | `unit-index-int64` | `assign_unique_id` cast unit indices to `int16`, giving wrong IDs above 32,767 pooled units | **Yes** |
| 004 | `trajectory-duration` | `.sum != 0` compared a method (always True); a bare `except` hid the numpy-2 error and left unshifted indices in the trajectory loop. Supersedes lab `bb4e984` | **Yes** |
| 005 | `astype-assign` | `extract_a_unit` discarded `astype(float32)`, so filtering ran on int16 | Yes |
| 006 | `lazy-gui-import` | `import UnitMatchPy` pulled in tkinter + matplotlib; GUI now loads on first access | Maybe |
| 007 | `torch-load-weights-only` | Load inference checkpoints with `weights_only=True` (no pickle code execution) | Yes |
| 008 | `record-drift-and-threshold` | Store per-shank drift (`param["drift_per_shank"]`) and the final threshold (`param["thrs_opt"]`) for provenance and tests. Results unchanged | No |

Upstream already fixed the match-threshold bug (`get_threshold`, `3427703`) before v3.7.0, so it needs no patch.

**Known upstream issues left unpatched:** NaN predictors snap to bin 0 in the Naive Bayes step; `extract_raw_data` and `paths_from_KS` call `os.chdir` (not thread-safe); the training scripts still use `torch.load` without `weights_only`. The lab wrapper (`falknerephys/unitmatch.py`) checks probe geometry across all sessions rather than session 0 only.

## Weights

Not committed. `weights.py` downloads each model from a raw GitHub URL pinned to the commit above, into `~/.cache/falknerephys/unitmatch` (or `$FALKNEREPHYS_CACHE/unitmatch`). It checks the SHA-256 before every load and loads with `weights_only=True`.

| Key | Upstream file | Size | SHA-256 | Use |
| --- | --- | --- | --- | --- |
| `2026-07` (default) | `model` | 22,149,339 B | `a389658c15dc6079f41f8e74df31ed5bdf6de26b5d72ace6a17be2cf56b6208e` | Upstream default since July 2026 |
| `pre-july-2026` | `model_PreJuly2026` | 21,746,148 B | `c6e186a25f65a719d897e027540ebbc9af9cfc5f714228465b428bf2590d5af3` | The model the old vendored copy shipped; use it to reproduce earlier DeepUnitMatch runs |

## Provenance

`falknerephys.unitmatch.match_sessions` (and `spikesort.run_unitmatch` / `run_deepunitmatch`, which wrap it) write these files to `out_dir` (default `<first session>/unitmatch`):

- `unitmatch_provenance.json`: upstream commit, patch set and patch list, model hash, library versions, device, lab git commit; per-session KS dir, hashes of `spike_times.npy`, the unit-label file and `channel_positions.npy`, `.meta` fields, extraction settings; the full `param` dict; `no_shanks`, `shank_dist`, `thrs_opt`, `n_expected_matches`, drift per shank
- `match_prob.npy`
- `unit_ids.csv`

## Regression tests (`tests/test_unitmatch.py`)

- **(a) Synthetic recovery.** NP2.0 four-shank probe, 120 units, session 2 shifted 0/15/30/45 µm per shank, about 10% dropped and 10% new units. Asserts 4 shanks, per-shank drift within 5 µm, recall ≥ 0.9 and a false-positive rate < 0.1%. With patch 002 reverted it fails: 1 shank, and drift comes back as a single value.
- **(b) Golden test on real data: TODO.** It needs a frozen `RawWaveforms` fixture from two halves of one short recording plus two short consecutive-day sessions, with the stored UID table and probability matrix to compare against.
- **(c) DeepUnitMatch.** Both models are loaded by hash, a fixed float64 input is encoded on CPU, and the result is compared to `tests/fixtures/dum_encoding_<model>.npy` (atol 1e-10).
- **Packaging checks:** every file in `PRISTINE.sha256` is present, no separate `UnitMatchPy` / `DeepUnitMatch` is importable, and importing does not load tkinter.

## Upgrade procedure

1. Clone upstream and check out the new tag. Compare it with `PRISTINE.sha256` to see which shipped files changed.
2. Update `UPSTREAM_TAG` / `UPSTREAM_COMMIT` in `tools/vendor_unitmatch.py` and `__init__.py`, and the weight entries in `weights.py` if upstream's models changed.
3. Run `python tools/vendor_unitmatch.py <checkout>`. If a patch fails, refresh it against the new code, or delete it if upstream has taken the fix. Bump `PATCH_SET`.
4. Adapt `falknerephys/unitmatch.py` to any API changes. Run `pytest tests/test_unitmatch.py`: (a) and (c) must pass unchanged; regenerate the (c) fixture only if the model itself changed. Once (b) exists, review and sign off any change in match counts and drifts.
5. Commit the vendored tree, `VENDORED.md`, the weight hashes and the fixtures together, in one commit.
6. Don't change the vendored version in the middle of a longitudinal cohort: UIDs from different versions or patch sets are not comparable.
