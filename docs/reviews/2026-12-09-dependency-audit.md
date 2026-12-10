# Dependency audit: one version set for every planned library

Audit date: 2026-12-09. Inputs: `requirements.txt`, the five reviews of 2026-12-08 (Kilosort4, Bombcell, UnitMatch, SpikeInterface, pynapple), `docs/features/web-gui.md`, PyPI metadata as of today, and the installed `FalknerEphys` env.

> **Update 2026-12-09 (later the same day):** SpikeInterface and neo were dropped (see the update at the top of the SpikeInterface review), so the `si` extra is gone and their rows below no longer apply. `probeinterface==0.5.0` moved into the core requirements. It needs only numpy, packaging and requests.

## Verdict

**A single set exists, but only on Python 3.12, with numpy 2.4.x (not the installed 2.5.2) and one Qt binding (PyQt6).** It resolves with `uv pip compile` on Windows and Linux. A fresh venv built from it imports every library below, and all 39 repo tests pass in it.

Kilosort still goes in its own CUDA environment, as the KS4 review says. The same pins resolve there too, so the two environments can share numpy, scipy and numba versions.

## Binding constraints

These are the requirements that decide the answer. Everything else is loose.

| Constraint | Source | Effect |
| --- | --- | --- |
| Python `>=3.12` | brainreg 1.0.17, brainrender 2.2.4, brainglobe-atlasapi 3.x, brainglobe-utils, morphapi 0.3.4, scipy 1.18, zarr 3.4 | 3.11 is ruled out for the analysis env (resolver confirms) |
| Python `<3.13` | `setup.py`; UnitMatch 3.7.0 upstream | **Python 3.12 exactly** |
| numpy `<2.5` | brainglobe-atlasapi **3.1.0** | Installed numpy 2.5.2 is incompatible with the current atlas API. The env works only because it has atlasapi 3.0.1, which declares no cap |
| numpy `<2.6` | numba 0.67/0.68 | |
| numpy `>=2.0` | spikeinterface 0.106, zarr 3, quantities (neo), umap-learn 0.6, opencv 5, imagecodecs | numpy 1.x is ruled out |
| numpy `<2` | UnitMatch 3.7.0 upstream | Ignored: the lab vendors UnitMatch and patches it for numpy 2. Covered by `tests/test_unitmatch.py` |
| pandas `<3` | UnitMatch 3.7.0 upstream | Not enforced (vendored), but the installed env runs pandas 3.0.5. See "Judgement calls" |
| pandas `>=2.3` | xarray 2026.12 (via pynapple) | |
| numba `>=0.61` | brainglobe-utils (bombcell ≥0.58.1, SI ≥0.59, pynapple ≥0.59 on 3.12, umap ≥0.60 are looser) | |
| zarr `>=3,<4` | spikeinterface (`<4`), brainglobe-atlasapi (`>3`) | |
| neo `>=0.14.6`, probeinterface `>=0.5.0` | spikeinterface 0.106 | Pin both exactly (SI review) |
| vedo `>=2026.6.3` | brainrender 2.2.4 | Installed vedo 2026.6.1 is too old for current brainrender |
| PyQt6 | napari `[all]` → `pyqt6`; kilosort `[gui]` → `pyqt6` | `requirements.txt` lists PyQt5 for `gui.py`. Both bindings install side by side and qtpy picks one at import. Drop PyQt5 |
| torch `>=2.1,<3` | kilosort, DeepUnitMatch | |
| CUDA torch for cp312 | download.pytorch.org | **2.15.0 exists only as cu132**; 2.14.1 exists as cu126 and cu130. Choose by GPU/driver |

## The version set

Exact versions are what the resolver picked today; the range column is what to write in `requirements.txt`.

### Analysis environment (`FalknerEphys`, Python 3.12)

| Package | Range | Resolved | Installed now |
| --- | --- | --- | --- |
| python | `>=3.12,<3.13` | 3.12 | 3.12.13 |
| numpy | `>=2.3,<2.5` | 2.4.6 | **2.5.2** (conflicts with atlasapi 3.1) |
| scipy | `>=1.14,<2` | 1.18.1 | 1.18.0 |
| pandas | `>=2.3,<3` | 2.3.3 | **3.0.5** |
| numba | `>=0.61` | 0.68.1 | 0.67.0 |
| scikit-learn | `>=1.6,<2` | 1.10.0 | 1.9.0 |
| h5py | `>=3.8,<4` | 3.16.0 | 3.16.0 |
| matplotlib | `>=3.6,<4` | 3.11.2 | 3.11.1 |
| torch | `>=2.1,<3` (CPU is fine here) | 2.15.0+cpu | 2.13.0+cpu |
| zarr | `>=3,<4` | 3.4.2 | 3.3.0 |
| bombcell | `==0.89` (+ hash) | 0.89 | 0.89 |
| psutil | unpinned, **declare it** | | 7.2.2 |
| spikeinterface | `==0.106.0` | 0.106.0 | not installed |
| neo | `==0.14.6` | 0.14.6 | not installed |
| probeinterface | `==0.5.0` | 0.5.0 | not installed |
| pynapple | `==0.11.4` | 0.11.4 | not installed |
| brainreg[napari] | `==1.0.17` | 1.0.17 (napari 0.10.0) | 1.0.15 (napari 0.8.0) |
| brainrender | `==2.2.4` | 2.2.4 (vedo 2026.6.3, vtk 9.7.2) | 2.2.1 |
| brainglobe-atlasapi | `>=3.1,<3.2` | 3.1.0 | 3.0.1 |
| opencv-python-headless | unpinned, **declare it** | 5.1.0.95 | (used by `register.py`, undeclared) |
| PyQt6 | via napari | 6.12.1 | 6.10.2, alongside PyQt5 5.15.11 |
| umap-learn | `>=0.5.7` | 0.6.0 | 0.5.12 |
| fastapi (web GUI, if chosen) | `>=0.115` | 0.166.0 (pydantic 2.14) | not installed |

Others (`statsmodels`, `joblib`, `tqdm`, `PyYAML`, `tifffile`, `networkx`, `mat73`, `mtscomp`, `npTDMS`, `tkfilebrowser`) have no conflicting constraints and can stay unpinned or floor-pinned.

### Sorting environment (`ks4-sort`)

| Package | Pin |
| --- | --- |
| python | 3.12 (3.11 also resolves, but matching the analysis env keeps one numpy/numba build) |
| kilosort | `kilosort @ git+https://github.com/MouseLand/Kilosort@0e07514` (no `[gui]`) |
| torch | `2.14.1+cu126` (or `+cu130`), or `2.15.0+cu132` if the driver supports CUDA 13.2; install from the matching `--index-url` |
| numpy, scipy, numba | same as the analysis env (resolved: 2.4.6, 1.18.1, 0.68.1) |
| faiss-cpu | 1.16.1 |

Until migration step 2 finishes, the analysis env also needs kilosort installed, because `kilosort4.py` and `io/npx.py` import it at module level. The pinned commit resolves inside the analysis set without changing any other version.

## Judgement calls

- **numpy 2.4 rather than 2.5.** The alternative is to keep numpy 2.5 and hold brainglobe-atlasapi at 3.0.1. That also resolves, but 3.0.1 has no cap only because it predates the problem upstream found; 3.1.0 is the maintainers' statement that numpy 2.5 is not supported. Moving to 2.4 also moves one step closer to UnitMatch upstream's tested numpy.
- **pandas 2.3 rather than 3.** Nothing in the set requires pandas 3, and pandas 3 resolves too. But UnitMatch upstream declares `<3`, and pandas 3's copy-on-write and string-dtype defaults are the kind of change that alters behaviour silently in Bombcell's and UnitMatch's table code. Moving back is free; staying on 3 needs a regression check on real data first.
- **Drop from `requirements.txt`:** `matplotloom` (never imported), `morphapi` (never imported; brainrender pulls it in), `PyQt5` (after `gui.py` is retired), `kilosort[gui]` (sorting env only, without the GUI extra).
- **Add:** `psutil` (Bombcell imports it but doesn't declare it), `opencv-python-headless` and `brainglobe-atlasapi` (imported by `register.py`).

## Other findings from the install test

- **Bombcell 0.89 crashes on import on Windows when stdout is not UTF-8.** `unit_quality_gui.py:19` prints an emoji at import. Under the default cp1252 code page with piped or redirected output (log files, subprocesses, a web server), `import bombcell` raises `UnicodeEncodeError`. Set `PYTHONUTF8=1` in the env (`conda env config vars set PYTHONUTF8=1`) or wrap the import.
- `tkfilebrowser` was last released in 2019. It installs and imports on 3.12 but should go once `run_ks4` stops opening dialogs (web GUI doc, "Interactive dialogs").
- `pydantic` emits a `json_encoders` deprecation warning from one of the napari/SI stack's models. Harmless until pydantic 3.

## How this was checked

1. `uv pip compile` of the full analysis set for Python 3.12 on `x86_64-pc-windows-msvc` and `x86_64-unknown-linux-gnu`: resolves on both.
2. Negative checks: numpy 2.5 with atlasapi 3.1 is unsatisfiable; Python 3.11 is unsatisfiable (brainreg); adding PyQt5 installs both Qt bindings.
3. The sorting set (kilosort `0e07514` + torch 2.15) resolves on 3.11 and 3.12.
4. A fresh venv from the resolved Windows lock, plus kilosort `0e07514` and an editable install of this repo: every library imports, and `pytest tests` passes (39 passed).

Not checked: CUDA sorting on a GPU, brainreg on real histology, the napari GUI opening, and pandas 3 against real Bombcell/UnitMatch output.
