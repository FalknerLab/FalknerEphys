# pynapple vs. In-House: Evaluation for the Falkner Lab Time-Series Layer

Review date: 2026-12-08. Living copy: the Claude Doc this file was exported from. This file is a snapshot for repo context; line numbers refer to the code as it stood on that date. Companion review: [`2026-12-08-spikeinterface-evaluation.md`](2026-12-08-spikeinterface-evaluation.md).

## Recommendation

**Keep `timeseries.py` as the lab's time layer, and use pynapple as an analysis library behind a thin, pinned bridge.** Don't adopt pynapple objects as the core. pynapple has no clock or drift fitting, which is the lab's central problem. Its windows and bins follow different conventions, and two core paths currently corrupt data silently. Its analysis functions, though, are better than the lab's own, and worth borrowing with explicit parameters.

This review read pynapple at commit `80d285c` (10 Nov 2026), with two parallel reviewers plus spot checks of the main findings.

- **pynapple and `timeseries.py` cover different halves of the problem.** pynapple has interval algebra, tuning curves, decoding, correlograms, PETHs, filters and NWB I/O. `timeseries.py` has clocks, drift fits, half-open windows and one shared grid. Neither replaces the other.
- **Don't trust pynapple's core time paths unguarded.** Unsorted timestamps are sorted without moving their data. Bin edges drift at bin sizes that aren't whole nanoseconds: 36 ms after 1 h of 30 kHz bins. 40 Hz and 1 kHz bins are exact. The bridge must sort, validate and pass explicit epochs.
- **Adopt with explicit parameters:** tuning curves, Skaggs information, CCGs, spike-path PETHs, Butterworth filtering, wavelets.
- **Reimplement:** the Bayesian decoder (20 lines; pynapple's lets unvisited bins win and can need tens of GB), shuffles, 40 Hz PETHs and event-triggered averages. Use `scipy.signal.welch` instead of its mean PSD.
- **The one gap on the lab side is an epoch type.** Write a small `Epochs` class (2–3 days), or use `nap.IntervalSet` through the bridge.
- **Fix in the lab's code regardless:** `modeling.bayesian_decode` is wrong in four ways, and `functional_connectivity` corrupts its input in place.
- **Dependency risk is moderate.** pynapple is alpha, its API changed in each minor release this year, and it has 1–3 maintainers. Confined to one optional module and pinned, that risk is contained.

## timeseries.py and pynapple, capability by capability

The two libraries solve different halves of the problem. `timeseries.py` owns clocks, drift and a shared grid with half-open windows. pynapple has none of that. Instead it offers interval algebra, I/O and a catalogue of analyses. Where they overlap, pynapple's conventions differ in ways that shift spike counts at bin and window edges.

| Capability | timeseries.py | pynapple | What differs |
| --- | --- | --- | --- |
| Sample index ↔ seconds | `Clock(fs, t0)` | None. Explicit float64 timestamp per sample | 2 h of 30 kHz data is about 1.7 GB of timestamps in pynapple |
| Drift fit from shared TTLs | `Clock.from_sync` | **None.** No sync, TTL or drift code anywhere | You fit clocks yourself and pass corrected times in |
| Frame times to a clock | `Clock.from_timestamps` | Pass raw frame times as `t` | No fit, no residual check |
| Window | `window`, half-open `[t_start, t_end)` | `restrict` / `get`, **closed** `[start, end]` | A spike exactly on the boundary lands in both adjacent pynapple windows |
| Shift | `shift` | None in core | Rebuild with `t + dt` |
| Linear sampling | `sample_at('linear')`, NaN outside | `interpolate` | pynapple **holds the edge value** outside the data instead of NaN |
| Nearest / previous | `sample_at('nearest' / 'previous')` | `value_from('closest' / 'before')` | Same tie rules; pynapple searches only within the same epoch |
| Bin-mean downsampling | `sample_at('mean')`, `resample` | `bin_average` | Grid anchored at the epoch start; edge drift bug (below) |
| Spikes from Kilosort samples | `SpikeTrains.from_samples` | Build `TsGroup({id: Ts(t)})` | Integer unit keys only |
| Spike counts | `bin`, bin i covers `[t_i − 0.5/fs, t_i + 0.5/fs)` | `count(bs, ep)`, bins `[lb, lb+bs)` stamped at centre | Matches only if you set `ep.start = t_start − 0.5/fs`. By default the grid starts at each unit's **first spike**, so different streams don't share a grid |
| Firing rate | `firing_rate`, edges padded with real neighbouring spikes, ±3 SD | `count` → `/bs` → `smooth` | pynapple zero-pads epoch edges (rate about halves at the edge), uses a ±50 SD kernel, and sets the kernel width from a support-based rate that is wrong with gaps |
| Overlap of streams | `overlap` | `IntervalSet.intersect` | Closed spans, defaulting to first/last sample |
| One shared grid for every stream | `align` | **None in one call** | Compose `count`, `bin_average` and `value_from` yourself and keep anchors consistent |
| Interval algebra (union, intersect, set difference, drop short epochs) | Not provided | `IntervalSet` | pynapple's real strength; inserts 1 µs gaps between touching epochs (below) |
| Analyses (tuning curves, decoding, CCGs, PETHs, filters, wavelets) | Not provided (`modeling.py` has its own) | `pynapple.process` | See the correctness section |
| NWB and Neo I/O | Not provided | `nap.load_file`, Neo interface | The Neo reader loads a full per-sample time vector |

### Two core bugs that corrupt data silently

- **Unsorted timestamps misalign data.** `TsIndex` sorts `t` with only a warning (`core/time_index.py:149-152`), but `Tsd` stores `d` unchanged (`core/time_series.py:225-236`). So `Tsd(t=[0,2,1], d=[a,b,c])` pairs time 1 with `b`. The warning can be switched off globally.
- **Bin edges drift when the bin size isn't a whole number of nanoseconds.** The binning loop rounds the left edge to 9 decimals after every step (`core/_jitted_functions.py:226-237`), so each 1/30000 s bin is slightly short and the error accumulates. The reviewer's re-implementation of that loop gives 36 ms of drift after 1 h at 30 kHz, with the last 36 ms of data dropped. At 40 Hz and 1 kHz bins the arithmetic is exact. At 30 Hz or 60 Hz it drifts by about 0.1 ms over 2 h. `count`, `bin_average` and event-triggered averages are all affected.

Two further core behaviours to know about:

- **Touching epochs get a 1 µs gap.** `end == next start` is shortened by 1 µs (`core/_jitted_functions.py:813-816`), and `split` always subtracts 1 µs (`core/interval_set.py:1038`). Trial epochs therefore never tile.
- **Some numpy operations re-stamp data without checking.** An operation that moves samples along the time axis without reporting it is re-wrapped with the original timestamps under "trusted construction" (`core/time_series.py:393-401`, added in 0.11.4). `np.apply_along_axis(np.flip, 0, tsd)` is an example.

## How pynapple is built

pynapple is about 21,000 lines in three packages: `core` 11.4k, `process` 5.1k and `io` 4.6k. Its tests are about the same size, 22k lines. Every object is a numpy array of data plus a float64 timestamp array in seconds and a `time_support` (an `IntervalSet`). Analyses are free functions in `process` that take those objects.

- **Objects.** `Ts` (timestamps only), `Tsd` (1-D), `TsdFrame` (2-D, with column metadata), `TsdTensor` (3-D or more), `TsGroup` (a dict of units with integer keys and a metadata table) and `IntervalSet`.
- **Time support.** Defaults to `[first sample, last sample]`, which is closed, so a regular stream spans (N−1)/fs rather than N/fs. `rate` is samples divided by support length, not a sampling rate. Any analysis that defaults `fs` to it is wrong whenever the support has gaps.
- **Units and precision.** Times in ms or µs are divided down to seconds and rounded to 9 decimals. Seconds are stored unrounded since 0.11.3. `time_index_precision` is fixed at 9 by a read-only property, despite a docstring calling it a setting (`core/config.py:110-119`).
- **numpy integration.** Element-wise ufuncs keep the type. `Tsd + Tsd` raises TypeError even when the timestamps are identical, so you work through `.values`. Sorting, `take` and all of `np.fft` are refused. Reductions over time return bare arrays.
- **Kernels.** All time operations run in numba. An optional JAX backend (`pynajax`, Python 3.11 and later) can replace convolution, binning and perievent.
- **I/O.** NWB through pynwb, Neo for raw formats, and a folder/file loader. The "Phy" loader reads spikes from NWB, not from a Phy folder.

### Dependencies

| Package | Used for | Needed for time semantics? |
| --- | --- | --- |
| numpy | Everything | Yes |
| numba | All time kernels | Yes |
| pandas | Imported at startup in four core modules; Series/DataFrame conversion | Yes, as a hard import |
| scipy | Filtering, convolution, decimation (lazy) | Only for `process` |
| neo | Raw-format I/O; loaded on `import pynapple` | No |
| pynwb (and h5py through it) | NWB I/O (lazy) | No |
| xarray | Tuning-curve and decoding outputs (lazy) | No |
| rich, tabulate | Display | No |

The classifiers list Python 3.8–3.10. CI tests 3.8–3.11 on Linux, macOS and Windows. FalknerEphys runs up to 3.12, which pynapple's CI never exercises.

## Correctness of pynapple's analysis functions

pynapple's analysis maths is mostly right, and better than the lab's own versions. Its weak spots are defaults and multi-epoch edges: unvisited bins, gaps between epochs, NaNs and float bin counts. Every family the lab would use is "adopt and verify". Two need workarounds before use: Bayesian decoding and shuffles.

Paths are relative to `pynapple/process/`.

| Family | What it computes | Trust | Verdict for this lab |
| --- | --- | --- | --- |
| Bayesian decoding (`decode_bayes`) | Zhang 1998 Poisson decoder, log domain with max-subtraction, uniform prior by default | Medium-high | **Adopt and verify.** Correct maths, and it replaces the lab's `modeling.py` decoder, which is wrong in four ways (below). Use `uniform_prior=False` or mask unvisited bins. Feed spike counts only. For long sessions, reimplement as a matrix product to avoid the memory blowup. |
| Tuning curves, spike path (`compute_tuning_curves`) | Occupancy-normalised histogram; position looked up at each spike with `value_from` (closest sample) | Medium-high | **Adopt and verify.** Always pass `range=` and `fs=40`. NaN-pad dropped SLEAP frames instead of deleting them. |
| Tuning curves, continuous path | Same, on rate time series | Low | **Skip.** A NaN rate sets its bin to 0 (`tuning_curves.py:323`), and unsampled bins come out 0 instead of NaN. |
| Mutual information (Skaggs 1993) | I = Σ pᵢ λᵢ log2(λᵢ/λ̄), bits/s and bits/spike | Medium | **Adopt and verify.** The formula is right. The mean rate defaults to spikes / session time rather than Σ pᵢλᵢ, which biases bits/spike when frames are NaN or out of range. Pass `rates=` yourself. There is no bias correction, so add a shuffle null. |
| Cross- and auto-correlograms | Numba two-pointer sweep; Hz, normalised to the target's rate by default | Medium | **Adopt and verify.** Pairs are counted across gaps between epochs. The autocorrelogram's whole zero-lag bin is set to 0 (`correlograms.py:240-242`, marked "Bug here" in the source), so don't use it for refractory QC. Bin count uses float `//`, so check the lag axis. |
| PETH, spike path (`compute_perievent`) | Spike times relative to each event, closed window | High | **Adopt.** Restrict spikes to your epochs first (it only restricts the events). |
| PETH, continuous path | Snaps each event to the nearest sample | Medium | **Reimplement** with `TimeSeries.sample_at`. At 40 Hz, snapping adds up to ±12.5 ms of silent jitter. |
| Event-triggered average | Hankel-style sum over binned events | Medium-low | **Skip near gaps or NaNs.** Edge and NaN bins add 0 but still count in the denominator, which biases the average toward 0. |
| Randomisation (`shift_timestamps`, `resample`, `shuffle_ts_intervals`) | Uniform shift, resample, ISI shuffle | Low-medium | **Reimplement** a per-epoch circular shift (about 10 lines). The default `mode="drop"` discards about half the spikes, `wrap` wraps across gaps, and `TsGroup` resampling puts every spike into the first epoch only. |
| Butterworth filter | SOS `sosfiltfilt` per epoch, zero phase | High | **Adopt.** The cutoff is at −6 dB, because the filter runs forward and backward. |
| Windowed-sinc filter | Blackman window per epoch | Medium | **Verify.** Transition width is a fraction of fs: 600 Hz at 30 kHz by default. |
| Periodogram (`compute_power_spectral_density`) | Rectangular window, single epoch | High | **Adopt.** |
| Mean PSD (`compute_mean_power_spectral_density`) | Welch-like, Hamming window | Low | **Skip; use `scipy.signal.welch`.** It divides by `fs·N` rather than `fs·Σw²` (`spectrum.py:299`), so absolute power is low by about 4 dB. The test reimplements the same formula, so it cannot catch this. |
| Morlet wavelets | PyWavelets `cmor` convention, L1 norm | Medium | **Adopt and verify** the amplitude scale. No cone-of-influence masking. |
| Hilbert phase/amplitude | `scipy.signal.hilbert` on the whole array | Low | **Apply per epoch yourself.** It ignores epochs, giving artefacts at every gap. |
| Time warping | Counts in trial-normalised bins | Medium | **Adopt and verify.** It returns counts in bins of unequal duration, so divide by duration yourself. |

### The two findings that would change results

- **Under the default uniform prior, unvisited spatial bins win the decode in quiet time bins.** Their rate-map entries are NaN, so `np.nansum` gives them log-likelihood 0. Every visited bin scores below 0 when few spikes arrive (`decoding.py:393`). The tests miss it because every fixture visits every bin.
- **The decoder builds a T × X × N array** with `np.tile` (`decoding.py:388`). Thirty minutes at 50 ms bins, a 30 × 30 arena and 200 units is about 52 GB. The equivalent `counts @ log(λ).T − τΣλ` needs O(T·X).

### What pynapple exposes in the lab's own code

- **`bayesian_decode` is wrong in four ways.** It applies a Poisson likelihood to z-scored rates. It multiplies probabilities without logs and underflows to NaN, then 0. It applies the occupancy prior once per unit instead of once. It computes occupancy on train and test data together, which leaks.
- **`functional_connectivity` rotates a view in place** (`modeling.py:468-474`). It corrupts `fr_data` for every later pair, and it only loops over the first 50 units.

Test coverage is broad (about 22,000 test lines), but fixtures are exact toy cases. There are no tests for NaNs, unvisited bins or gaps between epochs, which is exactly where the bugs above live.

## Pros and cons of depending on pynapple

As an analysis library called from lab code, pynapple pays for itself: its decoder, tuning curves and correlograms are better than what `modeling.py` has now. As the lab's time layer it does not. It cannot fit clocks, its windows and bins follow different conventions, and two of its core paths corrupt data silently.

### What pynapple gives you

| Benefit | Why it matters here |
| --- | --- |
| Interval algebra (`IntervalSet`: union, intersect, difference, drop short epochs, split) | `timeseries.py` has no epoch type at all. Trials, behaviour states and exclusion periods all need one |
| A Bayesian decoder with correct Poisson maths in the log domain | Replaces the lab's `bayesian_decode`, which is wrong in four ways |
| Tuning curves, Skaggs information, CCGs, spike-path PETHs, Butterworth filtering, wavelets | Saves writing and testing about 1,000 lines of analysis code |
| Fast numba kernels, with an optional JAX backend | Faster than plain numpy on large spike sets |
| NWB I/O through pynwb | Useful if the lab ever shares data in NWB |
| MIT license, about 22,000 lines of tests, CI on three operating systems | Better tested than most lab code |
| Growing community use (Flatiron Institute, many labs) | Students may already know it |

### What it costs

| Cost | Evidence |
| --- | --- |
| No clock or drift layer | No `Clock`, sync or TTL code anywhere. The lab's core problem stays lab code regardless |
| Different time conventions | Closed windows, bins anchored at the epoch start or first spike, edge values held when interpolating, 1 µs gaps between touching epochs |
| Silent data corruption in core | Unsorted timestamps misalign data. Bin edges drift at bin sizes that aren't whole nanoseconds (30 kHz, 30 Hz, 60 Hz) |
| Alpha status and API churn | Classifier "3 - Alpha". Five releases from Mar to Aug 2026. 0.10 deprecated the 1-D/2-D tuning-curve and decoding functions; 0.11 renamed or replaced perievent functions; 0.11.4 rewrote construction internals. 15 deprecation call sites today |
| Recent correctness fixes in kernels | 0.11.2 fixed out-of-bounds reads and segfaults in six numba kernels, including one that "could silently return wrong results" |
| Bus factor of 1–3 | `CODEOWNERS` is a single maintainer (G. Viejo); `doc/about.md` names three Flatiron leads |
| Dependency footprint | pandas, numba, scipy, neo, pynwb, h5py, xarray, rich and tabulate are all required installs, although only numpy, numba and pandas serve the time semantics |
| Memory model | An explicit timestamp per sample. Fine for spikes and 40 Hz behaviour, heavy for raw 30 kHz data |

### Is it bloat?

Less so than SpikeInterface: pynapple is 21,000 lines, and most of `process` matches analyses the lab actually runs. The bloat is in I/O. neo, pynwb and xarray are required for features the lab does not need, and `import pynapple` loads neo eagerly.

## What to own, adopt or bridge

Keep everything about time in `timeseries.py`. Add a one-way bridge that hands pynapple objects built on your grid to the analyses worth borrowing. Reimplement the handful of functions whose bugs sit on the lab's main path.

Effort figures are approximate, in one developer's days, including a test against a reference.

| Component | Decision | Effort |
| --- | --- | --- |
| Clocks, drift fitting, sync (`Clock`, `from_sync`, `from_timestamps`) | **Own.** pynapple has nothing here | Already owned; 3–5 days to add TTL edge extraction and piecewise fits |
| Windows, binning, rates, resampling, `align` | **Own.** Keep half-open windows and the shared grid as the source of truth | 0 |
| Epochs and interval algebra | **Own a small `Epochs` type** (sorted half-open intervals with union, intersect, difference, drop short epochs), about 150 lines. Or adopt `nap.IntervalSet` behind the bridge, accepting closed ends and 1 µs gaps | 2–3 days to own |
| Bridge `falknerephys/bridge/pynapple.py` | **Build.** `to_tsgroup(SpikeTrains)`, `to_tsd(TimeSeries)` and `from_pynapple(...)`. Always sort and validate times first, and always pass an explicit epoch whose start is `t_start − 0.5/fs` so pynapple's grid matches yours. Pin the pynapple version | 1–2 days |
| Tuning curves and Skaggs information | **Adopt through the bridge**, passing `range=`, `fs=` and `rates=` explicitly, and add a shuffle null | 1 day of tests |
| Bayesian decoding | **Reimplement in about 20 lines**, using pynapple's formula as the reference: `counts @ log(λ).T − τΣλ`, unvisited bins masked, occupancy or uniform prior. This replaces `modeling.bayesian_decode` and avoids the T×X×N memory blowup | 1–2 days |
| Cross- and auto-correlograms | **Adopt through the bridge**, computed per epoch and summed. Own a 20-line ISI histogram for refractory QC | 1 day |
| PETH, spike path | **Adopt**, after restricting spikes to the epochs yourself | 0.5 day |
| PETH on 40 Hz behaviour, event-triggered averages | **Own**, using `TimeSeries.sample_at` with interpolation and NaN-aware averaging | 1 day |
| Shuffles and nulls | **Own** a per-epoch circular shift | 0.5 day |
| Butterworth filtering, single-epoch periodogram, wavelets | **Adopt**, or call scipy directly | 0 |
| Mean PSD, Hilbert across epochs, continuous tuning curves | **Don't use.** Use `scipy.signal.welch`, and Hilbert per epoch | 0 |
| NWB and Neo I/O | **Skip** unless the lab starts sharing NWB. SpikeGLX reading goes through the SI adapter or the lab's own reader | 0 |

### Migration steps

1. **Freeze the time conventions.** Write the conventions in `timeseries.py`'s module docstring as a short spec, with tests at each boundary case pynapple handles differently: a spike exactly on a window end, touching epochs, and a stream starting mid-bin.
2. **Add `Epochs` to `timeseries.py`**, or decide to use `nap.IntervalSet` through the bridge. That is the one real gap on the lab side.
3. **Build the bridge** as an optional `analysis` extra. It is the only module that imports pynapple. Unit tests check that a round trip preserves every timestamp and that binning matches `SpikeTrains.bin`.
4. **Replace `modeling.bayesian_decode`** with the 20-line log-domain decoder, tested against `nap.decode_bayes` on a fully visited arena. Fix `functional_connectivity`'s in-place view bug at the same time.
5. **Move tuning curves, information, CCGs and spike PETHs onto pynapple through the bridge.** Keep each call's explicit `range`, `fs`, `rates` and epochs in one wrapper per analysis, so defaults never leak in.
6. **Re-check at each pynapple release** by running the bridge tests before bumping the pin. Report the two core bugs upstream; if they are fixed, the bridge's defensive sort and epoch anchoring can be relaxed.

## Sources

- [pynapple](https://github.com/pynapple-org/pynapple), commit `80d285c`, cloned 8 Dec 2026; `pyproject.toml`, `doc/releases.md`, `.github/`
- FalknerEphys `falknerephys/timeseries.py`, `tests/test_timeseries.py` and `falknerephys/modeling.py` at the state of 8 Dec 2026
