# Feature: probe and shank segmentation from registered histology

Living context file for the probe/shank segmentation (`probe_tracks.py`), which replaced `register.auto_segment_tracks` and `register.manual_segment_tracks` (removed 2026-12-11). Update it as decisions are made; record them in the log at the bottom.

## Goal

From a brainreg registration (the sample warped into the atlas, `downsampled_standard.tiff`, 25 µm, `asr`), find each probe's shank tracks, their tips, and the atlas position and region of every recorded channel. Automatic first; manual (clicked points) uses the same model and output. Works for NP1 (1 shank), NP2 4-shank, and several probes in one brain.

## What the example shows (`example0`, 2026-12-11)

Measured on `brainreg/downsampled_standard.tiff` of `DAE012_chan1.tiff` (NP2013 4-shank):

- Threshold 350 isolates the tracks: in every horizontal plane from DV 100 to 245 there are exactly four blobs, 200–290 µm apart in AP and within about ±50 µm in ML.
- Grouping touching voxels into whole tracks fails: one track merges with a bright blob at the brain surface. Blob centres taken plane by plane work.
- Tracks end at DV 242–255 (about 6.1–6.4 mm), not all at the same depth.
- The shanks are not quite parallel in the atlas: AP slopes 0.19, 0.25, 0.27, 0.29 per DV, i.e. tissue distortion and registration warp.
- The old manual file (`brainreg/shank_locations.npz`, from an older registration) puts channels 6–85 µm off the measured tracks, mostly in AP. Its slopes (0.21–0.25) are about right.
- probeinterface (`io.probe`) gives the geometry from the `.meta`: shank tips (NP2013: 4, 250 µm apart), each contact's height above its tip (the tip is 217 µm below the lowest electrode), shank thickness. The old code puts channels at `tip - yc` from a JSON map, leaving out the tip offset (about 200 µm).

## Problems with the old code

- `auto_segment_tracks`: 4 shanks hard-coded; keeps the four biggest clusters in a ±25-voxel box around the signal's mean; copies voxels as a weighting trick and clusters with single linkage (memory grows with the square of the points); ordering by tip position; channels from a JSON map without the tip offset.
- `manual_segment_tracks`: each shank's top point combines a click in the top-down view (AP, ML) with a separate click in the side view (AP, DV), paired only by click order, so they need not be the same physical point; 4 shanks hard-coded (`[:4]`); saves only the AP slope, so the lines can't be rebuilt from the file.

## Design

New module `falknerephys/probe_tracks.py` (numpy/scipy; atlas library imported only when needed). `register.py` keeps brainreg and the viewers.

**Probe geometry** from the recording's `.meta` through `io.probe` (probeinterface): number of shanks, their spacing in the probe plane, tip offset below the contacts, contact positions. No shank count or spacing is assumed in code.

**Model.** A probe is a comb of N shanks in one plane (NP1: N = 1, a single line), fitted with: insertion direction (2 angles), rotation of the shank plane about it (1), position (2), a spacing scale within limits (about 0.7–1.4, for warp), and the tip depth. Then each shank is refined on its own as a smooth curve (low-order polynomial in depth), with **liberal** limits on how far it may leave the comb (decision 3). The fit reports each shank's departure from the comb, the spacing found against the expected spacing, and the spread of tip depths.

**Automatic pipeline** (each stage a public function, tested on its own):
1. Mask: voxels above `min_sig` (default 350, or a percentile of the in-brain signal), inside the brain (atlas annotation, slightly dilated), small specks dropped.
2. Track points: slice across the mask's main direction (horizontal planes for near-vertical probes) and take each slice's intensity-weighted blob centres.
3. Fit (`fit_probe`): the starting direction is the best-supported straight line through the points (RANSAC; one vote per blob, so bright glow can't outweigh a faint track). The comb's offset and spacing scale come from a grid search across the shank plane, then a few robust rounds refit direction, plane and spacing from the shanks' centres. Each shank is then **traced** from its deepest points (where tracks are cleanest, away from surface glow) up and down, one point at a time, against a line through its nearby points; a point claimed by two shanks goes to the nearer. Each shank's curve is a ridge polynomial (degree 2) in depth off its comb line, capped at `max_bend_um` (300); beyond its points it runs parallel to the probe.
4. Tips: by default where the signal ends along each fitted shank, with smoothing, gaps under `gap_um` (150) bridged, and never shallower than the deepest point traced on that shank (decision 2). Optional per-probe **insertion depth** (µm from the brain surface along the track, e.g. from surgery notes): the tip is placed at that depth from where the track enters the brain (atlas surface), and the signal's end is reported next to it.
5. Shank identity: histology can't tell a probe from its mirror image, so the order is a **per-probe setting, default posterior to anterior** (`PostToAnt`: shank 0 most posterior) (decision 1). Stored with the result.
6. Channels, per recording: each channel's (x, y, shank) from that recording's `.ap.meta`, so the recorded bank is used. Position = along its shank's fitted curve from the tip by (y − tip y) of arc length, plus x within the shank plane. Region from the atlas. Output table (`channel_locations`): channel, shank, x/y on the probe, AP/DV/ML µm, depth along the track from the brain entry, region, and optionally the image signal at the channel.

**Several probes.** The user gives each probe's `.meta` (and its shank order). `detect_probes` counts probe-like groups first: track points split by single linkage across the shared direction (RANSAC line, not PCA), cut at 400 µm, small groups dropped; each with a rough shank count (the most common number of blobs per slice) and its deepest point. Segmenting several probes uses those groups, matched to the probes by `near_um` hints (Hungarian) or left to right by ML; if the count differs from the probes given it stops and says what it found. One probe given but a second sizeable group seen: the largest group is fitted, with a warning. Tested on synthetic volumes until real multi-probe histology exists. Automatic suggestion: group track points by direction and position and check the grouping fits the expected shank counts; if not, stop and ask instead of guessing. Which probe is `imec0`/`imec1` is the user's label (or a hint such as hemisphere). Tested on synthetic volumes until real multi-probe histology exists.

**Files.** Tracks belong to the histology: `probe_tracks.json` in the brainreg folder (curves, tips, quality, settings, geometry used). Channel locations depend on the recorded bank: `channel_locations.tsv` next to the sorting, where `load_phy` can find it later. A reader converts old `shank_locations.npz`.

**Manual mode** (`fit_manual`, built 2026-12-11): every click is a full 3D point (a plane index plus a position in it, `plane_point`), from the Register tab's slice views, so nothing is paired across views. Clicks go through the same comb-and-curve fit (`fit_probe(robust=False, points_per_degree=1)`: PCA start, every point kept, two points per shank give a straight line through both) and give the same output. Each click may name its shank (else the nearest shank of the comb, or of a fit to the named ones) and may mark the tip; a shank's tip is its marked click, else its deepest point (or the signal's end, or the insertion depth). With a saved automatic track as `base`, clicks correct it: its points join the clicks (clicks weigh 10x), so one marked click can move a tip. Clicks are saved with the registration (`probe_clicks.json`; `add_click`, `remove_click`, `clear_clicks`) and fitted by `segment_clicks`.

**GUI** (built 2026-12-11; `web-gui.md`, "Register tab"): per probe its `.meta`, shank order, insertion depth box and track group; threshold; Count probes; automatic segmentation as a job; manual clicks and fitting; tracks, tips and clicks drawn on the slice views (with zoom) and in the 3D page; channel tables with regions.

The old `auto_segment_tracks` / `manual_segment_tracks` / `show_shank_tracks` are removed. The 3D views (`register._registered_scene`) draw saved tracks; the CLI `-brainreg stack.tiff [probe.ap.meta ...]` (`register.register_probes`) registers, segments automatically, writes channel tables and opens brainrender. Old `shank_locations.npz` files are read by `tracks_from_legacy`.

## Tests

- Synthetic volumes: NP1 and NP2 combs drawn with known angles, tips, warp and bent shanks, plus noise, gaps, a merged surface blob, staggered tips, and two probes. The fit must recover angles, spacing, tips and channel positions within set tolerances.
- Real example (`test_real_data.py`): 4 tracks; AP slopes about 0.19–0.29; tips at DV 242–255; spacing about 200–290 µm; within about 100 µm of the old manual file.
- A quality-check figure (projections with tracks, tips and channels, like the 2026-12-11 scratch plot) as a library function.

## Build order

1. Probe geometry from `io.probe` (shanks, spacing, tip offset).
2. Synthetic volumes.
3. Mask and track points.
4. Comb fit and per-shank refinement.
5. Tips (signal end; insertion depth option).
6. Channel table and regions.
7. Saving and reading files (including old `.npz`).
8. Real-example check and the quality-check figure.

Then manual mode, the GUI, multi-probe detection (all done 2026-12-11).

## Decision log

- 2026-12-11: Plan agreed. Shank order is selectable per probe, default posterior to anterior (`PostToAnt`). Tip depth defaults to where the signal ends, with an optional manual insertion depth per probe. Shanks are fitted as a comb with liberal per-shank distortion (smooth curves), since shanks are often distorted in tissue. Automatic segmentation first; manual mode uses the same model with clicked 3D points.
- 2026-12-11: Automatic segmentation built (`probe_tracks.py`, `io.probe.probe_layout`). Per-shank RANSAC was replaced by tracing each shank from its deep end: on `example0` the shanks are unevenly spaced (shank 0 to 1 about 300 µm, the others about 200 µm), so nearest-comb-line assignment starved shank 0 and bent its curve toward the surface glow. Tips are never shallower than the deepest traced point (a curve end ~60 µm off a thin track made the profile stop short). The channel table reports depth along the track and the signal at each channel instead of a "distance to the track". On `example0`: slope 0.274 AP/DV, spacing scale 0.82, tips at DV voxels 246–253, shanks within ~70 µm of per-plane blob centres, old manual lines 56–98 µm (median) from the new tracks. Not yet done: manual mode, GUI, automatic probe count, removing the old functions.
- 2026-12-11: Manual mode, probe counting, the GUI and the CLI built; old segmentation removed. `main_axis` now uses a RANSAC line through the masked voxels (two probes far apart made the principal axis ML, so points were sliced the wrong way). Channel tables go into the probe's Phy folder when it has been sorted, else the registration folder. In the GUI, clicks are saved by the server so the front end only draws and forwards (axis, plane, row, col).
