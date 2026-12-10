import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import falknerephys.vendor.unitmatch.UnitMatchPy.extract_raw_data as erd
from joblib import Parallel, delayed

from falknerephys.plotting import venn2
from falknerephys.timeseries import Clock, SpikeTrains


def __getattr__(name):
    # Kilosort code moved to falknerephys.kilosort4 (2026-12-09). Imported lazily so that
    # loading spikesort (e.g. for load_phy) no longer pulls in kilosort/torch.
    if name in ('run_ks4', 'find_bins_no_ks', 'PROBE_MAP_DIR'):
        import warnings
        warnings.warn(f"falknerephys.spikesort.{name} moved to falknerephys.kilosort4.{name}",
                      DeprecationWarning, stacklevel=2)
        from falknerephys import kilosort4
        return getattr(kilosort4, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def load_phy(phy_path, offset_s=0, ephys_hz=30000, return_table=False, use_bombcell=False, clock=None,
             as_spiketrains=False):
    """
    Load curated 'good' units from a Kilosort/Phy output folder.

    Spike sample indices are converted to seconds with a :class:`~falknerephys.timeseries.Clock`:
    ``t = (sample / ephys_hz) - offset_s`` by default. All spikes are kept, including any
    that fall before the offset (they get negative times); window them afterwards if needed.

    Parameters
    ----------
    phy_path : str
        Directory containing all Phy output files.
    offset_s : float, optional
        Seconds subtracted from every spike time (e.g. ephys start relative to the reference).
    ephys_hz : float, optional
        Recording sampling rate. Ignored if ``clock`` is given.
    return_table : bool, optional
        Legacy output: return ``(unit_dict, cluster_info_rows)``.
    use_bombcell : bool, optional
        Select good units from the ``bombcell/`` subfolder instead of manual Phy labels.
    clock : Clock, optional
        Full ephys clock (e.g. fitted with ``Clock.from_sync`` to correct drift).
        Overrides ``ephys_hz`` and ``offset_s``.
    as_spiketrains : bool, optional
        Return a :class:`~falknerephys.timeseries.SpikeTrains` with per-unit ``info``
        ('amp', 'depth', 'shank', 'channel') when ``cluster_info.tsv`` is present.

    Returns
    -------
    SpikeTrains
        If ``as_spiketrains``.
    (unit_dict, cluster_info_rows)
        If ``return_table``.
    (unit_dict, amps, depths, shanks, chans)
        Otherwise. ``unit_dict`` is ``{unit_id_str: spike_times_s}``; the metadata arrays
        are aligned with its key order (None if ``cluster_info.tsv`` is missing).
    """
    if clock is None:
        clock = Clock(ephys_hz, t0=-offset_s)

    # Load spike data from Phy folder
    spks = np.load(os.path.join(phy_path, 'spike_times.npy'))
    spk_ids = np.load(os.path.join(phy_path, 'spike_clusters.npy'))
    good_units = np.loadtxt(os.path.join(phy_path, 'cluster_group.tsv'), delimiter='\t', skiprows=1, dtype=str, ndmin=2)
    info_path = os.path.join(phy_path, 'cluster_info.tsv')
    clus_info = None
    if os.path.isfile(info_path):
        clus_info = np.loadtxt(info_path, delimiter='\t', skiprows=1, dtype=str, ndmin=2)

    bc_path = os.path.join(phy_path, 'bombcell')
    if use_bombcell and os.path.exists(bc_path):
        from bombcell import load_bc_results
        from bombcell.quality_metrics import get_quality_unit_type

        param, quality_metrics, _ = load_bc_results(bc_path)
        unit_type, unit_type_string = get_quality_unit_type(param, quality_metrics)
        keep_clus = np.where(unit_type_string == 'GOOD')[0]
    else:
        if use_bombcell:
            print('Did not find the bombcell folder -> reverting to manual labels...')
        # Only keep the ones labeled good from the tsv
        keep_clus = good_units[good_units[:, 1] == 'good', 0].astype(int)
    keep_clus = [int(c) for c in keep_clus]

    st = SpikeTrains.from_samples(spks, spk_ids, clock, unit_ids=keep_clus)
    st = SpikeTrains({str(c): st[c] for c in keep_clus}, name=os.path.basename(os.path.normpath(phy_path)))

    # cluster_info rows in the same order as the units
    good_info = None
    if clus_info is not None:
        row_of = {int(cid): i for i, cid in enumerate(clus_info[:, 0])}
        good_info = clus_info[[row_of[c] for c in keep_clus], :]

    if return_table:
        return st.to_dict(), good_info

    if good_info is None:
        amps = depths = shanks = chans = None
    else:
        depths = good_info[:, 6].astype(float)
        shanks = good_info[:, 10].astype(float).astype(int)
        amps = good_info[:, 1].astype(float)
        chans = good_info[:, 5].astype(float).astype(int)

    if as_spiketrains:
        if good_info is not None:
            st.info = {'amp': amps, 'depth': depths, 'shank': shanks, 'channel': chans}
        return st
    return st.to_dict(), amps, depths, shanks, chans


def run_bombcell(raw_path, meta_path, phy_path, ks_version=4, do_plots=True):
    from bombcell import run_bombcell, get_default_parameters
    bc_path = os.path.join(phy_path, 'bombcell')
    param = get_default_parameters(phy_path,
                                      raw_file=raw_path,
                                      meta_file=meta_path,
                                      kilosort_version=ks_version)
    param['plotGlobal'] = do_plots
    quality_metrics, param, unit_type, unit_type_string = run_bombcell(phy_path, bc_path, param)
    return quality_metrics, param, unit_type, unit_type_string


def compare_bombcell_manual(phy_path, ax=None):
    from bombcell import load_bc_results
    from bombcell.quality_metrics import get_quality_unit_type
    if ax is None:
        ax = plt.gca()
    bc_path = os.path.join(phy_path, 'bombcell')
    param, quality_metrics, _ = load_bc_results(bc_path)
    unit_type, unit_type_string = get_quality_unit_type(param, quality_metrics)
    _, phy_info = load_phy(phy_path, return_table=True)
    man_good = phy_info[:, 0].astype(int)
    bc_good = np.where(unit_type_string == 'GOOD')[0]
    man_bc = set(man_good).intersection(set(bc_good))
    n_man, n_bc, n_both = len(man_good) - len(man_bc), len(bc_good) - len(man_bc), len(man_bc)
    venn2(n_man, n_bc, n_both, labels=('Manual', 'Bombcell'), ax=ax)
    return len(man_good), len(bc_good), n_both


def _write_extraction_params(ks_dir, sample_amount, spike_width, samples_before, only_good):
    import json
    from falknerephys.unitmatch import EXTRACTION_FILE
    with open(os.path.join(ks_dir, 'RawWaveforms', EXTRACTION_FILE), 'w') as f:
        json.dump({'sample_amount': sample_amount, 'spike_width': spike_width, 'samples_before': samples_before,
                   'extract_good_units_only': only_good}, f, indent=2)


def prep_raw_unitmatch(folds, only_good = True):
    """
    Extract average raw waveforms for UnitMatch into ``<phy>/RawWaveforms/`` for each session.

    Each entry of ``folds`` is a Phy folder or a recording folder holding exactly one sorting
    (see ``docs/features/recording-format.md``). The raw ``.ap.bin`` and ``.ap.meta`` are the
    ones next to the Phy folder; any SpikeGLX run name works. All sessions are checked before
    any extraction starts, so a sorted-only session (no ``.ap.bin``) fails up front.
    """
    from falknerephys.io.recording import find_sorting, probe_files_for_sorting
    KS_dirs = []
    data_paths = []
    meta_paths = []
    for f in folds:
        ks_dir = find_sorting(f)
        ap_bin, ap_meta = probe_files_for_sorting(ks_dir)
        if ap_bin is None:
            raise FileNotFoundError(f"UnitMatch needs the raw .ap.bin next to {ks_dir} to extract waveforms, "
                                    f"but there is none (found .meta: {ap_meta})")
        data_paths.append(str(ap_bin))
        meta_paths.append(str(ap_meta))
        KS_dirs.append(str(ks_dir))

    # Set Up Parameters
    sample_amount = 1000  # for both CV, at least 500 per CV
    spike_width = 82  # assuming 30khz sampling, 82 and 61 are common choices, covers the AP and space around needed for processing
    samples_before = 20
    samples_after = spike_width - samples_before
    half_width = np.floor(spike_width / 2).astype(int)
    max_width = np.floor(spike_width / 2).astype(
        int)  # Size of area at start and end of recording to ignore to get only full spikes
    n_channels = 384  # neuropixels default

    n_sessions = len(KS_dirs)  # How many session are being extracted
    spike_ids, spike_times, good_units, all_ids = erd.extract_KS_data(KS_dirs, extract_good_units_only=only_good)

    if only_good:
        for sid in range(n_sessions):
            # Load metadata
            meta_data = erd.read_meta(Path(meta_paths[sid]))
            n_elements = int(meta_data['fileSizeBytes']) / 2
            n_channels_tot = int(meta_data['nSavedChans'])

            # Create memmap to raw data, for that session
            data = np.memmap(data_paths[sid], dtype='int16', shape=(int(n_elements / n_channels_tot), n_channels_tot))

            # Remove spikes which won't have a full waveform recorded
            spike_ids_tmp = np.delete(spike_ids[sid], np.logical_or((spike_times[sid] < max_width),
                                                                    (spike_times[sid] > (data.shape[0] - max_width))))
            spike_times_tmp = np.delete(spike_times[sid], np.logical_or((spike_times[sid] < max_width), (
                        spike_times[sid] > (data.shape[0] - max_width))))

            # Might be slow extracting sample for good units only?
            sample_idx = erd.get_sample_idx(spike_times_tmp, spike_ids_tmp, sample_amount, units=good_units[sid])

            avg_waveforms = Parallel(n_jobs=-1, verbose=10, mmap_mode='r', max_nbytes=None)(
                delayed(erd.extract_a_unit_KS4)(sample_idx[uid], data, samples_before, samples_after, spike_width,
                                                n_channels, sample_amount)
                for uid in range(good_units[sid].shape[0])
            )
            avg_waveforms = np.asarray(avg_waveforms)

            # Save in file named 'RawWaveforms' in the KS Directory
            print(good_units[sid])
            erd.save_avg_waveforms(avg_waveforms, KS_dirs[sid], all_ids, good_units[sid], extract_good_units_only=True)
            _write_extraction_params(KS_dirs[sid], sample_amount, spike_width, samples_before, only_good)

    else:
        for sid in range(n_sessions):
            # Extracting ALL the Units

            n_units = len(np.unique(spike_ids[sid]))

            # Load metadata
            this_path = meta_paths[sid]
            meta_data = erd.read_meta(Path(this_path))

            n_elements = int(meta_data['fileSizeBytes']) / 2
            n_channels_tot = int(meta_data['nSavedChans'])

            # Create memmap to raw data, for that session
            data = np.memmap(data_paths[sid], dtype='int16', shape=(int(n_elements / n_channels_tot), n_channels_tot))

            # Remove spikes which won't have a full waveform recorded
            spike_ids_tmp = np.delete(spike_ids[sid], np.logical_or((spike_times[sid] < max_width),
                                                                    (spike_times[sid] > (data.shape[0] - max_width))))
            spike_times_tmp = np.delete(spike_times[sid], np.logical_or((spike_times[sid] < max_width), (
                        spike_times[sid] > (data.shape[0] - max_width))))

            # Extract sample indices for all units
            sample_idx = erd.get_sample_idx(spike_times_tmp, spike_ids_tmp, sample_amount,
                                            units=np.unique(spike_ids[sid]))

            avg_waveforms = Parallel(n_jobs=-1, verbose=10, mmap_mode='r', max_nbytes=None)(
                delayed(erd.extract_a_unit_KS4)(sample_idx[uid], data, samples_before, samples_after, spike_width,
                                                n_channels, sample_amount)
                for uid in range(n_units)
            )
            avg_waveforms = np.asarray(avg_waveforms)

            # Save in file named 'RawWaveforms' in the KS Directory
            erd.save_avg_waveforms(avg_waveforms, KS_dirs[sid], all_ids, good_units[sid])
            _write_extraction_params(KS_dirs[sid], sample_amount, spike_width, samples_before, only_good)


def load_unitmatch(fold0, fold1, only_good=True, use_bombcell=False):
    """Load RawWaveforms for two sessions. See :func:`falknerephys.unitmatch.load_sessions`."""
    from falknerephys.unitmatch import load_sessions
    waveform, channel_pos, session_id, session_switch, within_session, good_units, param, _ = load_sessions(
        [fold0, fold1], only_good=only_good, use_bombcell=use_bombcell)
    return channel_pos, waveform, session_id, session_switch, within_session, good_units, param


def run_unitmatch(fold0, fold1, only_good=True, thresh=0.75, use_bombcell=False, use_dum=True, model=None,
                  out_dir=None, device="cpu"):
    """
    Match units between two sessions with the vendored UnitMatch (``use_dum=False``) or
    DeepUnitMatch (default).

    Writes ``unitmatch_provenance.json``, ``match_prob.npy`` and ``unit_ids.csv`` to ``out_dir``
    (default ``<fold0>/unitmatch``). See :func:`falknerephys.unitmatch.match_sessions`.

    Returns
    -------
    (inds0, inds1, cluster_ids0, cluster_ids1, waveforms0, waveforms1)
        Unit indices of matched pairs within each session, their Kilosort cluster ids, and the
        first-half average waveforms of the matched units.
    """
    from falknerephys.unitmatch import match_sessions, between_session_matches
    res = match_sessions([fold0, fold1], out_dir=out_dir, use_dum=use_dum, model=model, thresh=thresh,
                         only_good=only_good, use_bombcell=use_bombcell, device=device)
    i0, i1, ids0, ids1 = between_session_matches(res, 0, 1)
    n0 = int(np.sum(res["session_id"] == 0))
    wf = res["waveform"]
    return i0, i1, ids0, ids1, wf[i0, :, :, 0], wf[n0 + i1, :, :, 0]


def run_deepunitmatch(fold0, fold1, only_good=True, thresh=0.5, use_bombcell=False, device="cpu", model=None,
                      out_dir=None):
    """DeepUnitMatch between two sessions; same as ``run_unitmatch(..., use_dum=True)``."""
    return run_unitmatch(fold0, fold1, only_good=only_good, thresh=thresh, use_bombcell=use_bombcell,
                         use_dum=True, model=model, out_dir=out_dir, device=device)


def split_trials_from_daq(spike_ts, daq_data, spike_len, daq_len, spike_hz=40, daq_hz=30303, do_split=False):
    if spike_len < daq_len:
        daq_data = daq_data[:int(np.floor(spike_len*daq_hz))]
    else:
        spike_ts = spike_ts[:int(np.floor(daq_len*spike_hz)), :]
    ds_chan0 = daq_data[np.floor(np.linspace(0, len(daq_data)-1, len(spike_ts))).astype(int)]
    trial_starts = np.where(np.logical_and(ds_chan0[:-1] < 2.5, ds_chan0[1:] > 2.5))[0]
    trial_ends = np.where(np.logical_and(ds_chan0[:-1] > 2.5, ds_chan0[1:] < 2.5))[0]
    trial_vec = np.zeros(len(spike_ts))
    for ti, (ts, te) in enumerate(zip(trial_starts, trial_ends)):
        trial_vec[ts:te] = ti + 1
    run_data = spike_ts[trial_vec > 0, :]
    trial_vec = trial_vec[trial_vec > 0] - 1
    if do_split:
        trial_list = []
        for i in range(max(trial_vec)):
            trial_list.append(spike_ts[trial_vec == i, :])
        return trial_list
    else:
        return run_data, trial_vec
