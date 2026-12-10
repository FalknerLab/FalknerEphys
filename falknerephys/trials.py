"""
Trial and epoch structure from DAQ signals.

``split_trials_from_daq`` is the legacy version (formerly in ``spikesort.py``), unchanged: it
resamples raw DAQ by index and thresholds at 2.5 V, with ``spike_hz``/``daq_hz`` arguments
instead of timeseries types. To be rewritten on ``io.sync`` edges and ``timeseries`` types
(the planned ``Epochs``); see CLAUDE.md, "Code not yet migrated".
"""
import numpy as np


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
