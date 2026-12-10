import h5py
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from falknerephys.io.spikes import load_phy
from falknerephys.io import whitematter as wm
from falknerephys.plotting import fr_heatmap, set_labels, jitter_plot, fr_per_xy
import os


def run_demo(path=None, f=None, example_id=41):
    if f is None:
        f = plt.figure()

    # Load and plot DAQ Data
    daq_h5, phy_path, slp_h5 = get_demo_data_paths(path)
    gs = GridSpec(4, 5)
    daq_ax = f.add_subplot(gs[0, :2])
    wm.show_daq(daq_h5, ax=daq_ax)

    daq_data, spikes, t, x, y, v = get_demo_data(path)

    # Make Heatmap
    hm_hz = 1000
    smooth_s = 0.2
    hm = spikes.firing_rate(hm_hz, 0, 60, kernel='gaussian', width_s=smooth_s).data
    hm_ax = f.add_subplot(gs[1:3, :2])
    unit_keys = np.array(spikes.unit_ids)
    unit_labs = unit_keys.copy()
    sel_vec = (np.arange(len(unit_labs)) % 5).astype(bool)
    unit_labs[sel_vec] = ''
    fr_heatmap(hm, ax=hm_ax, hz=hm_hz, unit_ids=unit_labs)
    hm_ax.set_title('Firing rate first 60s after video start')


    vel_ax = f.add_subplot(gs[3, :2])
    vel_ax.plot(t, v, 'k')
    set_labels('Mouse velocity', 'Time (s)', 'cm/s')
    vel_ax.set_xlim(0, 60)

    # Do sample unit processing plot
    ex_u = unit_keys[example_id]
    ex_spks = spikes[ex_u]
    jit_ax = f.add_subplot(gs[0, 2:4])
    jitter_plot(ex_spks, ax=jit_ax)
    jit_ax.set_xlim(0, 60)
    jit_ax.set_title('Unit ' + ex_u + ' Spikes')

    # Preprocessing example plots
    ex_unit = spikes.select([ex_u])
    processed = [ex_unit.bin(1 / smooth_s, 0, 60),
                 ex_unit.firing_rate(hm_hz, 0, 60, kernel='boxcar', width_s=smooth_s),
                 ex_unit.firing_rate(hm_hz, 0, 60, kernel='gaussian', width_s=smooth_s)]
    method = ['binned', 'moving average', 'gaussian']
    ylabs = ['# Spikes', 'Hz', 'Hz']
    for ind, s in enumerate(processed):
        this_ax = f.add_subplot(gs[ind+1, 2:4])
        if s.units == 'count':
            this_ax.step(s.times, s.data[:, 0], where='mid')  # bins are centered on their times
        else:
            this_ax.plot(s.times, s.data[:, 0])
        this_ax.set_xlim(0, 60)
        this_ax.set_title('Example unit smoothed: ' + method[ind])
        this_ax.set_ylabel(ylabs[ind])

    # FR heatmap over XY position
    fr_hm_ax = f.add_subplot(gs[:, 4:])
    hm_im = fr_per_xy(fr_hm_ax, ex_spks, x, y)
    set_labels('Mean firing rate across homecage', 'X Pos. (cm)', 'Y Pos. (cm)')
    fr_hm_ax.set_xlim(-25, 25)
    fr_hm_ax.set_ylim(-25, 25)
    plt.colorbar(hm_im, label='Hz', location='bottom')
    plt.subplots_adjust(wspace=0.6, hspace=0.6)
    plt.show()


def get_demo_data_paths(path=None):
    if path is not None:
        data_path = path
    else:
        this_dir = os.path.split(os.path.abspath(__file__))[0]
        data_path = os.path.join(this_dir, 'wm')
    daq_h5 = os.path.join(data_path, 'wm_demo_DAQ.h5')
    slp_h5 = os.path.join(data_path, 'wm_demo_SLEAP.h5')
    phy_path = os.path.join(data_path, 'phy')
    return daq_h5, phy_path, slp_h5


def get_demo_data(path=None):
    daq_h5, phy_path, slp_h5 = get_demo_data_paths(path)
    daq_data = wm.get_daq_data(daq_h5)
    # White Matter ephys is sampled at 25 kHz
    spikes = load_phy(phy_path, ephys_hz=25000, as_spiketrains=True)

    # Ephys for the first 60s after video start, re-referenced so video start is t=0
    wm_start, vid_start = wm.get_starts(daq_h5)
    start_t = vid_start - wm_start
    spikes = spikes.window(start_t, start_t + 60).shift(-start_t)

    # Get SLEAP first 60s
    t, x, y, vel = get_sleap_data(slp_h5, (638, 518), 7.382)
    f60s = t < 60
    t = t[f60s]
    v = vel[f60s]
    x = x[f60s]
    y = y[f60s]
    return daq_data, spikes, t, x, y, v


def xy_to_cm(xy, center_pt, px_per_cm):
    rel_xy = xy - center_pt
    rel_xy[:, 1] = -rel_xy[:, 1]
    cm_x = rel_xy[:, 0] / px_per_cm
    cm_y = rel_xy[:, 1] / px_per_cm
    return cm_x, cm_y


def get_sleap_data(slp_h5, origin_px, px_per_cm, hz=40):
    slp_data = h5py.File(slp_h5, 'r')
    mouse_data = slp_data['tracks'][0]
    mouse_centroid = np.nanmean(mouse_data, axis=1).T
    cm_x, cm_y = xy_to_cm(mouse_centroid, origin_px, px_per_cm)
    rel_xy = np.vstack((cm_x, cm_y)).T
    dist_vec = np.linalg.norm(rel_xy[1:, :] - rel_xy[:-1, :], axis=1) / px_per_cm
    vel_vec = np.hstack(([0], dist_vec))*hz
    time_vec = np.arange(len(cm_x)) / hz
    return time_vec, cm_x, cm_y, vel_vec


if __name__ == '__main__':
    run_demo()
