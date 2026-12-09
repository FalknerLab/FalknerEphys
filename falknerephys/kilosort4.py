"""Interface to Kilosort4: run the sorter and find recordings that still need sorting.

Results are written as a Phy folder, ``<bin_stem>_kilosort4/``, next to each ``.ap.bin``.
Downstream stages (``spikesort.load_phy``, ``run_bombcell``, UnitMatch) read that folder
from disk. See ``docs/reviews/2026-12-08-kilosort4-pinning.md`` before changing this module
or bumping the Kilosort pin.
"""
import glob
import os

import numpy as np
from kilosort import run_kilosort
from kilosort.io import load_probe, save_to_phy

PROBE_MAP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'io', 'probe_chan_maps')


def run_ks4(imec_data_paths=None, npx_probe=None, probe_name=None, bad_channels=None, n_chans=None,
           batch_size=60000, num_blocks=5):
    if type(imec_data_paths) is str:
        file_type = imec_data_paths.split('.')[-1]
        if file_type == 'txt':
            imec_data_paths = np.loadtxt(imec_data_paths, delimiter='\n')
        else:
            imec_data_paths = [imec_data_paths]

    if imec_data_paths is None:
        from tkfilebrowser import askopendirnames  # dialog only on the interactive path
        fold_paths = askopendirnames(title='Select folders to process')
        imec_data_paths = find_bins_no_ks(fold_paths)

    auto_chan_n = 385
    match npx_probe:
        case '3A':
            probe = load_probe(os.path.join(PROBE_MAP_DIR, 'neuropixPhase3A_kilosortChanMap.mat'))
            auto_chan_n = 385
        case '3B1':
            probe = load_probe(os.path.join(PROBE_MAP_DIR, 'neuropixPhase3B1_kilosortChanMap.mat'))
            auto_chan_n = 385
        case '3B2':
            probe = load_probe(os.path.join(PROBE_MAP_DIR, 'neuropixPhase3B2_kilosortChanMap.mat'))
            auto_chan_n = 385
        case 'NP2':
            probe = load_probe(os.path.join(PROBE_MAP_DIR, 'NP2_kilosortChanMap.mat'))
            auto_chan_n = 385
        case None:
            from tkfilebrowser import askopenfilename  # dialog only on the interactive path
            probe_file = askopenfilename(
                title="Select channel map file",
                filetypes=(("JSON", "*.json"), ("Matlab", "*.mat"), ("All files", "*.*")))
            probe = load_probe(probe_file)
        case _:
            probe = load_probe(npx_probe)

    if n_chans is None:
        n_chans = auto_chan_n

    settings = {'n_chan_bin': n_chans,
                'batch_size': batch_size,
                'nblocks': num_blocks}

    phy_results = []
    for f in imec_data_paths:
        f_split = os.path.split(f)
        out_dir = os.path.join(f_split[0], f_split[1].split('.')[0] + '_kilosort4')
        print(f"Run ks on {f} --> save to {out_dir}")
        ks_out = run_kilosort(settings, probe=probe, probe_name=probe_name, filename=f, results_dir=out_dir,
                              do_CAR=True, save_extra_vars=True, save_preprocessed_copy=False, bad_channels=bad_channels,
                              verbose_console=True, clear_cache=True)
        ops, st, clu, tF, Wall, similat_templates, is_ref, est_contam_rate, kept_spikes = ks_out[:]
        phy_res = save_to_phy(st, clu, tF, Wall, probe, ops, 0, results_dir=out_dir)
        phy_results.append(phy_res)
    return phy_results


def find_bins_no_ks(root_dirs):
    bins_to_run = []
    for f in root_dirs:
        bin_paths = glob.glob(os.path.join(f, '**/*.ap.bin'), recursive=True)
        for b in bin_paths:
            ap_root = os.path.split(b)[0]
            ks_path = glob.glob(os.path.join(ap_root, '*kilosort4'))
            if len(ks_path) == 0:
                bins_to_run.append(b)
    return bins_to_run
