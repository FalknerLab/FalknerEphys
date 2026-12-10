"""
Load spike-sorting output (the Phy-format folder Kilosort4 writes) as spike times in seconds.

``load_phy`` keeps the curated "good" units, from ``cluster_group.tsv`` or from Bombcell
(``use_bombcell=True``), and converts samples to seconds through a
:class:`~falknerephys.timeseries.Clock`. Light: numpy and ``timeseries`` only; Bombcell is
imported only when its labels are asked for.
"""
import os

import numpy as np

from falknerephys.timeseries import Clock, SpikeTrains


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
        from falknerephys.bombcell import good_units as bombcell_good_units  # only when asked for
        keep_clus = bombcell_good_units(phy_path)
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
