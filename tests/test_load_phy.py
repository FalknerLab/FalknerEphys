import numpy as np
import pytest

from falknerephys.io.spikes import load_phy
from falknerephys.timeseries import Clock, SpikeTrains

INFO_HEADER = 'cluster_id\tAmplitude\tContamPct\tKSLabel\tamp\tch\tdepth\tfr\tgroup\tn_spikes\tsh\n'


def _write_phy(folder, with_info=True):
    # cluster 3 is listed first in cluster_group to check ordering is preserved
    samples = np.array([0, 300, 30000, 60000, 90000, 45000], dtype=np.uint64)
    clusters = np.array([1, 1, 1, 3, 3, 2])
    np.save(folder / 'spike_times.npy', samples)
    np.save(folder / 'spike_clusters.npy', clusters)
    (folder / 'cluster_group.tsv').write_text('cluster_id\tgroup\n3\tgood\n1\tgood\n2\tnoise\n')
    if with_info:
        (folder / 'cluster_info.tsv').write_text(
            INFO_HEADER
            + '1\t10.0\t0\tgood\t1\t5\t100.0\t1\tgood\t3\t0\n'
            + '2\t20.0\t0\tgood\t1\t6\t200.0\t1\tnoise\t1\t1\n'
            + '3\t30.0\t0\tgood\t1\t7\t300.0\t1\tgood\t2\t2\n')


def test_legacy_output_seconds_and_order(tmp_path):
    _write_phy(tmp_path)
    units, amps, depths, shanks, chans = load_phy(str(tmp_path), ephys_hz=30000)
    assert list(units) == ['3', '1']
    # sample 0 is kept (old code silently dropped it)
    assert units['1'].tolist() == pytest.approx([0.0, 0.01, 1.0])
    assert units['3'].tolist() == pytest.approx([2.0, 3.0])
    # metadata aligned with unit order, not cluster_info row order
    assert depths.tolist() == [300.0, 100.0]
    assert shanks.tolist() == [2, 0]
    assert amps.tolist() == [30.0, 10.0]
    assert chans.tolist() == [7, 5]


def test_offset_keeps_spikes_before_it(tmp_path):
    _write_phy(tmp_path)
    units = load_phy(str(tmp_path), ephys_hz=30000, offset_s=0.5)[0]
    assert units['1'].tolist() == pytest.approx([-0.5, -0.49, 0.5])


def test_spiketrains_output_with_info(tmp_path):
    _write_phy(tmp_path)
    st = load_phy(str(tmp_path), ephys_hz=30000, as_spiketrains=True)
    assert isinstance(st, SpikeTrains)
    assert st.unit_ids == ['3', '1']
    assert st.info['depth'].tolist() == [300.0, 100.0]


def test_clock_overrides_rate_and_offset(tmp_path):
    _write_phy(tmp_path)
    st = load_phy(str(tmp_path), ephys_hz=1, offset_s=99, clock=Clock(15000, t0=10.0), as_spiketrains=True)
    assert st['3'].tolist() == pytest.approx([14.0, 16.0])


def test_missing_cluster_info(tmp_path):
    _write_phy(tmp_path, with_info=False)
    units, amps, depths, shanks, chans = load_phy(str(tmp_path))
    assert list(units) == ['3', '1']
    assert amps is None and depths is None
    st = load_phy(str(tmp_path), as_spiketrains=True)
    assert st.info == {}


def test_return_table_rows_match_units(tmp_path):
    _write_phy(tmp_path)
    units, table = load_phy(str(tmp_path), return_table=True)
    assert table[:, 0].tolist() == ['3', '1']


def test_loading_spikes_stays_light():
    """io.spikes must not pull in the sorting/curation stacks (the old spikesort did)."""
    import subprocess
    import sys
    code = ("import sys, falknerephys.io.spikes; "
            "heavy = [m for m in ('bombcell', 'kilosort', 'torch', 'joblib', 'falknerephys.vendor.unitmatch', "
            "'falknerephys.unitmatch', 'matplotlib') if m in sys.modules]; print(heavy)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]", out.stdout
