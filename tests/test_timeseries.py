import numpy as np
import pytest

from falknerephys.timeseries import (Clock, TimeSeries, SpikeTrains, make_grid, align, overlap, to_ms)


# --- Clock -------------------------------------------------------------------

def test_clock_roundtrip_with_offset():
    c = Clock(fs=30000, t0=2.5)
    assert c.to_seconds(30000) == pytest.approx(3.5)
    assert c.to_samples(3.5) == 30000
    assert c.to_samples(c.to_seconds(np.arange(10)), 'round').tolist() == list(range(10))


def test_clock_round_is_half_up():
    c = Clock(fs=10)
    # 0.05 s is exactly half a sample -> belongs to sample 1, not banker's-rounded to 0
    assert c.to_samples([0.05, 0.15, 0.25], 'round').tolist() == [1, 2, 3]


def test_clock_rejects_bad_rate():
    with pytest.raises(ValueError):
        Clock(fs=0)


def test_clock_from_sync_recovers_drift_and_offset():
    true = Clock(fs=30000.37, t0=-1.25)
    pulses = np.arange(0, 30000 * 3600, 30000 * 60)  # one per minute for an hour
    fitted = Clock.from_sync(pulses, true.to_seconds(pulses), max_resid_s=1e-6)
    assert fitted.fs == pytest.approx(true.fs, rel=1e-9)
    assert fitted.t0 == pytest.approx(true.t0, abs=1e-9)


def test_clock_from_sync_flags_bad_match():
    pulses = np.arange(10) * 1000
    ref = pulses / 1000.0
    ref[5] += 0.5  # a mismatched pulse
    with pytest.raises(ValueError):
        Clock.from_sync(pulses, ref, max_resid_s=0.01)


def test_clock_from_timestamps():
    t = 10 + np.arange(1000) / 40.0
    c = Clock.from_timestamps(t, max_jitter_s=1e-9)
    assert c.fs == pytest.approx(40)
    assert c.t0 == pytest.approx(10)


# --- grid / helpers ----------------------------------------------------------

def test_make_grid_half_open():
    g = make_grid(10, 0.0, 1.0)
    assert len(g) == 10
    assert g[-1] == pytest.approx(0.9)
    assert len(make_grid(10, 0.0, 0.05)) == 1
    assert len(make_grid(10, 1.0, 1.0)) == 0


def test_to_ms():
    assert to_ms([0.001, 1.5]).tolist() == [1.0, 1500.0]


# --- TimeSeries --------------------------------------------------------------

def test_timeseries_times_and_window_preserve_absolute_time():
    ts = TimeSeries.from_rate(np.arange(100), fs=10, t0=5.0)
    assert ts.t_end == pytest.approx(15.0)
    w = ts.window(7.0, 8.0)
    assert w.n_samples == 10
    assert w.t0 == pytest.approx(7.0)  # not re-zeroed
    assert w.data[0] == 20


def test_timeseries_shift():
    ts = TimeSeries.from_rate(np.zeros(10), fs=10, t0=0).shift(1.5)
    assert ts.times[0] == pytest.approx(1.5)


def test_sample_at_methods():
    ts = TimeSeries.from_rate(np.array([0.0, 10.0, 20.0]), fs=1, t0=0)
    t = np.array([0.5, 1.4, 1.6])
    assert ts.sample_at(t, 'linear').tolist() == pytest.approx([5, 14, 16])
    assert ts.sample_at(t, 'nearest').tolist() == [10, 10, 20]
    assert ts.sample_at(t, 'previous').tolist() == [0, 10, 10]
    out = ts.sample_at([-1, 5], 'linear')
    assert np.all(np.isnan(out))


def test_sample_at_multichannel_shape():
    ts = TimeSeries.from_rate(np.random.rand(50, 3, 2), fs=10)
    assert ts.sample_at(np.linspace(0, 4, 7)).shape == (7, 3, 2)


def test_resample_downsample_uses_bin_mean():
    # 1 kHz alternating 0/1 -> 10 Hz should give 0.5 (mean), not alias to 0 or 1
    ts = TimeSeries.from_rate(np.tile([0.0, 1.0], 5000), fs=1000)
    ds = ts.resample(10, t_start=0.1, t_end=9.9)
    assert ds.fs == 10
    assert np.allclose(ds.data, 0.5)


def test_resample_aligns_different_offsets():
    # Same underlying ramp f(t) = t recorded by two streams with different rates/offsets
    a = TimeSeries.from_rate(make_grid(30000, 0.0, 2.0), fs=30000, t0=0.0)
    b_t0 = 0.3
    b = TimeSeries.from_rate(make_grid(40, b_t0, 2.0), fs=40, t0=b_t0)
    times, al = align({'a': a, 'b': b}, fs=100, methods={'a': 'linear', 'b': 'linear'})
    assert times[0] == pytest.approx(b_t0)
    valid = ~np.isnan(al['b'].data)
    assert np.allclose(al['a'].data[valid], times[valid], atol=1e-6)
    assert np.allclose(al['b'].data[valid], times[valid], atol=1e-6)


def test_channels_validated():
    with pytest.raises(ValueError):
        TimeSeries.from_rate(np.zeros((10, 3)), fs=1, channels=['a', 'b'])


# --- SpikeTrains -------------------------------------------------------------

def test_from_samples_applies_clock():
    samples = np.array([0, 30000, 60000, 15000])
    clusters = np.array([1, 1, 2, 2])
    st = SpikeTrains.from_samples(samples, clusters, Clock(30000, t0=-1.0))
    assert st.unit_ids == [1, 2]
    assert st[1].tolist() == pytest.approx([-1.0, 0.0])
    assert st[2].tolist() == pytest.approx([-0.5, 1.0])  # sorted


def test_window_does_not_rezero():
    st = SpikeTrains({'a': [1.0, 2.0, 3.0], 'b': [2.5]})
    w = st.window(2.0, 3.0)
    assert w['a'].tolist() == [2.0]
    assert w['b'].tolist() == [2.5]


def test_bin_counts_centered_intervals():
    st = SpikeTrains({'u': [0.0, 0.04, 0.06, 0.149, 0.95]})
    ts = st.bin(fs=10, t_start=0.0, t_end=1.0)
    # bin 0 covers [-0.05, 0.05): 0.0, 0.04 ; bin 1 covers [0.05, 0.15): 0.06, 0.149
    assert ts.data[:, 0].tolist() == [2, 2, 0, 0, 0, 0, 0, 0, 0, 0]  # 0.95 is outside [.., 0.95)
    assert ts.channels == ['u']


def test_bin_total_matches_spike_count():
    rng = np.random.default_rng(0)
    spk = np.sort(rng.uniform(0, 60, 5000))
    ts = SpikeTrains({'u': spk}).bin(fs=40, t_start=-0.5 / 40, t_end=60)
    assert ts.data.sum() == 5000


def test_firing_rate_poisson_mean():
    rng = np.random.default_rng(1)
    rate = 20.0
    spk = np.sort(rng.uniform(0, 600, int(rate * 600)))
    for kern in ('gaussian', 'boxcar', None):
        fr = SpikeTrains({'u': spk}).firing_rate(1000, 10, 590, kernel=kern, width_s=0.25)
        assert fr.units == 'Hz'
        assert fr.data.mean() == pytest.approx(rate, rel=0.02)


def test_firing_rate_no_edge_dropoff():
    # Constant-rate regular spikes: smoothed rate should be flat right up to the window edges
    spk = np.arange(0, 100, 0.01)  # 100 Hz
    fr = SpikeTrains({'u': spk}).firing_rate(1000, 10, 20, kernel='gaussian', width_s=0.5)
    assert np.allclose(fr.data, 100, rtol=0.02)


def test_select_and_info():
    st = SpikeTrains({'a': [1.0], 'b': [2.0]}, info={'depth': np.array([100, 200])})
    s = st.select(['b'])
    assert s.unit_ids == ['b']
    assert s.info['depth'].tolist() == [200]
    with pytest.raises(ValueError):
        SpikeTrains({'a': [1.0]}, info={'depth': [1, 2]})


# --- align -------------------------------------------------------------------

def test_align_mixed_streams_shared_clock():
    spikes = SpikeTrains({'u1': [1.0, 1.01, 2.0], 'u2': [3.0]})
    behav = TimeSeries.from_rate(np.arange(400.0), fs=40, t0=0.5)
    times, al = align({'spk': spikes, 'pos': behav}, fs=40, t_start=1.0, t_end=3.5,
                      methods={'spk': 'rate', 'pos': 'previous'})
    assert len(times) == 100
    for ts in al.values():
        assert ts.n_samples == 100
        assert ts.t0 == pytest.approx(1.0)
        assert ts.fs == 40
    assert al['spk'].units == 'Hz'
    assert al['spk'].data[:, 0].sum() / 40 == pytest.approx(3)
    assert al['pos'].data[0] == 20  # (1.0 - 0.5) * 40


def test_overlap():
    a = TimeSeries.from_rate(np.zeros(100), fs=10, t0=0)    # [0, 10)
    b = TimeSeries.from_rate(np.zeros(100), fs=10, t0=4)    # [4, 14)
    assert overlap(a, b) == pytest.approx((4, 10))
