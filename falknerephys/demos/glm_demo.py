import matplotlib.pyplot as plt
from falknerephys.timeseries import SpikeTrains
from falknerephys.demos import wm_import_demo as wmd
from falknerephys.modeling import run_rc_glm


def run_demo(spikes=None, behavior_data=None, b_hz=40):
    """
    Fit a GLM from behavior to each unit's firing rate.

    Parameters
    ----------
    spikes : SpikeTrains
        Spike times in seconds, on the same timebase as ``behavior_data`` (sample 0 at t=0).
    behavior_data : np.ndarray
        Behavior sampled at ``b_hz``.
    """
    fr = SpikeTrains.firing_rate(spikes, b_hz, 0, len(behavior_data) / b_hz, kernel='gaussian', width_s=0.05)
    ts = fr.times
    for u in fr.data.T:
        f, axs = plt.subplots(2, 1)
        y_test, pred, full_pred, r2, model = run_rc_glm(u, behavior_data)
        axs[0].plot(ts, behavior_data)
        axs[0].plot(ts, full_pred)
        axs[1].plot(ts, u)
        axs[1].set_title('Unit FR R2=' + str(r2))
        plt.show()
    return None


if __name__ == '__main__':
    _, spikes, t, x, y, v = wmd.get_demo_data()
    run_demo(spikes=spikes, behavior_data=y)
