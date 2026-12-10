"""Phy-lite curation: label files in Phy's format, unit metrics and views, Bombcell results by
cluster ID, and the Curation tab's API, on a synthetic Kilosort/Phy folder."""
import numpy as np
import pytest

from falknerephys import bombcell, curation
from falknerephys.io.spikes import (cluster_metadata, labels_curated, load_phy, read_labels,
                                    write_labels)
from falknerephys.io.spikeglx import Stream
from falknerephys.timeseries import Clock
from sglx_fixtures import write_imec

FS = 30000.0
N_CH = 384
PEAKS = {0: 10, 1: 50, 2: 250}  # template -> peak channel


def _positions():
    c = np.arange(N_CH)
    return np.c_[(c % 2) * 32.0, (c // 2) * 20.0], (c >= 192).astype(np.float32)


def write_sorting(folder, n_samples=10 * 30000):
    """
    Three clusters on one probe:
      0: template 0, 10 Hz for 10 s (101 spikes, one ISI of 1 ms)
      5: a Phy merge of templates 1 (60 spikes) and 2 (20 spikes)
      7: template 2, only in the first 5 s
    """
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    t0 = np.r_[np.arange(100) * 3000 + 1000, 1000 + 30]                        # +1 ms violation
    t5 = np.r_[np.sort(rng.choice(np.arange(2000, n_samples - 2000, 97), 80, replace=False))]
    t7 = np.arange(25) * 6000 + 500
    t7 = t7[t7 < n_samples // 2]
    samples = np.r_[t0, t5, t7]
    clusters = np.r_[np.zeros(len(t0)), np.full(len(t5), 5), np.full(len(t7), 7)].astype(np.int32)
    templ = np.r_[np.zeros(len(t0)), np.ones(60), np.full(20, 2), np.full(len(t7), 2)].astype(np.int32)
    order = np.argsort(samples, kind="stable")
    np.save(folder / "spike_times.npy", samples[order].astype(np.int64))
    np.save(folder / "spike_clusters.npy", clusters[order])
    np.save(folder / "spike_templates.npy", templ[order])
    np.save(folder / "amplitudes.npy", np.full(len(samples), 12.0, np.float32))

    templates = np.zeros((3, 61, N_CH), np.float32)
    bump = -np.exp(-0.5 * ((np.arange(61) - 20) / 3.0) ** 2)
    for t, ch in PEAKS.items():
        templates[t, :, ch] = bump
        templates[t, :, ch + 2] = 0.4 * bump
    np.save(folder / "templates.npy", templates)
    np.save(folder / "whitening_mat_inv.npy", 2 * np.eye(N_CH, dtype=np.float32))
    np.save(folder / "channel_map.npy", np.arange(N_CH, dtype=np.int32))
    pos, shanks = _positions()
    np.save(folder / "channel_positions.npy", pos.astype(np.float32))
    np.save(folder / "channel_shanks.npy", shanks)
    (folder / "cluster_group.tsv").write_text("cluster_id\tKSLabel\n0\tgood\n5\tmua\n7\tgood\n")
    (folder / "cluster_KSLabel.tsv").write_text("cluster_id\tKSLabel\n0\tgood\n5\tmua\n7\tgood\n")
    (folder / "cluster_ContamPct.tsv").write_text("cluster_id\tContamPct\n0\t1.5\n5\t40.0\n7\t0.0\n")
    (folder / "cluster_Amplitude.tsv").write_text("cluster_id\tAmplitude\n0\t30.0\n5\t20.0\n7\t10.0\n")
    (folder / "params.py").write_text("n_channels_dat = 385\nsample_rate = 30000.0\n"
                                      "dat_path = 'run_g0_t0.imec0.ap.bin'\n")
    return folder


def write_bombcell(phy):
    """Bombcell 0.89's results table, with cluster IDs that aren't row positions and one empty row."""
    bc = phy / "bombcell"
    bc.mkdir()
    cols = ["", "phy_clusterID", "nSpikes", "nPeaks", "nTroughs", "waveformDuration_peakTrough",
            "spatialDecaySlope", "waveformBaselineFlatness", "scndPeakToTroughRatio",
            "percentageSpikesMissing_gaussian", "fractionRPVs_estimatedTauR", "presenceRatio",
            "rawAmplitude", "signalToNoiseRatio", "bc_unitType"]
    rows = [[0, 0, 101, 1, 1, 500, 0.05, 0.1, 0.1, 5, 0.0, 1.0, 80, 9, "MUA"],
            [1, 3, 0, "", "", "", "", "", "", "", "", "", "", "", ""],      # empty template
            [2, 5, 80, 1, 1, 500, 0.05, 0.1, 0.1, "", 0.0, 1.0, 80, 9, "GOOD"],  # NaN % missing
            [3, 7, 13, "", 1, 500, 0.05, 0.1, 0.1, 5, 0.0, 0.5, 80, 9, "NOISE"]]  # NaN peaks
    (bc / bombcell.METRICS_FILE).write_text(
        "\n".join(",".join(map(str, r)) for r in [cols] + rows) + "\n")
    params = {"maxNPeaks": 2, "maxNTroughs": 1, "minWvDuration": 100, "maxWvDuration": 1150,
              "maxWvBaselineFraction": 0.3, "maxScndPeakToTroughRatio_noise": 0.8, "minSpatialDecaySlopeExp": 0.01,
              "maxSpatialDecaySlopeExp": 0.1, "minSpatialDecaySlope": -0.008, "spDecayLinFit": False,
              "computeSpatialDecay": True, "maxPercSpikesMissing": 20, "minNumSpikes": 300,
              "maxRPVviolations": 0.1, "minPresenceRatio": 0.7, "minAmplitude": 40, "minSNR": 5, "extractRaw": True}
    (bc / bombcell.PARAMS_FILE).write_text(",".join(params) + "\n" + ",".join(map(str, params.values())) + "\n")


@pytest.fixture
def phy(tmp_path):
    return write_sorting(tmp_path / "run_g0_t0.imec0_kilosort4")


# ------------------------------------------------------------------ labels (io.spikes)
def test_kilosort_labels_are_read_but_not_curated(phy):
    assert read_labels(phy) == {0: "good", 5: "mua", 7: "good"}
    assert not labels_curated(phy)


def test_write_labels_in_phys_format_and_load_phy_uses_them(phy):
    merged = write_labels(phy, {7: "noise", "5": "good"})
    assert merged == {0: "good", 5: "good", 7: "noise"}
    assert (phy / "cluster_group.tsv").read_text() == "cluster_id\tgroup\n0\tgood\n5\tgood\n7\tnoise\n"
    assert labels_curated(phy)
    assert not list(phy.glob("*.tmp"))
    assert list(load_phy(str(phy))[0]) == ["0", "5"]
    write_labels(phy, {0: None})  # None removes a label ("unsorted" in Phy)
    assert read_labels(phy) == {5: "good", 7: "noise"}
    with pytest.raises(ValueError):
        write_labels(phy, {5: "great"})
    assert read_labels(phy) == {5: "good", 7: "noise"}  # a bad label writes nothing


def test_load_phy_reads_cluster_info_by_column_name(phy):
    """Bombcell's bc_unitType column lands between Phy's columns; fixed indices would read the wrong ones."""
    (phy / "cluster_info.tsv").write_text(
        "cluster_id\tAmplitude\tContamPct\tKSLabel\tamp\tbc_unitType\tch\tdepth\tfr\tgroup\tn_spikes\tsh\n"
        "0\t30.0\t1.5\tgood\t5\tGOOD\t10\t100.0\t10\tgood\t101\t0\n"
        "5\t20.0\t40\tmua\t4\tMUA\t50\t500.0\t8\tmua\t80\t0\n"
        "7\t10.0\t0\tgood\t3\tNOISE\t250\t2500.0\t2\tgood\t9\t1\n")
    st = load_phy(str(phy), as_spiketrains=True)
    assert st.unit_ids == ["0", "7"]
    assert st.info["channel"].tolist() == [10, 250]
    assert st.info["depth"].tolist() == [100.0, 2500.0]
    assert st.info["shank"].tolist() == [0, 1]
    assert st.info["amp"].tolist() == [30.0, 10.0]


def test_load_phy_metadata_without_cluster_info_comes_from_templates(phy):
    units, amps, depths, shanks, chans = load_phy(str(phy))
    assert list(units) == ["0", "7"]
    assert chans.tolist() == [10, 250] and shanks.tolist() == [0, 1]
    assert depths.tolist() == [100.0, 2500.0] and amps.tolist() == [30.0, 10.0]


def test_cluster_metadata_uses_the_dominant_template_of_a_merged_cluster(phy):
    m = cluster_metadata(phy)
    assert m["cluster_id"].tolist() == [0, 5, 7]
    assert m["template"].tolist() == [0, 1, 2]
    assert m["channel"].tolist() == [10, 50, 250]


# ------------------------------------------------------------------ metrics and views (curation)
def test_unit_metrics(phy):
    m = curation.unit_metrics(phy, Clock(FS), duration_s=10.0)
    row = {c: i for i, c in enumerate(m["cluster_id"])}
    assert m["n_spikes"][row[0]] == 101
    assert m["isi_viol"][row[0]] == pytest.approx(1 / 100)
    assert m["fr_hz"][row[0]] == pytest.approx(10.1)
    assert m["presence_ratio"][row[0]] == 1.0
    assert m["presence_ratio"][row[7]] == pytest.approx(0.5)  # 1 s bins (a tenth of 10 s), first half only
    assert m["ks_contam"].tolist() == [1.5, 40.0, 0.0]
    assert m["ks_label"].tolist() == ["good", "mua", "good"]


def test_sorting_clock_from_meta_else_params(phy, tmp_path):
    clock, duration, meta, ap_bin = curation.sorting_clock(phy)
    assert meta is None and clock.fs == FS                     # no .meta yet: params.py
    write_imec(phy.parent, n_samples=1000, fs=29999.5)
    clock, duration, meta, ap_bin = curation.sorting_clock(phy)
    assert clock.fs == 29999.5 and duration == pytest.approx(1000 / 29999.5) and ap_bin is not None


def test_autocorrelogram_matches_brute_force():
    t = np.sort(np.random.default_rng(2).uniform(0, 5, 400))
    edges, counts = curation.autocorrelogram(t, bin_s=0.001, window_s=0.02)
    d = np.abs(t[:, None] - t[None, :])[np.triu_indices(len(t), 1)]
    expect = np.histogram(d, bins=np.arange(21) * 0.001)[0]
    assert counts.tolist() == expect.tolist()


def test_template_waveforms_are_unwhitened_on_the_nearest_channels(phy):
    idx = curation.nearest_channels(phy, 50, n=4)
    assert idx[0] == 50 and set(idx) <= set(range(0, 192))   # same shank only
    w = curation.template_waveforms(phy, 1, idx)
    assert w.shape == (4, 61)
    assert w[0].min() == pytest.approx(-2.0)                  # whitening_mat_inv = 2 I
    assert curation.template_spike_index(61) == 20 and w[0].argmin() == 20


def test_raw_waveforms_center_the_spike(tmp_path):
    n, spikes = 6000, np.array([1000, 2500, 4000])
    data = np.zeros((n, 385), np.int16)
    for s in spikes:
        data[s - 1:s + 2, 10] = [-100, -300, -100]
    st = Stream.open(write_imec(tmp_path, data=data))
    w, used = curation.raw_waveforms(st, np.r_[spikes, 5990], [10, 11], half_width=20, pad=200)
    assert used.tolist() == spikes.tolist()                   # the spike too near the end is skipped
    assert w.shape == (3, 2, 40)
    assert w.mean(axis=0)[0].argmin() == 20
    assert np.abs(w[:, 1]).max() < 1e-9


# ------------------------------------------------------------------ Bombcell results
def test_bombcell_results_by_cluster_id(phy):
    write_bombcell(phy)
    labels, metrics, params = bombcell.read_results(phy)
    assert labels == {0: "MUA", 5: "GOOD", 7: "NOISE"}       # empty template (id 3) dropped
    assert bombcell.good_units(phy).tolist() == [5]           # by ID, not row position (1)
    assert list(load_phy(str(phy), use_bombcell=True)[0]) == ["5"]
    assert params["spDecayLinFit"] is False and params["minNumSpikes"] == 300


def test_bombcell_explain_unit(phy):
    write_bombcell(phy)
    _, metrics, params = bombcell.read_results(phy)
    by = lambda tests: {(t["metric"], t["test"]): t["fails"] for t in tests}
    good = by(bombcell.explain_unit(metrics[5], params))
    assert good[("percentageSpikesMissing_gaussian", ">")] is None      # NaN: passes in 0.89, shown n/a
    assert good[("nSpikes", "<")] is True                               # 80 < 300
    noise = by(bombcell.explain_unit(metrics[7], params))
    assert noise[("nPeaks", ">")] is True                               # NaN peak count is NOISE
    assert noise[("presenceRatio", "<")] is True
    assert ("spatialDecaySlope", "<") in noise and sum(m == "spatialDecaySlope" for m, _ in noise) == 2


def test_bombcell_run_on_sorting_refuses_without_raw(phy):
    with pytest.raises(FileNotFoundError):
        bombcell.run_on_sorting(phy)


# ------------------------------------------------------------------ the Curation tab's API
@pytest.fixture
def client(tmp_path):
    pytest.importorskip("fastapi", reason="headless install (no gui extra)")
    from fastapi.testclient import TestClient
    from falknerephys.gui.server import create_app
    rec = tmp_path / "rec"
    phy = write_sorting(rec / "run_g0_t0.imec0_kilosort4")
    data = np.zeros((10 * 30000, 385), np.int16)
    write_imec(rec, data=data)
    return TestClient(create_app(default_path=rec)), rec, phy


def test_api_curation_table_unit_and_labels(client):
    c, rec, phy = client
    assert [s["path"] for s in c.get("/api/recording", params={"path": str(rec)}).json()["sortings"]] == [str(phy)]
    info = c.get("/api/curation", params={"sorting": str(phy)}).json()
    assert info["has_raw"] and not info["curated"] and info["bombcell"] is None
    assert info["units"]["id"] == [0, 5, 7] and info["units"]["label"] == ["good", "mua", "good"]
    assert info["units"]["channel"] == [10, 50, 250] and info["units"]["bc_label"] is None
    assert "params.py" in info["phy_command"]

    u = c.get("/api/curation/unit", params={"sorting": str(phy), "cluster": 0}).json()
    assert u["n_spikes"] == 101 and len(u["acg"]["counts"]) == 100 and u["acg"]["counts"][2] == 1  # the 1 ms pair
    w = u["waveforms"]
    assert w["channels"][0] == 10 and len(w["template"]) == 12 and w["n_raw"] == 100
    assert w["template_start"] == -20 and w["raw_start"] < 0

    r = c.post("/api/curation/labels", json={"sorting": str(phy), "labels": {"5": "good", "7": None}}).json()
    assert r["curated"] and r["counts"] == {"good": 2, "mua": 0, "noise": 0}
    assert read_labels(phy) == {0: "good", 5: "good"}
    assert c.get("/api/curation", params={"sorting": str(phy)}).json()["curated"]


def test_api_curation_with_bombcell(client):
    c, rec, phy = client
    write_bombcell(phy)
    info = c.get("/api/curation", params={"sorting": str(phy)}).json()
    assert info["units"]["bc_label"] == ["MUA", "GOOD", "NOISE"]
    assert info["bombcell"]["counts"] == {"good": 1, "mua": 1, "noise": 1}
    u = c.get("/api/curation/unit", params={"sorting": str(phy), "cluster": 7}).json()
    assert u["bombcell"]["label"] == "NOISE"
    nan_row = next(t for t in u["bombcell"]["tests"] if t["metric"] == "nPeaks")
    assert nan_row["value"] is None and nan_row["fails"] is True


def test_api_curation_errors(client, tmp_path):
    c, rec, phy = client
    assert c.get("/api/curation", params={"sorting": str(tmp_path)}).status_code == 400
    assert c.get("/api/curation/unit", params={"sorting": str(phy), "cluster": 99}).status_code == 400
    bad = c.post("/api/curation/labels", json={"sorting": str(phy), "labels": {"5": "great"}})
    assert bad.status_code == 400 and "great" in bad.json()["error"]
    assert c.post("/api/curation/labels", json={"sorting": str(phy), "labels": {"99": "good"}}).status_code == 400
    assert c.post("/api/jobs", json={"task": "bombcell", "kwargs": {"phy_path": str(tmp_path)}}).status_code == 400
