"""The Analysis tab: unit firing rates and population embeddings (analysis.py), and their API."""
import numpy as np
import pytest

from falknerephys import analysis
from test_curation import write_sorting

FS = 30000.0
DUR = 40.0


def write_population(folder, n_units=8, seed=0):
    """A sorting without templates: two groups of units firing in antiphase with a 10 s cycle,
    so the population has one dominant dimension. Units 0-5 labeled good, 6 mua, 7 noise."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = np.arange(0, DUR, 0.001)
    samples, clusters = [], []
    for u in range(n_units):
        phase = 0 if u % 2 else np.pi
        rate = 20 * (1 + np.sin(2 * np.pi * t / 10 + phase))  # 0-40 Hz
        spikes = t[rng.random(t.size) < rate * 0.001]
        samples.append(np.round(spikes * FS).astype(np.int64))
        clusters.append(np.full(spikes.size, u))
    samples, clusters = np.concatenate(samples), np.concatenate(clusters)
    order = np.argsort(samples, kind="stable")
    np.save(folder / "spike_times.npy", samples[order])
    np.save(folder / "spike_clusters.npy", clusters[order].astype(np.int32))
    labels = ["good"] * 6 + ["mua", "noise"]
    (folder / "cluster_group.tsv").write_text("cluster_id\tgroup\n" + "".join(f"{u}\t{lab}\n" for u, lab in enumerate(labels)))
    (folder / "params.py").write_text("sample_rate = 30000.0\n")
    return folder


@pytest.fixture
def pop(tmp_path):
    return write_population(tmp_path / "pop_kilosort4")


def test_sorting_units_picks_units_by_label(tmp_path):
    phy = write_sorting(tmp_path / "run_g0_t0.imec0_kilosort4")  # Kilosort labels: 0 good, 5 mua, 7 good
    good, dur = analysis.sorting_units(phy, "good")
    assert good.unit_ids == [0, 7] and dur == pytest.approx(np.load(phy / "spike_times.npy").max() / FS)
    assert analysis.sorting_units(phy, "good+mua")[0].unit_ids == [0, 5, 7]
    st = analysis.sorting_units(phy, "all")[0]
    assert st.unit_ids == [0, 5, 7] and st.info["channel"].tolist() == [10, 50, 250]
    assert len(st[0]) == 101 and st[0][0] == pytest.approx(1000 / FS)  # seconds on the probe clock
    with pytest.raises(ValueError):
        analysis.sorting_units(phy, "best")


def test_sorting_units_without_templates(pop):
    st, _ = analysis.sorting_units(pop, "good+mua")
    assert st.unit_ids == list(range(7)) and st.info == {}
    assert analysis.sorting_units(pop, "all")[0].n_units == 8


def test_unit_rates_keep_spike_counts(pop):
    st, _ = analysis.sorting_units(pop, "good")
    binned = analysis.unit_rates(st, bin_s=0.01, smooth_s=0)  # to the last spike, inclusive
    assert binned.fs == pytest.approx(100) and binned.channels == st.unit_ids and binned.units == "Hz"
    counts = binned.data.sum(axis=0) * 0.01
    assert counts.tolist() == pytest.approx([len(st[u]) for u in st.unit_ids])
    smooth = analysis.unit_rates(st, bin_s=0.01, smooth_s=0.5)
    assert smooth.data.shape == binned.data.shape
    assert np.abs(smooth.data.mean(0) - binned.data.mean(0)).max() < 0.5  # smoothing keeps the mean rate
    assert smooth.data.std(0).mean() < binned.data.std(0).mean()
    with pytest.raises(ValueError):
        analysis.unit_rates(st, kernel="triangle")


def test_normalize_rates():
    x = np.array([[1.0, 0, 5], [3, 0, 5], [2, 0, 5]])
    z = analysis.normalize_rates(x, "zscore")
    assert z[:, 0].mean() == pytest.approx(0) and z[:, 0].std() == pytest.approx(1) and not z[:, 1:].any()
    assert analysis.normalize_rates(x, "max")[:, 0].tolist() == pytest.approx([1 / 3, 1, 2 / 3])


def test_pca_finds_the_antiphase_dimension(pop):
    st, dur = analysis.sorting_units(pop, "good")
    rates = analysis.unit_rates(st, bin_s=0.1, smooth_s=1.0, t_end=dur)
    e = analysis.embed_rates(rates, "pca", n_components=3)
    assert e["coords"].shape == (rates.n_samples, 3) and e["unit_ids"] == st.unit_ids
    assert e["explained_variance_ratio"][0] > 0.5
    signs = np.sign(e["loadings"][0])
    assert (signs[0::2] == -signs[1::2]).all()  # odd and even units load with opposite signs
    thin = analysis.embed_rates(rates, "pca", n_components=2, max_points=100)
    assert thin["coords"].shape == (100, 2) and thin["times"][0] == rates.times[0]


@pytest.mark.parametrize("method", ["tsne", "umap"])
def test_nonlinear_embeddings_run(pop, method):
    st, dur = analysis.sorting_units(pop, "good")
    rates = analysis.unit_rates(st, bin_s=0.2, smooth_s=1.0, t_end=dur)
    e = analysis.embed_rates(rates, method, n_components=5)
    assert e["coords"].shape == (rates.n_samples, 3 if method == "tsne" else 5)  # t-SNE: at most 3
    assert np.isfinite(e["coords"]).all() and "explained_variance_ratio" not in e


def test_embed_rates_refuses_too_little(pop):
    st, dur = analysis.sorting_units(pop, "good")
    rates = analysis.unit_rates(st.select([0]), bin_s=0.1, t_end=dur)
    with pytest.raises(ValueError, match="2 units"):
        analysis.embed_rates(rates)
    with pytest.raises(ValueError):
        analysis.embed_rates(analysis.unit_rates(st, bin_s=0.1, t_end=dur), "ica")


# ------------------------------------------------------------------ the Analysis tab's API
@pytest.fixture
def client(tmp_path):
    pytest.importorskip("fastapi", reason="headless install (no gui extra)")
    from fastapi.testclient import TestClient
    from falknerephys.gui.server import create_app
    return TestClient(create_app())


def test_api_rates(client, tmp_path):
    phy = write_sorting(tmp_path / "run_g0_t0.imec0_kilosort4")
    d = client.get("/api/analysis/rates", params={"sorting": str(phy), "units": "all", "bin_ms": 10,
                                                  "smooth_ms": 100, "width": 200}).json()
    assert d["unit_ids"] == [5, 0, 7] and d["shank"] == [0, 0, 1]  # by shank; on shank 0 the shallower (500 µm) first
    assert d["depth"] == [500, 100, 2500]
    assert len(d["heat"]) == 3 and len(d["heat"][0]) == 200 and len(d["pop_hz"]) == 200
    assert d["mean_hz"][d["unit_ids"].index(0)] == pytest.approx(101 / d["duration_s"], rel=0.02)


def test_api_embed_and_errors(client, tmp_path):
    pop = write_population(tmp_path / "pop_kilosort4")
    d = client.get("/api/analysis/embed", params={"sorting": str(pop), "method": "pca", "bin_ms": 100,
                                                  "smooth_ms": 500, "n_components": 3}).json()
    assert d["n_units"] == 6 and len(d["coords"]) == 3 and len(d["coords"][0]) == d["n_points"] == len(d["t"])
    assert d["explained"][0] > 0.5
    assert client.get("/api/analysis/embed", params={"sorting": str(pop), "method": "ica"}).status_code == 400
    assert client.get("/api/analysis/rates", params={"sorting": str(pop), "bin_ms": 0}).status_code == 400
    (pop / "cluster_group.tsv").write_text("cluster_id\tgroup\n0\tnoise\n")
    r = client.get("/api/analysis/rates", params={"sorting": str(pop)})
    assert r.status_code == 400 and "No good units" in r.json()["error"]
