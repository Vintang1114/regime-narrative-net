import numpy as np
import pandas as pd

from regime_net import dmd


def _linear_system(radius=0.95, theta=0.3, n=200, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    A = radius * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    X = np.zeros((2, n))
    X[:, 0] = [1.0, 0.0]
    for k in range(1, n):
        X[:, k] = A @ X[:, k - 1] + noise * rng.normal(size=2)
    return X


def test_fit_dmd_recovers_known_eigenvalues():
    res = dmd.fit_dmd(_linear_system(), rank=2)
    assert res.rank == 2
    np.testing.assert_allclose(np.sort(np.abs(res.eigenvalues)), [0.95, 0.95], atol=1e-8)
    np.testing.assert_allclose(np.sort(np.abs(np.angle(res.eigenvalues))), [0.3, 0.3], atol=1e-8)
    assert res.reconstruction_error < 1e-8


def test_rolling_features_are_causal():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2024-01-01", periods=120)
    rets = pd.DataFrame(rng.normal(0, 0.01, (120, 4)), index=idx, columns=list("ABCD"))
    feats = dmd.rolling_dmd_features(rets, window=30)
    assert len(feats) == 120 - 30 + 1
    assert feats.index[0] == idx[29]

    # Changing the future must not change earlier features.
    shocked = rets.copy()
    shocked.iloc[80:] *= 10
    feats2 = dmd.rolling_dmd_features(shocked, window=30)
    pd.testing.assert_frame_equal(feats.loc[: idx[79]], feats2.loc[: idx[79]])


def test_correlation_graph_detects_cluster():
    rng = np.random.default_rng(2)
    base = rng.normal(size=200)
    rets = pd.DataFrame({
        "A": base + 0.1 * rng.normal(size=200),
        "B": base + 0.1 * rng.normal(size=200),
        "C": rng.normal(size=200),
    })
    g = dmd.correlation_graph(rets, threshold=0.5)
    assert g.has_edge("A", "B") and not g.has_edge("A", "C")
    assert dmd.graph_features(g)["n_components"] == 2


def test_baseline_cli_on_fixture(tmp_path, fixtures_dir, monkeypatch, capsys):
    from regime_net import db, ingest

    monkeypatch.setenv("REGIME_UNIVERSE", "SPY,QQQ,TLT,GLD")
    path = tmp_path / "b.duckdb"
    ingest.main(["prices", "--csv", str(fixtures_dir / "prices_sample.csv"), "--db", str(path)])
    dmd.main(["--window", "30", "--db", str(path)])
    assert "spectral_radius" in capsys.readouterr().out
    con = db.connect(path, read_only=True)
    assert con.execute("SELECT status FROM runs").fetchone()[0] == "ok"
    con.close()
