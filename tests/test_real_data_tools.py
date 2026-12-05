"""Offline tests for the real-data tooling: loaders, A/A and effect replays, uplift learners.

All inputs are small synthetic fixtures written to a temp directory, so no download is needed.
"""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
import pytest

from expplatform.datasets import (
    CRITEO_FEATURES,
    CRITEO_FLAGS,
    convert_criteo,
    hillstrom_features,
    load_criteo,
    load_hillstrom,
)
from expplatform.replay import aa_replay, effect_replay, wilson_ci
from expplatform.report import build_readout
from expplatform.uplift import LEARNERS, curve_summary, evaluate_uplift, uplift_curve


def _criteo_like(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 12)).astype(np.float32), columns=CRITEO_FEATURES)
    t = (rng.random(n) < 0.85).astype(int)
    p = 0.04 + 0.02 * t * (df["f0"] > 0)
    df["treatment"] = t
    df["conversion"] = (rng.random(n) < 0.003).astype(int)
    df["visit"] = (rng.random(n) < p).astype(int)
    df["exposure"] = (t * (rng.random(n) < 0.04)).astype(int)
    return df


def test_criteo_convert_and_subsample(tmp_path):
    df = _criteo_like(3000)
    gz = tmp_path / "c.csv.gz"
    with gzip.open(gz, "wt") as fh:
        df.to_csv(fh, index=False)
    pq = tmp_path / "c.parquet"
    assert convert_criteo(gz, pq) == 3000
    back = load_criteo(pq, CRITEO_FLAGS)
    assert list(back.columns) == CRITEO_FLAGS and len(back) == 3000
    assert back["treatment"].dtype == np.int8
    assert back["visit"].sum() == df["visit"].sum()
    sub = load_criteo(pq, ["f0", "visit"], frac=0.5, seed=1)
    assert 1300 < len(sub) < 1700


def test_hillstrom_loader(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    raw = pd.DataFrame({
        "recency": rng.integers(1, 13, n), "history_segment": "1) $0 - $100",
        "history": rng.gamma(2, 100, n).round(2), "mens": rng.integers(0, 2, n),
        "womens": rng.integers(0, 2, n), "zip_code": rng.choice(["Urban", "Rural", "Surburban"], n),
        "newbie": rng.integers(0, 2, n), "channel": rng.choice(["Web", "Phone", "Multichannel"], n),
        "segment": rng.choice(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], n),
        "visit": rng.integers(0, 2, n), "conversion": 0, "spend": 0.0})
    path = tmp_path / "h.csv"
    raw.to_csv(path, index=False)
    df = load_hillstrom(path)
    assert set(df["variant"]) == {"control", "mens", "womens"}
    feats = hillstrom_features(df)
    assert "channel_web" in feats and "zip_code_rural" in feats
    assert np.isfinite(df[feats].to_numpy(float)).all()


def test_wilson_ci_contains_rate():
    lo, hi = wilson_ci(50, 1000)
    assert lo < 0.05 < hi and 0.03 < lo and hi < 0.07


def test_aa_replay_naive_inflates_msprt_controls():
    y = np.random.default_rng(1).normal(size=4000)
    out = aa_replay(y, n_reps=300, n_looks=30, seed=2)["rules"]
    assert out["naive_peeking"]["rate"] > 0.12
    assert out["msprt"]["rate"] < 0.06
    assert 0.01 < out["fixed"]["rate"] < 0.10
    assert out["obf"]["rate"] < 0.10


def test_effect_replay_detects_real_effect():
    rng = np.random.default_rng(3)
    n = 40_000
    t = (rng.random(n) < 0.5).astype(int)
    y = rng.normal(size=n) + 0.15 * t
    out = effect_replay(y, t, n_sub=8000, n_reps=60, n_looks=20, seed=4)["rules"]
    assert out["fixed"]["rate"] > 0.9
    assert out["msprt"]["rate"] > 0.6
    assert out["msprt"]["mean_stop_fraction"] < 1.0


def test_readout_without_assignment_audit():
    rng = np.random.default_rng(5)
    n = 4000
    df = pd.DataFrame({"unit_id": np.arange(n),
                       "variant": rng.choice(["control", "treatment"], n),
                       "visit": rng.integers(0, 2, n)})
    from expplatform.config import ExperimentConfig, MetricSpec

    cfg = ExperimentConfig(name="x", metrics=[MetricSpec(name="visit", kind="binary",
                                                         role="primary")])
    out = build_readout(df, cfg, include_segments=False, check_assignment=False)
    assert out["assignment_check"]["skipped"] and not out["warnings"]


def test_uplift_curve_oracle_beats_random():
    rng = np.random.default_rng(6)
    n = 20_000
    x = rng.normal(size=n)
    t = (rng.random(n) < 0.5).astype(int)
    tau = np.where(x > 1, 0.3, 0.0)
    y = (rng.random(n) < 0.1 + tau * t).astype(float)
    good = curve_summary(uplift_curve(x, y, t))
    rand = curve_summary(uplift_curve(rng.random(n), y, t))
    assert good["auuc_gain"] > 0.01 > abs(rand["auuc_gain"])
    # x > 1 is the top ~16% of users and holds the whole effect.
    assert good["share_top_20"] > 0.75
    assert good["ate"] == pytest.approx(y[t == 1].mean() - y[t == 0].mean())


@pytest.mark.parametrize("name", list(LEARNERS))
def test_learners_rank_responders(name):
    rng = np.random.default_rng(7)
    n = 6000
    x = rng.normal(size=(n, 3))
    t = (rng.random(n) < 0.7).astype(int)
    tau = 0.4 * (x[:, 0] > 0)
    y = 0.5 * x[:, 1] + tau * t + rng.normal(scale=0.5, size=n)
    tr = np.arange(n) < 4000
    s = LEARNERS[name](x[tr], y[tr], t[tr], x[~tr], e=0.7)
    assert s.shape == (n - 4000,)
    if name != "response":
        assert np.corrcoef(s, tau[~tr])[0, 1] > 0.4


def test_evaluate_uplift_bootstrap_intervals():
    rng = np.random.default_rng(8)
    n = 5000
    x = rng.normal(size=n)
    t = (rng.random(n) < 0.5).astype(int)
    y = (rng.random(n) < 0.1 + 0.2 * (x > 0.5) * t).astype(float)
    ev = evaluate_uplift({"random": rng.random(n), "oracle": x}, y, t, n_boot=50, seed=9)
    o = ev["models"]["oracle"]
    assert o["auuc_gain"]["ci_low"] <= o["auuc_gain"]["estimate"] <= o["auuc_gain"]["ci_high"]
    assert o["auuc_gain_vs_random"]["ci_low"] > 0
    assert len(o["curve"]["phi"]) == 100


def test_balance_check_flags_shifted_feature():
    from expplatform.analysis import balance_check

    rng = np.random.default_rng(10)
    xt = rng.normal(size=(20_000, 2))
    xc = rng.normal(size=(20_000, 2))
    ok = balance_check(xt, xc, ["a", "b"])
    assert not ok["imbalanced"]
    xt[:, 1] += 0.1
    bad = balance_check(xt, xc, ["a", "b"])
    assert bad["imbalanced"] and bad["features"][1]["p_holm"] < 1e-6


def test_aipw_removes_confounding():
    from expplatform.analysis import aipw_ate

    rng = np.random.default_rng(11)
    n = 50_000
    x = rng.normal(size=n)
    e = 1 / (1 + np.exp(-x))
    t = (rng.random(n) < e).astype(float)
    y = x + 0.3 * t + rng.normal(size=n)
    naive = y[t == 1].mean() - y[t == 0].mean()
    res = aipw_ate(y, t, x, x + 0.3, e)
    assert naive > 0.8
    assert res.ci_low < 0.3 < res.ci_high


def test_evaluate_uplift_ipw_corrects_confounded_arms():
    rng = np.random.default_rng(12)
    n = 40_000
    x = rng.normal(size=n)
    e = 1 / (1 + np.exp(-x))
    t = (rng.random(n) < e).astype(int)
    y = x + 0.2 * t + rng.normal(size=n)
    raw = evaluate_uplift({"s": x}, y, t, n_boot=5, seed=1)["models"]["s"]["ate"]["estimate"]
    ipw = evaluate_uplift({"s": x}, y, t, n_boot=5, seed=1, propensity=e)
    assert raw > 0.8
    assert abs(ipw["models"]["s"]["ate"]["estimate"] - 0.2) < 0.06
    assert ipw["weighting"] == "ipw"
