"""Readout, A/A checks, sequential replays and uplift models on two real randomized experiments.

Run ``bash scripts/download_data.sh`` first. Each stage writes its section of
``docs/results/real_data.json`` so stages can be re-run on their own::

    python examples/real_data.py --stage all
    python examples/real_data.py --stage hillstrom criteo_readout aa replay uplift

Stages and sample sizes (fixed seeds):
* ``hillstrom``       all 64,000 customers (three arms).
* ``criteo_readout``  all 13,979,592 Criteo users; the randomization check classifier uses a
                      1,000,000-user random subsample.
* ``aa``              Criteo control group (2,096,937 users) and Hillstrom control group.
* ``replay``          random subsamples of Criteo (sizes stated in the output).
* ``uplift``          a 20% random subsample of Criteo split 50/50 into train and test; the
                      causal forest is trained on 300,000 of the training users.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from expplatform import analysis as an
from expplatform.assignment import srm_test
from expplatform.config import ExperimentConfig, MetricSpec, SequentialSpec
from expplatform.datasets import (
    CRITEO_FEATURES,
    CRITEO_FLAGS,
    convert_criteo,
    hillstrom_features,
    load_criteo,
    load_hillstrom,
)
from expplatform.replay import aa_replay, effect_replay
from expplatform.report import build_readout
from expplatform.uplift import LEARNERS, evaluate_uplift

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "docs" / "results" / "real_data.json"
CRITEO_GZ = RAW / "criteo-research-uplift-v2.1.csv.gz"
CRITEO_PQ = RAW / "criteo-uplift-v2.1.parquet"
HILLSTROM = RAW / "hillstrom.csv"
N_JOBS = 4


def lgbm(**kw):
    from lightgbm import LGBMRegressor

    params = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 63,
              "min_child_samples": 500, "subsample": 0.8, "subsample_freq": 1,
              "colsample_bytree": 0.9, "n_jobs": N_JOBS, "random_state": 0, "verbose": -1}
    params.update(kw)
    return lambda: LGBMRegressor(**params)


def save(section: str, payload: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data[section] = payload
    OUT.write_text(json.dumps(data, indent=1, default=float))
    print(f"wrote {section} -> {OUT.relative_to(ROOT)}")


def effect_row(res: an.EffectResult) -> dict:
    d = res.to_dict()
    d["ci_width"] = res.ci_high - res.ci_low
    return d


def compare_adjustments(y_t, y_c, covs: dict[str, tuple[np.ndarray, np.ndarray]], binary: bool):
    """Unadjusted vs each covariate adjustment: effects, variance cut, CI-width shrink."""
    if binary:
        raw = an.two_proportion_ztest(int(y_t.sum()), len(y_t), int(y_c.sum()), len(y_c))
    else:
        raw = an.welch_ttest(y_t, y_c)
    out = {"unadjusted": effect_row(raw)}
    for name, (xt, xc) in covs.items():
        adj = an.cuped(y_t, xt, y_c, xc)
        row = effect_row(adj)
        row["variance_reduction"] = 1 - (adj.se / raw.se) ** 2
        row["ci_width_shrink"] = 1 - (adj.ci_high - adj.ci_low) / (raw.ci_high - raw.ci_low)
        out[name] = row
    return out


# ------------------------------------------------------------------------ Hillstrom


def stage_hillstrom() -> None:
    df = load_hillstrom(HILLSTROM)
    feats = hillstrom_features(df)
    x = df[feats].to_numpy(float)
    counts = df["variant"].value_counts().to_dict()
    srm = srm_test(counts, {"control": 1, "mens": 1, "womens": 1})
    outcomes = {"visit": True, "conversion": True, "spend": False}
    # CUPAC covariates: cross-fitted predictions of each outcome from pre-period features,
    # fit on all three arms (no unit's own outcome is used for its own covariate).
    for col in outcomes:
        df[f"cupac_{col}"] = an.cupac_covariate(x, df[col].to_numpy(float), n_folds=5, seed=0)

    comparisons, pvals, labels = {}, [], []
    for arm in ("mens", "womens"):
        sub = df[df["variant"].isin(["control", arm])].sample(frac=1.0, random_state=1)
        t, c = sub[sub["variant"] == arm], sub[sub["variant"] == "control"]
        bal = an.balance_check(t[feats].to_numpy(float), c[feats].to_numpy(float), feats)
        metrics = {}
        for col, binary in outcomes.items():
            covs = {"cuped_history": (t["history"].to_numpy(float), c["history"].to_numpy(float)),
                    "cupac_gbm": (t[f"cupac_{col}"].to_numpy(), c[f"cupac_{col}"].to_numpy())}
            metrics[col] = compare_adjustments(t[col].to_numpy(float), c[col].to_numpy(float),
                                               covs, binary)
            metrics[col]["corr_history"] = float(np.corrcoef(sub[col], sub["history"])[0, 1])
            pvals.append(metrics[col]["cupac_gbm"]["p_value"])
            labels.append(f"{arm}:{col}")
        cfg = ExperimentConfig(
            name=f"hillstrom-{arm}", variants={"control": 0.5, arm: 0.5}, control="control",
            unit_col="unit_id",
            metrics=[MetricSpec(name="visit", kind="binary", role="primary",
                                covariate="cupac_visit"),
                     MetricSpec(name="conversion", kind="binary", covariate="cupac_conversion"),
                     MetricSpec(name="spend", covariate="cupac_spend")],
            sequential=SequentialSpec(looks=20), segment_col="channel")
        ro = build_readout(sub.reset_index(drop=True), cfg, check_assignment=False)
        comparisons[arm] = {
            "metrics": metrics, "balance": bal,
            "readout": {"status": ro["status"], "srm_two_arm": ro["srm"],
                        "metrics": [{k: m[k] for k in ("name", "p_adjusted", "significant",
                                                         "variance_reduction")} |
                                    {"effect": m["effect"]} for m in ro["metrics"]],
                        "sequential": {k: ro["sequential"].get(k) for k in
                                       ("rejected_at_n", "significant", "mixture_sd")} |
                        {"n_total": len(sub), "obf": ro["sequential"].get("obf")},
                        "segments": {"q_p_value": ro["segments"]["q_p_value"],
                                     "segments": [{k: s[k] for k in ("segment", "estimate",
                                                   "ci_low", "ci_high", "p_adjusted")}
                                                  for s in ro["segments"]["segments"]]}},
        }
    holm = an.holm(pvals)
    bh = an.benjamini_hochberg(pvals)
    raw_sig = [p < 0.05 for p in pvals]
    save("hillstrom", {
        "n": len(df), "arm_counts": counts, "srm_three_arm": srm, "features": feats,
        "comparisons": comparisons,
        "multiplicity": {"tests": labels, "p_raw": pvals, "raw_significant": raw_sig,
                         "holm_adjusted": holm["adjusted"], "holm_reject": holm["reject"],
                         "bh_adjusted": bh["adjusted"], "bh_reject": bh["reject"]},
    })


# --------------------------------------------------------------------------- Criteo


def ensure_parquet() -> None:
    if not CRITEO_PQ.exists():
        t0 = time.time()
        n = convert_criteo(CRITEO_GZ, CRITEO_PQ)
        print(f"converted {n:,} rows to parquet in {time.time() - t0:.0f}s")


def crossfit_predict(x: np.ndarray, y: np.ndarray, make_model, n_folds: int, seed: int):
    from sklearn.model_selection import KFold

    pred = np.zeros(len(y), dtype=np.float32)
    for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(x):
        m = make_model()
        m.fit(x[tr], y[tr])
        pred[te] = m.predict(x[te])
    return pred


def stage_criteo_readout() -> None:
    ensure_parquet()
    df = load_criteo(CRITEO_PQ, CRITEO_FEATURES + CRITEO_FLAGS)
    n = len(df)
    t = df["treatment"].to_numpy()
    counts = {"control": int((t == 0).sum()), "treatment": int((t == 1).sum())}
    srm = srm_test(counts, {"control": 0.15, "treatment": 0.85})

    # Covariate balance: standardized mean differences and a classifier that tries to predict
    # treatment from the pre-treatment features (AUC near 0.5 means nothing to predict).
    smd = {}
    for f in CRITEO_FEATURES:
        a, b = df.loc[t == 1, f].to_numpy(np.float64), df.loc[t == 0, f].to_numpy(np.float64)
        smd[f] = float((a.mean() - b.mean()) / math.sqrt((a.var() + b.var()) / 2))
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    rng = np.random.default_rng(11)
    sub = rng.choice(n, 1_000_000, replace=False)
    xs, ts = df[CRITEO_FEATURES].to_numpy()[sub], t[sub]
    ps = np.zeros(len(sub))
    for tr, te in StratifiedKFold(2, shuffle=True, random_state=0).split(xs, ts):
        clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=63,
                             min_child_samples=500, n_jobs=N_JOBS, verbose=-1, random_state=0)
        clf.fit(xs[tr], ts[tr])
        ps[te] = clf.predict_proba(xs[te])[:, 1]
    auc = float(roc_auc_score(ts, ps))
    # Permutation reference for the AUC: same classifier, treatment labels shuffled.
    ts_perm = rng.permutation(ts)
    pp = np.zeros(len(sub))
    for tr, te in StratifiedKFold(2, shuffle=True, random_state=0).split(xs, ts_perm):
        clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=63,
                             min_child_samples=500, n_jobs=N_JOBS, verbose=-1, random_state=0)
        clf.fit(xs[tr], ts_perm[tr])
        pp[te] = clf.predict_proba(xs[te])[:, 1]
    auc_perm = float(roc_auc_score(ts_perm, pp))
    del xs, ps, pp

    # CUPED covariate: the single feature most correlated with the outcome, chosen on a 10%
    # planning subsample. CUPAC: 2-fold cross-fitted LightGBM prediction from all 12 features.
    plan = rng.random(n) < 0.10
    x = df[CRITEO_FEATURES].to_numpy()
    covs_out = {}
    for col in ("visit", "conversion"):
        y = df[col].to_numpy(np.float32)
        cors = {f: float(np.corrcoef(x[plan, i], y[plan])[0, 1])
                for i, f in enumerate(CRITEO_FEATURES)}
        best = max(cors, key=lambda k: abs(cors[k]))
        t0 = time.time()
        df[f"cupac_{col}"] = crossfit_predict(x, y, lgbm(n_estimators=200), 2, seed=0)
        covs_out[col] = {"cuped_feature": best, "feature_correlations": cors,
                         "cupac_seconds": time.time() - t0}
        print(col, best, f"cupac {time.time() - t0:.0f}s")
    del x

    tr_mask = t == 1
    metrics = {}
    for col in ("visit", "conversion"):
        f = covs_out[col]["cuped_feature"]
        y = df[col].to_numpy(np.float64)
        covs = {"cuped_" + f: (df.loc[tr_mask, f].to_numpy(np.float64),
                               df.loc[~tr_mask, f].to_numpy(np.float64)),
                "cupac_lgbm": (df.loc[tr_mask, f"cupac_{col}"].to_numpy(np.float64),
                               df.loc[~tr_mask, f"cupac_{col}"].to_numpy(np.float64))}
        metrics[col] = compare_adjustments(y[tr_mask], y[~tr_mask], covs, binary=True)
        metrics[col].update(covs_out[col])

    slim = df[["visit", "conversion", "cupac_visit", "cupac_conversion"]].copy()
    slim["variant"] = pd.Categorical(np.where(tr_mask, "treatment", "control"))
    slim["unit_id"] = np.arange(n)
    del df
    order = np.random.default_rng(5).permutation(n)  # stream in random order
    slim = slim.iloc[order].reset_index(drop=True)
    cfg = ExperimentConfig(
        name="criteo-uplift", variants={"control": 0.15, "treatment": 0.85},
        metrics=[MetricSpec(name="visit", kind="binary", role="primary",
                            covariate="cupac_visit"),
                 MetricSpec(name="conversion", kind="binary", covariate="cupac_conversion")],
        sequential=SequentialSpec(looks=20))
    ro = build_readout(slim, cfg, include_segments=False, check_assignment=False)
    save("criteo_readout", {
        "n": n, "arm_counts": counts, "treated_share": counts["treatment"] / n, "srm": srm,
        "balance": {"smd": smd, "max_abs_smd": max(abs(v) for v in smd.values()),
                    "classifier_auc": auc, "classifier_auc_permuted": auc_perm,
                    "classifier_n": len(sub)},
        "metrics": metrics,
        "readout": {"status": ro["status"],
                    "metrics": [{k: m[k] for k in ("name", "p_adjusted", "significant",
                                                     "variance_reduction")} |
                                {"effect": m["effect"]} for m in ro["metrics"]],
                    "sequential": {k: ro["sequential"].get(k) for k in
                                   ("rejected_at_n", "significant", "mixture_sd", "obf")}},
    })


def lgbm_clf():
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=63,
                          min_child_samples=500, n_jobs=N_JOBS, verbose=-1, random_state=0)


def crossfit_nuisance(x, y, t, n_folds: int = 2, seed: int = 0, outcomes: bool = True):
    """Cross-fitted propensity e(x) and, optionally, arm-specific outcome models mu0, mu1."""
    from sklearn.model_selection import StratifiedKFold

    e = np.zeros(len(t), dtype=np.float64)
    mu0 = np.zeros(len(t), dtype=np.float32) if outcomes else None
    mu1 = np.zeros(len(t), dtype=np.float32) if outcomes else None
    for tr, te in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(x, t):
        clf = lgbm_clf()
        clf.fit(x[tr], t[tr])
        e[te] = clf.predict_proba(x[te])[:, 1]
        if outcomes:
            t1, t0 = tr[t[tr] == 1], tr[t[tr] == 0]
            mu1[te] = lgbm(n_estimators=200)().fit(x[t1], y[t1]).predict(x[te])
            mu0[te] = lgbm(n_estimators=200)().fit(x[t0], y[t0]).predict(x[te])
    return e, mu0, mu1


def stage_criteo_balance() -> None:
    """Pre-treatment balance on the full data and doubly robust (AIPW) effects."""
    from sklearn.metrics import roc_auc_score

    ensure_parquet()
    df = load_criteo(CRITEO_PQ, CRITEO_FEATURES + ["treatment", "visit", "conversion"])
    t = df["treatment"].to_numpy().astype(int)
    x = df[CRITEO_FEATURES].to_numpy()
    bal = an.balance_check(x[t == 1], x[t == 0], CRITEO_FEATURES)
    out = {"n": len(t), "balance": bal}
    for col in ("visit", "conversion"):
        y = df[col].to_numpy(np.float32)
        t0 = time.time()
        e, mu0, mu1 = crossfit_nuisance(x, y, t, n_folds=2, seed=0)
        aipw = an.aipw_ate(y, t, mu0, mu1, e)
        w = np.where(t == 1, 1 / np.clip(e, 0.01, 0.99), 1 / np.clip(1 - e, 0.01, 0.99))
        hajek = float((w * y * t).sum() / (w * t).sum() - (w * y * (1 - t)).sum() /
                      (w * (1 - t)).sum())
        unadj = an.two_proportion_ztest(int(y[t == 1].sum()), int(t.sum()),
                                        int(y[t == 0].sum()), int((t == 0).sum()))
        out[col] = {"unadjusted": effect_row(unadj), "aipw": effect_row(aipw),
                    "ipw_hajek": hajek, "seconds": time.time() - t0}
        if col == "visit":
            q = np.quantile(e, [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
            out["propensity"] = {"auc_full_data": float(roc_auc_score(t, e)),
                                 "quantiles": dict(zip(["min", "p01", "p05", "p25", "p50", "p75",
                                                        "p95", "p99", "max"], q.tolist())),
                                 "share_clipped": float(((e < 0.01) | (e > 0.99)).mean())}
        print(col, f"{time.time() - t0:.0f}s", aipw.estimate, unadj.estimate)
    save("criteo_balance", out)


def stage_aa() -> None:
    ensure_parquet()
    df = load_criteo(CRITEO_PQ, ["treatment", "visit", "conversion"])
    ctrl = df[df["treatment"] == 0]
    out = {}
    for col in ("visit", "conversion"):
        t0 = time.time()
        out[f"criteo_{col}"] = aa_replay(ctrl[col].to_numpy(float), n_reps=1000, n_looks=50,
                                         seed=100)
        print(col, f"{time.time() - t0:.0f}s", out[f"criteo_{col}"]["rules"]["naive_peeking"])
    del df, ctrl
    h = load_hillstrom(HILLSTROM)
    hc = h[h["variant"] == "control"]
    for col in ("visit", "spend"):
        y = hc[col].to_numpy(float)
        res = aa_replay(y, n_reps=2000, n_looks=50, seed=200)
        res["share_zero"] = float((y == 0).mean())
        res["skewness"] = float(((y - y.mean()) ** 3).mean() / y.std() ** 3)
        out[f"hillstrom_{col}"] = res
    save("aa", out)


def stage_replay() -> None:
    ensure_parquet()
    df = load_criteo(CRITEO_PQ, ["treatment", "visit", "conversion"])
    t = df["treatment"].to_numpy()
    out = {}
    for col, n_sub in (("visit", 50_000), ("conversion", 200_000)):
        y = df[col].to_numpy(float)
        t0 = time.time()
        out[col] = effect_replay(y, t, n_sub=n_sub, n_reps=500, n_looks=50, seed=300)
        out[col]["full_data_effect"] = float(y[t == 1].mean() - y[t == 0].mean())
        print(col, f"{time.time() - t0:.0f}s", {k: v["rate"] for k, v in out[col]["rules"].items()})
    save("replay", out)


def stage_uplift() -> None:
    ensure_parquet()
    df = load_criteo(CRITEO_PQ, CRITEO_FEATURES + ["treatment", "visit", "conversion"],
                     frac=0.20, seed=7)
    df = df.sample(frac=1.0, random_state=8).reset_index(drop=True)  # random tie order
    n = len(df)
    split = np.random.default_rng(9).random(n) < 0.5
    x = df[CRITEO_FEATURES].to_numpy(np.float32)
    y = df["visit"].to_numpy(np.float64)
    t = df["treatment"].to_numpy().astype(int)
    e = float(t.mean())
    xtr, ytr, ttr = x[split], y[split], t[split]
    xte, yte, tte = x[~split], y[~split], t[~split]
    scores, timing = {}, {}
    scores["random"] = np.random.default_rng(10).random(len(yte))
    make = lgbm()
    for name, fn in LEARNERS.items():
        t0 = time.time()
        scores[name] = np.asarray(fn(xtr, ytr, ttr, xte, e=e, make_model=make), float)
        timing[name] = time.time() - t0
        print(name, f"{timing[name]:.0f}s")
    # Causal forest (generalized random forest) on a 300k training subsample.
    try:
        from econml.grf import CausalForest

        t0 = time.time()
        cf_idx = np.random.default_rng(12).choice(len(ytr), 300_000, replace=False)
        cf = CausalForest(n_estimators=200, min_samples_leaf=500, max_samples=0.3,
                          max_depth=12, n_jobs=N_JOBS, random_state=0)
        cf.fit(xtr[cf_idx], ttr[cf_idx].astype(float), ytr[cf_idx])
        scores["causal_forest"] = np.ravel(cf.predict(xte))
        timing["causal_forest"] = time.time() - t0
        print("causal_forest", f"{timing['causal_forest']:.0f}s")
    except ImportError:
        print("econml not installed: skipping the causal forest")
    # The arms are not balanced on the features (see criteo_balance), so the curves are also
    # computed with cross-fitted inverse-propensity weights on the test set.
    t0 = time.time()
    e_te, _, _ = crossfit_nuisance(xte, yte, tte, n_folds=2, seed=14, outcomes=False)
    ev = evaluate_uplift(scores, yte, tte, n_boot=200, n_points=100, seed=13)
    ev_ipw = evaluate_uplift(scores, yte, tte, n_boot=200, n_points=100, seed=13,
                             propensity=e_te)
    print(f"bootstrap {time.time() - t0:.0f}s")
    ev["ipw"] = ev_ipw
    ev.update({"n_sample": n, "n_train": int(split.sum()), "n_test": int((~split).sum()),
               "treated_share": e, "outcome": "visit", "fit_seconds": timing,
               "causal_forest_train_n": 300_000 if "causal_forest" in scores else None,
               "test_ate": float(yte[tte == 1].mean() - yte[tte == 0].mean())})
    save("uplift", ev)


STAGES = {"hillstrom": stage_hillstrom, "criteo_readout": stage_criteo_readout,
          "criteo_balance": stage_criteo_balance,
          "aa": stage_aa, "replay": stage_replay, "uplift": stage_uplift}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", nargs="+", default=["all"], choices=["all", *STAGES])
    args = ap.parse_args()
    for s in STAGES if "all" in args.stage else args.stage:
        t0 = time.time()
        STAGES[s]()
        print(f"stage {s}: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
