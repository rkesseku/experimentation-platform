"""Uplift (CATE) models and their evaluation on held-out randomized data.

Learners take a ``make_model`` factory that returns a fresh regressor with ``fit`` and
``predict``. scikit-learn's ``HistGradientBoostingRegressor`` is the default and LightGBM's
``LGBMRegressor`` works unchanged. The treated share ``e`` is the known randomization
probability, so no propensity model is needed.

Evaluation uses the uplift curve. Sort held-out units by predicted uplift, take the top
fraction ``phi`` and estimate the effect in that group by a difference in means, which is
unbiased because treatment was randomized within every group. The curve
``U(phi) = phi * (mean_T(top phi) - mean_C(top phi))`` is the extra outcome per user in the
whole population if only the top ``phi`` were treated. Random targeting gives the straight line
``phi * ATE``. ``U(phi) / U(1)`` is the share of the total effect captured by treating the top
``phi``. AUUC is the area under ``U`` and is reported net of the random line.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def default_model():
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, min_samples_leaf=100,
                                         random_state=0)


ModelFactory = Callable[[], object]


def _fit(make_model: ModelFactory, x: np.ndarray, y: np.ndarray):
    m = make_model()
    m.fit(x, y)
    return m


def response_model(x, y, t, x_new, make_model: ModelFactory = default_model, **_) -> np.ndarray:
    """Baseline that targets users most likely to respond under treatment (not an uplift model)."""
    return _fit(make_model, x[t == 1], y[t == 1]).predict(x_new)


def t_learner(x, y, t, x_new, make_model: ModelFactory = default_model, **_) -> np.ndarray:
    """``mu1(x) - mu0(x)`` from separate outcome models per arm."""
    m1 = _fit(make_model, x[t == 1], y[t == 1])
    m0 = _fit(make_model, x[t == 0], y[t == 0])
    return m1.predict(x_new) - m0.predict(x_new)


def x_learner(x, y, t, x_new, e: float, make_model: ModelFactory = default_model, **_):
    """Kunzel et al. (2019) X-learner with known propensity ``e``.

    Imputed effects ``y1 - mu0(x1)`` and ``mu1(x0) - y0`` are regressed on ``x`` within each arm,
    and the two effect models are blended as ``e * tau0 + (1 - e) * tau1``, which puts more
    weight on the model trained in the larger arm's counterpart.
    """
    t1, t0 = t == 1, t == 0
    m1 = _fit(make_model, x[t1], y[t1])
    m0 = _fit(make_model, x[t0], y[t0])
    tau1 = _fit(make_model, x[t1], y[t1] - m0.predict(x[t1]))
    tau0 = _fit(make_model, x[t0], m1.predict(x[t0]) - y[t0])
    return e * tau0.predict(x_new) + (1 - e) * tau1.predict(x_new)


def dr_learner(x, y, t, x_new, e: float, make_model: ModelFactory = default_model,
               n_folds: int = 2, seed: int = 0, **_) -> np.ndarray:
    """Kennedy (2023) DR-learner: regress the cross-fitted AIPW pseudo-outcome on ``x``.

    ``phi = mu1 - mu0 + t (y - mu1) / e - (1 - t)(y - mu0) / (1 - e)`` with outcome models fit on
    the other folds, so each unit's pseudo-outcome does not reuse its own residual noise.
    """
    from sklearn.model_selection import KFold

    phi = np.zeros(len(y))
    for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(x):
        ttr = t[tr]
        m1 = _fit(make_model, x[tr][ttr == 1], y[tr][ttr == 1])
        m0 = _fit(make_model, x[tr][ttr == 0], y[tr][ttr == 0])
        mu1, mu0 = m1.predict(x[te]), m0.predict(x[te])
        phi[te] = mu1 - mu0 + t[te] * (y[te] - mu1) / e - (1 - t[te]) * (y[te] - mu0) / (1 - e)
    return _fit(make_model, x, phi).predict(x_new)


LEARNERS = {"response": response_model, "t_learner": t_learner, "x_learner": x_learner,
            "dr_learner": dr_learner}


def uplift_curve(
    score: np.ndarray, y: np.ndarray, t: np.ndarray, n_points: int = 100,
    weights: np.ndarray | None = None, order: np.ndarray | None = None,
) -> dict:
    """Uplift curve ``U(phi)`` on a grid of top fractions (``phi`` = 1/n_points .. 1).

    Ties in ``score`` are broken at random by the caller's ordering. ``weights`` supports the
    Poisson bootstrap, and a precomputed ``order`` (descending score) avoids re-sorting.
    """
    if order is None:
        order = np.argsort(-np.asarray(score), kind="stable")
    y, t = np.asarray(y, float)[order], np.asarray(t, float)[order]
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)[order]
    wt, wc = w * t, w * (1 - t)
    cwt, cwc = np.cumsum(wt), np.cumsum(wc)
    cyt, cyc = np.cumsum(wt * y), np.cumsum(wc * y)
    cw = np.cumsum(w)
    n = len(y)
    idx = np.clip(np.round(np.arange(1, n_points + 1) / n_points * n).astype(int) - 1, 0, n - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tau_top = cyt[idx] / cwt[idx] - cyc[idx] / cwc[idx]
    phi = cw[idx] / cw[-1]
    u = np.nan_to_num(phi * tau_top)
    return {"phi": phi, "uplift": u, "ate": float(u[-1])}


def curve_summary(curve: dict, at: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5)) -> dict:
    phi, u = curve["phi"], curve["uplift"]
    ate = curve["ate"]
    # Trapezoid area including the origin.
    p = np.concatenate([[0.0], phi])
    uu = np.concatenate([[0.0], u])
    area = float(np.sum((p[1:] - p[:-1]) * (uu[1:] + uu[:-1]) / 2))
    out = {"auuc": area, "auuc_random": ate / 2, "auuc_gain": area - ate / 2, "ate": ate}
    for a in at:
        k = int(np.argmin(np.abs(phi - a)))
        out[f"share_top_{round(a * 100)}"] = float(u[k] / ate) if ate else float("nan")
        out[f"uplift_top_{round(a * 100)}"] = float(u[k] / phi[k])
    return out


def evaluate_uplift(
    scores: dict[str, np.ndarray], y: np.ndarray, t: np.ndarray, n_boot: int = 200,
    n_points: int = 100, alpha: float = 0.05, seed: int = 0,
    propensity: np.ndarray | None = None,
) -> dict:
    """Point summaries and Poisson-bootstrap CIs for several score vectors on one test set.

    The same bootstrap weights are used for every model in a replicate, so differences between
    models (``<stat>_vs_<other>`` for every pair) get paired intervals. The fitted models
    are held fixed: the intervals cover test-set sampling noise, not training variability.

    With ``propensity`` (cross-fitted ``P(T=1 | x)`` on the test set) every unit is weighted by
    ``1/e`` (treated) or ``1/(1-e)`` (control), so the group effects along the curve are inverse-
    propensity-weighted. Use it when a balance check shows the arms differ before treatment.
    """
    rng = np.random.default_rng(seed)
    t = np.asarray(t)
    if propensity is None:
        base = np.ones(len(y))
    else:
        e = np.clip(np.asarray(propensity, float), 0.01, 0.99)
        base = np.where(t == 1, 1 / e, 1 / (1 - e))
    names = list(scores)
    orders = {k: np.argsort(-np.asarray(s), kind="stable") for k, s in scores.items()}
    curves = {k: uplift_curve(s, y, t, n_points, base, orders[k]) for k, s in scores.items()}
    point = {k: curve_summary(c) for k, c in curves.items()}
    boots: dict[str, list[dict]] = {k: [] for k in names}
    for _ in range(n_boot):
        w = rng.poisson(1.0, len(y)) * base
        for k in names:
            boots[k].append(curve_summary(
                uplift_curve(scores[k], y, t, n_points, w, orders[k])))
    out = {}
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    for k in names:
        res = {}
        for stat, val in point[k].items():
            arr = np.array([b[stat] for b in boots[k]])
            res[stat] = {"estimate": val, "ci_low": float(np.quantile(arr, lo_q)),
                         "ci_high": float(np.quantile(arr, hi_q))}
        for other in names:
            if other == k:
                continue
            for stat in ("auuc_gain", "share_top_10", "share_top_20"):
                diff = np.array([b[stat] - r[stat] for b, r in zip(boots[k], boots[other])])
                res[f"{stat}_vs_{other}"] = {
                    "estimate": point[k][stat] - point[other][stat],
                    "ci_low": float(np.quantile(diff, lo_q)),
                    "ci_high": float(np.quantile(diff, hi_q))}
        res["curve"] = {"phi": curves[k]["phi"].tolist(), "uplift": curves[k]["uplift"].tolist()}
        out[k] = res
    return {"models": out, "n_test": len(y), "n_boot": n_boot,
            "weighting": "none" if propensity is None else "ipw"}
