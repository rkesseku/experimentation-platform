"""Replays of sequential monitoring on recorded experiment data.

Simulations only show how a test behaves on data that follow the simulator's assumptions. These
replays feed *recorded* outcomes through the same monitoring rules:

* :func:`aa_replay` splits one arm (normally the control group) into two random halves and
  streams the units in random order. There is no treatment, so every rejection is a false
  positive. Repeating the random split and order many times gives a real-data estimate of the
  false-positive rate under naive peeking, the mSPRT, O'Brien-Fleming and a fixed horizon.
* :func:`effect_replay` streams random subsamples of a real treatment-control experiment in
  random order and records how often, and how early, each rule detects the effect.

Both work on cumulative sums at the look points, so each replay costs one permutation of the
data and no per-look refitting.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from .sequential import group_sequential_bounds, msprt_log_lr


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = stats.norm.isf(alpha / 2)
    p = k / n
    den = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (float(mid - half), float(mid + half))


def _look_points(n: int, n_looks: int) -> np.ndarray:
    pts = np.unique(np.round(np.linspace(n / n_looks, n, n_looks)).astype(int))
    return pts[pts >= 2]


def _path_stats(y: np.ndarray, arm: np.ndarray, looks: np.ndarray) -> tuple[np.ndarray, ...]:
    """Difference in means (arm 1 - arm 0) and its Welch variance at each look."""
    out_d, out_v, ok = [], [], []
    c1 = np.cumsum(arm)
    s1, q1 = np.cumsum(y * arm), np.cumsum(y * y * arm)
    s, q = np.cumsum(y), np.cumsum(y * y)
    for m in looks:
        n1 = c1[m - 1]
        n0 = m - n1
        if n1 < 2 or n0 < 2:
            out_d.append(0.0), out_v.append(np.inf), ok.append(False)
            continue
        a1, b1 = s1[m - 1], q1[m - 1]
        a0, b0 = s[m - 1] - a1, q[m - 1] - b1
        m1, m0 = a1 / n1, a0 / n0
        v1 = max(b1 - n1 * m1 * m1, 0.0) / (n1 - 1)
        v0 = max(b0 - n0 * m0 * m0, 0.0) / (n0 - 1)
        out_d.append(m1 - m0)
        out_v.append(v1 / n1 + v0 / n0)
        ok.append(v1 + v0 > 0)
    return np.array(out_d), np.array(out_v), np.array(ok)


def _rules(d, v, ok, tau2, alpha, gs_idx, gs_bounds):
    """First look index at which each rule rejects (or -1)."""
    z = np.where(ok, d / np.sqrt(np.where(ok, v, 1.0)), 0.0)
    zc = stats.norm.isf(alpha / 2)
    naive = np.flatnonzero(ok & (np.abs(z) > zc))
    llr = np.where(ok, msprt_log_lr(d, np.where(ok, v, 1.0), tau2), -np.inf)
    ms = np.flatnonzero(llr >= math.log(1 / alpha))
    obf = [gs_idx[k] for k, b in enumerate(gs_bounds) if ok[gs_idx[k]] and abs(z[gs_idx[k]]) >= b]
    return {
        "fixed": len(z) - 1 if ok[-1] and abs(z[-1]) > zc else -1,
        "naive_peeking": int(naive[0]) if naive.size else -1,
        "msprt": int(ms[0]) if ms.size else -1,
        "obf": int(obf[0]) if obf else -1,
    }


def _summarise(first: dict[str, list[int]], looks: np.ndarray, alpha: float) -> dict:
    n_reps = len(next(iter(first.values())))
    out = {}
    for rule, idx in first.items():
        idx = np.array(idx)
        k = int((idx >= 0).sum())
        lo, hi = wilson_ci(k, n_reps, alpha)
        stop = looks[idx[idx >= 0]] / looks[-1] if k else np.array([])
        out[rule] = {"rejections": k, "rate": k / n_reps, "ci_low": lo, "ci_high": hi,
                     "mean_stop_fraction": float(stop.mean()) if k else None}
    return out


def _gs_setup(looks: np.ndarray, gs_looks: int, alpha: float):
    fr_target = np.arange(1, gs_looks + 1) / gs_looks
    idx = np.array([int(np.argmin(np.abs(looks / looks[-1] - f))) for f in fr_target])
    idx = np.unique(idx)
    bounds = group_sequential_bounds(looks[idx] / looks[-1], alpha, "obf")
    return idx, bounds


def aa_replay(
    y: np.ndarray, n_reps: int = 1000, n_looks: int = 50, alpha: float = 0.05,
    tau_scale: float = 0.1, gs_looks: int = 5, share: float = 0.5, seed: int = 0,
) -> dict:
    """False-positive rates of each monitoring rule on random A/A splits of real outcomes.

    ``y`` holds the outcomes of one arm. Each replay shuffles the units, labels a random
    ``share`` of them as the pseudo-treatment and looks ``n_looks`` times at equally spaced
    sample sizes. ``tau`` (the mSPRT mixing sd) is ``tau_scale`` times the outcome sd, the same
    default as the readout.
    """
    y = np.asarray(y, float)
    n = len(y)
    rng = np.random.default_rng(seed)
    looks = _look_points(n, n_looks)
    gs_idx, gs_b = _gs_setup(looks, gs_looks, alpha)
    tau2 = (tau_scale * y.std()) ** 2
    first: dict[str, list[int]] = {"fixed": [], "naive_peeking": [], "msprt": [], "obf": []}
    for _ in range(n_reps):
        yy = y[rng.permutation(n)]
        arm = (rng.random(n) < share).astype(float)
        d, v, ok = _path_stats(yy, arm, looks)
        for rule, i in _rules(d, v, ok, tau2, alpha, gs_idx, gs_b).items():
            first[rule].append(i)
    return {"n_units": n, "n_reps": n_reps, "n_looks": len(looks), "alpha": alpha,
            "tau": float(math.sqrt(tau2)), "obf_bounds": gs_b.tolist(),
            "rules": _summarise(first, looks, alpha)}


def effect_replay(
    y: np.ndarray, treat: np.ndarray, n_sub: int, n_reps: int = 200, n_looks: int = 50,
    alpha: float = 0.05, tau_scale: float = 0.1, gs_looks: int = 5, seed: int = 0,
) -> dict:
    """Detection rate and stopping time of each rule on random subsamples of a real experiment.

    Each replay draws ``n_sub`` units without replacement from the full experiment (so the
    treated share matches the design), streams them in random order and applies every rule.
    """
    y = np.asarray(y, float)
    t = np.asarray(treat).astype(float)
    rng = np.random.default_rng(seed)
    looks = _look_points(n_sub, n_looks)
    gs_idx, gs_b = _gs_setup(looks, gs_looks, alpha)
    tau2 = (tau_scale * y.std()) ** 2
    first: dict[str, list[int]] = {"fixed": [], "naive_peeking": [], "msprt": [], "obf": []}
    for _ in range(n_reps):
        idx = rng.choice(len(y), n_sub, replace=False)
        d, v, ok = _path_stats(y[idx], t[idx], looks)
        for rule, i in _rules(d, v, ok, tau2, alpha, gs_idx, gs_b).items():
            first[rule].append(i)
    return {"n_sub": n_sub, "n_reps": n_reps, "n_looks": len(looks), "alpha": alpha,
            "tau": float(math.sqrt(tau2)), "rules": _summarise(first, looks, alpha)}
