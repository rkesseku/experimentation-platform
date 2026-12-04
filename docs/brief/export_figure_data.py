"""Writes docs/brief/figure_data.json, the inputs to make_figures.R that are not in
examples/results.json: the demo readout and the illustrative null path for the peeking figure.

Run from the repository root:  PYTHONPATH=src python docs/brief/export_figure_data.py
"""
import json
import math
from pathlib import Path

import numpy as np

from expplatform.demo import demo_config, demo_frame
from expplatform.report import build_readout
from expplatform.sequential import msprt_path

HERE = Path(__file__).parent

# Illustrative null experiment: 50 looks, 100 new units per arm per look, known variance.
# The seed is the first one whose path the naive 95% test mis-calls (crosses 1.96 after the
# fifth look without ever passing 3.0), so the panel shows the mechanism, not a rate.
K, m = 50, 100
ns = m * np.arange(1, K + 1)
v = 2.0 / ns
for seed in range(2000):
    rng = np.random.default_rng(seed)
    d = np.cumsum(rng.normal(0, math.sqrt(2.0 / m), K)) / np.arange(1, K + 1)
    z = d / np.sqrt(v)
    if (np.abs(z) > 1.96).any() and not (np.abs(z) > 3.0).any() and np.argmax(np.abs(z) > 1.96) > 5:
        break
path = msprt_path(d, v, 0.2 ** 2)
hit = int(np.argmax(np.abs(d) > 1.96 * np.sqrt(v)))

out = {
    "null_path": {
        "seed": seed, "tau": 0.2, "n_per_arm": ns.tolist(), "estimate": d.tolist(),
        "naive_halfwidth": (1.96 * np.sqrt(v)).tolist(),
        "cs_low": np.asarray(path.cs_low).tolist(), "cs_high": np.asarray(path.cs_high).tolist(),
        "first_naive_crossing_index": hit,
    },
    "readout": build_readout(demo_frame(), demo_config()),
}
(HERE / "figure_data.json").write_text(json.dumps(out, indent=1, default=float))
print("null path seed", seed, "hit at n =", int(ns[hit]))
