"""Public demo: why A/B tests need guard rails, shown on simulated and real experiments.

Run locally:   streamlit run app/streamlit_app.py
Hugging Face:  see deploy/huggingface/README.md

Three pages:
  1. Peeking: simulate A/A tests (no real effect) and count how many look like wins when
     someone checks the dashboard every day, with and without the anytime-valid mSPRT.
  2. Readout: the platform's readout on a simulated experiment. Turn on a logging bug that drops
     treated users and watch the sample-ratio check block the decision.
  3. Targeting: pick an ad budget and read off how much of the incremental effect each model
     captures on 1.4 million held-out Criteo users (saved results, nothing is refit).

Pages can be opened directly with query parameters, for example ``?page=peeking&looks=50``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def _find_root() -> Path:
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent):
        if (cand / "docs" / "results" / "real_data.json").exists():
            return cand
    return here.parent


ROOT = _find_root()
if (ROOT / "src").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from expplatform.dashboard import render_readout
from expplatform.demo import demo_frame
from expplatform.sequential import peeking_simulation

REPO = "https://github.com/rkesseku/experimentation-platform"
PAGES = {"peeking": "1. Peeking", "readout": "2. Readout", "targeting": "3. Targeting"}
MODEL_LAB = {"random": "Random", "response": "Response model", "t_learner": "T-learner",
             "x_learner": "X-learner", "dr_learner": "DR-learner",
             "causal_forest": "Causal forest"}
PALETTE = ["#9a9a9a", "#c08a2e", "#6b7f99", "#2f8f83", "#2f4b7c", "#7d5a8c"]
RULE_LAB = {"naive_peeking": "Check daily, stop at p < 0.05", "fixed": "One look at the end",
            "obf": "O'Brien-Fleming, up to 5 planned looks", "msprt": "mSPRT, check any time"}


@st.cache_data
def load_results() -> dict:
    with open(ROOT / "docs" / "results" / "real_data.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def run_peeking(looks: int, n_sims: int, seed: int) -> dict:
    return peeking_simulation(n_sims=n_sims, n_looks=looks, n_per_look=100, effect=0.0,
                              tau=0.2, gs_looks=min(5, looks), seed=seed)


def _qp(name: str, default: str) -> str:
    return str(st.query_params.get(name, default))


def page_peeking(res: dict) -> None:
    st.header("How often does a test with no real effect look like a win?")
    st.write(
        "Each simulated test compares two identical versions (an A/A test), so every "
        "\"significant\" result is a false win. Product teams often check the dashboard every "
        "day and stop as soon as p < 0.05. Move the slider to see what that does.")
    looks = st.slider("Times someone checks the dashboard", 1, 100,
                      int(_qp("looks", "50")), key="looks")
    n_sims = st.select_slider("Simulated A/A tests", [1000, 2000, 5000], 2000)
    sim = run_peeking(looks, n_sims, 2026)
    rows = pd.DataFrame({"rule": [RULE_LAB[k] for k in RULE_LAB],
                         "rate": [sim[k] for k in RULE_LAB]})
    c1, c2 = st.columns(2)
    c1.metric("False wins per 100 tests, daily checking", f"{100 * sim['naive_peeking']:.0f}")
    c2.metric("False wins per 100 tests, mSPRT", f"{100 * sim['msprt']:.1f}")
    chart = alt.Chart(rows).mark_bar().encode(
        x=alt.X("rate:Q", title="share of A/A tests declared a win",
                axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.6])),
        y=alt.Y("rule:N", sort=list(RULE_LAB.values()), title=None,
                axis=alt.Axis(labelLimit=320, labelFontSize=13)),
        color=alt.condition(alt.datum.rule == RULE_LAB["naive_peeking"],
                            alt.value("#b5544a"), alt.value("#2f4b7c")),
        tooltip=[alt.Tooltip("rate:Q", format=".1%")]).properties(height=220)
    rule = alt.Chart(pd.DataFrame({"x": [0.05]})).mark_rule(strokeDash=[4, 3]).encode(x="x:Q")
    st.altair_chart(chart + rule, width="stretch")
    st.caption(f"{n_sims:,} simulated tests, 100 users per arm between looks, alpha = 0.05. "
               "The dashed line is the 5% error rate the team thinks it is running at.")

    aa = res["aa"]["criteo_visit"]
    st.subheader("Same check on real traffic")
    st.write(
        f"The repository repeats this on the {aa['n_units']:,} control users of Criteo's ad "
        f"experiment, split at random {aa['n_reps']:,} times and checked {aa['n_looks']} times. "
        f"Daily checking produced a false win in "
        f"**{100 * aa['rules']['naive_peeking']['rate']:.1f}%** of splits. The mSPRT did in "
        f"**{100 * aa['rules']['msprt']['rate']:.1f}%**.")


def page_readout() -> None:
    st.header("The readout a product team would see")
    st.write(
        "A simulated checkout redesign with 40,000 users and a real lift in revenue per user. "
        "Now add a logging bug that silently drops some treated users. The effect still looks "
        "fine, but the sample-ratio check stops anyone from shipping on broken data.")
    drop_pct = st.slider("Logging bug: % of treated users lost", 0.0, 10.0,
                         float(_qp("srm", "0")), 0.5, key="srm")
    render_readout(demo_frame(7, 40_000, drop_pct / 100.0), check=True)


def _curve_frame(models: dict) -> pd.DataFrame:
    parts = []
    for key, lab in MODEL_LAB.items():
        if key not in models:
            continue
        m = models[key]
        phi = np.r_[0.0, m["curve"]["phi"]]
        share = np.r_[0.0, m["curve"]["uplift"]] / m["ate"]["estimate"]
        parts.append(pd.DataFrame({"model": lab, "targeted": phi, "share": share}))
    return pd.concat(parts, ignore_index=True)


def page_targeting(res: dict) -> None:
    up = res["uplift"]
    st.header("Who should see the ad?")
    st.write(
        f"Uplift models rank users by how much the ad changes their behavior. These curves "
        f"come from {up['n_test']:,} held-out users of Criteo's experiment (saved results, "
        "nothing is refit here). Pick a budget and read off the share of all ad-driven visits "
        "you would still get.")
    budget = st.slider("Budget: % of users who see the ad", 5, 100,
                       int(_qp("budget", "20")), 5, key="budget")
    ipw = st.checkbox("Reweight for the small randomization imbalance found in this data (IPW)",
                      _qp("ipw", "0") == "1")
    cv = _curve_frame(up["ipw"]["models"] if ipw else up["models"])
    at = (cv.assign(gap=(cv["targeted"] - budget / 100).abs())
          .sort_values("gap").groupby("model", sort=False).head(1))
    best = at[at["model"] != "Random"].sort_values("share", ascending=False).iloc[0]
    c1, c2 = st.columns(2)
    c1.metric(f"Best model at {budget}% budget", best["model"])
    c2.metric("Share of incremental visits kept", f"{100 * min(best['share'], 1.0):.0f}%",
              f"random targeting: {budget}%", delta_color="off")
    line = alt.Chart(cv).mark_line().encode(
        x=alt.X("targeted:Q", title="users who see the ad", axis=alt.Axis(format="%")),
        y=alt.Y("share:Q", title="share of all incremental visits", axis=alt.Axis(format="%")),
        color=alt.Color("model:N", sort=list(MODEL_LAB.values()), title=None,
                        scale=alt.Scale(domain=list(MODEL_LAB.values()), range=PALETTE)),
        strokeDash=alt.condition(alt.datum.model == "Random", alt.value([4, 3]),
                                 alt.value([1, 0]))).properties(height=330)
    mark = alt.Chart(pd.DataFrame({"x": [budget / 100]})).mark_rule(color="#777").encode(x="x:Q")
    st.altair_chart(line + mark, width="stretch")
    st.caption("Curves are estimated from a randomized test set, so they wobble, and the weighted "
               "ones can pass 100%. In this data a plain response model ranks users about as "
               "well as the dedicated uplift learners.")


def main() -> None:
    st.set_page_config(page_title="A/B testing guard rails", layout="wide")
    res = load_results()
    with st.sidebar:
        st.title("A/B testing guard rails")
        start = _qp("page", "peeking")
        keys = list(PAGES)
        page = st.radio("Page", keys, index=keys.index(start) if start in keys else 0,
                        format_func=PAGES.get)
        st.markdown(
            "Tested on 14 million users from two public randomized experiments "
            "(Criteo ad incrementality and the Hillstrom e-mail test).")
        st.markdown(f"[Code and full report]({REPO})")
    if page == "peeking":
        page_peeking(res)
    elif page == "readout":
        page_readout()
    else:
        page_targeting(res)


main()
