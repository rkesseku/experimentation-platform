# Online Experimentation Platform

[![CI](https://github.com/rkesseku/experimentation-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/rkesseku/experimentation-platform/actions/workflows/ci.yml)

**The problem.** Companies launch features, prices and campaigns on the strength of A/B tests, and most bad launch decisions come from the process, not the math. People check the dashboard every day and stop at the first significant result, trust randomization without checking it, and show a campaign to everyone when only some users respond.

**Headline.** In 1,000 A/A tests built from 2.1 million real Criteo users, checking 50 times and stopping at the first p < 0.05 declared a winner in **31 of every 100 tests where nothing had changed**. This platform's sequential readout did so in **0.5 of every 100**. On the same data it caught a randomization flaw that the standard check missed (the reported lift fell from +1.03 to +0.75 points), and its uplift models kept **76% of the ad's extra visits while showing the ad to 20% of users**.

**Known bar.** Johari, Pekelis and Walsh (2019) warn that continuous monitoring can raise the false-positive rate fivefold even with 10,000 samples. On real traffic I measured a sixfold rise over the nominal 5%, and the sequential test kept it below 5%, which is the guarantee it is built to meet. The published uplift benchmark on the Criteo data (Diemert et al., 2021) reports results only as a chart, with a different curve metric, features and split, so a fair numeric comparison is not possible. Its finding that models only separate with about a million test users matches what I saw with 1.4 million.

![Demo: peeking simulator, readout with a logging bug, and ad targeting by budget](docs/demo/demo.gif)

**Try it.** `streamlit run app/streamlit_app.py` starts the demo shown above: change how often the dashboard is checked, add a logging bug that drops treated users, or pick an ad budget. The files for a free Hugging Face Space are in [`deploy/huggingface/`](deploy/huggingface/) (`bash scripts/build_space.sh`). The Space is not deployed yet.

**Read more.** A two-page summary is in [`docs/brief/brief.pdf`](docs/brief/brief.pdf). Methods, every table and the simulation checks are in the [technical report](docs/brief/technical_report.pdf).

## Technical details

### Overview

A Python library, FastAPI service and Streamlit dashboard for **designing, monitoring and analysing online A/B tests** with statistically defensible defaults: variance-reduced power analysis, deterministic bucketing with sample-ratio-mismatch and covariate-balance checks, CUPED/CUPAC, delta-method and doubly robust analysis, anytime-valid sequential monitoring, multiplicity control, guardrail non-inferiority tests, and uplift (heterogeneous-effect) models with uplift-curve evaluation.

The methods are checked in two ways. A simulator with known ground truth backs the test suite. Two public randomized experiments show how the same readout behaves on real traffic: the **Criteo Uplift Prediction** data (13,979,592 users, display advertising, 85% treated) and the **Hillstrom MineThatData** e-mail test (64,000 customers, three arms).

### Results on real experiments

Every number below comes from `python examples/real_data.py` (fixed seeds, output in [`docs/results/real_data.json`](docs/results/real_data.json)). Sample sizes are stated with each result. The uplift models and the effect replays are the only places that use subsamples.

**Headline numbers**

* **Peeking on real data.** I split the 2,096,937 Criteo control users into random A/A halves 1,000 times and looked 50 times per split. Naive peeking declared a "significant" visit effect in **30.8%** of splits (95% CI 28.0 to 33.7). The mSPRT did so in **0.5%** (0.2 to 1.2), O'Brien-Fleming in 5.9% and a single fixed look in 5.3%. The Hillstrom control group gives the same picture, including for spend, which is 99.4% zeros with skewness 26.
* **A randomization check that fails.** SRM passes on Criteo (observed treated share 0.85000, p = 0.999). Yet all 12 pre-treatment features differ between arms (largest |SMD| 0.049, every Holm p < 1e-11, cross-fitted propensity AUC 0.510). The unadjusted visit lift of **+1.03 pp** drops to **+0.75 pp** (95% CI 0.72 to 0.77) with a doubly robust AIPW estimate. Hillstrom passes both checks (largest |SMD| 0.014).
* **Variance reduction depends on the data.** On Criteo a cross-fitted LightGBM covariate (CUPAC) cut the variance of the visit estimate by **30.8%** (CI 16.8% narrower), against 22.3% for the best single feature. On Hillstrom, past-year spend predicts two-week response so weakly that CUPED removed 0.4% of visit variance and CUPAC 2.4%.
* **Uplift targeting.** On 1.4M held-out Criteo users, treating the top 20% ranked by an X-learner captures **76%** of all incremental visits (95% CI 71 to 81), or **89%** (82 to 98) after inverse-propensity weighting for the imbalance. Random targeting captures 20% by construction. A plain response model ranks users about as well. Its AUUC is higher than that of the T-, X- and DR-learners (paired bootstrap), and the causal forest trails it by only 0.1e-3.

#### Criteo: readout on all 13,979,592 users

| Visit (control rate 3.82%) | Effect, pp [95% CI] | Variance cut | CI width shrink |
|---|---|---|---|
| Unadjusted difference | +1.034 [1.006, 1.063] | | |
| CUPED on f9 (best single feature) | +0.786 [0.761, 0.811] | 22.3% | 11.9% |
| CUPAC, cross-fitted LightGBM | +0.634 [0.611, 0.658] | 30.8% | 16.8% |
| AIPW, cross-fitted LightGBM nuisances | +0.749 [0.724, 0.774] | | |

Conversion (control rate 0.194%): unadjusted +0.115 pp [0.109, 0.122], CUPED on f11 +0.107 [0.100, 0.113] with a 9.0% variance cut, CUPAC +0.090 [0.084, 0.096] with 12.9%, and AIPW +0.101 [0.094, 0.108]. Both metrics stay significant after Holm correction. In a random-order replay of all users, the mSPRT confidence sequence excluded zero after 698,980 users (5% of the data), and every O'Brien-Fleming checkpoint was crossed.

The four estimates disagree by more than their intervals allow, and the balance check explains why. Under clean randomization CUPED changes only the variance, not the expected estimate. Here the arms differ slightly before treatment, so each adjustment removes a different share of that pre-existing gap. AIPW is consistent when either its outcome models or its propensity model is right, so I treat +0.75 pp as the best estimate and the spread from 0.63 to 1.03 as the cost of imperfect randomization. Criteo describes the data as pooled from several incrementality tests. Differences in treated share between those tests would produce this pattern, but I cannot verify that from the released file. A classifier check on 1,000,000 users gave AUC 0.504 against 0.501 for shuffled labels, so the imbalance is small per user and only shows up at this scale.

#### Hillstrom: three-arm e-mail test on all 64,000 customers

SRM p = 0.904 (21,307 men's, 21,387 women's, 21,306 control). Effects of each e-mail against no e-mail, CUPAC-adjusted:

| Arm | Visit, pp [95% CI] | Conversion, pp | Spend per customer, $ |
|---|---|---|---|
| Men's e-mail | +7.61 [6.95, 8.26] | +0.68 [0.50, 0.86] | +0.77 [0.48, 1.05] |
| Women's e-mail | +4.55 [3.92, 5.18] | +0.31 [0.15, 0.47] | +0.42 [0.17, 0.68] |

All six tests survive Holm and Benjamini-Hochberg correction (largest Holm-adjusted p = 0.0011). The control visit rate is 10.6%. CUPAC shrank the visit CI by 1.2% and the spend CI by 0.01%, so on this data covariate adjustment costs nothing but buys almost nothing. Visit effects did not differ by purchase channel (Cochran Q p = 0.80 for men's, 0.97 for women's). The mSPRT stopped after about 2,130 of roughly 42,650 customers in each comparison.

#### A/A false-positive rates on real outcomes

Each split shuffles one control group, assigns half of it to a pseudo-treatment and looks 50 times at equal steps (alpha = 0.05, mSPRT mixing sd = 0.1 times the outcome sd). Wilson 95% intervals are in brackets.

| Outcome (units, splits) | Fixed, 1 look | Naive, 50 looks | mSPRT | O'Brien-Fleming, 5 looks |
|---|---|---|---|---|
| Criteo visit (2,096,937, 1,000) | 0.053 [0.041, 0.069] | **0.308** [0.280, 0.337] | 0.005 [0.002, 0.012] | 0.059 [0.046, 0.075] |
| Criteo conversion (2,096,937, 1,000) | 0.052 [0.040, 0.068] | **0.331** [0.303, 0.361] | 0.006 [0.003, 0.013] | 0.061 [0.048, 0.078] |
| Hillstrom visit (21,306, 2,000) | 0.046 [0.038, 0.056] | **0.307** [0.288, 0.328] | 0.019 [0.014, 0.026] | 0.045 [0.037, 0.055] |
| Hillstrom spend (21,306, 2,000) | 0.045 [0.037, 0.056] | **0.270** [0.251, 0.289] | 0.005 [0.003, 0.010] | 0.043 [0.035, 0.052] |

The real-data rates match the simulation (naive 0.322, mSPRT 0.017, O'Brien-Fleming 0.048). The O'Brien-Fleming rates on Criteo sit just above 5%, but their intervals include it.

**Power on real effects.** I streamed 500 random subsamples of the Criteo experiment in random order (50,000 users each for visit, 200,000 for conversion). The mSPRT detected the visit effect in 91.8% of replays and stopped after 40% of the subsample on average. A single fixed look detected it in 98.2%, and O'Brien-Fleming in 98.6% after 57% of the subsample on average. For conversion the rates were 84.2% (mSPRT), 97.6% (fixed) and 97.0% (O'Brien-Fleming). The mSPRT pays a few points of power for the right to look at any time.

#### Uplift models on Criteo

A 20% random sample of users (2,797,999) is split 50/50 into train and test, with visit as the outcome. The T-, X- and DR-learners use LightGBM outcome models. The causal forest (EconML GRF) is trained on 300,000 of the training users. The "response model" predicts the visit probability under treatment and ignores the control group, which is the usual marketing baseline. Curves are evaluated on the 1,398,911 test users with 200 Poisson-bootstrap replicates, holding the models fixed. The IPW column weights each test user by the inverse of a cross-fitted propensity to correct the imbalance found above.

| Model | AUUC gain over random (x1e-3) [95% CI] | Top 10% share | Top 20% share | Top 20% share, IPW |
|---|---|---|---|---|
| Random targeting | -0.1 [-0.4, 0.1] | 9% | 17% | 14% |
| Response model | **3.6** [3.2, 3.9] | 53% | 73% | 92% |
| T-learner | 3.0 [2.7, 3.4] | 60% | 74% | 86% |
| X-learner | 3.1 [2.8, 3.5] | 60% | 76% | 89% |
| DR-learner | 2.7 [2.3, 3.1] | 56% | 70% | 87% |
| Causal forest | 3.4 [3.0, 3.8] | 52% | 75% | 94% |

Every model concentrates the effect far beyond what random targeting achieves. Users in the X-learner's top 10% show a visit lift of 6.1 pp, against 1.03 pp on average. The dedicated uplift learners do not beat the response model, though. Paired AUUC differences against it are negative for the T-learner (-0.5e-3, CI -1.0e-3 to -0.1e-3), the X-learner and the DR-learner, and the causal forest trails by only 0.1e-3 (CI from -0.2e-3 to just below zero). On this data the users who respond most to ads are also the users most likely to visit anyway, so the cheaper model does the same job. Without weighting, the T- and X-learners place more of the effect in the top 10% (+6 points against the response model, CI 1 to 12 for the X-learner), but that edge disappears after IPW weighting.

### Common failure modes

Most experimentation mistakes are procedural rather than arithmetic:

* **Peeking.** Teams watch a dashboard and stop as soon as `p < 0.05`. With 50 looks at nominal 5%, the real false-positive rate is about a third (see Results).
* **Wrong variance.** Ratio metrics such as revenue per session, when analysed per row, ignore within-user correlation. Heavy-tailed metrics make the t-test under-powered.
* **Broken randomisation.** A logging bug that drops 3% of the treated users is invisible in the effect estimate and fatal to its validity. A sample-ratio-mismatch (SRM) check catches it for free.
* **Many metrics, one story.** Ten metrics tested at 5% give a 40% chance of a spurious "win".
* **Wasted sample.** Pre-period data can remove a quarter to a half of the metric variance.

This project packages the countermeasures behind one readout.

### Data and licences

* **Criteo Uplift Prediction Dataset v2.1** (Diemert et al., 2018), CC BY-NC-SA 4.0, downloaded from the official Hugging Face mirror `criteo/criteo-uplift`: 13,979,592 rows, 12 anonymised features, `treatment`, `visit`, `conversion` and `exposure`. Non-commercial use only.
* **Hillstrom MineThatData E-Mail Analytics and Data Mining Challenge** (Hillstrom, 2008), from minethatdata.com: 64,000 customers randomized to a men's e-mail, a women's e-mail or no e-mail. The file has no stated licence. It was published for public analysis and is cited here to the author's blog post.

Raw files stay in `data/raw/` and are not committed. `scripts/download_data.sh` fetches them. The tests use small synthetic fixtures and need no download.

### Architecture

```
src/expplatform/
  design.py       power, sample size, MDE (means, proportions, ratio metrics, r2-aware)
  assignment.py   SHA-256 bucketing, salts, mutually-exclusive layers, SRM chi-square
  analysis.py     Welch, two-proportion, delta method, CUPED, Lin regression (HC2),
                  CUPAC (cross-fitted GBM covariate), percentile/BCa bootstrap,
                  Holm / Benjamini-Hochberg, non-inferiority, covariate balance,
                  AIPW (doubly robust) ATE
  sequential.py   mSPRT + confidence sequences, Lan-DeMets O'Brien-Fleming bounds,
                  peeking simulation
  cate.py         corrected segment effects (+ Cochran Q), cross-fitted T-learner
                  (scikit-learn or EconML backend) with randomisation-based validation
  uplift.py       response / T / X / DR learners, uplift curves, AUUC, top-k capture,
                  paired Poisson bootstrap, optional IPW weighting
  replay.py       A/A and effect replays of sequential rules on recorded outcomes
  datasets.py     Criteo and Hillstrom loaders (CSV to compact Parquet, subsampling)
  simulator.py    ground-truth generator: heavy tails, novelty, HTE, SRM bugs, ratio metrics
  report.py       build_readout(): one JSON for SRM, effects, guardrails, sequential, segments
  config.py       pydantic experiment/metric specs
  api.py          FastAPI service (design, assignment, event ingest, analysis endpoints)
  dashboard.py    Streamlit readout (render_readout is shared with the demo)
  demo.py         demo scenarios shared by the dashboard, the CLI demo and the results script
tests/            74 tests; Monte-Carlo checks use fixed seeds and stated tolerances
app/streamlit_app.py            public demo, deployable to Hugging Face Spaces
examples/reproduce_results.py   regenerates the simulation numbers
examples/real_data.py           regenerates the real-data numbers (docs/results/real_data.json)
scripts/download_data.sh        fetches the two public data sets into data/raw/
scripts/build_space.sh          assembles the Hugging Face Space in build/space/
scripts/record_demo_gif.py      records docs/demo/demo.gif from a running demo
```

```
 unit-level events
 (CSV/parquet via POST /experiments/{id}/events, or a CSV upload in the dashboard)
   |
   v
 report.build_readout()
   |
   +-- SRM chi-square + hash-assignment audit
   +-- adjusted effects (CUPED, delta method for ratios) --> Holm/BH over primary+secondary
   +-- guardrail non-inferiority tests
   +-- sequential path on the primary metric (mSPRT CS, OBF checkpoints)
   +-- segment effects on the primary metric (cate.py)
   |
   v
 readout JSON (status, warnings and every result above)
   +--> GET /experiments/{id}/analysis
   +--> dashboard.py
```

### Methods

**Design.** For a mean difference `delta` with per-unit sd `sigma`, allocation ratio `k = n_t/n_c` and covariate `R^2 = r2`:
`n_c = (z_{1-a/2} + z_{power})^2 * sigma^2 (1 - r2)(1 + 1/k) / delta^2`.
Proportions use the pooled-null / unpooled-alternative formula. MDE solves the exact power function. Ratio metrics are sized from the delta-method per-user variance.

**Assignment.** Each unit gets `u = SHA256(salt:unit)[:8] / 2^64`, and variants are cumulative-weight intervals of `u`. A `Layer` hashes units into 10,000 buckets and gives each experiment a disjoint bucket range (mutual exclusion). Different layer salts give independent experiments. SRM is a chi-square goodness-of-fit test of observed arm counts against the intended split, flagged at `p < 0.001`.

**Analysis.**
* Welch t-test with Satterthwaite degrees of freedom, and a two-proportion z test (pooled p-value, Wald CI).
* Ratio metrics `R = sum N / sum D` per arm: `Var(R) ~ [Var(N) - 2R Cov(N,D) + R^2 Var(D)] / (n * mean(D)^2)` (delta method), arms independent.
* CUPED: `Y_adj = Y - theta (X - mean X)` with `theta = Cov(Y,X)/Var(X)` pooled within arm. Variance shrinks by `rho^2`, and the bias is zero because `X` is pre-treatment. CUPAC replaces `X` with a **cross-fitted** gradient-boosting prediction from pre-period features. Lin's interacted regression with HC2 errors handles several covariates.
* Bootstrap: percentile and BCa (jackknife acceleration) for heavy-tailed metrics.
* Multiplicity: Holm (FWER) or Benjamini-Hochberg (FDR) across primary + secondary metrics. Guardrails use one-sided non-inferiority tests, `H0: delta <= -margin`. An intersection-union "all guardrails pass" claim needs no correction.

**Sequential monitoring.** With estimate `D_n ~ N(theta, V_n)` and a `N(0, tau^2)` mixing prior,
`Lambda_n = sqrt(V_n/(V_n + tau^2)) * exp( tau^2 D_n^2 / (2 V_n (V_n + tau^2)) )`
is a non-negative martingale under H0, so by Ville's inequality `P(sup_n Lambda_n >= 1/alpha) <= alpha`. The test rejects the first time `Lambda_n >= 1/alpha`, with the always-valid p-value `min(1, 1/max_j Lambda_j)`. Inverting gives a confidence sequence with radius `r^2 = 2V(V + tau^2)/tau^2 * (log(1/alpha) + 0.5 log((V + tau^2)/V))`. For a planned number of looks the library also computes Lan-DeMets O'Brien-Fleming-type boundaries (spending `a(t) = 2 - 2 Phi(z_{a/2} / sqrt t)`) by numerical integration of the surviving Brownian-motion sub-density, and the tests check them by Monte Carlo simulation. In the readout, `tau` defaults to 0.1x the metric sd unless pre-specified. It affects power but not validity. The variance is re-estimated at each look (a plug-in, asymptotic version of the mSPRT).

**Heterogeneity.** Per-segment Welch effects are multiplicity-corrected and accompanied by Cochran's Q omnibus test. The CATE option is a cross-fitted T-learner (`mu1(x) - mu0(x)`, scikit-learn or EconML `TLearner`). Units are grouped into out-of-fold CATE quantiles, and the *realised* effect per group is estimated by an ordinary Welch test. That test is valid under randomisation and shows whether the model finds real heterogeneity.

**Balance and doubly robust estimation.** `balance_check` reports standardized mean differences and Holm-adjusted z-tests for every pre-treatment feature. `aipw_ate` computes the augmented IPW estimate `mean(mu1 - mu0 + T(Y - mu1)/e - (1-T)(Y - mu0)/(1-e))` with an influence-function standard error, from cross-fitted outcome and propensity models. It stays consistent if either set of models is right.

**Uplift models** (`uplift.py`). The module has a T-learner `mu1(x) - mu0(x)`, an X-learner (Künzel et al., 2019) blended with the known treated share, a DR-learner (Kennedy, 2023) that regresses the cross-fitted AIPW pseudo-outcome on `x`, and a response-model baseline. All of them take any regressor factory (LightGBM in the results). The uplift curve `U(phi) = phi * (mean_T - mean_C)` over the top `phi` of users ranked by score is unbiased under randomization. `U(phi)/U(1)` is the share of the total effect captured by treating only that fraction, and AUUC is reported net of the random line. `evaluate_uplift` gives Poisson-bootstrap intervals with shared weights across models, so differences between models get paired intervals. It also accepts propensity weights.

**Replays** (`replay.py`). `aa_replay` splits one recorded arm into random halves and streams it in random order through the fixed-horizon, naive, mSPRT and O'Brien-Fleming rules. `effect_replay` does the same with random subsamples of a real treatment-control experiment. Both work from cumulative sums, so a replay of 2 million users costs one permutation.

### Quick start

```bash
pip install -e ".[dev,dashboard]"          # add ",econml" for the EconML backend
pytest -q                                   # 74 tests, about 2-3 min
python -m expplatform.demo                  # text readout on simulated data
streamlit run app/streamlit_app.py          # public demo (peeking, readout, targeting)
streamlit run src/expplatform/dashboard.py  # full dashboard, also takes a CSV upload
uvicorn expplatform.api:app --reload        # API docs at http://127.0.0.1:8000/docs
python examples/reproduce_results.py        # regenerate the simulation numbers (~75 s)
bash scripts/download_data.sh               # Criteo (~311 MB) and Hillstrom (~4 MB) into data/raw/
python examples/real_data.py --stage all    # real-data results (about 90 min on 4 cores)
```

`real_data.py` has the stages `hillstrom`, `criteo_readout`, `criteo_balance`, `aa`, `replay` and `uplift`, and each can run on its own. The first Criteo stage converts the CSV into a compact Parquet file (140 MB) that later stages read column by column. Peak memory is about 4 GB.

```python
from expplatform import design
from expplatform.sequential import peeking_simulation
from expplatform.simulator import SimConfig, simulate_experiment

design.sample_size_means(delta=0.2, sd=1.0, r2=0.25)      # SampleSize(n_control=295, ...)
df = simulate_experiment(SimConfig(n=40_000, effect=0.25, rho=0.5, srm_drop=0.0, seed=7))
peeking_simulation(effect=0.0, seed=2026)                 # naive vs mSPRT vs O'Brien-Fleming
```

API flow:

```bash
curl -X POST localhost:8000/experiments -H 'content-type: application/json' -d @config.json   # -> {"id": ...}
curl -X POST "localhost:8000/experiments/$ID/events?format=csv" --data-binary @events.csv       # or format=parquet
curl localhost:8000/experiments/$ID/analysis
```

Events are unit-level rows (`unit_id`, `variant`, optional `ts`, metric and covariate columns). Other endpoints: `POST /design/sample-size`, `GET /experiments/{id}/assign/{unit_id}`.

### Simulation checks

Produced by `examples/reproduce_results.py` (simulated data with known truth, seeds stated, output in `examples/results.json`).

**Peeking vs sequential methods, no true effect** (50 looks, 100 new units per arm per look, sd 1, alpha = 0.05, 20,000 simulations, seed 2026, with the arm-mean difference simulated exactly and the variance known):

| Procedure | False-positive rate |
|---|---|
| Fixed-horizon test, one look at the end | 0.049 |
| **Naive peeking** (|z| > 1.96 at any of 50 looks) | **0.322** |
| **mSPRT** (tau = 0.2), any look | **0.017** |
| O'Brien-Fleming (Lan-DeMets), 5 equally spaced looks | 0.048 |

With the variance **re-estimated at every look** from raw simulated data (30 looks, 1,000 simulations, seed 2028): fixed 0.062, naive peeking 0.297, mSPRT 0.022, O'Brien-Fleming 0.054 (Monte-Carlo sd of a rate near 0.05 is about 0.007 at this size).
Power with a true effect of 0.1 sd (20,000 simulations, seed 2027, mSPRT tau = 0.1): fixed 0.999, mSPRT 0.982, O'Brien-Fleming 0.999 (this effect is large for the sample sizes used). Among rejecting runs, mSPRT stopped on average after 36% of the maximum sample. mSPRT is conservative. It pays for validity under continuous monitoring with a lower rejection rate and a wider interval than a single look. O'Brien-Fleming 5-look boundaries: 4.383, 3.100, 2.553, 2.254, 2.064.

**CUPED / CUPAC** (500 simulated experiments of n = 2,000, true effect 0.4, corr(x_pre, y) = 0.5, seeds 0-499): mean CUPED estimate 0.405 vs 0.401 unadjusted (Monte-Carlo se 0.003), so there is no detectable bias. The variance ratio CUPED / unadjusted is **0.735** (theory `1 - rho^2` = 0.75), a **26.5%** variance reduction. On 8 datasets of n = 8,000 where outcomes depend non-linearly on pre-period features, variance reduction was 25.2% with the single pre-period covariate and **45.6%** with a cross-fitted gradient-boosting CUPAC covariate.

**Calibration.** Welch type-I error under the null was 0.0472 (5,000 sims, n = 200/arm, unequal variances, seed 31). For power, the calculator asks for 566 per arm for delta = 0.5, sd = 3, power 0.8, and simulated power was 0.802 (3,000 sims, seed 32). Delta-method 95% CI coverage for a ratio-of-means effect was 0.9485 (2,000 simulated experiments, 1,500 users/arm, seed 33). For sizing, delta = 0.2 sd needs 393/arm, or 295/arm with `r2 = 0.25`, and detecting a lift from 10% to 12% conversion needs 3,841/arm.

**SRM detection** (n = 40,000, 200 simulations per row, random treated-user loss, threshold p < 0.001). The false-alarm rate was 0.0 with no loss. The check flagged 1% of runs at 1% loss, 8% at 2% loss and 94% at 5% loss. Small losses are genuinely hard to detect at this n, so treat SRM as a screen rather than a guarantee.

**End-to-end readout** (simulated "checkout redesign", n = 40,000, seed 7, true average primary effect about +0.275 with segment effects): the primary effect was +0.317, 95% CI [0.250, 0.385] with CUPED (24.7% variance reduction), and SRM p = 0.418. mSPRT rejected at n = 4,000 of 40,000. Segments A and B were significant after Holm correction, with Cochran Q p = 5e-7. Losing 3% of treated users in the same data trips the SRM check (p = 1.3e-4) and the readout is marked `invalid_srm`.

### Limitations

* The analysis is two-arm per comparison (control plus one treatment). Hillstrom's two e-mails are each compared with control and the six tests corrected together. A dedicated multi-arm readout is not implemented.
* Criteo fails the covariate-balance check. The AIPW estimate corrects for observed features only, and the data card does not say how the pooled tests were randomized, so the true average effect may differ from +0.75 pp. The A/A results use the control group alone and are not affected.
* Criteo features are anonymised, and Hillstrom has only a handful of pre-period variables. Neither data set has a pre-period copy of the outcome, which is what CUPED usually runs on in production. The variance cuts here are therefore likely lower bounds for platforms that log pre-period behaviour.
* Uplift intervals hold the fitted models fixed and cover test-set noise only. The causal forest was trained on 300,000 users for memory reasons, which may handicap it slightly against the LightGBM learners trained on 1.4M.
* The replays stream rows in random order. Real experiments arrive in time order with day-of-week and novelty effects, which these public files do not record.
* Randomisation is at the unit level with independent units. Cluster/network interference and switchback designs are not covered.
* The service keeps state in memory (one process). Swap `Store` for a database to persist it. There is no authentication.

### References

* Athey, S., Tibshirani, J., & Wager, S. (2019). Generalized random forests. *Annals of Statistics, 47*(2), 1148-1178.
* Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). Improving the sensitivity of online controlled experiments by utilizing pre-experiment data. *WSDM*.
* Diemert, E., Betlei, A., Renaudin, C., & Amini, M.-R. (2018). A large scale benchmark for uplift modeling. *AdKDD & TargetAd Workshop, KDD*.
* Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., Gregoir, T., & Rahier, T. (2021). A large scale benchmark for individual treatment effect prediction and uplift modeling. arXiv:2111.10106.
* Hillstrom, K. (2008). The MineThatData e-mail analytics and data mining challenge. MineThatData blog.
* Johari, R., Koomen, P., Pekelis, L., & Walsh, D. (2017). Peeking at A/B tests. *KDD*.
* Johari, R., Pekelis, L., & Walsh, D. J. (2019). Always valid inference: Continuous monitoring of A/B tests. arXiv:1512.04922v3.
* Kennedy, E. H. (2023). Towards optimal doubly robust estimation of heterogeneous causal effects. *Electronic Journal of Statistics, 17*(2), 3008-3049.
* Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS, 116*(10), 4156-4165.

## License

MIT
