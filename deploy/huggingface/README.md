---
title: A/B Testing Guard Rails
emoji: 📊
colorFrom: blue
colorTo: gray
sdk: streamlit
sdk_version: 1.50.0
app_file: app/streamlit_app.py
pinned: false
license: mit
short_description: Peeking, sample-ratio checks and uplift targeting, on real A/B data
---

# A/B testing guard rails

Interactive demo for [experimentation-platform](https://github.com/rkesseku/experimentation-platform).

1. **Peeking.** Simulate A/A tests and count how many look like wins when the dashboard is checked
   every day, with and without an anytime-valid sequential test.
2. **Readout.** The platform's readout on a simulated experiment. Turn on a logging bug and watch
   the sample-ratio check block the decision.
3. **Targeting.** Saved uplift curves from 1.4 million held-out users of the Criteo uplift data
   set. Pick an ad budget and read off the share of incremental visits each model keeps.

The targeting page reads summary results derived from the Criteo Uplift Prediction Dataset
(Diemert et al., 2018, CC BY-NC-SA 4.0). No raw data are included, and the demo is for
non-commercial use.
