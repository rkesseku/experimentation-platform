"""Smoke tests for the public Streamlit demo (app/streamlit_app.py)."""

from pathlib import Path

import pytest

pytest.importorskip("altair")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _run(**params) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    for k, v in params.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, at.exception
    return at


def test_peeking_page_shows_false_win_rates():
    at = _run(page="peeking", looks="20")
    labels = [m.label for m in at.metric]
    assert "False wins per 100 tests, daily checking" in labels
    assert any("30.8%" in md.value for md in at.markdown)


def test_peeking_page_handles_a_single_look():
    _run(page="peeking", looks="1")


def test_readout_page_blocks_on_srm_bug():
    at = _run(page="readout", srm="3")
    assert any("sample-ratio mismatch" in e.value for e in at.error)


def test_targeting_page_matches_saved_top20_share():
    at = _run(page="targeting", budget="20")
    vals = {m.label: m.value for m in at.metric}
    assert vals["Best model at 20% budget"] == "X-learner"
    assert vals["Share of incremental visits kept"] == "76%"
