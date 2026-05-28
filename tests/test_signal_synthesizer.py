from __future__ import annotations

from datetime import date
from pathlib import Path

import json

import pandas as pd

from src.signal_synthesizer import synthesize_scores, load_fundamental_scores


def test_synthesize_scores_basic():
    technical = {"AAPL": 0.5, "MSFT": 1.0}
    fundamental = {"AAPL": 0.0, "NVDA": 0.25}

    out = synthesize_scores(technical_scores=technical, fundamental_scores=fundamental)

    assert set(out.keys()) == {"AAPL", "MSFT", "NVDA"}

    # AAPL: 0.7*0.5 + 0.3*0.0 = 0.35
    assert abs(out["AAPL"]["final_score"] - 0.35) < 1e-9
    assert abs(out["MSFT"]["final_score"] - 0.7) < 1e-9  # fund missing => 0
    assert abs(out["NVDA"]["final_score"] - 0.075) < 1e-9  # tech missing => 0


def test_load_fundamental_scores_missing_file(tmp_path: Path):
    p = tmp_path / "nope.json"
    out = load_fundamental_scores(p)
    assert out == {}

