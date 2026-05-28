from __future__ import annotations

import pandas as pd

from research_sandbox.combined_candidate_v1 import _gate_verdict, _scores_comparable


def test_scores_comparable_true_when_all_components_have_scores():
    df = pd.DataFrame(
        [
            {"source_idea": "benchmark_relative_strength_pullback", "score": 1.0},
            {"source_idea": "gap_down_reversal", "score": 0.5},
            {"source_idea": "pead_positive_surprise_reaction", "score": 2.0},
        ]
    )
    assert _scores_comparable(df) is True


def test_scores_comparable_false_when_any_component_missing_score():
    df = pd.DataFrame(
        [
            {"source_idea": "benchmark_relative_strength_pullback", "score": 1.0},
            {"source_idea": "gap_down_reversal", "score": None},
            {"source_idea": "pead_positive_surprise_reaction", "score": 2.0},
        ]
    )
    assert _scores_comparable(df) is False


def test_gate_verdict_pass_condition():
    metrics = {
        "excess_CAGR": 0.01,
        "portfolio_sharpe": 0.7,
        "benchmark_sharpe": 0.6,
        "portfolio_max_drawdown": -0.20,
        "benchmark_max_drawdown": -0.30,
    }
    verdict, _ = _gate_verdict(metrics)
    assert verdict == "PASS_BENCHMARK_GATE"


def test_gate_verdict_fail_condition():
    metrics = {
        "excess_CAGR": -0.01,
        "portfolio_sharpe": 0.3,
        "benchmark_sharpe": 0.6,
        "portfolio_max_drawdown": -0.20,
        "benchmark_max_drawdown": -0.30,
    }
    verdict, _ = _gate_verdict(metrics)
    assert verdict == "FAIL_BENCHMARK_GATE"
