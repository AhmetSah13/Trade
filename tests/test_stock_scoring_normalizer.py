from __future__ import annotations

import pandas as pd

from src.stock_scoring.normalizer import add_normalized_factor_scores, percentile_score


def test_percentile_score_orders_values() -> None:
    scores = percentile_score(pd.Series([1, 2, 3]))
    inverse = percentile_score(pd.Series([1, 2, 3]), higher_is_better=False)

    assert list(scores.round(2)) == [33.33, 66.67, 100.0]
    assert list(inverse.round(2)) == [100.0, 66.67, 33.33]


def test_add_normalized_factor_scores_adds_mvp_groups() -> None:
    df = pd.DataFrame(
        {
            "relative_momentum_60": [0.1, 0.0, -0.1],
            "relative_momentum_20": [0.05, 0.0, -0.05],
            "distance_trend_ma": [0.1, 0.02, -0.1],
            "momentum_20": [0.1, 0.03, -0.03],
            "volatility_20": [0.02, 0.01, 0.04],
            "avg_volume_20": [500_000, 300_000, 100_000],
            "liquidity_ok": [True, True, False],
        }
    )

    out = add_normalized_factor_scores(df)

    assert "relative_momentum_score" in out
    assert "trend_quality_score" in out
    assert "risk_volatility_score" in out
    assert out.loc[0, "relative_momentum_score"] > out.loc[2, "relative_momentum_score"]
    assert out.loc[2, "liquidity_score"] < out.loc[1, "liquidity_score"]

