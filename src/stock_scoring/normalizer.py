from __future__ import annotations

import pandas as pd


def percentile_score(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().sum() == 0:
        return pd.Series([pd.NA] * len(values), index=values.index, dtype="Float64")
    ranked_input = numeric if higher_is_better else -numeric
    return ranked_input.rank(pct=True, method="average") * 100.0


def add_normalized_factor_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["relative_momentum_score"] = (
        percentile_score(out["relative_momentum_60"], True) * 0.7
        + percentile_score(out["relative_momentum_20"], True) * 0.3
    )
    out["trend_quality_score"] = (
        percentile_score(out["distance_trend_ma"], True) * 0.5
        + percentile_score(out["momentum_20"], True) * 0.5
    )
    out["risk_volatility_score"] = percentile_score(out["volatility_20"], higher_is_better=False)
    out["liquidity_score"] = percentile_score(out["avg_volume_20"], higher_is_better=True)
    out.loc[out["liquidity_ok"] == False, "liquidity_score"] = out.loc[  # noqa: E712
        out["liquidity_ok"] == False, "liquidity_score"
    ].fillna(0.0) * 0.25
    out["pullback_extension_score"] = percentile_score(out["distance_trend_ma"].abs(), higher_is_better=False)
    return out

