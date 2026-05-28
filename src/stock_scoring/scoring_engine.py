from __future__ import annotations

import pandas as pd

from .config import ScoringConfig

SCORE_COLUMNS = [
    "relative_momentum_score",
    "trend_quality_score",
    "risk_volatility_score",
    "liquidity_score",
    "pullback_extension_score",
]


def calculate_final_scores(df: pd.DataFrame, config: ScoringConfig, benchmark_context: dict) -> pd.DataFrame:
    out = df.copy()
    total_weight = sum(config.factor_weights.get(column, 0.0) for column in SCORE_COLUMNS)
    final = pd.Series(0.0, index=out.index)
    for column in SCORE_COLUMNS:
        final += pd.to_numeric(out[column], errors="coerce").fillna(0.0) * config.factor_weights.get(column, 0.0)
    out["final_score"] = final / total_weight if total_weight else final
    out.loc[out["data_quality_status"] == "INSUFFICIENT_DATA", "final_score"] = pd.NA
    out["benchmark_context_flag"] = ",".join(benchmark_context.get("context_flags", []))
    scored = out["final_score"].notna()
    out.loc[scored, "rank"] = out.loc[scored, "final_score"].rank(ascending=False, method="first").astype(int)
    out.loc[~scored, "rank"] = pd.NA
    return out

