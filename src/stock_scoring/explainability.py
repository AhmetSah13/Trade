from __future__ import annotations

import pandas as pd

from .config import ScoringConfig
from .scoring_engine import SCORE_COLUMNS

MODEL_LIMITATIONS = [
    "Read-only research classification; not financial advice.",
    "Uses OHLCV and benchmark context only.",
    "Historical factor values do not prove future performance.",
    "Data quality and survivorship effects can affect scores.",
]


def build_explanations(
    scored_df: pd.DataFrame,
    config: ScoringConfig,
    benchmark_context: dict,
    run_date: str,
) -> dict:
    items = []
    for _, row in scored_df.sort_values(["rank", "ticker"], na_position="last").iterrows():
        contributions = _factor_contributions(row, config)
        positives = _top_drivers(contributions, reverse=True)
        negatives = _top_drivers(contributions, reverse=False)
        items.append(
            {
                "ticker": row["ticker"],
                "label": row["label"],
                "final_score": _nullable_float(row.get("final_score")),
                "factor_contributions": contributions,
                "top_positive_drivers": positives,
                "top_negative_drivers": negatives,
                "data_warnings": row.get("data_warnings") or [],
                "benchmark_context": benchmark_context,
                "label_reason": row.get("label_reason"),
                "model_limitations": MODEL_LIMITATIONS,
            }
        )
    return {
        "run_date": run_date,
        "universe": config.universe,
        "benchmark": config.benchmark,
        "model_version": config.model_version,
        "read_only_scope": "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE",
        "items": items,
    }


def _factor_contributions(row: pd.Series, config: ScoringConfig) -> dict[str, float | None]:
    contributions: dict[str, float | None] = {}
    for column in SCORE_COLUMNS:
        value = row.get(column)
        if pd.isna(value):
            contributions[column] = None
        else:
            contributions[column] = round(float(value) * config.factor_weights.get(column, 0.0), 6)
    return contributions


def _top_drivers(contributions: dict[str, float | None], reverse: bool) -> list[str]:
    valid = [(name, value) for name, value in contributions.items() if value is not None]
    ordered = sorted(valid, key=lambda item: item[1], reverse=reverse)
    return [name for name, _ in ordered[:2]]


def _nullable_float(value: object) -> float | None:
    return None if pd.isna(value) else round(float(value), 6)

