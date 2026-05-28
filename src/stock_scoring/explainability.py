from __future__ import annotations

import pandas as pd

from .config import ScoringConfig
from .scoring_engine import SCORE_COLUMNS

MODEL_LIMITATIONS = [
    "Read-only research classification; not investment advice.",
    "Uses OHLCV and benchmark context only.",
    "Historical factor values do not prove future performance.",
    "Data quality and survivorship effects can affect scores.",
]

FACTOR_TEXT = {
    "relative_momentum_score": "Relative momentum versus benchmark",
    "trend_quality_score": "Trend quality",
    "risk_volatility_score": "Risk/volatility profile",
    "liquidity_score": "Liquidity profile",
    "pullback_extension_score": "Pullback/extension balance",
}


def build_explanations(
    scored_df: pd.DataFrame,
    config: ScoringConfig,
    benchmark_context: dict,
    run_date: str,
) -> dict:
    items = []
    for _, row in scored_df.sort_values(["rank", "ticker"], na_position="last").iterrows():
        contributions = _factor_contributions(row, config)
        is_insufficient = row["label"] == "Insufficient Data"
        positives = [] if is_insufficient else _top_drivers(contributions, reverse=True)
        negatives = [] if is_insufficient else _top_drivers(contributions, reverse=False)
        items.append(
            {
                "ticker": row["ticker"],
                "label": row["label"],
                "final_score": _nullable_float(row.get("final_score")),
                "factor_contributions": contributions,
                "top_positive_drivers": positives,
                "top_negative_drivers": negatives,
                "human_readable_reason": _human_readable_reason(row, positives, negatives),
                "missing_data_reason": _missing_data_reason(row) if is_insufficient else None,
                "missing_factors": _missing_factors(row),
                "data_warnings": row.get("data_warnings") or [],
                "benchmark_context": benchmark_context,
                "label_reason": row.get("label_reason"),
                "model_limitations": MODEL_LIMITATIONS,
            }
        )
    return {
        "run_date": run_date,
        "universe": config.universe,
        "universe_display_name": config.universe_display_name or config.universe,
        "universe_note": config.universe_note,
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


def _human_readable_reason(row: pd.Series, positives: list[str], negatives: list[str]) -> str:
    if row["label"] == "Insufficient Data":
        return _missing_data_reason(row)
    parts = []
    for driver in positives[:2]:
        parts.append(_positive_sentence(driver))
    for driver in negatives[:1]:
        parts.append(_negative_sentence(driver, row))
    label_reason = row.get("label_reason")
    if label_reason:
        parts.append(str(label_reason))
    return " ".join(parts)


def _positive_sentence(driver: str) -> str:
    if driver == "relative_momentum_score":
        return "Relative momentum is strong versus benchmark."
    if driver == "trend_quality_score":
        return "Trend quality is strong."
    if driver == "liquidity_score":
        return "Liquidity support is strong within this universe."
    if driver == "risk_volatility_score":
        return "Volatility profile is comparatively controlled."
    if driver == "pullback_extension_score":
        return "Pullback/extension balance is comparatively favorable."
    return f"{FACTOR_TEXT.get(driver, driver)} is supportive."


def _negative_sentence(driver: str, row: pd.Series) -> str:
    if driver == "risk_volatility_score":
        return "Volatility penalty keeps this name under closer review."
    if driver == "relative_momentum_score":
        return "Relative momentum is weak versus benchmark."
    if driver == "trend_quality_score":
        return "Trend quality is weak."
    if driver == "liquidity_score" or not bool(row.get("liquidity_ok", True)):
        return "Liquidity is a limiting factor."
    if driver == "pullback_extension_score":
        return "Pullback/extension balance is less favorable."
    return f"{FACTOR_TEXT.get(driver, driver)} is a limiting factor."


def _missing_data_reason(row: pd.Series) -> str:
    warnings = row.get("data_warnings") or []
    if "DATA_MISSING" in warnings:
        return "Missing OHLCV data prevents this ticker from receiving a reliable score."
    if "INSUFFICIENT_HISTORY" in warnings:
        return "Available OHLCV history is shorter than the required factor windows."
    return "Required factor inputs are incomplete for this ticker."


def _missing_factors(row: pd.Series) -> list[str]:
    missing = []
    for factor in [
        "relative_momentum_60",
        "relative_momentum_20",
        "volatility_20",
        "avg_volume_20",
        "distance_trend_ma",
        "pullback_5",
    ]:
        if factor in row and pd.isna(row[factor]):
            missing.append(factor)
    return missing
