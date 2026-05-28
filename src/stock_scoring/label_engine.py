from __future__ import annotations

import pandas as pd

from .config import ScoringConfig


def label_row(row: pd.Series, config: ScoringConfig) -> tuple[str, str]:
    warnings = row.get("data_warnings") or []
    if row.get("data_quality_status") == "INSUFFICIENT_DATA" or pd.isna(row.get("final_score")):
        return "Insufficient Data", "Reliable score could not be produced from the available OHLCV data."
    if not bool(row.get("liquidity_ok")):
        return "Avoid", "Liquidity requirement is not met for this read-only classification model."
    if warnings:
        return "Watchlist", "One or more data quality warnings require review."
    score = float(row["final_score"])
    if score >= config.candidate_threshold:
        return "Candidate", "High cross-sectional score with acceptable data quality and liquidity."
    if score < config.avoid_threshold:
        return "Avoid", "Low cross-sectional score or weak factor mix in the selected universe."
    return "Watchlist", "Mixed or middle-ranked factor profile in the selected universe."


def add_labels(df: pd.DataFrame, config: ScoringConfig) -> pd.DataFrame:
    out = df.copy()
    labels = out.apply(lambda row: label_row(row, config), axis=1)
    out["label"] = [label for label, _ in labels]
    out["label_reason"] = [reason for _, reason in labels]
    return out

