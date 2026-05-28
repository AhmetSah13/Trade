from __future__ import annotations

import pandas as pd

from .config import ScoringConfig


MAJOR_WARNINGS = {"STALE_TICKER_DATA", "DATA_MISSING", "INSUFFICIENT_HISTORY"}


def label_row(row: pd.Series, config: ScoringConfig) -> tuple[str, str]:
    warnings = row.get("data_warnings") or []
    if row.get("data_quality_status") == "INSUFFICIENT_DATA" or pd.isna(row.get("final_score")):
        return "Insufficient Data", _insufficient_reason(warnings)
    if not bool(row.get("liquidity_ok")):
        return "Avoid", "Liquidity is below the model requirement for this read-only classification."
    if _has_major_warning(warnings):
        return "Watchlist", "High-ranking classification is held back by a major data quality warning."

    score = float(row["final_score"])
    rank = _nullable_int(row.get("rank"))
    scored_count = _nullable_int(row.get("scored_count"))
    rank_percentile = _rank_percentile(rank, scored_count)
    candidate_limit = _candidate_rank_limit(scored_count, config)

    if _is_high_momentum_high_volatility(row, config):
        return "Watchlist", "High relative momentum is offset by elevated volatility."
    if (
        rank is not None
        and rank <= candidate_limit
        and score >= config.candidate_score_floor
        and score >= config.candidate_threshold
        and not warnings
    ):
        return "Candidate", "Top-ranked cross-sectional profile with acceptable data quality and liquidity."

    if rank is not None and rank <= candidate_limit and score >= config.candidate_score_floor:
        return "Watchlist", "High-scoring profile, but at least one factor or warning keeps it outside Candidate."
    if rank_percentile is not None and rank_percentile <= 0.35:
        return "Watchlist", "High-scoring watchlist profile within the selected universe."
    if score < config.avoid_threshold:
        return "Avoid", _avoid_reason(row)
    if rank_percentile is not None and rank_percentile >= 0.75:
        return "Avoid", _avoid_reason(row)
    return "Watchlist", "Mixed factor profile in the selected universe."


def add_labels(df: pd.DataFrame, config: ScoringConfig) -> pd.DataFrame:
    out = df.copy()
    scored_count = int(out["final_score"].notna().sum()) if "final_score" in out else 0
    out["scored_count"] = scored_count
    labels = out.apply(lambda row: label_row(row, config), axis=1)
    out["label"] = [label for label, _ in labels]
    out["label_reason"] = [reason for _, reason in labels]
    return out


def _candidate_rank_limit(scored_count: int | None, config: ScoringConfig) -> int:
    if not scored_count:
        return 0
    percentile_limit = int((scored_count * config.candidate_top_percentile) + 0.999999)
    return max(1, min(scored_count, max(percentile_limit, config.candidate_min_count)))


def _rank_percentile(rank: int | None, scored_count: int | None) -> float | None:
    if not rank or not scored_count:
        return None
    return float(rank / scored_count)


def _nullable_int(value: object) -> int | None:
    if pd.isna(value):
        return None
    return int(value)


def _has_major_warning(warnings: list[str]) -> bool:
    return any(warning in MAJOR_WARNINGS for warning in warnings)


def _is_high_momentum_high_volatility(row: pd.Series, config: ScoringConfig) -> bool:
    momentum = row.get("relative_momentum_score")
    volatility_score = row.get("risk_volatility_score")
    return (
        not pd.isna(momentum)
        and not pd.isna(volatility_score)
        and float(momentum) >= 70.0
        and float(volatility_score) <= config.high_volatility_score_cutoff
    )


def _avoid_reason(row: pd.Series) -> str:
    weak = []
    if not pd.isna(row.get("relative_momentum_score")) and float(row["relative_momentum_score"]) < 35.0:
        weak.append("relative momentum")
    if not pd.isna(row.get("trend_quality_score")) and float(row["trend_quality_score"]) < 35.0:
        weak.append("trend quality")
    if not pd.isna(row.get("risk_volatility_score")) and float(row["risk_volatility_score"]) < 35.0:
        weak.append("risk/volatility")
    if weak:
        return "Weak " + ", ".join(weak) + " profile in the selected universe."
    return "Low cross-sectional score in the selected universe."


def _insufficient_reason(warnings: list[str]) -> str:
    if "DATA_MISSING" in warnings:
        return "Missing OHLCV data prevents a reliable read-only score."
    if "INSUFFICIENT_HISTORY" in warnings:
        return "Not enough OHLCV history is available for the required factor windows."
    return "Reliable score could not be produced from the available OHLCV data."
