from __future__ import annotations

from pathlib import Path

import pandas as pd

HISTORY_COLUMNS = [
    "run_date",
    "generated_at",
    "universe",
    "universe_display_name",
    "benchmark",
    "ticker",
    "rank",
    "final_score",
    "label",
    "relative_momentum_score",
    "trend_quality_score",
    "risk_volatility_score",
    "liquidity_score",
    "pullback_extension_score",
    "warning_count",
    "data_quality_status",
    "model_version",
]

DEDUP_KEYS = ["run_date", "universe", "benchmark", "ticker"]


def build_score_history_rows(scores_df: pd.DataFrame, model_metadata: dict) -> pd.DataFrame:
    rows = scores_df.copy()
    rows["generated_at"] = model_metadata.get("generated_at")
    rows["model_version"] = model_metadata.get("model_version")
    for column in HISTORY_COLUMNS:
        if column not in rows.columns:
            rows[column] = pd.NA
    rows = rows[HISTORY_COLUMNS].copy()
    rows["rank"] = pd.to_numeric(rows["rank"], errors="coerce").astype("Int64")
    for column in [
        "final_score",
        "relative_momentum_score",
        "trend_quality_score",
        "risk_volatility_score",
        "liquidity_score",
        "pullback_extension_score",
        "warning_count",
    ]:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    return rows


def append_score_history(history_path: Path, scores_df: pd.DataFrame, model_metadata: dict) -> pd.DataFrame:
    new_rows = build_score_history_rows(scores_df, model_metadata)
    if history_path.exists():
        existing = pd.read_csv(history_path)
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows
    combined = _normalize_history(combined)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(history_path, index=False)
    return combined


def _normalize_history(history: pd.DataFrame) -> pd.DataFrame:
    out = history.copy()
    for column in HISTORY_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out = out[HISTORY_COLUMNS]
    out["rank"] = pd.to_numeric(out["rank"], errors="coerce").astype("Int64")
    out = out.drop_duplicates(subset=DEDUP_KEYS, keep="last")
    return out.sort_values(["run_date", "universe", "benchmark", "ticker"]).reset_index(drop=True)
