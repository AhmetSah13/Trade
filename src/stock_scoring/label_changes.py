from __future__ import annotations

from pathlib import Path

import pandas as pd

CHANGE_COLUMNS = [
    "change_date",
    "generated_at",
    "universe",
    "universe_display_name",
    "benchmark",
    "ticker",
    "previous_run_date",
    "current_run_date",
    "previous_label",
    "current_label",
    "previous_score",
    "current_score",
    "score_delta",
    "previous_rank",
    "current_rank",
    "rank_delta",
    "model_version",
    "change_type",
]

DEDUP_KEYS = [
    "change_date",
    "universe",
    "benchmark",
    "ticker",
    "previous_label",
    "current_label",
]


def build_label_changes(current_scores: pd.DataFrame, previous_history: pd.DataFrame, model_metadata: dict) -> pd.DataFrame:
    if previous_history is None or previous_history.empty:
        return pd.DataFrame(columns=CHANGE_COLUMNS)
    rows = []
    history = _normalize_history(previous_history)
    current = current_scores.copy()
    current["run_date"] = pd.to_datetime(current["run_date"], errors="coerce")
    history["run_date"] = pd.to_datetime(history["run_date"], errors="coerce")

    for _, current_row in current.iterrows():
        previous = _latest_previous_row(history, current_row)
        if previous is None:
            continue
        previous_label = previous.get("label")
        current_label = current_row.get("label")
        if previous_label == current_label:
            continue
        rows.append(_change_row(previous, current_row, model_metadata))
    return pd.DataFrame(rows, columns=CHANGE_COLUMNS)


def append_label_changes(
    changes_path: Path,
    current_scores: pd.DataFrame,
    history_path: Path,
    model_metadata: dict,
) -> pd.DataFrame:
    previous_history = pd.read_csv(history_path) if history_path.exists() else pd.DataFrame()
    new_changes = build_label_changes(current_scores, previous_history, model_metadata)
    if changes_path.exists():
        existing = pd.read_csv(changes_path)
        combined = pd.concat([existing, new_changes], ignore_index=True)
    else:
        combined = new_changes
    combined = _normalize_changes(combined)
    changes_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(changes_path, index=False)
    return combined


def _normalize_history(history: pd.DataFrame) -> pd.DataFrame:
    out = history.copy()
    for column in ["run_date", "universe", "benchmark", "ticker", "label", "final_score", "rank"]:
        if column not in out:
            out[column] = pd.NA
    out["final_score"] = pd.to_numeric(out["final_score"], errors="coerce")
    out["rank"] = pd.to_numeric(out["rank"], errors="coerce")
    return out


def _latest_previous_row(history: pd.DataFrame, current_row: pd.Series) -> pd.Series | None:
    mask = (
        (history["universe"].astype(str) == str(current_row.get("universe")))
        & (history["benchmark"].astype(str) == str(current_row.get("benchmark")))
        & (history["ticker"].astype(str) == str(current_row.get("ticker")))
        & (history["run_date"] < current_row.get("run_date"))
    )
    previous = history.loc[mask].sort_values("run_date")
    if previous.empty:
        return None
    return previous.iloc[-1]


def _change_row(previous: pd.Series, current: pd.Series, model_metadata: dict) -> dict:
    previous_score = _nullable_float(previous.get("final_score"))
    current_score = _nullable_float(current.get("final_score"))
    previous_rank = _nullable_float(previous.get("rank"))
    current_rank = _nullable_float(current.get("rank"))
    current_run_date = pd.to_datetime(current.get("run_date"), errors="coerce")
    previous_run_date = pd.to_datetime(previous.get("run_date"), errors="coerce")
    return {
        "change_date": current_run_date.date().isoformat() if not pd.isna(current_run_date) else None,
        "generated_at": model_metadata.get("generated_at"),
        "universe": current.get("universe"),
        "universe_display_name": current.get("universe_display_name"),
        "benchmark": current.get("benchmark"),
        "ticker": current.get("ticker"),
        "previous_run_date": previous_run_date.date().isoformat() if not pd.isna(previous_run_date) else None,
        "current_run_date": current_run_date.date().isoformat() if not pd.isna(current_run_date) else None,
        "previous_label": previous.get("label"),
        "current_label": current.get("label"),
        "previous_score": previous_score,
        "current_score": current_score,
        "score_delta": _delta(current_score, previous_score),
        "previous_rank": _nullable_int(previous_rank),
        "current_rank": _nullable_int(current_rank),
        "rank_delta": _delta(current_rank, previous_rank),
        "model_version": model_metadata.get("model_version"),
        "change_type": classify_label_change(previous.get("label"), current.get("label")),
    }


def classify_label_change(previous_label: str, current_label: str) -> str:
    if current_label == "Candidate" and previous_label != "Candidate":
        return "ENTERED_CANDIDATE"
    if previous_label == "Candidate" and current_label != "Candidate":
        return "LEFT_CANDIDATE"
    if current_label == "Insufficient Data":
        return "BECAME_INSUFFICIENT_DATA"
    if previous_label == "Insufficient Data" and current_label != "Insufficient Data":
        return "RECOVERED_FROM_INSUFFICIENT_DATA"
    if current_label == "Watchlist":
        return "MOVED_TO_WATCHLIST"
    if current_label == "Avoid" and previous_label == "Watchlist":
        return "MOVED_TO_AVOID"
    if previous_label == "Avoid" and current_label != "Avoid":
        return "RECOVERED_FROM_AVOID"
    return "LABEL_CHANGED_OTHER"


def _normalize_changes(changes: pd.DataFrame) -> pd.DataFrame:
    out = changes.copy()
    for column in CHANGE_COLUMNS:
        if column not in out:
            out[column] = pd.NA
    out = out[CHANGE_COLUMNS]
    out = out.drop_duplicates(subset=DEDUP_KEYS, keep="last")
    return out.sort_values(["change_date", "universe", "benchmark", "ticker"]).reset_index(drop=True)


def _nullable_float(value: object) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def _nullable_int(value: object) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _delta(current: float | None, previous: float | None) -> float | None:
    if current is None or previous is None:
        return None
    return current - previous
