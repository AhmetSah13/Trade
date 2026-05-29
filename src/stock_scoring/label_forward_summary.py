from __future__ import annotations

from pathlib import Path

import pandas as pd

from .forward_shadow import (
    OUTCOME_COLUMNS,
    OUTCOME_COMPLETED,
    OUTCOME_INSUFFICIENT,
    OUTCOME_MISSING_DATA,
    OUTCOME_PENDING,
)

LABEL_FORWARD_SUMMARY_COLUMNS = [
    "generated_at",
    "universe",
    "universe_display_name",
    "benchmark",
    "model_version",
    "label_at_run",
    "horizon_days",
    "total_observations",
    "completed_count",
    "pending_count",
    "missing_data_count",
    "insufficient_data_count",
    "average_forward_return",
    "median_forward_return",
    "average_benchmark_forward_return",
    "median_benchmark_forward_return",
    "average_excess_forward_return",
    "median_excess_forward_return",
    "positive_forward_observation_rate",
    "positive_excess_observation_rate",
    "sample_note",
]

GROUP_KEYS = ["universe", "benchmark", "model_version", "label_at_run", "horizon_days"]
SMALL_SAMPLE_MAX_COMPLETED = 4
SAMPLE_NOTE_NO_COMPLETED = "NO_COMPLETED_OBSERVATIONS_YET"
SAMPLE_NOTE_SMALL = "SMALL_SAMPLE"
SAMPLE_NOTE_OK = "OK_SAMPLE"


def build_label_forward_summary(
    outcomes_df: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    if outcomes_df is None or outcomes_df.empty:
        return _empty_summary_frame()

    frame = _normalize_outcomes(outcomes_df)
    if frame.empty:
        return _empty_summary_frame()

    rows: list[dict[str, object]] = []
    for group_key, group in frame.groupby(GROUP_KEYS, dropna=False, sort=True):
        universe, benchmark, model_version, label_at_run, horizon_days = group_key
        completed = group[group["outcome_status"] == OUTCOME_COMPLETED]
        completed_count = int((group["outcome_status"] == OUTCOME_COMPLETED).sum())
        pending_count = int((group["outcome_status"] == OUTCOME_PENDING).sum())
        missing_data_count = int((group["outcome_status"] == OUTCOME_MISSING_DATA).sum())
        insufficient_data_count = int((group["outcome_status"] == OUTCOME_INSUFFICIENT).sum())
        total_observations = int(len(group))

        row: dict[str, object] = {
            "generated_at": generated_at,
            "universe": universe,
            "universe_display_name": group["universe_display_name"].iloc[0],
            "benchmark": benchmark,
            "model_version": model_version,
            "label_at_run": label_at_run,
            "horizon_days": int(horizon_days),
            "total_observations": total_observations,
            "completed_count": completed_count,
            "pending_count": pending_count,
            "missing_data_count": missing_data_count,
            "insufficient_data_count": insufficient_data_count,
            "sample_note": _sample_note(completed_count),
        }
        row.update(_completed_return_metrics(completed))
        rows.append(row)

    summary = pd.DataFrame(rows, columns=LABEL_FORWARD_SUMMARY_COLUMNS)
    return summary.sort_values(GROUP_KEYS, kind="mergesort").reset_index(drop=True)


def write_label_forward_summary(path: Path, summary_df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = summary_df.copy()
    if out.empty:
        out = _empty_summary_frame()
    for column in LABEL_FORWARD_SUMMARY_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out = out[LABEL_FORWARD_SUMMARY_COLUMNS]
    out.to_csv(path, index=False)
    return path


def update_label_forward_summary(
    outcomes_path: Path,
    summary_path: Path,
    generated_at: str,
) -> Path:
    if outcomes_path.exists():
        outcomes_df = pd.read_csv(outcomes_path)
    else:
        outcomes_df = pd.DataFrame(columns=OUTCOME_COLUMNS)
    summary = build_label_forward_summary(outcomes_df, generated_at)
    return write_label_forward_summary(summary_path, summary)


def _normalize_outcomes(outcomes_df: pd.DataFrame) -> pd.DataFrame:
    frame = outcomes_df.copy()
    for column in OUTCOME_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    if "horizon_days" in frame.columns:
        frame["horizon_days"] = pd.to_numeric(frame["horizon_days"], errors="coerce")
    for column in ("forward_return", "benchmark_forward_return", "excess_forward_return"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=["universe", "benchmark", "model_version", "label_at_run", "horizon_days"])


def _completed_return_metrics(completed: pd.DataFrame) -> dict[str, float]:
    metrics = {
        "average_forward_return": float("nan"),
        "median_forward_return": float("nan"),
        "average_benchmark_forward_return": float("nan"),
        "median_benchmark_forward_return": float("nan"),
        "average_excess_forward_return": float("nan"),
        "median_excess_forward_return": float("nan"),
        "positive_forward_observation_rate": float("nan"),
        "positive_excess_observation_rate": float("nan"),
    }
    if completed.empty:
        return metrics

    forward = completed["forward_return"].dropna()
    benchmark = completed["benchmark_forward_return"].dropna()
    excess = completed["excess_forward_return"].dropna()

    if not forward.empty:
        metrics["average_forward_return"] = float(forward.mean())
        metrics["median_forward_return"] = float(forward.median())
        metrics["positive_forward_observation_rate"] = float((forward > 0).mean())
    if not benchmark.empty:
        metrics["average_benchmark_forward_return"] = float(benchmark.mean())
        metrics["median_benchmark_forward_return"] = float(benchmark.median())
    if not excess.empty:
        metrics["average_excess_forward_return"] = float(excess.mean())
        metrics["median_excess_forward_return"] = float(excess.median())
        metrics["positive_excess_observation_rate"] = float((excess > 0).mean())
    return metrics


def _sample_note(completed_count: int) -> str:
    if completed_count == 0:
        return SAMPLE_NOTE_NO_COMPLETED
    if completed_count <= SMALL_SAMPLE_MAX_COMPLETED:
        return SAMPLE_NOTE_SMALL
    return SAMPLE_NOTE_OK


def _empty_summary_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=LABEL_FORWARD_SUMMARY_COLUMNS)
