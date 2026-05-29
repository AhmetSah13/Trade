from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import ForwardShadowConfig, ScoringConfig

READ_ONLY_SCOPE = "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE"

REGISTRY_COLUMNS = [
    "run_date",
    "generated_at",
    "universe",
    "universe_display_name",
    "benchmark",
    "ticker",
    "label",
    "rank",
    "final_score",
    "model_version",
    "data_quality_status",
    "warning_count",
    "tracking_status",
    "read_only_scope",
]

OUTCOME_COLUMNS = [
    "run_date",
    "outcome_generated_at",
    "universe",
    "universe_display_name",
    "benchmark",
    "ticker",
    "label_at_run",
    "rank_at_run",
    "score_at_run",
    "model_version",
    "horizon_days",
    "entry_date",
    "outcome_date",
    "entry_close",
    "outcome_close",
    "benchmark_entry_close",
    "benchmark_outcome_close",
    "forward_return",
    "benchmark_forward_return",
    "excess_forward_return",
    "outcome_status",
]

REGISTRY_DEDUP_KEYS = ["run_date", "universe", "benchmark", "ticker", "model_version"]
OUTCOME_DEDUP_KEYS = ["run_date", "universe", "benchmark", "ticker", "model_version", "horizon_days"]

TRACKING_ACTIVE = "TRACKING"
TRACKING_INSUFFICIENT = "INSUFFICIENT_DATA_AT_ENTRY"

OUTCOME_COMPLETED = "COMPLETED"
OUTCOME_PENDING = "PENDING"
OUTCOME_MISSING_DATA = "MISSING_DATA"
OUTCOME_INSUFFICIENT = "INSUFFICIENT_DATA_AT_ENTRY"


def update_forward_shadow_tracking(
    config: ScoringConfig,
    scores_df: pd.DataFrame,
    model_metadata: dict,
    market_data: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
) -> dict[str, Path]:
    shadow = config.forward_shadow
    if not shadow.enabled:
        return {}

    registry_path = _resolve_path(config.output_dir, shadow.registry_file)
    outcomes_path = _resolve_path(config.output_dir, shadow.outcomes_file)
    registry = append_forward_shadow_registry(registry_path, scores_df, model_metadata)
    outcomes = update_forward_shadow_outcomes(
        outcomes_path,
        registry,
        market_data,
        benchmark_df,
        shadow,
        model_metadata,
    )
    return {"forward_shadow_registry": registry_path, "forward_shadow_outcomes": outcomes_path}


def append_forward_shadow_registry(
    registry_path: Path,
    scores_df: pd.DataFrame,
    model_metadata: dict,
) -> pd.DataFrame:
    new_rows = build_registry_rows(scores_df, model_metadata)
    if registry_path.exists():
        existing = pd.read_csv(registry_path)
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows
    combined = _normalize_registry(combined)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(registry_path, index=False)
    return combined


def build_registry_rows(scores_df: pd.DataFrame, model_metadata: dict) -> pd.DataFrame:
    generated_at = model_metadata.get("generated_at") or datetime.now(timezone.utc).isoformat()
    model_version = model_metadata.get("model_version")
    rows: list[dict] = []
    for _, row in scores_df.iterrows():
        label = str(row.get("label", ""))
        tracking_status = TRACKING_INSUFFICIENT if label == "Insufficient Data" else TRACKING_ACTIVE
        rows.append(
            {
                "run_date": row.get("run_date"),
                "generated_at": generated_at,
                "universe": row.get("universe"),
                "universe_display_name": row.get("universe_display_name"),
                "benchmark": row.get("benchmark"),
                "ticker": str(row.get("ticker")),
                "label": label,
                "rank": _nullable_int(row.get("rank")),
                "final_score": _nullable_float(row.get("final_score")),
                "model_version": model_version,
                "data_quality_status": row.get("data_quality_status"),
                "warning_count": int(pd.to_numeric(row.get("warning_count"), errors="coerce") or 0),
                "tracking_status": tracking_status,
                "read_only_scope": READ_ONLY_SCOPE,
            }
        )
    return pd.DataFrame(rows, columns=REGISTRY_COLUMNS)


def update_forward_shadow_outcomes(
    outcomes_path: Path,
    registry: pd.DataFrame,
    market_data: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    shadow: ForwardShadowConfig,
    model_metadata: dict,
) -> pd.DataFrame:
    outcome_generated_at = model_metadata.get("generated_at") or datetime.now(timezone.utc).isoformat()
    benchmark_prices = _prepare_price_series(benchmark_df)
    rows: list[dict] = []
    for _, record in registry.iterrows():
        ticker = str(record["ticker"])
        ticker_df = market_data.get(ticker, pd.DataFrame())
        for horizon in shadow.horizons:
            rows.append(
                _build_outcome_row(
                    record=record,
                    horizon_days=int(horizon),
                    ticker_df=ticker_df,
                    benchmark_prices=benchmark_prices,
                    outcome_generated_at=outcome_generated_at,
                )
            )

    new_outcomes = pd.DataFrame(rows, columns=OUTCOME_COLUMNS)
    if outcomes_path.exists():
        existing = pd.read_csv(outcomes_path)
        combined = pd.concat([existing, new_outcomes], ignore_index=True)
    else:
        combined = new_outcomes
    combined = _normalize_outcomes(combined)
    outcomes_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(outcomes_path, index=False)
    return combined


def _build_outcome_row(
    *,
    record: pd.Series,
    horizon_days: int,
    ticker_df: pd.DataFrame,
    benchmark_prices: pd.DataFrame,
    outcome_generated_at: str,
) -> dict:
    base = {
        "run_date": record.get("run_date"),
        "outcome_generated_at": outcome_generated_at,
        "universe": record.get("universe"),
        "universe_display_name": record.get("universe_display_name"),
        "benchmark": record.get("benchmark"),
        "ticker": str(record.get("ticker")),
        "label_at_run": record.get("label"),
        "rank_at_run": _nullable_int(record.get("rank")),
        "score_at_run": _nullable_float(record.get("final_score")),
        "model_version": record.get("model_version"),
        "horizon_days": horizon_days,
        "entry_date": None,
        "outcome_date": None,
        "entry_close": None,
        "outcome_close": None,
        "benchmark_entry_close": None,
        "benchmark_outcome_close": None,
        "forward_return": None,
        "benchmark_forward_return": None,
        "excess_forward_return": None,
        "outcome_status": OUTCOME_PENDING,
    }

    if str(record.get("tracking_status")) == TRACKING_INSUFFICIENT:
        base["outcome_status"] = OUTCOME_INSUFFICIENT
        return base

    run_date = pd.to_datetime(record.get("run_date"), errors="coerce")
    if pd.isna(run_date):
        base["outcome_status"] = OUTCOME_MISSING_DATA
        return base

    entry_date, entry_close, outcome_date, outcome_close = _forward_closes(ticker_df, run_date, horizon_days)
    if entry_date is None or entry_close is None:
        base["outcome_status"] = OUTCOME_MISSING_DATA
        return base
    if outcome_date is None or outcome_close is None:
        base["entry_date"] = entry_date.date().isoformat()
        base["entry_close"] = entry_close
        base["outcome_status"] = OUTCOME_PENDING
        return base

    bench_entry_date, bench_entry_close, bench_outcome_date, bench_outcome_close = _forward_closes(
        benchmark_prices, run_date, horizon_days
    )
    forward_return = _return_ratio(entry_close, outcome_close)
    benchmark_forward_return = (
        _return_ratio(bench_entry_close, bench_outcome_close)
        if bench_entry_close is not None and bench_outcome_close is not None
        else None
    )
    excess_forward_return = (
        forward_return - benchmark_forward_return
        if forward_return is not None and benchmark_forward_return is not None
        else None
    )

    base.update(
        {
            "entry_date": entry_date.date().isoformat(),
            "outcome_date": outcome_date.date().isoformat(),
            "entry_close": entry_close,
            "outcome_close": outcome_close,
            "benchmark_entry_close": bench_entry_close,
            "benchmark_outcome_close": bench_outcome_close,
            "forward_return": forward_return,
            "benchmark_forward_return": benchmark_forward_return,
            "excess_forward_return": excess_forward_return,
            "outcome_status": OUTCOME_COMPLETED,
        }
    )
    return base


def _forward_closes(
    price_df: pd.DataFrame,
    run_date: pd.Timestamp,
    horizon_days: int,
) -> tuple[pd.Timestamp | None, float | None, pd.Timestamp | None, float | None]:
    prices = _prepare_price_series(price_df)
    if prices.empty:
        return None, None, None, None

    target = pd.Timestamp(run_date).normalize()
    on_or_before = prices[prices["Date"] <= target]
    if on_or_before.empty:
        return None, None, None, None

    entry_row = on_or_before.iloc[-1]
    entry_idx = prices.index.get_loc(entry_row.name)
    outcome_idx = entry_idx + int(horizon_days)
    if outcome_idx >= len(prices):
        return entry_row["Date"], float(entry_row["Close"]), None, None

    outcome_row = prices.iloc[outcome_idx]
    return (
        entry_row["Date"],
        float(entry_row["Close"]),
        outcome_row["Date"],
        float(outcome_row["Close"]),
    )


def _prepare_price_series(price_df: pd.DataFrame) -> pd.DataFrame:
    if price_df is None or price_df.empty:
        return pd.DataFrame(columns=["Date", "Close"])
    out = price_df.copy()
    if "Date" not in out.columns:
        return pd.DataFrame(columns=["Date", "Close"])
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.normalize()
    out["Close"] = pd.to_numeric(out["Close"], errors="coerce")
    out = out.dropna(subset=["Date", "Close"]).drop_duplicates(subset=["Date"], keep="last")
    return out.sort_values("Date").reset_index(drop=True)


def _return_ratio(start: float | None, end: float | None) -> float | None:
    if start is None or end is None or start == 0:
        return None
    return round(float(end / start - 1.0), 8)


def _normalize_registry(registry: pd.DataFrame) -> pd.DataFrame:
    if registry.empty:
        return pd.DataFrame(columns=REGISTRY_COLUMNS)
    out = registry.copy()
    for column in REGISTRY_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out = out[REGISTRY_COLUMNS]
    out["rank"] = pd.to_numeric(out["rank"], errors="coerce").astype("Int64")
    out["final_score"] = pd.to_numeric(out["final_score"], errors="coerce")
    out["warning_count"] = pd.to_numeric(out["warning_count"], errors="coerce").fillna(0).astype(int)
    return out.drop_duplicates(subset=REGISTRY_DEDUP_KEYS, keep="last").sort_values(
        ["run_date", "universe", "benchmark", "ticker"]
    ).reset_index(drop=True)


def _normalize_outcomes(outcomes: pd.DataFrame) -> pd.DataFrame:
    if outcomes.empty:
        return pd.DataFrame(columns=OUTCOME_COLUMNS)
    out = outcomes.copy()
    for column in OUTCOME_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    out = out[OUTCOME_COLUMNS]
    out["rank_at_run"] = pd.to_numeric(out["rank_at_run"], errors="coerce").astype("Int64")
    for column in ["score_at_run", "entry_close", "outcome_close", "benchmark_entry_close", "benchmark_outcome_close"]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    for column in ["forward_return", "benchmark_forward_return", "excess_forward_return"]:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out["horizon_days"] = pd.to_numeric(out["horizon_days"], errors="coerce").astype("Int64")
    return out.drop_duplicates(subset=OUTCOME_DEDUP_KEYS, keep="last").sort_values(
        ["run_date", "ticker", "horizon_days"]
    ).reset_index(drop=True)


def _resolve_path(output_dir: Path, file_name: str | Path) -> Path:
    path = Path(file_name)
    if path.is_absolute():
        return path
    return output_dir / path


def _nullable_int(value: object) -> int | None:
    if pd.isna(value):
        return None
    return int(value)


def _nullable_float(value: object) -> float | None:
    if pd.isna(value):
        return None
    return round(float(value), 6)
