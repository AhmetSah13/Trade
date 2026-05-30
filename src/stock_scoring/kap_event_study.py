from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import KapEventResearchConfig


STUDY_COLUMNS = [
    "event_id",
    "ticker",
    "event_date",
    "event_type",
    "kap_label",
    "horizon_days",
    "event_close",
    "forward_close",
    "forward_return",
    "benchmark_forward_return",
    "excess_return",
    "return_status",
]

TYPE_SUMMARY_COLUMNS = [
    "event_type",
    "kap_label",
    "horizon_days",
    "event_count",
    "positive_rate",
    "average_excess_return",
    "median_excess_return",
]


def build_kap_event_study(
    events: pd.DataFrame,
    labels: pd.DataFrame,
    config: KapEventResearchConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if events.empty:
        return (
            pd.DataFrame(columns=STUDY_COLUMNS),
            pd.DataFrame(columns=TYPE_SUMMARY_COLUMNS),
        )

    merged = events.merge(labels[["event_id", "kap_label"]], on="event_id", how="left")
    benchmark = _load_price_frame(Path(config.benchmark_file))
    rows: list[dict[str, object]] = []
    for _, event in merged.iterrows():
        ticker = str(event.get("ticker", "")).upper()
        prices = _load_price_frame(Path(config.market_data_dir) / f"{ticker}.csv")
        for horizon in config.horizons:
            rows.append(_study_row(event, prices, benchmark, horizon))
    detail = pd.DataFrame(rows, columns=STUDY_COLUMNS)
    summary = summarize_kap_event_study(detail)
    return detail, summary


def summarize_kap_event_study(detail: pd.DataFrame) -> pd.DataFrame:
    if detail.empty:
        return pd.DataFrame(columns=TYPE_SUMMARY_COLUMNS)
    valid = detail[detail["return_status"] == "OK"].copy()
    if valid.empty:
        return pd.DataFrame(columns=TYPE_SUMMARY_COLUMNS)
    grouped = valid.groupby(["event_type", "kap_label", "horizon_days"], dropna=False)
    rows = []
    for keys, group in grouped:
        event_type, kap_label, horizon = keys
        excess = pd.to_numeric(group["excess_return"], errors="coerce").dropna()
        rows.append(
            {
                "event_type": event_type,
                "kap_label": kap_label,
                "horizon_days": int(horizon),
                "event_count": int(len(excess)),
                "positive_rate": float((excess > 0).mean()) if len(excess) else 0.0,
                "average_excess_return": float(excess.mean()) if len(excess) else 0.0,
                "median_excess_return": float(excess.median()) if len(excess) else 0.0,
            }
        )
    return pd.DataFrame(rows, columns=TYPE_SUMMARY_COLUMNS)


def write_kap_event_study(
    study_path: Path,
    summary_path: Path,
    detail: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    study_path.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(study_path, index=False)
    summary.to_csv(summary_path, index=False)


def _study_row(
    event: pd.Series,
    prices: pd.DataFrame,
    benchmark: pd.DataFrame,
    horizon: int,
) -> dict[str, object]:
    base = {
        "event_id": str(event.get("event_id", "")),
        "ticker": str(event.get("ticker", "")),
        "event_date": str(event.get("event_date", "")),
        "event_type": str(event.get("event_type", "")),
        "kap_label": str(event.get("kap_label", "")),
        "horizon_days": int(horizon),
        "event_close": None,
        "forward_close": None,
        "forward_return": None,
        "benchmark_forward_return": None,
        "excess_return": None,
        "return_status": "MISSING_PRICE_DATA",
    }
    if prices.empty or benchmark.empty:
        return base
    event_close, forward_close = _forward_close_pair(prices, str(event.get("event_date", "")), horizon)
    bench_event, bench_forward = _forward_close_pair(benchmark, str(event.get("event_date", "")), horizon)
    if None in {event_close, forward_close, bench_event, bench_forward}:
        return base
    forward_return = (forward_close / event_close) - 1.0
    benchmark_return = (bench_forward / bench_event) - 1.0
    base.update(
        {
            "event_close": float(event_close),
            "forward_close": float(forward_close),
            "forward_return": float(forward_return),
            "benchmark_forward_return": float(benchmark_return),
            "excess_return": float(forward_return - benchmark_return),
            "return_status": "OK",
        }
    )
    return base


def _load_price_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["Date", "Close"])
    frame = pd.read_csv(path)
    if "Date" not in frame.columns or "Close" not in frame.columns:
        return pd.DataFrame(columns=["Date", "Close"])
    frame = frame[["Date", "Close"]].copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame["Close"] = pd.to_numeric(frame["Close"], errors="coerce")
    frame = frame.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    return frame


def _forward_close_pair(frame: pd.DataFrame, event_date: str, horizon: int) -> tuple[float | None, float | None]:
    event_ts = pd.Timestamp(event_date)
    eligible = frame[frame["Date"] >= event_ts].reset_index(drop=True)
    if eligible.empty or len(eligible) <= horizon:
        return None, None
    return float(eligible.loc[0, "Close"]), float(eligible.loc[horizon, "Close"])
