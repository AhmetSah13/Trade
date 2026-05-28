from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.stock_scoring.config import ScoringConfig
from src.stock_scoring.factors import build_factor_row
from src.stock_scoring.market_data_loader import load_ohlcv_csv


def _write_csv(path: Path, base: float, step: float, volume: int, periods: int = 130) -> None:
    dates = pd.date_range("2026-01-01", periods=periods)
    rows = []
    for i, date in enumerate(dates):
        close = base + step * i
        rows.append(
            {
                "Date": date.date().isoformat(),
                "Open": close - 1,
                "High": close + 1,
                "Low": close - 2,
                "Close": close,
                "Volume": volume + i,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_factor_row_computes_relative_momentum_and_quality(tmp_path: Path) -> None:
    ticker_path = tmp_path / "AAA.csv"
    bench_path = tmp_path / "SPY.csv"
    _write_csv(ticker_path, 100, 1.7, 500_000)
    _write_csv(bench_path, 100, 0.8, 1_000_000)
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path / "out",
    )

    row = build_factor_row("AAA", load_ohlcv_csv(ticker_path), load_ohlcv_csv(bench_path), config)

    assert row["data_quality_status"] == "OK"
    assert row["relative_momentum_60"] > 0
    assert row["relative_momentum_20"] > 0
    assert row["volatility_20"] >= 0
    assert row["liquidity_ok"] is True


def test_factor_row_marks_insufficient_history_first(tmp_path: Path) -> None:
    ticker_path = tmp_path / "SHORT.csv"
    bench_path = tmp_path / "SPY.csv"
    _write_csv(ticker_path, 100, 1.0, 500_000, periods=20)
    _write_csv(bench_path, 100, 0.8, 1_000_000)
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path / "out",
    )

    row = build_factor_row("SHORT", load_ohlcv_csv(ticker_path), load_ohlcv_csv(bench_path), config)

    assert row["data_quality_status"] == "INSUFFICIENT_DATA"
    assert "INSUFFICIENT_HISTORY" in row["data_warnings"]

