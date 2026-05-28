from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from src.stock_scoring.runner import run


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


def test_runner_writes_read_only_scoring_outputs(tmp_path: Path) -> None:
    data_dir = tmp_path / "market"
    bench_dir = tmp_path / "benchmarks"
    out_dir = tmp_path / "scoring"
    data_dir.mkdir()
    bench_dir.mkdir()
    _write_csv(data_dir / "AAA.csv", 100, 1.7, 500_000)
    _write_csv(data_dir / "BBB.csv", 80, 0.55, 350_000)
    _write_csv(data_dir / "CCC.csv", 120, -0.45, 150_000)
    _write_csv(bench_dir / "SPY.csv", 100, 0.8, 1_000_000)
    ticker_file = tmp_path / "tickers.txt"
    ticker_file.write_text("AAA\nBBB\nCCC\n", encoding="utf-8")
    cfg = {
        "universe": "fixture",
        "benchmark": "SPY",
        "ticker_file": str(ticker_file),
        "data_dir": str(data_dir),
        "benchmark_dir": str(bench_dir),
        "output_dir": str(out_dir),
        "min_history_days": 120,
        "trend_window": 100,
        "min_avg_volume": 200_000,
    }
    cfg_path = tmp_path / "stock_scoring.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    result = run(cfg_path)

    assert result["status"] == "SUCCESS"
    assert result["read_only_scope"] == "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE"
    assert (out_dir / "stock_scores_latest.csv").exists()
    assert (out_dir / "stock_score_explanations_latest.json").exists()
    assert (out_dir / "benchmark_context.json").exists()
    assert (out_dir / "data_quality_report.json").exists()
    assert not (out_dir / "order_log.csv").exists()
    assert not (out_dir / "execution_log.csv").exists()
    assert not (out_dir / "live_gate_report.json").exists()

    scores = pd.read_csv(out_dir / "stock_scores_latest.csv")
    assert set(scores["label"]).issubset({"Candidate", "Watchlist", "Avoid", "Insufficient Data"})
    assert "Recommendation" not in (out_dir / "stock_scores_latest.csv").read_text(encoding="utf-8")
    explanations = json.loads((out_dir / "stock_score_explanations_latest.json").read_text(encoding="utf-8"))
    assert explanations["read_only_scope"] == "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE"
