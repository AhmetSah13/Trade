from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from src.shadow.cross_sectional_shadow_runner import _load_shadow_config, run


def _write_market_csv(path: Path, ticker: str, periods: int = 130) -> None:
    dates = pd.bdate_range("2023-01-02", periods=periods)
    df = pd.DataFrame(
        {
            "date": dates,
            "open": [100 + i for i in range(periods)],
            "high": [101 + i for i in range(periods)],
            "low": [99 + i for i in range(periods)],
            "close": [100 + i for i in range(periods)],
            "volume": [300_000 + i for i in range(periods)],
            "ticker": ticker,
        }
    )
    df.to_csv(path, index=False)


def test_config_loads_correctly(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "enabled": True,
        "mode": "report_only",
        "universe": "sp500",
        "benchmark_primary": "SPY",
        "benchmark_secondary": None,
        "top_n": 10,
        "rebalance": "weekly",
        "cost_bps": 10,
        "overlay": "high_vol_no_new_buys",
        "output_dir": str(tmp_path / "out"),
        "data_dir": str(tmp_path / "data"),
        "benchmark_dir": str(tmp_path / "bench"),
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    loaded = _load_shadow_config(cfg_path)
    assert loaded["mode"] == "report_only"
    assert loaded["top_n"] == 10


def test_runner_writes_only_shadow_outputs(tmp_path: Path) -> None:
    data_dir = tmp_path / "sp500"
    bench_dir = tmp_path / "benchmarks"
    out_dir = tmp_path / "shadow_out"
    data_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)
    _write_market_csv(data_dir / "AAA.csv", "AAA")
    _write_market_csv(data_dir / "BBB.csv", "BBB")
    _write_market_csv(data_dir / "CCC.csv", "CCC")
    _write_market_csv(bench_dir / "SPY.csv", "SPY")

    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "enabled": True,
        "mode": "report_only",
        "universe": "sp500",
        "benchmark_primary": "SPY",
        "benchmark_secondary": None,
        "top_n": 2,
        "rebalance": "weekly",
        "cost_bps": 10,
        "overlay": "high_vol_no_new_buys",
        "output_dir": str(out_dir),
        "data_dir": str(data_dir),
        "benchmark_dir": str(bench_dir),
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    result = run(cfg_path)
    assert result["status"] == "SUCCESS"

    expected_files = {
        "latest_candidates.csv",
        "weekly_rebalance_plan.csv",
        "run_metadata.json",
        "shadow_report.md",
        "shadow_positions.csv",
        "shadow_equity.csv",
        "shadow_rebalance_log.csv",
        "benchmark_comparison.json",
    }
    assert expected_files.issubset({p.name for p in out_dir.iterdir()})
    assert not (out_dir / "order_log.csv").exists()
    assert not (out_dir / "execution_log.csv").exists()
    assert not (out_dir / "live_gate_report.json").exists()

    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert "NO_ORDERS" in meta["safety_boundaries"]
    assert "latest_signal_date" in meta
    assert "latest_applied_signal_date" in meta
    assert "latest_equity_date" in meta
    assert meta["signal_date"] == meta["latest_signal_date"]
    assert meta["data_freshness_status"] == "FRESH"
    assert "universe_latest_date" in meta
    assert "universe_common_latest_date" in meta
    assert "benchmark_latest_date" in meta
    assert "expected_latest_signal_date" in meta
    assert "stale_ticker_count" in meta
    assert "stale_ticker_examples" in meta


def test_non_rebalance_day_keeps_positions(tmp_path: Path) -> None:
    data_dir = tmp_path / "sp500"
    bench_dir = tmp_path / "benchmarks"
    out_dir = tmp_path / "shadow_out"
    data_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)
    _write_market_csv(data_dir / "AAA.csv", "AAA", periods=30)
    _write_market_csv(data_dir / "BBB.csv", "BBB", periods=30)
    _write_market_csv(bench_dir / "SPY.csv", "SPY", periods=30)

    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "enabled": True,
        "mode": "report_only",
        "universe": "sp500",
        "benchmark_primary": "SPY",
        "benchmark_secondary": None,
        "top_n": 1,
        "rebalance": "weekly",
        "cost_bps": 10,
        "overlay": "high_vol_no_new_buys",
        "output_dir": str(out_dir),
        "data_dir": str(data_dir),
        "benchmark_dir": str(bench_dir),
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run(cfg_path)
    reb = pd.read_csv(out_dir / "shadow_rebalance_log.csv")
    no_days = reb[reb["action"] == "NO_REBALANCE_DAY"]
    assert len(no_days) > 0


def test_benchmark_alignment_and_mtm_schema(tmp_path: Path) -> None:
    data_dir = tmp_path / "sp500"
    bench_dir = tmp_path / "benchmarks"
    out_dir = tmp_path / "shadow_out"
    data_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)
    _write_market_csv(data_dir / "AAA.csv", "AAA", periods=140)
    _write_market_csv(data_dir / "BBB.csv", "BBB", periods=140)
    _write_market_csv(data_dir / "CCC.csv", "CCC", periods=140)
    _write_market_csv(bench_dir / "SPY.csv", "SPY", periods=140)

    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "enabled": True,
        "mode": "report_only",
        "universe": "sp500",
        "benchmark_primary": "SPY",
        "benchmark_secondary": None,
        "top_n": 2,
        "rebalance": "weekly",
        "cost_bps": 10,
        "overlay": "high_vol_no_new_buys",
        "output_dir": str(out_dir),
        "data_dir": str(data_dir),
        "benchmark_dir": str(bench_dir),
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run(cfg_path)

    eq = pd.read_csv(out_dir / "shadow_equity.csv")
    assert {
        "date",
        "equity",
        "daily_return",
        "action",
        "pending_shadow_rebalance",
        "priced_holding_count",
        "position_count",
        "target_position_count",
    }.issubset(eq.columns)
    assert eq["equity"].notna().any()
    assert float(eq.iloc[-1]["equity"]) != float(eq.iloc[0]["equity"])
    assert (eq["priced_holding_count"] == eq["holding_count"]).all()

    bench = json.loads((out_dir / "benchmark_comparison.json").read_text(encoding="utf-8"))
    assert "excess_total_return" in bench
    assert "beta" in bench


def test_date_advancement_d2_to_d3(tmp_path: Path) -> None:
    data_dir = tmp_path / "sp500"
    bench_dir = tmp_path / "benchmarks"
    out_dir = tmp_path / "shadow_out"
    data_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2026-01-01", periods=130)
    d2 = dates[:-1]
    d3 = dates
    for ticker in ["AAA", "BBB", "CCC"]:
        _write_market_csv(data_dir / f"{ticker}.csv", ticker, periods=len(d2))
    _write_market_csv(bench_dir / "SPY.csv", "SPY", periods=len(d2))

    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "enabled": True,
        "mode": "report_only",
        "universe": "sp500",
        "benchmark_primary": "SPY",
        "benchmark_secondary": None,
        "top_n": 2,
        "rebalance": "weekly",
        "cost_bps": 10,
        "overlay": "high_vol_no_new_buys",
        "output_dir": str(out_dir),
        "data_dir": str(data_dir),
        "benchmark_dir": str(bench_dir),
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run(cfg_path)
    m1 = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))

    # Ayni baslangicla bir gun ileri gidilmis veri seti olustur.
    for ticker in ["AAA", "BBB", "CCC"]:
        rows = []
        for i, d in enumerate(d3):
            rows.append(
                {
                    "date": d,
                    "open": 100 + i,
                    "high": 101 + i,
                    "low": 99 + i,
                    "close": 100 + i,
                    "volume": 300_000 + i,
                    "ticker": ticker,
                }
            )
        pd.DataFrame(rows).to_csv(data_dir / f"{ticker}.csv", index=False)
    rows_b = []
    for i, d in enumerate(d3):
        rows_b.append(
            {
                "date": d,
                "open": 100 + i,
                "high": 101 + i,
                "low": 99 + i,
                "close": 100 + i,
                "volume": 300_000 + i,
                "ticker": "SPY",
            }
        )
    pd.DataFrame(rows_b).to_csv(bench_dir / "SPY.csv", index=False)
    run(cfg_path)
    m2 = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))

    assert m2["latest_signal_date"] > m1["latest_signal_date"]
    assert m2["latest_equity_date"] > m1["latest_equity_date"]


def test_stale_ticker_observability(tmp_path: Path) -> None:
    data_dir = tmp_path / "sp500"
    bench_dir = tmp_path / "benchmarks"
    out_dir = tmp_path / "shadow_out"
    data_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)
    _write_market_csv(data_dir / "AAA.csv", "AAA", periods=140)
    _write_market_csv(data_dir / "BBB.csv", "BBB", periods=120)
    _write_market_csv(data_dir / "CCC.csv", "CCC", periods=140)
    _write_market_csv(bench_dir / "SPY.csv", "SPY", periods=140)

    cfg_path = tmp_path / "cfg.yaml"
    cfg = {
        "enabled": True,
        "mode": "report_only",
        "universe": "sp500",
        "benchmark_primary": "SPY",
        "benchmark_secondary": None,
        "top_n": 2,
        "rebalance": "weekly",
        "cost_bps": 10,
        "overlay": "high_vol_no_new_buys",
        "output_dir": str(out_dir),
        "data_dir": str(data_dir),
        "benchmark_dir": str(bench_dir),
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    result = run(cfg_path)
    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))

    assert result["status"] == "WARNING_STALE_DATA"
    assert meta["stale_ticker_count"] > 0
    assert len(meta["stale_ticker_examples"]) > 0
