from __future__ import annotations

import pandas as pd

from research_sandbox.data_loader import load_ohlcv_csv
from research_sandbox.ideas.benchmark_relative_momentum_acceleration import (
    generate_signals as generate_benchmark_relative_momentum_acceleration,
)
from research_sandbox.ideas.benchmark_aware_gap_up_continuation import (
    generate_signals as generate_benchmark_aware_gap_up_continuation,
)
from research_sandbox.ideas.benchmark_relative_strength_pullback import generate_signals as generate_benchmark_relative_strength_pullback
from research_sandbox.ideas.example_breakout_20d import generate_signals
from research_sandbox.ideas.gap_down_reversal import generate_signals as generate_gap_down_reversal
from research_sandbox.ideas.pead_positive_surprise import generate_signals as generate_pead_positive_surprise
from research_sandbox.ideas.pead_positive_surprise_reaction import generate_signals as generate_pead_positive_surprise_reaction
from research_sandbox.ideas.relative_strength_pullback import generate_signals as generate_relative_strength_pullback
from research_sandbox.metrics import max_drawdown, summarize_trades
from research_sandbox.run_idea import run as run_idea
from research_sandbox.simple_backtest import NO_FUTURE_BAR, backtest_signals


def test_data_normalization(tmp_path):
    path = tmp_path / "aapl.csv"
    pd.DataFrame(
        [
            {"Date": "2026-01-02", "Open": "10", "High": "11", "Low": "9", "Adj Close": "10.5", "Volume": "1000"},
            {"Date": "", "Open": "10", "High": "11", "Low": "9", "Adj Close": "10.5", "Volume": "1000"},
        ]
    ).to_csv(path, index=False)

    out = load_ohlcv_csv(path)

    assert list(out.columns) == ["ticker", "date", "open", "high", "low", "close", "volume"]
    assert len(out) == 1
    assert out.iloc[0]["ticker"] == "AAPL"
    assert out.iloc[0]["close"] == 10.5


def test_breakout_uses_prior_high_without_lookahead():
    rows = []
    for i in range(25):
        rows.append(
            {
                "ticker": "AAA",
                "date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=i),
                "open": 10.0,
                "high": 10.0 if i < 20 else 20.0,
                "low": 9.0,
                "close": 10.0 if i < 20 else 15.0,
                "volume": 100.0 if i < 20 else 1000.0,
            }
        )
    df = pd.DataFrame(rows)

    signals = generate_signals(df, {"lookback": 20, "volume_window": 20, "volume_mult": 1.5})

    assert signals["signal_date"].dt.date.astype(str).tolist() == ["2026-01-21"]


def test_gap_down_reversal_uses_previous_close_and_shifted_volume():
    rows = []
    for i in range(22):
        rows.append(
            {
                "ticker": "AAA",
                "date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=i),
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": 100.0,
            }
        )
    rows[-1].update({"open": 96.0, "close": 98.0, "volume": 150.0})
    df = pd.DataFrame(rows)

    signals = generate_gap_down_reversal(df, {"gap_threshold": -0.03, "volume_window": 20, "volume_mult": 1.0})

    assert signals["signal_date"].dt.date.astype(str).tolist() == ["2026-01-22"]


def test_relative_strength_pullback_uses_shifted_trend_ma():
    rows = []
    for i in range(105):
        close = 100.0 + i
        rows.append(
            {
                "ticker": "AAA",
                "date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=i),
                "open": close,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 100.0,
            }
        )
    rows[-1]["close"] = 190.0
    rows[-1]["open"] = 190.0
    df = pd.DataFrame(rows)

    signals = generate_relative_strength_pullback(
        df,
        {
            "momentum_window": 60,
            "pullback_window": 5,
            "pullback_threshold": -0.03,
            "trend_window": 100,
        },
    )

    assert signals["signal_date"].dt.date.astype(str).tolist() == ["2026-04-15"]


def test_benchmark_relative_strength_pullback_requires_benchmark():
    df = pd.DataFrame(
        [
            {
                "ticker": "AAA",
                "date": pd.Timestamp("2026-01-01"),
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": 100.0,
            }
        ]
    )

    try:
        generate_benchmark_relative_strength_pullback(df, params=None)
    except ValueError as exc:
        assert "requires benchmark data" in str(exc)
    else:
        raise AssertionError("benchmark_relative_strength_pullback should fail without benchmark data")


def test_benchmark_relative_strength_pullback_uses_relative_strength_filter():
    stock_rows = []
    benchmark_rows = []
    for i in range(105):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)
        stock_close = 100.0 + i
        benchmark_close = 100.0 + (0.2 * i)
        stock_rows.append(
            {
                "ticker": "AAA",
                "date": date,
                "open": stock_close,
                "high": stock_close + 1.0,
                "low": stock_close - 1.0,
                "close": stock_close,
                "volume": 100.0,
            }
        )
        benchmark_rows.append(
            {
                "ticker": "SPY",
                "date": date,
                "open": benchmark_close,
                "high": benchmark_close + 1.0,
                "low": benchmark_close - 1.0,
                "close": benchmark_close,
                "volume": 100.0,
            }
        )
    stock_rows[-1]["close"] = 190.0
    stock_rows[-1]["open"] = 190.0
    stock = pd.DataFrame(stock_rows)
    benchmark = pd.DataFrame(benchmark_rows)

    signals = generate_benchmark_relative_strength_pullback(stock, {"benchmark": benchmark})

    assert signals["signal_date"].dt.date.astype(str).tolist() == ["2026-04-15"]
    assert signals.iloc[0]["reason"] == "benchmark_relative_strength_pullback"


def test_benchmark_relative_momentum_acceleration_requires_benchmark():
    df = pd.DataFrame(
        [
            {
                "ticker": "AAA",
                "date": pd.Timestamp("2026-01-01"),
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": 100.0,
            }
        ]
    )

    try:
        generate_benchmark_relative_momentum_acceleration(df, params=None)
    except ValueError as exc:
        assert "requires benchmark data" in str(exc)
    else:
        raise AssertionError("benchmark_relative_momentum_acceleration should fail without benchmark data")


def test_benchmark_relative_momentum_acceleration_signal_logic():
    stock_rows = []
    benchmark_rows = []
    for i in range(105):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)
        stock_close = 100.0 + (0.3 * i)
        if 85 <= i <= 94:
            stock_close = 112.0 + (0.1 * (i - 85))
        if i >= 95:
            stock_close = 115.0 + ((i - 94) * 4.0)
        benchmark_close = 100.0 + (0.1 * i)
        volume = 100.0
        if i == 104:
            volume = 150.0
        stock_rows.append(
            {
                "ticker": "AAA",
                "date": date,
                "open": stock_close,
                "high": stock_close + 1.0,
                "low": stock_close - 1.0,
                "close": stock_close,
                "volume": volume,
            }
        )
        benchmark_rows.append(
            {
                "ticker": "SPY",
                "date": date,
                "open": benchmark_close,
                "high": benchmark_close + 1.0,
                "low": benchmark_close - 1.0,
                "close": benchmark_close,
                "volume": 100.0,
            }
        )
    stock = pd.DataFrame(stock_rows)
    benchmark = pd.DataFrame(benchmark_rows)

    signals = generate_benchmark_relative_momentum_acceleration(stock, {"benchmark": benchmark})

    assert signals["signal_date"].dt.date.astype(str).tolist() == ["2026-04-15"]
    assert signals.iloc[0]["reason"] == "benchmark_relative_momentum_acceleration"


def test_benchmark_aware_gap_up_continuation_requires_benchmark():
    df = pd.DataFrame(
        [
            {
                "ticker": "AAA",
                "date": pd.Timestamp("2026-01-01"),
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": 100.0,
            }
        ]
    )
    try:
        generate_benchmark_aware_gap_up_continuation(df, params=None)
    except ValueError as exc:
        assert "requires benchmark data" in str(exc)
    else:
        raise AssertionError("benchmark_aware_gap_up_continuation should fail without benchmark data")


def test_benchmark_aware_gap_up_continuation_signal_logic():
    stock_rows = []
    benchmark_rows = []
    for i in range(130):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)
        stock_open = 100.0 + (0.4 * i)
        stock_close = stock_open + 0.2
        stock_volume = 100.0
        if i == 129:
            prev_close = stock_rows[-1]["close"]
            stock_open = prev_close * 1.05
            stock_close = stock_open * 1.01
            stock_volume = 220.0
        stock_rows.append(
            {
                "ticker": "AAA",
                "date": date,
                "open": stock_open,
                "high": stock_close + 0.5,
                "low": stock_open - 0.5,
                "close": stock_close,
                "volume": stock_volume,
            }
        )
        benchmark_close = 100.0 + (0.1 * i)
        benchmark_rows.append(
            {
                "ticker": "SPY",
                "date": date,
                "open": benchmark_close,
                "high": benchmark_close + 1.0,
                "low": benchmark_close - 1.0,
                "close": benchmark_close,
                "volume": 100.0,
            }
        )

    stock = pd.DataFrame(stock_rows)
    benchmark = pd.DataFrame(benchmark_rows)
    signals = generate_benchmark_aware_gap_up_continuation(stock, {"benchmark": benchmark})

    assert signals["signal_date"].dt.date.astype(str).tolist() == ["2026-05-10"]
    assert signals.iloc[0]["reason"] == "benchmark_aware_gap_up_continuation"


def test_next_open_entry_and_hold_days_close_exit():
    ohlcv = pd.DataFrame(
        [
            {"ticker": "AAA", "date": "2026-01-01", "open": 10, "high": 11, "low": 9, "close": 10, "volume": 1},
            {"ticker": "AAA", "date": "2026-01-02", "open": 11, "high": 12, "low": 10, "close": 11.5, "volume": 1},
            {"ticker": "AAA", "date": "2026-01-03", "open": 12, "high": 13, "low": 11, "close": 13.2, "volume": 1},
        ]
    )
    signals = pd.DataFrame([{"ticker": "AAA", "signal_date": "2026-01-01", "signal": 1, "score": 1.0, "reason": "x"}])

    trades, skipped = backtest_signals(ohlcv, signals, hold_days=2, cost_bps=10)

    assert skipped.empty
    assert trades.iloc[0]["entry_date"] == "2026-01-02"
    assert trades.iloc[0]["exit_date"] == "2026-01-03"
    assert trades.iloc[0]["entry_price"] == 11.0
    assert trades.iloc[0]["exit_price"] == 13.2
    assert round(trades.iloc[0]["gross_return"], 6) == 0.2
    assert round(trades.iloc[0]["net_return"], 6) == 0.198


def test_missing_future_bar_skip():
    ohlcv = pd.DataFrame([{"ticker": "AAA", "date": "2026-01-01", "open": 10, "high": 11, "low": 9, "close": 10}])
    signals = pd.DataFrame([{"ticker": "AAA", "signal_date": "2026-01-01", "signal": 1}])

    trades, skipped = backtest_signals(ohlcv, signals, hold_days=1)

    assert trades.empty
    assert skipped.iloc[0]["skip_reason"] == NO_FUTURE_BAR


def test_metrics_profit_factor_win_rate_max_drawdown():
    trades = pd.DataFrame({"net_return": [0.10, -0.05, 0.05, -0.10], "hold_days": [2, 2, 2, 2]})

    summary = summarize_trades(trades, skipped_count=3)

    assert summary["trade_count"] == 4
    assert summary["win_rate"] == 0.5
    assert round(summary["profit_factor"], 6) == 1.0
    assert summary["exposure_days"] == 8
    assert summary["skipped_count"] == 3
    assert round(max_drawdown(pd.Series([0.10, -0.05, 0.05, -0.10])), 6) == -0.10225


def test_pead_positive_surprise_pct_calculation_and_signal_date():
    ohlcv = pd.DataFrame(
        [
            {"ticker": "AAA", "date": "2026-01-01", "open": 10, "high": 10, "low": 10, "close": 10, "volume": 1},
            {"ticker": "AAA", "date": "2026-01-02", "open": 11, "high": 11, "low": 11, "close": 11, "volume": 1},
        ]
    )
    earnings = pd.DataFrame(
        [
            {"ticker": "AAA", "date": "2026-01-01", "eps_actual": 1.20, "eps_estimate": 1.00},
        ]
    )
    out = generate_pead_positive_surprise(ohlcv, {"earnings": earnings, "surprise_threshold": 0.05})
    assert len(out) == 1
    assert out.iloc[0]["signal_date"].date().isoformat() == "2026-01-01"
    assert round(float(out.iloc[0]["surprise"]), 6) == 0.2
    assert round(float(out.iloc[0]["surprise_pct"]), 6) == 0.2


def test_pead_positive_surprise_eps_estimate_zero_safely_skips():
    ohlcv = pd.DataFrame(
        [{"ticker": "AAA", "date": "2026-01-01", "open": 10, "high": 10, "low": 10, "close": 10, "volume": 1}]
    )
    earnings = pd.DataFrame(
        [{"ticker": "AAA", "date": "2026-01-01", "eps_actual": 1.00, "eps_estimate": 0.00}]
    )
    out = generate_pead_positive_surprise(ohlcv, {"earnings": earnings})
    assert out.empty


def test_pead_positive_surprise_negative_or_no_surprise_no_signal():
    ohlcv = pd.DataFrame(
        [{"ticker": "AAA", "date": "2026-01-01", "open": 10, "high": 10, "low": 10, "close": 10, "volume": 1}]
    )
    earnings = pd.DataFrame(
        [
            {"ticker": "AAA", "date": "2026-01-01", "eps_actual": 0.90, "eps_estimate": 1.00},
            {"ticker": "AAA", "date": "2026-02-01", "eps_actual": 1.00, "eps_estimate": 1.00},
        ]
    )
    out = generate_pead_positive_surprise(ohlcv, {"earnings": earnings, "surprise_threshold": 0.05})
    assert out.empty


def test_existing_ideas_run_without_earnings_file(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"Date": "2026-01-01", "Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Volume": 100},
            {"Date": "2026-01-02", "Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Volume": 100},
            {"Date": "2026-01-03", "Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Volume": 100},
            {"Date": "2026-01-04", "Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Volume": 100},
            {"Date": "2026-01-05", "Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Volume": 100},
        ]
    ).to_csv(data_dir / "AAA.csv", index=False)
    summary = run_idea(
        data_dir=data_dir,
        idea="example_breakout_20d",
        hold_days=2,
        cost_bps=10.0,
        output_dir=out_dir,
        earnings_file=None,
    )
    assert summary["idea"] == "example_breakout_20d"


def test_pead_positive_surprise_reaction_generates_signal():
    ohlcv = pd.DataFrame(
        [
            {"ticker": "AAA", "date": "2026-01-01", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-02", "open": 101.0, "high": 102.0, "low": 100.0, "close": 101.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-03", "open": 102.0, "high": 103.0, "low": 101.0, "close": 102.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-04", "open": 103.0, "high": 104.0, "low": 102.0, "close": 103.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-05", "open": 104.0, "high": 105.0, "low": 103.0, "close": 104.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-06", "open": 105.0, "high": 106.0, "low": 104.0, "close": 105.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-07", "open": 106.0, "high": 107.0, "low": 105.0, "close": 106.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-08", "open": 107.0, "high": 108.0, "low": 106.0, "close": 107.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-09", "open": 108.0, "high": 109.0, "low": 107.0, "close": 108.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-10", "open": 109.0, "high": 110.0, "low": 108.0, "close": 109.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-11", "open": 110.0, "high": 111.0, "low": 109.0, "close": 110.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-12", "open": 111.0, "high": 112.0, "low": 110.0, "close": 111.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-13", "open": 112.0, "high": 113.0, "low": 111.0, "close": 112.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-14", "open": 113.0, "high": 114.0, "low": 112.0, "close": 113.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-15", "open": 114.0, "high": 115.0, "low": 113.0, "close": 114.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-16", "open": 115.0, "high": 116.0, "low": 114.0, "close": 115.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-17", "open": 116.0, "high": 117.0, "low": 115.0, "close": 116.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-18", "open": 117.0, "high": 118.0, "low": 116.0, "close": 117.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-19", "open": 118.0, "high": 119.0, "low": 117.0, "close": 118.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-20", "open": 119.0, "high": 120.0, "low": 118.0, "close": 119.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-21", "open": 120.0, "high": 123.0, "low": 119.0, "close": 122.0, "volume": 180.0},
        ]
    )
    earnings = pd.DataFrame([{"ticker": "AAA", "date": "2026-01-21", "eps_actual": 1.20, "eps_estimate": 1.00}])
    out = generate_pead_positive_surprise_reaction(ohlcv, {"earnings": earnings})
    assert len(out) == 1
    assert out.iloc[0]["signal_date"].date().isoformat() == "2026-01-21"


def test_pead_positive_surprise_reaction_requires_reaction():
    ohlcv = pd.DataFrame(
        [
            {"ticker": "AAA", "date": "2026-01-01", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-02", "open": 101.0, "high": 102.0, "low": 100.0, "close": 101.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-03", "open": 102.0, "high": 103.0, "low": 101.0, "close": 102.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-04", "open": 103.0, "high": 104.0, "low": 102.0, "close": 103.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-05", "open": 104.0, "high": 105.0, "low": 103.0, "close": 104.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-06", "open": 105.0, "high": 106.0, "low": 104.0, "close": 105.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-07", "open": 106.0, "high": 107.0, "low": 105.0, "close": 106.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-08", "open": 107.0, "high": 108.0, "low": 106.0, "close": 107.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-09", "open": 108.0, "high": 109.0, "low": 107.0, "close": 108.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-10", "open": 109.0, "high": 110.0, "low": 108.0, "close": 109.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-11", "open": 110.0, "high": 111.0, "low": 109.0, "close": 110.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-12", "open": 111.0, "high": 112.0, "low": 110.0, "close": 111.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-13", "open": 112.0, "high": 113.0, "low": 111.0, "close": 112.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-14", "open": 113.0, "high": 114.0, "low": 112.0, "close": 113.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-15", "open": 114.0, "high": 115.0, "low": 113.0, "close": 114.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-16", "open": 115.0, "high": 116.0, "low": 114.0, "close": 115.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-17", "open": 116.0, "high": 117.0, "low": 115.0, "close": 116.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-18", "open": 117.0, "high": 118.0, "low": 116.0, "close": 117.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-19", "open": 118.0, "high": 119.0, "low": 117.0, "close": 118.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-20", "open": 119.0, "high": 120.0, "low": 118.0, "close": 119.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-21", "open": 120.0, "high": 121.0, "low": 117.0, "close": 118.0, "volume": 180.0},
        ]
    )
    earnings = pd.DataFrame([{"ticker": "AAA", "date": "2026-01-21", "eps_actual": 1.20, "eps_estimate": 1.00}])
    out = generate_pead_positive_surprise_reaction(ohlcv, {"earnings": earnings})
    assert out.empty


def test_pead_positive_surprise_reaction_volume_filter_and_safe_estimate_zero():
    ohlcv = pd.DataFrame(
        [
            {"ticker": "AAA", "date": "2026-01-01", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-02", "open": 101.0, "high": 102.0, "low": 100.0, "close": 101.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-03", "open": 102.0, "high": 103.0, "low": 101.0, "close": 102.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-04", "open": 103.0, "high": 104.0, "low": 102.0, "close": 103.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-05", "open": 104.0, "high": 105.0, "low": 103.0, "close": 104.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-06", "open": 105.0, "high": 106.0, "low": 104.0, "close": 105.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-07", "open": 106.0, "high": 107.0, "low": 105.0, "close": 106.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-08", "open": 107.0, "high": 108.0, "low": 106.0, "close": 107.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-09", "open": 108.0, "high": 109.0, "low": 107.0, "close": 108.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-10", "open": 109.0, "high": 110.0, "low": 108.0, "close": 109.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-11", "open": 110.0, "high": 111.0, "low": 109.0, "close": 110.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-12", "open": 111.0, "high": 112.0, "low": 110.0, "close": 111.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-13", "open": 112.0, "high": 113.0, "low": 111.0, "close": 112.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-14", "open": 113.0, "high": 114.0, "low": 112.0, "close": 113.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-15", "open": 114.0, "high": 115.0, "low": 113.0, "close": 114.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-16", "open": 115.0, "high": 116.0, "low": 114.0, "close": 115.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-17", "open": 116.0, "high": 117.0, "low": 115.0, "close": 116.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-18", "open": 117.0, "high": 118.0, "low": 116.0, "close": 117.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-19", "open": 118.0, "high": 119.0, "low": 117.0, "close": 118.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-20", "open": 119.0, "high": 120.0, "low": 118.0, "close": 119.0, "volume": 100.0},
            {"ticker": "AAA", "date": "2026-01-21", "open": 120.0, "high": 123.0, "low": 119.0, "close": 122.0, "volume": 110.0},
        ]
    )
    earnings = pd.DataFrame(
        [
            {"ticker": "AAA", "date": "2026-01-21", "eps_actual": 1.20, "eps_estimate": 0.00},
            {"ticker": "AAA", "date": "2026-01-21", "eps_actual": 1.20, "eps_estimate": 1.00},
        ]
    )
    out = generate_pead_positive_surprise_reaction(ohlcv, {"earnings": earnings, "volume_mult": 1.2})
    assert out.empty
