# -*- coding: utf-8 -*-
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import numpy as np

from src.signals import check_pead_signal
from src import daily_signal_generator as dsg


def _price_df() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=30, freq="D")
    # Düzgün artan seri: mom20 pozitif çıkar
    close = [100.0 + i for i in range(30)]
    vol = [1_000_000.0] * 30
    df = pd.DataFrame(
        {
            "Close": close,
            "Volume": vol,
            "SMA20": close,
            "SMA50": close,
            "RSI14": [50.0] * 30,
            "PrevHigh20": close,
            "PrevAvgVolume20": vol,
        },
        index=idx,
    )
    return df


def test_check_pead_signal_true_for_valid_case() -> None:
    df = _price_df()
    # mom20'yi hafif negatif yapmak için yumuşak düşüş yarat (~ -4.5%)
    df.loc["2024-01-10":"2024-01-30", "Close"] = list(np.linspace(110.0, 105.0, 21))
    out = check_pead_signal(
        ticker="AAPL",
        signal_date=date(2024, 1, 30),
        price_data=df,
        earnings_surprise=6.0,
        vix_value=19.0,
        params={"min_earnings_surprise_pct": 5.0, "momentum_20d_min": -10.0, "momentum_20d_max": 0.0, "vix_threshold": 20.0},
    )
    assert out["signal"] is True


def test_check_pead_signal_false_when_vix_high() -> None:
    out = check_pead_signal(
        ticker="AAPL",
        signal_date=date(2024, 1, 30),
        price_data=_price_df(),
        earnings_surprise=6.0,
        vix_value=25.0,
        params={"vix_threshold": 20.0},
    )
    assert out["signal"] is False
    assert out["reason"] == "vix_filter"


def test_check_pead_signal_false_when_surprise_low() -> None:
    out = check_pead_signal(
        ticker="AAPL",
        signal_date=date(2024, 1, 30),
        price_data=_price_df(),
        earnings_surprise=5.0,
        vix_value=19.0,
        params={"min_earnings_surprise_pct": 5.0},
    )
    assert out["signal"] is False
    assert out["reason"] == "low_surprise"


def test_check_pead_signal_false_when_momentum_positive() -> None:
    out = check_pead_signal(
        ticker="AAPL",
        signal_date=date(2024, 1, 30),
        price_data=_price_df(),
        earnings_surprise=7.0,
        vix_value=19.0,
        params={"momentum_20d_min": -10.0, "momentum_20d_max": 0.0},
    )
    assert out["signal"] is False
    assert out["reason"] == "momentum_filter"


def test_daily_signals_has_strategy_type_column(monkeypatch, tmp_path: Path) -> None:
    df = _price_df()
    # PEAD koşulunu sağlayacak şekilde momentum hafif negatif yap
    df.loc["2024-01-10":"2024-01-30", "Close"] = list(np.linspace(110.0, 105.0, 21))

    def fake_load_strategy_data(*args, **kwargs):
        return {"AAPL": df}

    monkeypatch.setattr(dsg, "load_strategy_data", fake_load_strategy_data)
    monkeypatch.setattr(dsg, "filter_data_by_liquidity", lambda x: x)
    monkeypatch.setattr(dsg, "_fetch_benchmarks", lambda period: (pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(dsg, "_build_filter_columns", lambda data, *_args, **_kwargs: data)
    monkeypatch.setattr(dsg, "compute_candidate_trades_for_signals", lambda **kwargs: [])
    monkeypatch.setattr(dsg, "evaluate_signal_quality", lambda df, **kwargs: (df, df.iloc[0:0], {}))
    monkeypatch.setattr(dsg, "construct_portfolio", lambda df, cfg: (df, {}))
    monkeypatch.setattr(dsg, "get_earnings_surprise", lambda ticker, d: 8.0)
    monkeypatch.setattr(dsg, "_get_vix_value_for_date", lambda d, period="1y": 19.0)
    monkeypatch.setattr(
        dsg,
        "load_pead_params_from_baseline",
        lambda: {
            "enabled": True,
            "min_earnings_surprise_pct": 5.0,
            "momentum_20d_min": -10.0,
            "momentum_20d_max": 0.0,
            "vix_threshold": 20.0,
        },
    )

    out = dsg.generate_signals_dataframe(config={}, as_of_date="2024-01-30", period="1y")
    assert "strategy_type" in out.columns
    assert "pead" in set(out["strategy_type"].astype(str))

    csv_path = tmp_path / "daily_signals.csv"
    out.to_csv(csv_path, index=False)
    back = pd.read_csv(csv_path)
    assert "strategy_type" in back.columns
