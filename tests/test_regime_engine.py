# -*- coding: utf-8 -*-
"""
Regime Engine testleri.
Sentetik veri ile trend/vol/combined etiketleme, get_regime_for_date ve çıktı şeması doğrulanır.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.regime_engine import (
    TREND_UP,
    TREND_DOWN,
    TREND_RANGE,
    VOL_HIGH,
    VOL_LOW,
    load_regime_config,
    detect_market_regime,
    label_regime_series,
    get_regime_for_date,
    write_market_regime_series,
    run_regime_engine,
    get_current_regime_from_file,
    REGIME_SERIES_COLUMNS,
)


def _synthetic_prices(up_then_down: bool = True, vol_high_second_half: bool = True) -> pd.DataFrame:
    """Sentetik günlük fiyat: ilk yarı yukarı, ikinci yarı aşağı (veya tersi); isteğe bağlı volatilite artışı."""
    n = 252
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    # Basit trend: ilk yarı +%20, ikinci yarı -%10
    ret = pd.Series(0.001, index=idx)
    if up_then_down:
        ret.iloc[: n // 2] = 0.0008
        ret.iloc[n // 2 :] = -0.0004
    else:
        ret.iloc[: n // 2] = -0.0004
        ret.iloc[n // 2 :] = 0.0008
    if vol_high_second_half:
        ret.iloc[n // 2 :] *= 2.0
    prices = (1 + ret).cumprod() * 100
    return pd.DataFrame({"Close": prices}, index=idx)


def test_load_regime_config(tmp_path: Path) -> None:
    """Config yükleme: dosya varsa değerler, yoksa varsayılan."""
    cfg = load_regime_config()
    assert cfg["sma_window"] == 200
    assert cfg["vol_window"] == 20
    assert cfg["vol_split_method"] in ("median", "percentile")
    yaml_path = tmp_path / "regime_rules.yaml"
    yaml_path.write_text("regime_rules:\n  sma_window: 100\n  vol_window: 10\n", encoding="utf-8")
    cfg2 = load_regime_config(yaml_path)
    assert cfg2["sma_window"] == 100
    assert cfg2["vol_window"] == 10


def test_sma_based_trend_up_labeling() -> None:
    """Fiyat SMA200 üzerindeyse trend_up."""
    # Uzun yükseliş: fiyat sürekli SMA'nın üstünde
    n = 300
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    prices = pd.Series([100 + i * 0.5 for i in range(n)], index=idx)  # linear up
    df = pd.DataFrame({"Close": prices})
    config = {"sma_window": 200, "vol_window": 20, "use_range": False}
    trend, vol = detect_market_regime(df, config=config)
    assert trend is not None and not trend.empty
    # Son birkaç bar kesinlikle trend_up (fiyat > SMA)
    last_trend = trend.dropna().iloc[-20:]
    assert (last_trend == TREND_UP).all() or (last_trend == TREND_UP).sum() >= 15


def test_sma_based_trend_down_labeling() -> None:
    """Fiyat SMA200 altındaysa trend_down."""
    n = 300
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    prices = pd.Series([200 - i * 0.3 for i in range(n)], index=idx)
    df = pd.DataFrame({"Close": prices})
    config = {"sma_window": 200, "vol_window": 20, "use_range": False}
    trend, vol = detect_market_regime(df, config=config)
    last_trend = trend.dropna().iloc[-20:]
    assert (last_trend == TREND_DOWN).all() or (last_trend == TREND_DOWN).sum() >= 15


def test_volatility_high_low_labeling() -> None:
    """rolling_vol > median -> high_vol, aksi halde low_vol."""
    df = _synthetic_prices(vol_high_second_half=True)
    config = {"sma_window": 50, "vol_window": 20, "vol_split_method": "median"}
    trend, vol = detect_market_regime(df, config=config)
    assert vol is not None and not vol.empty
    uniq = vol.dropna().unique().tolist()
    assert VOL_HIGH in uniq or VOL_LOW in uniq
    assert set(uniq) <= {VOL_HIGH, VOL_LOW}


def test_combined_regime_creation() -> None:
    """label_regime_series combined_regime = trend_regime + _ + vol_regime."""
    df = _synthetic_prices()
    out = label_regime_series(df, config={"sma_window": 50, "vol_window": 20})
    assert not out.empty
    assert "combined_regime" in out.columns
    assert "trend_regime" in out.columns
    assert "vol_regime" in out.columns
    combined = out["combined_regime"].dropna().astype(str)
    assert combined.str.contains("_").all()
    for _, row in out.tail(10).iterrows():
        expected = f"{row['trend_regime']}_{row['vol_regime']}"
        assert row["combined_regime"] == expected


def test_get_regime_for_date() -> None:
    """Tarih için rejim lookup; tam eşleşme ve en yakın geçmiş."""
    df = _synthetic_prices()
    regime_df = label_regime_series(df, config={"sma_window": 50, "vol_window": 20})
    regime_df["date"] = pd.to_datetime(regime_df["date"]).dt.normalize()
    # Tam tarih
    some_date = regime_df["date"].iloc[100]
    r = get_regime_for_date(some_date, regime_df, regime_col="combined_regime")
    assert r is not None
    row = regime_df[regime_df["date"] == some_date].iloc[0]
    assert r == row["combined_regime"]
    # String tarih
    r2 = get_regime_for_date(some_date.strftime("%Y-%m-%d"), regime_df)
    assert r2 == r
    # Gelecek tarih: en son rejim
    future = regime_df["date"].max() + pd.Timedelta(days=5)
    r3 = get_regime_for_date(future, regime_df)
    assert r3 is not None
    assert r3 == regime_df["combined_regime"].iloc[-1]


def test_graceful_short_price_history() -> None:
    """Kısa fiyat geçmişi: boş veya kısmi çıktı, hata fırlatmaz."""
    short = pd.DataFrame({"Close": [100.0, 101.0]}, index=pd.DatetimeIndex(["2020-01-01", "2020-01-02"]))
    trend, vol = detect_market_regime(short)
    assert trend is not None
    assert vol is not None
    out = label_regime_series(short)
    assert "date" in out.columns and "combined_regime" in out.columns
    empty = pd.DataFrame()
    trend_e, vol_e = detect_market_regime(empty)
    assert trend_e.empty or len(trend_e) == 0
    out_empty = label_regime_series(empty)
    assert out_empty.empty
    assert list(out_empty.columns) == REGIME_SERIES_COLUMNS


def test_output_schema_generation(tmp_path: Path) -> None:
    """market_regime_series.csv şeması: date, close, sma200, rolling_vol_20d, trend_regime, vol_regime, combined_regime."""
    df = _synthetic_prices()
    regime_df = label_regime_series(df, config={"sma_window": 50, "vol_window": 20})
    path = tmp_path / "market_regime_series.csv"
    write_market_regime_series(regime_df, path)
    assert path.exists()
    loaded = pd.read_csv(path)
    for col in REGIME_SERIES_COLUMNS:
        assert col in loaded.columns
    assert len(loaded) == len(regime_df)


def test_run_regime_engine(tmp_path: Path) -> None:
    """run_regime_engine DataFrame ile çalışır ve CSV yazar."""
    df = _synthetic_prices()
    out_path = tmp_path / "market_regime_series.csv"
    result = run_regime_engine(df, output_path=out_path)
    assert not result.empty
    assert out_path.exists()
    assert result.columns.tolist() == REGIME_SERIES_COLUMNS


def test_get_current_regime_from_file(tmp_path: Path) -> None:
    """get_current_regime_from_file dosyadan okur."""
    df = _synthetic_prices()
    regime_df = label_regime_series(df, config={"sma_window": 50, "vol_window": 20})
    path = tmp_path / "market_regime_series.csv"
    write_market_regime_series(regime_df, path)
    some_date = regime_df["date"].iloc[50]
    r = get_current_regime_from_file(path, some_date)
    assert r is not None
    assert r == get_regime_for_date(some_date, regime_df)
    assert get_current_regime_from_file(tmp_path / "yok.csv", some_date) is None
