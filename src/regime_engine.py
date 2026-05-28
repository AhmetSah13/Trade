# -*- coding: utf-8 -*-
"""
Regime Detection + Market State Engine.

Piyasa rejim etiketleri için tek kaynak: trend (trend_up / trend_down / range) ve
volatilite (high_vol / low_vol) ve bunların birleşimi. Tüm modüller aynı tanımları kullanır.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# Rejim etiketleri (talep edilen isimler)
TREND_UP = "trend_up"
TREND_DOWN = "trend_down"
TREND_RANGE = "range"
VOL_HIGH = "high_vol"
VOL_LOW = "low_vol"

# Sinyal filtresi için insan okunur etiketler (market_regime_series.csv trend_regime eşlemesi)
REGIME_LABEL_BULLISH = "bullish"
REGIME_LABEL_NEUTRAL = "neutral"
REGIME_LABEL_BEARISH = "bearish"

# market_regime_filter modları
REGIME_FILTER_ANY = "any"
REGIME_FILTER_BULLISH_ONLY = "bullish_only"
REGIME_FILTER_NEUTRAL_AND_BULLISH = "neutral_and_bullish"

DEFAULT_REGIME_CONFIG_PATH = Path("configs/regime_rules.yaml")
DEFAULT_OUTPUT_PATH = Path("outputs/research_results/market_regime_series.csv")

# Çıktı şeması
REGIME_SERIES_COLUMNS = [
    "date",
    "close",
    "sma200",
    "rolling_vol_20d",
    "trend_regime",
    "vol_regime",
    "combined_regime",
]


def load_regime_config(config_path: Optional[Union[Path, str]] = None) -> Dict[str, Any]:
    """regime_rules.yaml yükler; yoksa varsayılan değerler döner."""
    path = Path(config_path or DEFAULT_REGIME_CONFIG_PATH)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                rules = (data or {}).get("regime_rules") or {}
                return {
                    "sma_window": int(rules.get("sma_window", 200)),
                    "vol_window": int(rules.get("vol_window", 20)),
                    "range_threshold": float(rules.get("range_threshold", 0.02)),
                    "use_range": bool(rules.get("use_range", True)),
                    "vol_split_method": str(rules.get("vol_split_method", "median")).strip().lower(),
                    "vol_high_percentile": float(rules.get("vol_high_percentile", 75.0)),
                    "vol_low_percentile": float(rules.get("vol_low_percentile", 25.0)),
                }
        except Exception:  # pylint: disable=broad-except
            pass
    return {
        "sma_window": 200,
        "vol_window": 20,
        "range_threshold": 0.02,
        "use_range": True,
        "vol_split_method": "median",
        "vol_high_percentile": 75.0,
        "vol_low_percentile": 25.0,
    }


def _prices_from_df(price_df: Union[pd.DataFrame, pd.Series]) -> pd.Series:
    """DataFrame veya Series'ten fiyat serisi çıkarır (DatetimeIndex ile)."""
    if price_df is None or (hasattr(price_df, "empty") and price_df.empty):
        return pd.Series(dtype=float)
    if isinstance(price_df, pd.Series):
        return price_df.sort_index()
    if isinstance(price_df, pd.DataFrame):
        if "Close" in price_df.columns:
            s = price_df["Close"].copy()
        elif "Adj Close" in price_df.columns:
            s = price_df["Adj Close"].copy()
        else:
            s = price_df.iloc[:, 0].copy()
        if price_df.index is not None and hasattr(price_df.index, "name"):
            s.index = price_df.index
        return s.sort_index()
    return pd.Series(dtype=float)


def detect_market_regime(
    price_df: Union[pd.DataFrame, pd.Series],
    config: Optional[Dict[str, Any]] = None,
    config_path: Optional[Union[Path, str]] = None,
) -> Tuple[pd.Series, pd.Series]:
    """
    Fiyat serisine göre trend ve volatilite rejimi serileri döndürür.
    Döner: (trend_regime, vol_regime) — her biri index ile uyumlu Series.
    """
    cfg = config or load_regime_config(config_path)
    prices = _prices_from_df(price_df)
    if prices.empty or len(prices) < 2:
        return pd.Series(dtype=object), pd.Series(dtype=object)

    sma_w = min(cfg["sma_window"], len(prices))
    sma = prices.rolling(window=sma_w, min_periods=1).mean()
    # Trend: close > SMA -> trend_up; close < SMA -> trend_down; range opsiyonel
    use_range = cfg.get("use_range", True)
    thresh = float(cfg.get("range_threshold", 0.02))
    rel_dist = (prices - sma).abs() / sma.replace(0, float("nan"))

    trend = pd.Series(index=prices.index, dtype=object)
    above = prices > sma
    below = prices < sma
    in_range = rel_dist < thresh
    if use_range:
        trend.loc[above & ~in_range] = TREND_UP
        trend.loc[below & ~in_range] = TREND_DOWN
        trend.loc[in_range] = TREND_RANGE
        trend.loc[above & in_range] = TREND_RANGE
        trend.loc[below & in_range] = TREND_RANGE
    else:
        trend.loc[above] = TREND_UP
        trend.loc[below] = TREND_DOWN

    # Volatilite: rolling std(returns)
    returns = prices.pct_change().dropna()
    vol_w = min(cfg["vol_window"], len(returns))
    rolling_vol = returns.rolling(window=vol_w, min_periods=1).std()
    # Align to prices index (rolling_vol has same index as returns)
    rolling_vol = rolling_vol.reindex(prices.index).ffill().bfill()

    method = cfg.get("vol_split_method", "median")
    if method == "median":
        vol_median = rolling_vol.median()
        vol_regime = rolling_vol.apply(lambda v: VOL_HIGH if v > vol_median else VOL_LOW)
    else:
        vol_high_p = cfg.get("vol_high_percentile", 75.0)
        vol_low_p = cfg.get("vol_low_percentile", 25.0)
        vol_high = rolling_vol.quantile(vol_high_p / 100.0)
        vol_low = rolling_vol.quantile(vol_low_p / 100.0)
        vol_regime = pd.Series(index=rolling_vol.index, dtype=object)
        vol_regime[rolling_vol >= vol_high] = VOL_HIGH
        vol_regime[rolling_vol <= vol_low] = VOL_LOW
        vol_regime[(rolling_vol > vol_low) & (rolling_vol < vol_high)] = VOL_LOW  # or use "mid" if we add it

    vol_regime = vol_regime.reindex(prices.index).ffill().bfill()
    vol_regime = vol_regime.fillna(VOL_LOW)
    trend = trend.fillna(TREND_DOWN)
    return trend, vol_regime


def label_regime_series(
    price_df: Union[pd.DataFrame, pd.Series],
    config: Optional[Dict[str, Any]] = None,
    config_path: Optional[Union[Path, str]] = None,
) -> pd.DataFrame:
    """
    Fiyat serisi için tam rejim tablosu üretir.
    Kolonlar: date, close, sma200, rolling_vol_20d, trend_regime, vol_regime, combined_regime.
    """
    cfg = config or load_regime_config(config_path)
    prices = _prices_from_df(price_df)
    if prices.empty:
        return pd.DataFrame(columns=REGIME_SERIES_COLUMNS)

    sma_w = min(cfg["sma_window"], len(prices))
    vol_w = min(cfg["vol_window"], len(prices))
    sma = prices.rolling(window=sma_w, min_periods=1).mean()
    returns = prices.pct_change().dropna()
    rolling_vol = returns.rolling(window=vol_w, min_periods=1).std().reindex(prices.index).ffill().bfill()

    trend_regime, vol_regime = detect_market_regime(price_df, config=cfg)

    combined = trend_regime.astype(str) + "_" + vol_regime.astype(str)

    out = pd.DataFrame({
        "date": prices.index,
        "close": prices.values,
        "sma200": sma.values,
        "rolling_vol_20d": rolling_vol.values,
        "trend_regime": trend_regime.values,
        "vol_regime": vol_regime.values,
        "combined_regime": combined.values,
    })
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    return out


def get_regime_for_date(
    date: Union[str, pd.Timestamp],
    regime_df: pd.DataFrame,
    regime_col: str = "combined_regime",
    date_col: str = "date",
) -> Optional[str]:
    """
    Verilen tarih için rejim etiketini döndürür.
    regime_df'te tarih yoksa en yakın geçmiş tarih kullanılır; yoksa None.
    """
    if regime_df is None or regime_df.empty or regime_col not in regime_df.columns:
        return None
    regime_df = regime_df.copy()
    regime_df[date_col] = pd.to_datetime(regime_df[date_col], errors="coerce").dt.normalize()
    dt = pd.Timestamp(date).normalize()
    exact = regime_df[regime_df[date_col] == dt]
    if not exact.empty:
        return str(exact[regime_col].iloc[0])
    past = regime_df[regime_df[date_col] <= dt].sort_values(date_col, ascending=False)
    if past.empty:
        return None
    return str(past[regime_col].iloc[0])


def write_market_regime_series(
    regime_df: pd.DataFrame,
    output_path: Union[Path, str] = DEFAULT_OUTPUT_PATH,
) -> Path:
    """market_regime_series.csv yazar; outputs/research_results kullanılabilir."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [c for c in REGIME_SERIES_COLUMNS if c in regime_df.columns]
    regime_df[cols].to_csv(path, index=False)
    logger.info("Market regime series yazıldı: %s", path)
    return path


def run_regime_engine(
    price_df_or_path: Union[pd.DataFrame, pd.Series, Path, str],
    output_path: Union[Path, str] = DEFAULT_OUTPUT_PATH,
    config_path: Optional[Union[Path, str]] = None,
) -> pd.DataFrame:
    """
    Benchmark fiyatlarından rejim serisi üretir ve market_regime_series.csv yazar.
    price_df_or_path: DataFrame, Series veya CSV yolu (Close veya tek fiyat kolonu).
    """
    if isinstance(price_df_or_path, (Path, str)):
        p = Path(price_df_or_path)
        if not p.exists():
            logger.warning("Rejim verisi bulunamadı: %s", p)
            return pd.DataFrame(columns=REGIME_SERIES_COLUMNS)
        try:
            df = pd.read_csv(p)
            if "date" in df.columns:
                df = df.set_index(pd.to_datetime(df["date"]))
            elif "Date" in df.columns:
                df = df.set_index(pd.to_datetime(df["Date"]))
            price_df_or_path = df
        except Exception as e:  # pylint: disable=broad-except
            logger.warning("Rejim verisi okunamadı: %s", e)
            return pd.DataFrame(columns=REGIME_SERIES_COLUMNS)

    regime_df = label_regime_series(price_df_or_path, config_path=config_path)
    if not regime_df.empty:
        write_market_regime_series(regime_df, output_path)
    return regime_df


def get_current_regime_from_file(
    regime_series_path: Union[Path, str],
    date: Union[str, pd.Timestamp],
    regime_col: str = "combined_regime",
) -> Optional[str]:
    """
    Önceden yazılmış market_regime_series.csv'den verilen tarih için rejim döndürür.
    Günlük pipeline ve raporlar için kullanılır.
    """
    path = Path(regime_series_path)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(path)
        return get_regime_for_date(date, df, regime_col=regime_col)
    except Exception:  # pylint: disable=broad-except
        return None


def load_regime_series(regime_series_path: Union[Path, str]) -> Optional[pd.DataFrame]:
    """
    market_regime_series.csv'yi yükler. Eksik/boş dosyada None.
    Ortak regime lookup için tek yükleme ile birden fazla tarih sorgulanabilir.
    """
    path = Path(regime_series_path)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_csv(path)
    except Exception:  # pylint: disable=broad-except
        return None


def _trend_to_label(trend_value: Optional[str]) -> Optional[str]:
    """trend_regime değerini bullish/neutral/bearish etiketine çevirir."""
    if trend_value is None:
        return None
    v = str(trend_value).strip().lower()
    if v == TREND_UP:
        return REGIME_LABEL_BULLISH
    if v == TREND_DOWN:
        return REGIME_LABEL_BEARISH
    if v == TREND_RANGE:
        return REGIME_LABEL_NEUTRAL
    return None


def get_regime_label_for_date(
    date: Union[str, pd.Timestamp],
    regime_series_path: Optional[Union[Path, str]] = None,
    regime_df: Optional[pd.DataFrame] = None,
    date_col: str = "date",
) -> Optional[str]:
    """
    Verilen tarih için rejim etiketini döndürür: bullish, neutral veya bearish.
    trend_regime kolonunu kullanır (TREND_UP->bullish, TREND_DOWN->bearish, TREND_RANGE->neutral).
    regime_series_path veya regime_df verilmeli. Eksik tarihte None (makul fallback: çağıran taraf karar verir).
    """
    if regime_df is None and regime_series_path is not None:
        regime_df = load_regime_series(regime_series_path)
    if regime_df is None or regime_df.empty or "trend_regime" not in regime_df.columns:
        return None
    raw = get_regime_for_date(date, regime_df, regime_col="trend_regime", date_col=date_col)
    return _trend_to_label(raw)


def allow_signal_generation_for_date(
    regime_series_path: Union[Path, str],
    date: Union[str, pd.Timestamp],
    filter_mode: str,
) -> bool:
    """
    Belirli bir günde sinyal üretimine izin verilip verilmeyeceğini döndürür.
    filter_mode: "any" -> her zaman True; "bullish_only" -> sadece bullish; "neutral_and_bullish" -> bullish veya neutral.
    Eksik tarih veya rejim verisi (None): bullish_only / neutral_and_bullish için False, any için True.
    """
    mode = (filter_mode or "").strip().lower()
    if mode == REGIME_FILTER_ANY:
        return True
    if mode == REGIME_FILTER_BULLISH_ONLY:
        label = get_regime_label_for_date(date, regime_series_path=regime_series_path)
        return label == REGIME_LABEL_BULLISH
    if mode == REGIME_FILTER_NEUTRAL_AND_BULLISH:
        label = get_regime_label_for_date(date, regime_series_path=regime_series_path)
        return label in (REGIME_LABEL_BULLISH, REGIME_LABEL_NEUTRAL)
    return True


def filter_trades_by_regime(
    trades: List[Any],
    regime_series_path: Union[Path, str],
    filter_mode: str,
) -> List[Any]:
    """
    Trade listesini gün bazlı rejim filtresine göre filtreler.
    - any: liste olduğu gibi döner.
    - bullish_only: sadece entry_date rejimi bullish olan trade'ler.
    - neutral_and_bullish: entry_date rejimi bullish veya neutral olan trade'ler (bearish engellenir).
    CSV tek sefer yüklenir.
    """
    mode = (filter_mode or "").strip().lower()
    if mode == REGIME_FILTER_ANY:
        return trades
    if mode not in (REGIME_FILTER_BULLISH_ONLY, REGIME_FILTER_NEUTRAL_AND_BULLISH):
        return trades

    regime_df = load_regime_series(regime_series_path)
    if regime_df is None or regime_df.empty:
        path = Path(regime_series_path)
        raise RuntimeError(
            f"{mode} için market_regime_series.csv gerekli ama bulunamadı. "
            f"Dosya yolu: {path.absolute()}. "
            "Önce şu komutla üretin: python -m src.generate_regime_series"
        )

    if mode == REGIME_FILTER_BULLISH_ONLY:
        return [
            t for t in trades
            if get_regime_label_for_date(t.entry_date, regime_df=regime_df, date_col="date") == REGIME_LABEL_BULLISH
        ]
    # neutral_and_bullish: bearish olmayan günlerde trade serbest
    return [
        t for t in trades
        if get_regime_label_for_date(t.entry_date, regime_df=regime_df, date_col="date") in (
            REGIME_LABEL_BULLISH,
            REGIME_LABEL_NEUTRAL,
        )
    ]
