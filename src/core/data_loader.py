# -*- coding: utf-8 -*-
"""
Store'dan evren yükleme; araştırma indikatörleri ile zenginleştirme.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from config.paths import PROJECT_ROOT
from src.data_pipeline.market_data_store import (
    load_benchmark_tickers_from_store,
    load_universe_from_store,
    period_to_date_range,
)
from src.indicators import calculate_sma
from src.utils import read_tickers_file

from .indicators import enrich_research_dataframe
from .regime_filter import MarketRegimeFilter


def _endeks_rejim_cercevesi(
    sembol: str,
    period: str,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """
    Benchmark: kapanış, SMA200 (geriye uyumluluk), yapılandırılabilir rejim MA, isteğe bağlı eğim.
    """
    veri = load_benchmark_tickers_from_store([sembol], period)
    ham = veri.get(sembol.upper())
    if ham is None or (isinstance(ham, pd.DataFrame) and ham.empty):
        ham = veri.get(sembol)
    if ham is None or ham.empty or "Close" not in ham.columns:
        return pd.DataFrame()
    kapanis = ham["Close"]
    sma200 = calculate_sma(kapanis, 200)
    ma_p = int(cfg.get("market_regime_sma_period", 200))
    sma_reg = calculate_sma(kapanis, ma_p)
    tablo = pd.DataFrame(
        {
            "bench_Close": kapanis,
            "bench_SMA200": sma200,
            "bench_SMA_regime": sma_reg,
        }
    ).sort_index()
    egim_lb = int(cfg.get("market_regime_slope_lookback", 0) or 0)
    if egim_lb > 0:
        tablo["bench_regime_slope"] = sma_reg - sma_reg.shift(egim_lb)

    if bool(cfg.get("use_regime_filter", False)):
        gerekli = {"High", "Low", "Close"}.issubset(set(ham.columns))
        if gerekli:
            rejim_ek = MarketRegimeFilter.detect_regime(ham, cfg)
            for kol in rejim_ek.columns:
                tablo[kol] = rejim_ek[kol]
        else:
            tablo["trend_ok"] = False
            tablo["vol_ok"] = False
            tablo["regime_ok"] = False

    return tablo.sort_index()


def _kazanc_csv_tablosu(cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    data/earnings.csv (veya data.earnings_file): ticker, date, eps_actual, eps_estimate.
    earnings_surprise = (actual - estimate) / abs(estimate); gecersiz tahmin -> NaN.
    """
    data_cfg = cfg.get("data") or {}
    rel = str(data_cfg.get("earnings_file") or "data/earnings.csv").strip()
    yol = PROJECT_ROOT / rel if not Path(rel).is_absolute() else Path(rel)
    if not yol.exists():
        return pd.DataFrame(columns=["ticker", "date", "earnings_surprise"])
    ham = pd.read_csv(yol)
    if ham.empty:
        return pd.DataFrame(columns=["ticker", "date", "earnings_surprise"])
    kol_map = {str(c).strip().lower(): c for c in ham.columns}
    zorunlu = ("ticker", "date", "eps_actual", "eps_estimate")
    if any(z not in kol_map for z in zorunlu):
        return pd.DataFrame(columns=["ticker", "date", "earnings_surprise"])
    tab = pd.DataFrame(
        {
            "ticker": ham[kol_map["ticker"]],
            "date": ham[kol_map["date"]],
            "eps_actual": ham[kol_map["eps_actual"]],
            "eps_estimate": ham[kol_map["eps_estimate"]],
        }
    )
    tab["date"] = pd.to_datetime(tab["date"], errors="coerce")
    tab["ticker"] = tab["ticker"].astype(str).str.strip().str.upper()
    tahmin = pd.to_numeric(tab["eps_estimate"], errors="coerce")
    gercek = pd.to_numeric(tab["eps_actual"], errors="coerce")
    pay = np.abs(tahmin)
    tab["earnings_surprise"] = np.where(
        np.isfinite(tahmin) & np.isfinite(gercek) & (pay > 1e-12),
        (gercek - tahmin) / pay,
        np.nan,
    )
    return tab[["ticker", "date", "earnings_surprise"]].dropna(subset=["date"])


def _kazanc_surprizini_ekle(
    df: pd.DataFrame,
    sembol: str,
    kazanc: pd.DataFrame,
) -> pd.DataFrame:
    """Sembol + takvim gunu ile birlestirir; eslesmeyen satirlar NaN."""
    d = df.copy()
    if kazanc.empty:
        d["earnings_surprise"] = np.nan
        return d
    ust = str(sembol).strip().upper()
    alt = kazanc.loc[kazanc["ticker"] == ust, ["date", "earnings_surprise"]].copy()
    if alt.empty:
        d["earnings_surprise"] = np.nan
        return d
    alt["date"] = pd.to_datetime(alt["date"], errors="coerce").dt.normalize()
    alt = alt.dropna(subset=["date"]).drop_duplicates(subset=["date"], keep="last")
    seri = alt.set_index("date")["earnings_surprise"]
    norm = pd.DatetimeIndex(d.index).normalize()
    d["earnings_surprise"] = seri.reindex(norm).values
    return d


def _tarih_indeksine_cevir(df: pd.DataFrame) -> pd.DataFrame:
    """Date kolonunu DatetimeIndex yapar (store çıktısı ile uyumlu)."""
    if df is None or df.empty:
        return df
    if "Date" in df.columns:
        d = df.copy()
        d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
        d = d.dropna(subset=["Date"])
        return d.set_index("Date").sort_index()
    return df


def load_universe_frames(cfg: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """
    cfg içinde 'data' alt sözlüğü beklenir:
      ticker_file: proje köküne göre yol (örn. data/tickers_nasdaq100.txt)
      universe: örn. nasdaq100
      period: örn. 2y, 5y
    Döner: {ticker: DataFrame} — index DatetimeIndex, araştırma kolonları dolu.
    """
    data_cfg = cfg.get("data") or {}
    rel = data_cfg.get("ticker_file") or "data/tickers_nasdaq100.txt"
    ticker_path = PROJECT_ROOT / rel if not Path(rel).is_absolute() else Path(rel)
    universe = str(data_cfg.get("universe") or "nasdaq100")
    period = str(data_cfg.get("period") or "2y")

    tickers = read_tickers_file(ticker_path)
    ust_sinir = data_cfg.get("max_tickers")
    if ust_sinir is not None:
        tickers = tickers[: int(ust_sinir)]

    start_date, end_date = period_to_date_range(period)
    raw = load_universe_from_store(universe, tickers, start_date=start_date, end_date=end_date)

    kazanc_tablosu = _kazanc_csv_tablosu(cfg)

    rejim_tablosu: pd.DataFrame | None = None
    if (
        cfg.get("use_market_regime_filter")
        or cfg.get("market_regime_benchmark")
        or cfg.get("use_regime_filter")
    ):
        bsym = str(cfg.get("market_regime_benchmark") or "SPY").strip().upper()
        rejim_tablosu = _endeks_rejim_cercevesi(bsym, period, cfg)

    out: Dict[str, pd.DataFrame] = {}
    for sym, df in raw.items():
        if df is None or df.empty:
            continue
        d = _tarih_indeksine_cevir(df.copy())
        if not isinstance(d.index, pd.DatetimeIndex):
            continue
        d = enrich_research_dataframe(d)
        d = _kazanc_surprizini_ekle(d, sym, kazanc_tablosu)
        if rejim_tablosu is not None and not rejim_tablosu.empty:
            d = d.join(rejim_tablosu, how="left")
            for kol in rejim_tablosu.columns:
                if kol in d.columns:
                    d[kol] = d[kol].ffill()
            for bb in ("trend_ok", "vol_ok", "regime_ok"):
                if bb in d.columns:
                    d[bb] = d[bb].fillna(False).astype(bool)
        out[sym] = d
    return out
