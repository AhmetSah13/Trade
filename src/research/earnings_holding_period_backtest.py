# -*- coding: utf-8 -*-
"""
Earnings edge için holding süresi karşılaştırma backtesti (bağımsız).

Çalıştır:
    python src/research/earnings_holding_period_backtest.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

KOK = Path(__file__).resolve().parent.parent.parent
TICKER_DOSYA = KOK / "data" / "tickers_nasdaq100.txt"
CIKTI = KOK / "outputs" / "research" / "earnings_holding_results.json"

BASLANGIC = pd.Timestamp("2020-01-01")
BITIS = pd.Timestamp("2024-12-31")
INDIRME_BITIS = "2025-02-15"
MALIYET_PCT = 0.2

# Giriş T+1 open; çıkış T+(1+hold) close
HOLDLAR = {
    "hold_1d_T2_close": 1,   # T+2 close
    "hold_2d_T3_close": 2,   # T+3 close
    "hold_3d_T4_close": 3,   # T+4 close
    "hold_5d_T6_close": 5,   # T+6 close (baseline)
    "hold_10d_T11_close": 10,  # T+11 close
}
UZUN_HOLDLAR = {
    "hold_15d_T16_close": 15,  # T+16 close
    "hold_20d_T21_close": 20,  # T+21 close
}


def surpriz_yuzde(ham: Any) -> Optional[float]:
    if ham is None:
        return None
    try:
        v = float(ham)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    if -1.0 <= v <= 1.0 and v != 0.0:
        return v * 100.0
    return v


def surpriz_sutunu(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        if "surprise" in str(c).lower().replace(" ", ""):
            return c
    return None


def eps_sutunlari(df: pd.DataFrame) -> tuple[Optional[str], Optional[str]]:
    tah = rap = None
    for c in df.columns:
        s = str(c).lower()
        if "estimate" in s and "eps" in s:
            tah = c
        if "reported" in s and "eps" in s:
            rap = c
    return tah, rap


def kazanc_satirlari(ticker: str) -> pd.DataFrame:
    t = yf.Ticker(ticker)
    try:
        d = t.get_earnings_dates(limit=100)
    except Exception:
        d = None
    if d is not None and not d.empty:
        return d
    try:
        fn = getattr(t, "_get_earnings_dates_using_screener", None)
        if callable(fn):
            d = fn(limit=100)
    except Exception:
        d = None
    return d if d is not None else pd.DataFrame()


def fiyat_cek(ticker: str) -> Optional[pd.DataFrame]:
    try:
        df = yf.download(
            ticker,
            start=str(BASLANGIC.date()),
            end=INDIRME_BITIS,
            progress=False,
            auto_adjust=True,
            threads=False,
        )
    except Exception:
        return None
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(1, axis=1) if df.columns.nlevels > 1 else df
    df = df.rename(columns=str.title)
    if "Open" not in df.columns or "Close" not in df.columns:
        return None
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df.sort_index()


def t_testi(getiriler_pct: List[float]) -> Dict[str, Any]:
    n = len(getiriler_pct)
    if n < 2:
        return {"t_istat": None, "p_value": None}
    a = np.array(getiriler_pct, dtype=float) / 100.0
    s = float(np.std(a, ddof=1))
    if s < 1e-12:
        return {"t_istat": None, "p_value": None}
    t = float(np.mean(a) / (s / math.sqrt(n)))
    p = float(math.erfc(abs(t) / math.sqrt(2.0)))
    return {"t_istat": t, "p_value": p}


def sharpe_trade(getiriler_pct: List[float]) -> Optional[float]:
    if len(getiriler_pct) < 2:
        return None
    a = np.array(getiriler_pct, dtype=float) / 100.0
    s = float(np.std(a, ddof=1))
    if s < 1e-12:
        return None
    return float(np.mean(a) / s)


def ozet_hesapla(getiriler_pct: List[float]) -> Dict[str, Any]:
    n = len(getiriler_pct)
    if n == 0:
        return {
            "trade_sayisi": 0,
            "win_rate_pct": None,
            "ortalama_getiri_pct": None,
            "sharpe_trade_bazli": None,
            "p_value": None,
            "maliyetli_win_rate_pct": None,
            "maliyetli_ortalama_getiri_pct": None,
            "maliyetli_sharpe_trade_bazli": None,
        }
    maliyetli = [x - MALIYET_PCT for x in getiriler_pct]
    tt = t_testi(getiriler_pct)
    return {
        "trade_sayisi": n,
        "win_rate_pct": float(100.0 * sum(1 for x in getiriler_pct if x > 0) / n),
        "ortalama_getiri_pct": float(np.mean(getiriler_pct)),
        "sharpe_trade_bazli": sharpe_trade(getiriler_pct),
        "p_value": tt["p_value"],
        "maliyetli_win_rate_pct": float(100.0 * sum(1 for x in maliyetli if x > 0) / n),
        "maliyetli_ortalama_getiri_pct": float(np.mean(maliyetli)),
        "maliyetli_sharpe_trade_bazli": sharpe_trade(maliyetli),
    }


def satir_yaz(ad: str, o: Dict[str, Any]) -> str:
    def f(v: Any, d: int = 4) -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.{d}f}"
        return str(v)

    return (
        f"{ad:<22} | {f(o['trade_sayisi'],0):>5} | {f(o['win_rate_pct'],2):>8} | "
        f"{f(o['ortalama_getiri_pct'],4):>10} | {f(o['sharpe_trade_bazli'],4):>8} | "
        f"{f(o['p_value'],6):>10} | {f(o['maliyetli_win_rate_pct'],2):>9} | "
        f"{f(o['maliyetli_ortalama_getiri_pct'],4):>13} | {f(o['maliyetli_sharpe_trade_bazli'],4):>12}"
    )


def wf_test_metrik(satlar: List[Dict[str, Any]]) -> Dict[str, Any]:
    getiriler = [float(x["getiri_yuzde"]) for x in satlar]
    n = len(getiriler)
    return {
        "trade_sayisi": n,
        "win_rate_pct": float(100.0 * sum(1 for v in getiriler if v > 0) / n) if n else None,
        "ortalama_getiri_pct": float(np.mean(getiriler)) if n else None,
        "p_value": t_testi(getiriler)["p_value"] if n else None,
    }


def walk_forward_10g(tum_islemler: List[Dict[str, Any]]) -> Dict[str, Any]:
    pencereler = [
        ("wf_2020_2021_train_2022_test", (2020, 2021), 2022),
        ("wf_2021_2022_train_2023_test", (2021, 2022), 2023),
        ("wf_2022_2023_train_2024_test", (2022, 2023), 2024),
    ]
    on_gun = [x for x in tum_islemler if x.get("holding") == "hold_10d_T11_close"]
    out: Dict[str, Any] = {}
    for ad, train, test in pencereler:
        test_sat = []
        for x in on_gun:
            try:
                y = int(pd.Timestamp(x["earnings_tarihi"]).year)
            except Exception:
                continue
            if y == test:
                test_sat.append(x)
        out[ad] = {
            "train_yillari": list(train),
            "test_yili": test,
            "test_sonuclari": wf_test_metrik(test_sat),
        }
    return out


def rejim_filtreli_20g(tum_islemler: List[Dict[str, Any]]) -> Dict[str, Any]:
    """20g işlemleri için SPY/VIX rejim filtreleri ve kombine WF testi."""
    hedef = [x for x in tum_islemler if x.get("holding") == "hold_20d_T21_close"]

    spy = fiyat_cek("SPY")
    vix = fiyat_cek("^VIX")
    if spy is None or spy.empty or vix is None or vix.empty:
        return {
            "hata": "SPY veya VIX verisi alinamadi",
            "spy_sma200": {"trade_sayisi": 0, "win_rate_pct": None, "ortalama_getiri_pct": None, "p_value": None},
            "vix_alt_25": {"trade_sayisi": 0, "win_rate_pct": None, "ortalama_getiri_pct": None, "p_value": None},
            "kombine_spy_ve_vix": {"trade_sayisi": 0, "win_rate_pct": None, "ortalama_getiri_pct": None, "p_value": None},
            "walk_forward_kombine_20g": {},
        }

    spy = spy.copy()
    spy["sma200"] = spy["Close"].rolling(200, min_periods=200).mean()
    spy_ok = set(spy.index[(spy["Close"] > spy["sma200"]).fillna(False)])
    vix_ok = set(vix.index[(vix["Close"] < 25.0).fillna(False)])

    spy_f = []
    vix_f = []
    komb = []
    for x in hedef:
        try:
            d = pd.Timestamp(x["earnings_tarihi"]).normalize()
        except Exception:
            continue
        s_ok = d in spy_ok
        v_ok = d in vix_ok
        if s_ok:
            spy_f.append(x)
        if v_ok:
            vix_f.append(x)
        if s_ok and v_ok:
            komb.append(x)

    wf_pencereler = [
        ("wf_2020_2021_train_2022_test", (2020, 2021), 2022),
        ("wf_2021_2022_train_2023_test", (2021, 2022), 2023),
        ("wf_2022_2023_train_2024_test", (2022, 2023), 2024),
    ]
    wf_out: Dict[str, Any] = {}
    for ad, train, test in wf_pencereler:
        test_sat = []
        for x in komb:
            try:
                y = int(pd.Timestamp(x["earnings_tarihi"]).year)
            except Exception:
                continue
            if y == test:
                test_sat.append(x)
        wf_out[ad] = {
            "train_yillari": list(train),
            "test_yili": test,
            "test_sonuclari": wf_test_metrik(test_sat),
        }

    return {
        "spy_sma200": wf_test_metrik(spy_f),
        "vix_alt_25": wf_test_metrik(vix_f),
        "kombine_spy_ve_vix": wf_test_metrik(komb),
        "walk_forward_kombine_20g": wf_out,
    }


def _sektor_haritasi() -> Dict[str, str]:
    """data/ticker_categories.csv varsa ticker->sector map okur."""
    yol = KOK / "data" / "ticker_categories.csv"
    if not yol.exists():
        return {}
    try:
        df = pd.read_csv(yol)
    except Exception:
        return {}
    if df.empty:
        return {}
    kol = {str(c).lower(): c for c in df.columns}
    tk_col = kol.get("ticker") or kol.get("symbol")
    sc_col = kol.get("sector") or kol.get("category")
    if not tk_col or not sc_col:
        return {}
    out: Dict[str, str] = {}
    for _, r in df.iterrows():
        try:
            out[str(r[tk_col]).strip().upper()] = str(r[sc_col]).strip()
        except Exception:
            continue
    return out


def teshis_2022(
    tum_islemler: List[Dict[str, Any]],
    rej20: Dict[str, Any],
) -> Dict[str, Any]:
    """2022 WF başarısızlığını teşhis eder."""
    hedef = [x for x in tum_islemler if x.get("holding") == "hold_20d_T21_close"]

    spy = fiyat_cek("SPY")
    vix = fiyat_cek("^VIX")
    if spy is None or spy.empty or vix is None or vix.empty:
        return {"hata": "SPY veya VIX verisi alinamadi"}
    spy = spy.copy()
    spy["sma200"] = spy["Close"].rolling(200, min_periods=200).mean()
    spy_ok = set(spy.index[(spy["Close"] > spy["sma200"]).fillna(False)])
    vix_ok_25 = set(vix.index[(vix["Close"] < 25.0).fillna(False)])
    vix_ok_20 = set(vix.index[(vix["Close"] < 20.0).fillna(False)])

    sec_map = _sektor_haritasi()

    comb_2022: List[Dict[str, Any]] = []
    filtresiz_2022: List[Dict[str, Any]] = []
    vix20_2022: List[Dict[str, Any]] = []
    for x in hedef:
        try:
            d = pd.Timestamp(x["earnings_tarihi"]).normalize()
            y = int(d.year)
        except Exception:
            continue
        if y != 2022:
            continue
        filtresiz_2022.append(x)
        s_ok = d in spy_ok
        v25 = d in vix_ok_25
        v20 = d in vix_ok_20
        if s_ok and v25:
            comb_2022.append(x)
        if s_ok and v20:
            vix20_2022.append(x)

    # 11 trade detay listesi
    detaylar: List[Dict[str, Any]] = []
    for x in comb_2022:
        d = pd.Timestamp(x["earnings_tarihi"]).normalize()
        spy_v = float(spy.loc[d, "Close"]) if d in spy.index else None
        vix_v = float(vix.loc[d, "Close"]) if d in vix.index else None
        detaylar.append(
            {
                "ticker": x.get("ticker"),
                "earnings_date": x.get("earnings_tarihi"),
                "surprise": float(x.get("surpriz_yuzde", 0.0)),
                "mom20_pct": float(x.get("momentum20_pre_pct", 0.0)),
                "entry_price": float(x.get("entry_price", float("nan"))) if "entry_price" in x else None,
                "exit_price": float(x.get("exit_price", float("nan"))) if "exit_price" in x else None,
                "return_pct": float(x.get("getiri_yuzde", 0.0)),
                "SPY_degeri": spy_v,
                "VIX_degeri": vix_v,
                "sektor": sec_map.get(str(x.get("ticker", "")).upper()),
            }
        )

    # entry/exit fiyatı yoksa mevcut tarihlerden tamamla
    for d in detaylar:
        if d["entry_price"] is None or d["exit_price"] is None:
            tk = str(d["ticker"]).upper()
            df = fiyat_cek(tk)
            if df is None or df.empty:
                continue
            try:
                eg = pd.Timestamp(d["earnings_date"]).normalize()
                ix_arr = np.where(df.index == eg)[0]
                if len(ix_arr) == 0:
                    continue
                ix = int(ix_arr[0])
                gi = ix + 1
                ci = ix + 21
                if ci < len(df):
                    d["entry_price"] = float(df["Open"].iloc[gi])
                    d["exit_price"] = float(df["Close"].iloc[ci])
            except Exception:
                continue

    # Ortak özellik özetleri
    sektor_sayim: Dict[str, int] = {}
    ay_sayim: Dict[str, int] = {}
    vix_yakin = 0
    surprise_vals: List[float] = []
    for d in detaylar:
        sec = d.get("sektor") or "bilinmiyor"
        sektor_sayim[sec] = sektor_sayim.get(sec, 0) + 1
        ay = str(pd.Timestamp(d["earnings_date"]).strftime("%Y-%m"))
        ay_sayim[ay] = ay_sayim.get(ay, 0) + 1
        vv = d.get("VIX_degeri")
        if isinstance(vv, (float, int)) and 23.0 <= float(vv) < 25.0:
            vix_yakin += 1
        surprise_vals.append(float(d.get("surprise", 0.0)))

    filtresiz_rets = [float(x["getiri_yuzde"]) for x in filtresiz_2022]
    vix20_rets = [float(x["getiri_yuzde"]) for x in vix20_2022]

    return {
        "kombine_2022_trade_listesi": detaylar,
        "ortak_ozellikler": {
            "sektor_dagilimi": sektor_sayim,
            "tarih_kumesi_aylik": ay_sayim,
            "vix_23_24_yakin_trade_sayisi": vix_yakin,
            "surprise_ortalama": float(np.mean(surprise_vals)) if surprise_vals else None,
            "surprise_medyan": float(np.median(surprise_vals)) if surprise_vals else None,
            "surprise_min": float(np.min(surprise_vals)) if surprise_vals else None,
            "surprise_max": float(np.max(surprise_vals)) if surprise_vals else None,
        },
        "filtresiz_2022": {
            "trade_sayisi": len(filtresiz_2022),
            "ortalama_getiri_pct": float(np.mean(filtresiz_rets)) if filtresiz_rets else None,
        },
        "vix_esik_20_2022": {
            "trade_sayisi": len(vix20_2022),
            "ortalama_getiri_pct": float(np.mean(vix20_rets)) if vix20_rets else None,
        },
    }


def rejim_optimizasyon_20g(tum_islemler: List[Dict[str, Any]]) -> Dict[str, Any]:
    """20g işlemlerde farklı rejim kombinasyonlarını 2022/2023/2024 için tarar."""
    hedef = [x for x in tum_islemler if x.get("holding") == "hold_20d_T21_close"]
    spy = fiyat_cek("SPY")
    vix = fiyat_cek("^VIX")
    if spy is None or spy.empty or vix is None or vix.empty:
        return {"hata": "SPY veya VIX verisi alinamadi", "kombinasyonlar": {}}

    spy = spy.copy()
    spy["sma50"] = spy["Close"].rolling(50, min_periods=50).mean()
    spy["sma200"] = spy["Close"].rolling(200, min_periods=200).mean()
    spy["ret20"] = spy["Close"] / spy["Close"].shift(20) - 1.0

    def _yila_ozet(satlar: List[Dict[str, Any]], yil: int) -> Dict[str, Any]:
        g = [float(x["getiri_yuzde"]) for x in satlar if pd.Timestamp(x["earnings_tarihi"]).year == yil]
        return {
            "trade_sayisi": len(g),
            "ortalama_getiri_pct": float(np.mean(g)) if g else None,
        }

    def _sec(kural) -> Dict[str, Any]:
        sec = []
        for x in hedef:
            try:
                d = pd.Timestamp(x["earnings_tarihi"]).normalize()
            except Exception:
                continue
            if d not in spy.index or d not in vix.index:
                continue
            if bool(kural(d)):
                sec.append(x)
        y22 = _yila_ozet(sec, 2022)
        y23 = _yila_ozet(sec, 2023)
        y24 = _yila_ozet(sec, 2024)
        avg_23_24 = []
        for y in (y23, y24):
            if y["ortalama_getiri_pct"] is not None:
                avg_23_24.append(float(y["ortalama_getiri_pct"]))
        hedef_ok = (
            y22["trade_sayisi"] < 10
            and y23["trade_sayisi"] > 20
            and y24["trade_sayisi"] > 20
            and (len(avg_23_24) == 2 and np.mean(avg_23_24) > 0)
        )
        return {
            "2022_test": y22,
            "2023_test": y23,
            "2024_test": y24,
            "hedef_kriter_karsilandi_mi": bool(hedef_ok),
        }

    komb = {
        "spy_sma200_ve_vix20": _sec(
            lambda d: (spy.loc[d, "Close"] > spy.loc[d, "sma200"]) and (vix.loc[d, "Close"] < 20.0)
        ),
        "spy_sma50_ve_sma200": _sec(
            lambda d: (spy.loc[d, "Close"] > spy.loc[d, "sma50"]) and (spy.loc[d, "Close"] > spy.loc[d, "sma200"])
        ),
        "spy_ret20_pozitif_ve_vix25": _sec(
            lambda d: (spy.loc[d, "ret20"] > 0.0) and (vix.loc[d, "Close"] < 25.0)
        ),
        "spy_sma200_ve_ret20_gt_eksi3": _sec(
            lambda d: (spy.loc[d, "Close"] > spy.loc[d, "sma200"]) and (spy.loc[d, "ret20"] > -0.03)
        ),
        "sadece_vix20": _sec(lambda d: vix.loc[d, "Close"] < 20.0),
    }

    return {
        "hedef_kriterleri": {
            "2022_trade_lt_10": True,
            "2023_trade_gt_20": True,
            "2024_trade_gt_20": True,
            "2023_2024_avg_return_pozitif": True,
        },
        "kombinasyonlar": komb,
    }


def fiyat_cek_aralik(ticker: str, baslangic: pd.Timestamp, bitis: pd.Timestamp) -> Optional[pd.DataFrame]:
    """Verilen tarih aralığı için fiyat çeker."""
    bitis_tampon = (pd.Timestamp(bitis) + pd.Timedelta(days=45)).date()
    try:
        df = yf.download(
            ticker,
            start=str(pd.Timestamp(baslangic).date()),
            end=str(bitis_tampon),
            progress=False,
            auto_adjust=True,
            threads=False,
        )
    except Exception:
        return None
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df = df.droplevel(1, axis=1) if df.columns.nlevels > 1 else df
    df = df.rename(columns=str.title)
    if "Open" not in df.columns or "Close" not in df.columns:
        return None
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df.sort_index()


def islemleri_uret_aralik(
    baslangic: pd.Timestamp,
    bitis: pd.Timestamp,
    holding_gun: int = 20,
) -> List[Dict[str, Any]]:
    """
    Sabit strateji için işlem listesi üretir:
    surprise>5, -10%<mom20<=0, giriş T+1 open, çıkış T+(1+holding) close.
    """
    if not TICKER_DOSYA.exists():
        return []
    tickerlar = [x.strip().upper() for x in TICKER_DOSYA.read_text(encoding="utf-8").splitlines() if x.strip()]
    tum: List[Dict[str, Any]] = []
    for i, tk in enumerate(tickerlar):
        try:
            fiyat = fiyat_cek_aralik(tk, baslangic - pd.Timedelta(days=45), bitis)
            if fiyat is None or len(fiyat) < 50:
                continue
            fiyat["mom20_pre"] = fiyat["Close"].shift(1) / fiyat["Close"].shift(20) - 1.0
            edf = kazanc_satirlari(tk)
            if edf is None or edf.empty:
                continue
            sur_col = surpriz_sutunu(edf)
            tah_col, rap_col = eps_sutunlari(edf)
            for ktime, row in edf.iterrows():
                try:
                    kd = pd.Timestamp(ktime).tz_localize(None).normalize()
                except Exception:
                    continue
                if kd < pd.Timestamp(baslangic) or kd > pd.Timestamp(bitis):
                    continue

                ham = row.get(sur_col) if sur_col else None
                if ham is None or (isinstance(ham, float) and math.isnan(ham)):
                    if tah_col and rap_col:
                        try:
                            tah = float(row[tah_col])
                            rap = float(row[rap_col])
                            if math.isfinite(tah) and math.isfinite(rap) and abs(tah) > 1e-12:
                                ham = (rap - tah) / abs(tah)
                        except Exception:
                            ham = None
                sur = surpriz_yuzde(ham)
                if sur is None or sur <= 5.0:
                    continue

                ix_arr = np.where(fiyat.index == kd)[0]
                if len(ix_arr) == 0:
                    continue
                ix = int(ix_arr[0])
                if ix < 20:
                    continue
                mom_pct = float(fiyat["mom20_pre"].iloc[ix]) * 100.0
                if not (-10.0 < mom_pct <= 0.0):
                    continue

                gi = ix + 1
                ci = ix + 1 + int(holding_gun)
                if ci >= len(fiyat):
                    continue
                op = float(fiyat["Open"].iloc[gi])
                cp = float(fiyat["Close"].iloc[ci])
                if not (math.isfinite(op) and math.isfinite(cp)) or op <= 0:
                    continue
                ret = (cp / op - 1.0) * 100.0
                tum.append(
                    {
                        "ticker": tk,
                        "earnings_tarihi": str(kd.date()),
                        "surpriz_yuzde": float(sur),
                        "momentum20_pre_pct": float(mom_pct),
                        "entry_price": float(op),
                        "exit_price": float(cp),
                        "getiri_yuzde": float(ret),
                    }
                )
        except Exception:
            continue
        if i % 10 == 9:
            time.sleep(0.2)
    return tum


def _ozet_from_satirlar(satlar: List[Dict[str, Any]]) -> Dict[str, Any]:
    g = [float(x["getiri_yuzde"]) for x in satlar]
    n = len(g)
    return {
        "trade_sayisi": n,
        "win_rate_pct": float(100.0 * sum(1 for v in g if v > 0) / n) if n else None,
        "ortalama_getiri_pct": float(np.mean(g)) if n else None,
        "p_value": t_testi(g)["p_value"] if n else None,
    }


def analiz_2019_2020_ve_tam_donem() -> Dict[str, Any]:
    """2019-2020 detay + 2019-2024 tam dönem (VIX<20) özetini üretir."""
    islem_19_20 = islemleri_uret_aralik(pd.Timestamp("2019-01-01"), pd.Timestamp("2020-12-31"), 20)
    vix = fiyat_cek_aralik("^VIX", pd.Timestamp("2018-12-01"), pd.Timestamp("2024-12-31"))
    if vix is None or vix.empty:
        return {"test_2019_2020": {"hata": "VIX verisi alınamadı"}, "tam_donem_ozet_2019_2024": {"hata": "VIX verisi alınamadı"}}
    vix20 = set(vix.index[(vix["Close"] < 20.0).fillna(False)])

    f19_20 = []
    for x in islem_19_20:
        d = pd.Timestamp(x["earnings_tarihi"]).normalize()
        if d in vix20:
            f19_20.append(x)

    y2019 = [x for x in f19_20 if pd.Timestamp(x["earnings_tarihi"]).year == 2019]
    y2020 = [x for x in f19_20 if pd.Timestamp(x["earnings_tarihi"]).year == 2020]
    y2020_h1 = [x for x in y2020 if pd.Timestamp(x["earnings_tarihi"]).month <= 6]
    y2020_h2 = [x for x in y2020 if pd.Timestamp(x["earnings_tarihi"]).month >= 7]

    mart_filt = [x for x in f19_20 if pd.Timestamp(x["earnings_tarihi"]).year == 2020 and pd.Timestamp(x["earnings_tarihi"]).month == 3]
    mart_filtsiz = [x for x in islem_19_20 if pd.Timestamp(x["earnings_tarihi"]).year == 2020 and pd.Timestamp(x["earnings_tarihi"]).month == 3]

    islem_19_24 = islemleri_uret_aralik(pd.Timestamp("2019-01-01"), pd.Timestamp("2024-12-31"), 20)
    f19_24 = []
    for x in islem_19_24:
        d = pd.Timestamp(x["earnings_tarihi"]).normalize()
        if d in vix20:
            f19_24.append(x)

    test_2019_2020 = {
        "yil_bazli": {
            "2019": _ozet_from_satirlar(y2019),
            "2020": _ozet_from_satirlar(y2020),
            "2020_H1": _ozet_from_satirlar(y2020_h1),
            "2020_H2": _ozet_from_satirlar(y2020_h2),
        },
        "covid_mart_2020": {
            "vix20_filtreli_mart_2020_trade_sayisi": len(mart_filt),
            "filtresiz_mart_2020": {
                "trade_sayisi": len(mart_filtsiz),
                "ortalama_getiri_pct": float(np.mean([float(x["getiri_yuzde"]) for x in mart_filtsiz])) if mart_filtsiz else None,
            },
        },
    }
    tam_donem = _ozet_from_satirlar(f19_24)
    return {"test_2019_2020": test_2019_2020, "tam_donem_ozet_2019_2024": tam_donem}


def ana() -> None:
    if not TICKER_DOSYA.exists():
        print(f"Ticker dosyası bulunamadı: {TICKER_DOSYA}", file=sys.stderr)
        sys.exit(1)

    tickerlar = [x.strip().upper() for x in TICKER_DOSYA.read_text(encoding="utf-8").splitlines() if x.strip()]
    getiriler_map: Dict[str, List[float]] = {k: [] for k in HOLDLAR.keys()}
    uzun_getiriler_map: Dict[str, List[float]] = {k: [] for k in UZUN_HOLDLAR.keys()}
    tum_islemler: List[Dict[str, Any]] = []

    for i, tk in enumerate(tickerlar):
        try:
            fiyat = fiyat_cek(tk)
            if fiyat is None or len(fiyat) < 50:
                continue
            fiyat["mom20_pre"] = fiyat["Close"].shift(1) / fiyat["Close"].shift(20) - 1.0

            edf = kazanc_satirlari(tk)
            if edf is None or edf.empty:
                continue
            sur_col = surpriz_sutunu(edf)
            tah_col, rap_col = eps_sutunlari(edf)

            for ktime, row in edf.iterrows():
                try:
                    kd = pd.Timestamp(ktime).tz_localize(None).normalize()
                except Exception:
                    continue
                if kd < BASLANGIC or kd > BITIS:
                    continue

                ham = row.get(sur_col) if sur_col else None
                if ham is None or (isinstance(ham, float) and math.isnan(ham)):
                    if tah_col and rap_col:
                        try:
                            tah = float(row[tah_col])
                            rap = float(row[rap_col])
                            if math.isfinite(tah) and math.isfinite(rap) and abs(tah) > 1e-12:
                                ham = (rap - tah) / abs(tah)
                        except Exception:
                            ham = None

                sur = surpriz_yuzde(ham)
                if sur is None:
                    continue

                ix_arr = np.where(fiyat.index == kd)[0]
                if len(ix_arr) == 0:
                    continue
                ix = int(ix_arr[0])
                if ix < 20:
                    continue
                mom_pct = float(fiyat["mom20_pre"].iloc[ix]) * 100.0

                # Sabit filtre: surprise > 5 ve -10 < mom20 <= 0
                if not (sur > 5.0 and -10.0 < mom_pct <= 0.0):
                    continue

                giris_ix = ix + 1
                if giris_ix >= len(fiyat):
                    continue
                op = float(fiyat["Open"].iloc[giris_ix])
                if not math.isfinite(op) or op <= 0:
                    continue

                for hold_ad, hold_gun in HOLDLAR.items():
                    cikis_ix = ix + 1 + hold_gun
                    if cikis_ix >= len(fiyat):
                        continue
                    cp = float(fiyat["Close"].iloc[cikis_ix])
                    if not math.isfinite(cp):
                        continue
                    ret = (cp / op - 1.0) * 100.0
                    getiriler_map[hold_ad].append(ret)
                    tum_islemler.append(
                        {
                            "ticker": tk,
                            "earnings_tarihi": str(kd.date()),
                            "surpriz_yuzde": float(sur),
                            "momentum20_pre_pct": float(mom_pct),
                            "holding": hold_ad,
                            "giris_tarihi": str(pd.Timestamp(fiyat.index[giris_ix]).date()),
                            "cikis_tarihi": str(pd.Timestamp(fiyat.index[cikis_ix]).date()),
                            "getiri_yuzde": float(ret),
                        }
                    )
                for hold_ad, hold_gun in UZUN_HOLDLAR.items():
                    cikis_ix = ix + 1 + hold_gun
                    if cikis_ix >= len(fiyat):
                        continue
                    cp = float(fiyat["Close"].iloc[cikis_ix])
                    if not math.isfinite(cp):
                        continue
                    ret = (cp / op - 1.0) * 100.0
                    uzun_getiriler_map[hold_ad].append(ret)
                    tum_islemler.append(
                        {
                            "ticker": tk,
                            "earnings_tarihi": str(kd.date()),
                            "surpriz_yuzde": float(sur),
                            "momentum20_pre_pct": float(mom_pct),
                            "holding": hold_ad,
                            "giris_tarihi": str(pd.Timestamp(fiyat.index[giris_ix]).date()),
                            "cikis_tarihi": str(pd.Timestamp(fiyat.index[cikis_ix]).date()),
                            "getiri_yuzde": float(ret),
                        }
                    )
        except Exception:
            continue

        if i % 10 == 9:
            time.sleep(0.25)

    sonuc_ozet: Dict[str, Any] = {}
    for ad in HOLDLAR.keys():
        sonuc_ozet[ad] = ozet_hesapla(getiriler_map[ad])
    uzun_ozet: Dict[str, Any] = {}
    for ad in UZUN_HOLDLAR.keys():
        uzun_ozet[ad] = ozet_hesapla(uzun_getiriler_map[ad])
    wf_10g = walk_forward_10g(tum_islemler)
    rej20 = rejim_filtreli_20g(tum_islemler)
    t22 = teshis_2022(tum_islemler, rej20)
    rej_opt = rejim_optimizasyon_20g(tum_islemler)
    ek_19_20 = analiz_2019_2020_ve_tam_donem()

    print(
        "Holding                | Trade | WinRate% | AvgRet%    | Sharpe   | p-value    | MaliyWin% | MaliyAvgRet% | MaliySharpe"
    )
    print("-" * 132)
    for ad in HOLDLAR.keys():
        print(satir_yaz(ad, sonuc_ozet[ad]))
    print("\nUzun holding (15g ve 20g)")
    print("-" * 132)
    for ad in UZUN_HOLDLAR.keys():
        print(satir_yaz(ad, uzun_ozet[ad]))

    print("\nWalk-forward 10g (test sonuçları)")
    print("Pencere                              | Trade | WinRate% | AvgRet%    | p-value")
    print("-" * 90)
    for ad in (
        "wf_2020_2021_train_2022_test",
        "wf_2021_2022_train_2023_test",
        "wf_2022_2023_train_2024_test",
    ):
        t = wf_10g[ad]["test_sonuclari"]
        win_s = "—" if t["win_rate_pct"] is None else f"{t['win_rate_pct']:.2f}"
        avg_s = "—" if t["ortalama_getiri_pct"] is None else f"{t['ortalama_getiri_pct']:.4f}"
        p_s = "—" if t["p_value"] is None else f"{t['p_value']:.6f}"
        print(f"{ad:<36} | {t['trade_sayisi']:>5} | {win_s:>8} | {avg_s:>10} | {p_s:>10}")

    print("\n2022 teşhis özeti")
    f0 = t22.get("filtresiz_2022", {})
    f1 = t22.get("vix_esik_20_2022", {})
    print(
        f"Filtresiz 2022: trade={f0.get('trade_sayisi')}, avg={f0.get('ortalama_getiri_pct')}"
    )
    print(
        f"VIX<20 2022: trade={f1.get('trade_sayisi')}, avg={f1.get('ortalama_getiri_pct')}"
    )

    print("\nRejim optimizasyon (20g)")
    print("Kombinasyon                          | 2022 N/Avg | 2023 N/Avg | 2024 N/Avg | Hedef")
    print("-" * 105)
    for ad, r in rej_opt.get("kombinasyonlar", {}).items():
        a22 = r["2022_test"]
        a23 = r["2023_test"]
        a24 = r["2024_test"]
        s22 = f"{a22['trade_sayisi']}/{('—' if a22['ortalama_getiri_pct'] is None else f'{a22['ortalama_getiri_pct']:.2f}')}"
        s23 = f"{a23['trade_sayisi']}/{('—' if a23['ortalama_getiri_pct'] is None else f'{a23['ortalama_getiri_pct']:.2f}')}"
        s24 = f"{a24['trade_sayisi']}/{('—' if a24['ortalama_getiri_pct'] is None else f'{a24['ortalama_getiri_pct']:.2f}')}"
        print(f"{ad:<36} | {s22:<12} | {s23:<12} | {s24:<12} | {r['hedef_kriter_karsilandi_mi']}")

    print("\n2019-2020 VIX<20 test özeti")
    yb = ek_19_20["test_2019_2020"]["yil_bazli"]
    for k in ("2019", "2020", "2020_H1", "2020_H2"):
        r = yb[k]
        print(
            f"{k}: trade={r['trade_sayisi']}, win={r['win_rate_pct']}, "
            f"avg={r['ortalama_getiri_pct']}, p={r['p_value']}"
        )
    cm = ek_19_20["test_2019_2020"]["covid_mart_2020"]
    print(
        f"Mart 2020 filtreli trade={cm['vix20_filtreli_mart_2020_trade_sayisi']} | "
        f"filtresiz trade={cm['filtresiz_mart_2020']['trade_sayisi']}, "
        f"avg={cm['filtresiz_mart_2020']['ortalama_getiri_pct']}"
    )
    td = ek_19_20["tam_donem_ozet_2019_2024"]
    print(
        f"Tam dönem 2019-2024 (VIX<20): trade={td['trade_sayisi']}, "
        f"avg={td['ortalama_getiri_pct']}, p={td['p_value']}"
    )

    print("\nRejim filtreli 20g")
    print("Filtre                | Trade | WinRate% | AvgRet%    | p-value")
    print("-" * 74)
    for ad, key in (
        ("SPY > SMA200", "spy_sma200"),
        ("VIX < 25", "vix_alt_25"),
        ("SPY>SMA200 ve VIX<25", "kombine_spy_ve_vix"),
    ):
        t = rej20[key]
        win_s = "—" if t["win_rate_pct"] is None else f"{t['win_rate_pct']:.2f}"
        avg_s = "—" if t["ortalama_getiri_pct"] is None else f"{t['ortalama_getiri_pct']:.4f}"
        p_s = "—" if t["p_value"] is None else f"{t['p_value']:.6f}"
        print(f"{ad:<20} | {t['trade_sayisi']:>5} | {win_s:>8} | {avg_s:>10} | {p_s:>10}")

    print("\nWalk-forward kombine filtre (20g)")
    print("Pencere                              | Trade | WinRate% | AvgRet%    | p-value")
    print("-" * 90)
    for ad in (
        "wf_2020_2021_train_2022_test",
        "wf_2021_2022_train_2023_test",
        "wf_2022_2023_train_2024_test",
    ):
        t = rej20["walk_forward_kombine_20g"][ad]["test_sonuclari"]
        win_s = "—" if t["win_rate_pct"] is None else f"{t['win_rate_pct']:.2f}"
        avg_s = "—" if t["ortalama_getiri_pct"] is None else f"{t['ortalama_getiri_pct']:.4f}"
        p_s = "—" if t["p_value"] is None else f"{t['p_value']:.6f}"
        print(f"{ad:<36} | {t['trade_sayisi']:>5} | {win_s:>8} | {avg_s:>10} | {p_s:>10}")

    payload = {
        "donem": {"baslangic": str(BASLANGIC.date()), "bitis": str(BITIS.date())},
        "filtre": "surprise > 5 ve -10% < mom20 <= 0",
        "giris": "T+1 open",
        "holding_sureleri": HOLDLAR,
        "uzun_holding_sureleri": UZUN_HOLDLAR,
        "maliyet_round_trip_pct": MALIYET_PCT,
        "ozet": sonuc_ozet,
        "walk_forward_10g": wf_10g,
        "uzun_holding": uzun_ozet,
        "rejim_filtreli_20g": rej20,
        "teşhis_2022": t22,
        "rejim_optimizasyon": rej_opt,
        "test_2019_2020": ek_19_20["test_2019_2020"],
        "tam_donem_ozet_2019_2024": ek_19_20["tam_donem_ozet_2019_2024"],
        "islemler": tum_islemler,
    }
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    CIKTI.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nJSON kaydedildi: {CIKTI}")


if __name__ == "__main__":
    ana()
