# -*- coding: utf-8 -*-
"""
Earnings + momentum kesisim backtest (bagimsiz script).

Calistirma:
    python src/research/earnings_momentum_backtest.py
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
CIKTI = KOK / "outputs" / "research" / "earnings_momentum_results.json"

BASLANGIC = pd.Timestamp("2020-01-01")
BITIS = pd.Timestamp("2024-12-31")
INDIRME_BITIS = "2025-01-15"  # T+6 icin tampon
MALIYET_PCT = 0.2  # round-trip


def surpriz_yuzde(ham: Any) -> Optional[float]:
    if ham is None:
        return None
    try:
        v = float(ham)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    # Bazi surumlerde 0.05=5%, bazilarinda 5=5%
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
    std = float(np.std(a, ddof=1))
    if std < 1e-12:
        return {"t_istat": None, "p_value": None}
    t = float(np.mean(a) / (std / math.sqrt(n)))
    p = float(math.erfc(abs(t) / math.sqrt(2.0)))  # normal yaklasim
    return {"t_istat": t, "p_value": p}


def sharpe_trade(getiriler_pct: List[float]) -> Optional[float]:
    if len(getiriler_pct) < 2:
        return None
    a = np.array(getiriler_pct, dtype=float) / 100.0
    s = float(np.std(a, ddof=1))
    if s < 1e-12:
        return None
    return float(np.mean(a) / s)


def grup_ozet(getiriler_pct: List[float]) -> Dict[str, Any]:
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


def satir_yaz(grup: str, o: Dict[str, Any]) -> str:
    def f(v: Any, d: int = 4) -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.{d}f}"
        return str(v)

    return (
        f"{grup:<20} | {f(o['trade_sayisi'],0):>5} | {f(o['win_rate_pct'],2):>8} | "
        f"{f(o['ortalama_getiri_pct'],4):>10} | {f(o['sharpe_trade_bazli'],4):>8} | "
        f"{f(o['p_value'],6):>10} | {f(o['maliyetli_win_rate_pct'],2):>9} | "
        f"{f(o['maliyetli_ortalama_getiri_pct'],4):>13} | {f(o['maliyetli_sharpe_trade_bazli'],4):>12}"
    )


def kontrol_derin_ozet(islemeler: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Kontrol grubu (mom<=0) icin alt kirilimlari hesaplar."""
    kontrol = [x for x in islemeler if str(x.get("grup")) == "kontrol"]

    def satirlar_ozet(satlar: List[Dict[str, Any]]) -> Dict[str, Any]:
        getiriler = [float(x["getiri_yuzde"]) for x in satlar]
        o = grup_ozet(getiriler)
        return {
            "trade_sayisi": o["trade_sayisi"],
            "win_rate_pct": o["win_rate_pct"],
            "ortalama_getiri_pct": o["ortalama_getiri_pct"],
            "p_value": o["p_value"],
            "maliyetli_sharpe": o["maliyetli_sharpe_trade_bazli"],
        }

    mom_hafif = [x for x in kontrol if -10.0 < float(x["momentum20_pre"]) * 100.0 <= 0.0]
    mom_orta = [x for x in kontrol if -25.0 < float(x["momentum20_pre"]) * 100.0 <= -10.0]
    mom_derin = [x for x in kontrol if float(x["momentum20_pre"]) * 100.0 <= -25.0]

    kucuk_neg = [x for x in kontrol if 0.0 < float(x["surpriz_yuzde"]) <= 5.0]
    buyuk_neg = [x for x in kontrol if float(x["surpriz_yuzde"]) > 5.0]

    yil_map: Dict[str, List[Dict[str, Any]]] = {str(y): [] for y in range(2020, 2025)}
    for x in kontrol:
        try:
            yil = str(pd.Timestamp(x["earnings_tarihi"]).year)
        except Exception:
            continue
        if yil in yil_map:
            yil_map[yil].append(x)

    yil_kirim: Dict[str, Any] = {}
    for y, satlar in yil_map.items():
        yil_kirim[y] = satirlar_ozet(satlar)

    return {
        "momentum_alt_gruplar": {
            "hafif_negatif_-10_0": satirlar_ozet(mom_hafif),
            "orta_negatif_-25_-10": satirlar_ozet(mom_orta),
            "derin_negatif_25_alti": satirlar_ozet(mom_derin),
        },
        "surpriz_x_negatif_momentum": {
            "kucuk_surpriz_0_5_negatif_mom": satirlar_ozet(kucuk_neg),
            "buyuk_surpriz_5_ustu_negatif_mom": satirlar_ozet(buyuk_neg),
        },
        "yil_bazli_kontrol": yil_kirim,
    }


def derin_satir_yaz(ad: str, o: Dict[str, Any]) -> str:
    def f(v: Any, d: int = 4) -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.{d}f}"
        return str(v)

    return (
        f"{ad:<36} | {f(o['trade_sayisi'],0):>5} | {f(o['win_rate_pct'],2):>8} | "
        f"{f(o['ortalama_getiri_pct'],4):>10} | {f(o['p_value'],6):>10} | {f(o['maliyetli_sharpe'],4):>12}"
    )


def hedef_kombinasyon_ozet(islemeler: List[Dict[str, Any]]) -> Dict[str, Any]:
    """surprise>5 ve -10%<mom20<=0 kesişimi."""
    secili: List[Dict[str, Any]] = []
    for x in islemeler:
        try:
            sur = float(x["surpriz_yuzde"])
            mom_pct = float(x["momentum20_pre"]) * 100.0
        except (TypeError, ValueError, KeyError):
            continue
        if sur > 5.0 and (-10.0 < mom_pct <= 0.0):
            secili.append(x)
    getiriler = [float(x["getiri_yuzde"]) for x in secili]
    o = grup_ozet(getiriler)
    return {
        "trade_sayisi": o["trade_sayisi"],
        "win_rate_pct": o["win_rate_pct"],
        "ortalama_getiri_pct": o["ortalama_getiri_pct"],
        "p_value": o["p_value"],
        "sharpe_trade_bazli": o["sharpe_trade_bazli"],
        "maliyetli_win_rate_pct": o["maliyetli_win_rate_pct"],
        "maliyetli_ortalama_getiri_pct": o["maliyetli_ortalama_getiri_pct"],
        "maliyetli_sharpe_trade_bazli": o["maliyetli_sharpe_trade_bazli"],
        "islemler": secili,
    }


def _wf_metrik(satlar: List[Dict[str, Any]]) -> Dict[str, Any]:
    getiriler = [float(x["getiri_yuzde"]) for x in satlar]
    n = len(getiriler)
    return {
        "trade_sayisi": n,
        "win_rate_pct": float(100.0 * sum(1 for v in getiriler if v > 0) / n) if n else None,
        "ortalama_getiri_pct": float(np.mean(getiriler)) if n else None,
        "p_value": t_testi(getiriler)["p_value"] if n else None,
    }


def walk_forward_ozet(secili_islemler: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Sabit filtre için train/test pencereleri; rapor sadece test metrikleri."""
    pencereler = [
        ("wf_2020_2021_train_2022_test", (2020, 2021), 2022),
        ("wf_2021_2022_train_2023_test", (2021, 2022), 2023),
        ("wf_2022_2023_train_2024_test", (2022, 2023), 2024),
    ]
    out: Dict[str, Any] = {}
    for ad, train_y, test_y in pencereler:
        test_sat = []
        for x in secili_islemler:
            try:
                y = int(pd.Timestamp(x["earnings_tarihi"]).year)
            except Exception:
                continue
            if y == test_y:
                test_sat.append(x)
        out[ad] = {
            "train_yillari": list(train_y),
            "test_yili": test_y,
            "test_sonuclari": _wf_metrik(test_sat),
        }
    return out


def rejim_filtreli_ozet(secili_islemler: List[Dict[str, Any]]) -> Dict[str, Any]:
    """SPY close > SMA200 (earnings tarihi) için filtreli metrikler."""
    spy = fiyat_cek("SPY")
    if spy is None or spy.empty:
        return {
            "filtre": "SPY close > SMA200",
            "trade_sayisi": 0,
            "win_rate_pct": None,
            "p_value": None,
            "not": "SPY verisi alinamadi",
        }
    spy = spy.copy()
    spy["sma200"] = spy["Close"].rolling(200, min_periods=200).mean()
    uygun_gunler = set(spy.index[(spy["Close"] > spy["sma200"]).fillna(False)])

    filt = []
    for x in secili_islemler:
        try:
            g = pd.Timestamp(x["earnings_tarihi"]).normalize()
        except Exception:
            continue
        if g in uygun_gunler:
            filt.append(x)
    m = _wf_metrik(filt)
    return {
        "filtre": "SPY close > SMA200",
        "trade_sayisi": m["trade_sayisi"],
        "win_rate_pct": m["win_rate_pct"],
        "ortalama_getiri_pct": m["ortalama_getiri_pct"],
        "p_value": m["p_value"],
    }


def ana() -> None:
    if not TICKER_DOSYA.exists():
        print(f"Ticker dosyasi bulunamadi: {TICKER_DOSYA}", file=sys.stderr)
        sys.exit(1)

    tickerlar = [x.strip().upper() for x in TICKER_DOSYA.read_text(encoding="utf-8").splitlines() if x.strip()]
    kesisim_getiriler: List[float] = []
    kontrol_getiriler: List[float] = []
    tum_islemler: List[Dict[str, Any]] = []

    for i, tk in enumerate(tickerlar):
        try:
            fiyat = fiyat_cek(tk)
            if fiyat is None or len(fiyat) < 40:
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

                sy = surpriz_yuzde(ham)
                if sy is None or sy <= 0:
                    continue

                ix_arr = np.where(fiyat.index == kd)[0]
                if len(ix_arr) == 0:
                    continue
                ix = int(ix_arr[0])
                if ix < 20:
                    continue
                giris_ix = ix + 1
                cikis_ix = ix + 6
                if cikis_ix >= len(fiyat):
                    continue

                mom = float(fiyat["mom20_pre"].iloc[ix])
                op = float(fiyat["Open"].iloc[giris_ix])
                cp = float(fiyat["Close"].iloc[cikis_ix])
                if not (math.isfinite(mom) and math.isfinite(op) and math.isfinite(cp)) or op <= 0:
                    continue
                ret = (cp / op - 1.0) * 100.0

                grup = "kesisim" if mom > 0 else "kontrol"
                if grup == "kesisim":
                    kesisim_getiriler.append(ret)
                else:
                    kontrol_getiriler.append(ret)

                tum_islemler.append(
                    {
                        "ticker": tk,
                        "earnings_tarihi": str(kd.date()),
                        "giris_tarihi": str(pd.Timestamp(fiyat.index[giris_ix]).date()),
                        "cikis_tarihi": str(pd.Timestamp(fiyat.index[cikis_ix]).date()),
                        "surpriz_yuzde": float(sy),
                        "momentum20_pre": float(mom),
                        "getiri_yuzde": float(ret),
                        "grup": grup,
                    }
                )
        except Exception:
            continue

        if i % 10 == 9:
            time.sleep(0.25)

    kesisim = grup_ozet(kesisim_getiriler)
    kontrol = grup_ozet(kontrol_getiriler)

    print(
        "Grup                 | Trade | WinRate% | AvgRet%    | Sharpe   | p-value    | MaliyWin% | MaliyAvgRet% | MaliySharpe"
    )
    print("-" * 130)
    print(satir_yaz("kesisim (surp>0,mom>0)", kesisim))
    print(satir_yaz("kontrol (surp>0,mom<=0)", kontrol))

    derin = kontrol_derin_ozet(tum_islemler)

    print("\nKontrol grubu - momentum alt gruplar")
    print("Alt grup                             | Trade | WinRate% | AvgRet%    | p-value    | MaliySharpe")
    print("-" * 100)
    for ad, o in derin["momentum_alt_gruplar"].items():
        print(derin_satir_yaz(ad, o))

    print("\nKontrol grubu - surpriz x negatif momentum")
    print("Kombinasyon                          | Trade | WinRate% | AvgRet%    | p-value    | MaliySharpe")
    print("-" * 100)
    for ad, o in derin["surpriz_x_negatif_momentum"].items():
        print(derin_satir_yaz(ad, o))

    print("\nKontrol grubu - yil bazli")
    print("Yil                                  | Trade | WinRate% | AvgRet%    | p-value    | MaliySharpe")
    print("-" * 100)
    for y in ("2020", "2021", "2022", "2023", "2024"):
        print(derin_satir_yaz(y, derin["yil_bazli_kontrol"][y]))

    hedef = hedef_kombinasyon_ozet(tum_islemler)
    wf = walk_forward_ozet(hedef["islemler"])
    rej = rejim_filtreli_ozet(hedef["islemler"])

    print("\nHedef kombinasyon (surprise>5 ve -10%<mom20<=0)")
    print("Grup                 | Trade | WinRate% | AvgRet%    | Sharpe   | p-value    | MaliyWin% | MaliyAvgRet% | MaliySharpe")
    print("-" * 130)
    print(
        satir_yaz(
            "hedef_kombinasyon",
            {
                "trade_sayisi": hedef["trade_sayisi"],
                "win_rate_pct": hedef["win_rate_pct"],
                "ortalama_getiri_pct": hedef["ortalama_getiri_pct"],
                "sharpe_trade_bazli": hedef["sharpe_trade_bazli"],
                "p_value": hedef["p_value"],
                "maliyetli_win_rate_pct": hedef["maliyetli_win_rate_pct"],
                "maliyetli_ortalama_getiri_pct": hedef["maliyetli_ortalama_getiri_pct"],
                "maliyetli_sharpe_trade_bazli": hedef["maliyetli_sharpe_trade_bazli"],
            },
        )
    )

    print("\nWalk-forward (hedef kombinasyon, test pencereleri)")
    print("Pencere                              | Trade | WinRate% | AvgRet%    | p-value")
    print("-" * 90)
    for ad in (
        "wf_2020_2021_train_2022_test",
        "wf_2021_2022_train_2023_test",
        "wf_2022_2023_train_2024_test",
    ):
        t = wf[ad]["test_sonuclari"]
        win_s = "—" if t["win_rate_pct"] is None else f"{t['win_rate_pct']:.2f}"
        avg_s = "—" if t["ortalama_getiri_pct"] is None else f"{t['ortalama_getiri_pct']:.4f}"
        p_s = "—" if t["p_value"] is None else f"{t['p_value']:.6f}"
        print(
            f"{ad:<36} | {t['trade_sayisi']:>5} | "
            f"{win_s:>8} | {avg_s:>10} | {p_s:>10}"
        )

    print("\nRejim filtreli (SPY > SMA200)")
    rej_win = "—" if rej["win_rate_pct"] is None else f"{rej['win_rate_pct']:.2f}"
    rej_avg = "—" if rej["ortalama_getiri_pct"] is None else f"{rej['ortalama_getiri_pct']:.4f}"
    rej_p = "—" if rej["p_value"] is None else f"{rej['p_value']:.6f}"
    print(
        f"Trade: {rej['trade_sayisi']}, WinRate%: {rej_win}, "
        f"AvgRet%: {rej_avg}, p-value: {rej_p}"
    )

    sonuc = {
        "donem": {"baslangic": str(BASLANGIC.date()), "bitis": str(BITIS.date())},
        "kurallar": {
            "kesisim": "EPS surprise > 0 ve pre-earnings momentum20 > 0",
            "kontrol": "EPS surprise > 0 ve pre-earnings momentum20 <= 0",
            "giris": "T+1 open",
            "cikis": "T+6 close",
            "maliyet_round_trip_pct": MALIYET_PCT,
        },
        "ozet": {"kesisim": kesisim, "kontrol": kontrol},
        "derinlestirilmis_kontrol": derin,
        "hedef_kombinasyon": {k: v for k, v in hedef.items() if k != "islemler"},
        "walk_forward": wf,
        "rejim_filtreli": rej,
        "islemler": tum_islemler,
    }
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    CIKTI.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nJSON kaydedildi: {CIKTI}")


if __name__ == "__main__":
    ana()
