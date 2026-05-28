# -*- coding: utf-8 -*-
"""
Minimal kazanç sürprizi backtest — yalnızca bu dosya; proje modülü import edilmez.

Calistirma: python src/research/earnings_drift_backtest.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

# --- Yollar (proje kokune gore) ---
_KOK = Path(__file__).resolve().parent.parent.parent
_TICKER_DOSYA = _KOK / "data" / "tickers_nasdaq100.txt"
_CIKTI_JSON = _KOK / "outputs" / "research" / "earnings_drift_results.json"

_BASLANGIC = "2020-01-01"
_BITIS = "2024-12-31"
_INDIRME_BITIS = "2025-01-15"  # T+6 icin tampon


@dataclass
class Islem:
    ticker: str
    kazanc_tarihi: str
    surpriz_yuzde: float
    giris_fiyat: float
    cikis_fiyat: float
    getiri_yuzde: float
    yil: int
    surpriz_kovasi: str
    giris_tarihi: str
    cikis_tarihi: str


def _surpriz_yuzdeye_cevir(ham: Any) -> Optional[float]:
    """Yahoo/yfinance surpriz degerini yuzde birimine cevirir (kovalar icin)."""
    if ham is None or (isinstance(ham, float) and math.isnan(ham)):
        return None
    try:
        v = float(ham)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    # Bazi surumlerde ondalik (0.052 = %%5.2), bazilarinda dogrudan yuzde (5.2)
    if -1.0 <= v <= 1.0 and v != 0.0:
        return v * 100.0
    return v


def _surpriz_kovasi(yuzde: float) -> str:
    if yuzde <= 5.0:
        return "kucuk_0_5"
    if yuzde <= 15.0:
        return "orta_5_15"
    return "buyuk_15_ustu"


def _surpriz_sutununu_bul(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        cl = str(c).strip().lower().replace(" ", "")
        if "surprise" in cl:
            return c
    return None


def _eps_sutunlari(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    tah_col = rap_col = None
    for c in df.columns:
        s = str(c).lower()
        if "estimate" in s and "eps" in s:
            tah_col = c
        if "reported" in s and "eps" in s:
            rap_col = c
    return tah_col, rap_col


def _kazanc_satirlarini_oku(ticker: str) -> pd.DataFrame:
    """
    Oncelik: get_earnings_dates (takvim HTML; pandas read_html icin lxml gerekebilir).
    Bos veya hata: yfinance ic API _get_earnings_dates_using_screener (JSON, lxml sartsiz).
    """
    t = yf.Ticker(ticker)
    ed: Optional[pd.DataFrame] = None
    try:
        ed = t.get_earnings_dates(limit=100)
    except Exception:
        ed = None
    if ed is not None and not ed.empty:
        return ed
    try:
        fn = getattr(t, "_get_earnings_dates_using_screener", None)
        if callable(fn):
            ed = fn(limit=100)
    except Exception:
        ed = None
    if ed is None or ed.empty:
        return pd.DataFrame()
    return ed


def _fiyat_indir(sembol: str) -> Optional[pd.DataFrame]:
    try:
        df = yf.download(
            sembol,
            start=_BASLANGIC,
            end=_INDIRME_BITIS,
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
    for gerekli in ("Open", "Close"):
        if gerekli not in df.columns:
            return None
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df.sort_index()


def _kazanc_gunu_indeksi(fiyat: pd.DataFrame, kazanc_gunu: pd.Timestamp) -> Optional[int]:
    hedef = pd.Timestamp(kazanc_gunu).tz_localize(None).normalize()
    ix = fiyat.index.searchsorted(hedef)
    # Tam eslesme
    if ix < len(fiyat.index) and fiyat.index[ix] == hedef:
        return int(ix)
    if ix > 0 and fiyat.index[ix - 1] == hedef:
        return int(ix - 1)
    # Tatil: sonraki islem gunu kazanc olarak kabul edilmez; atla
    return None


def _tek_ticker_islemler(ticker: str) -> List[Islem]:
    sonuc: List[Islem] = []
    fiyat = _fiyat_indir(ticker)
    if fiyat is None:
        return sonuc
    edf = _kazanc_satirlarini_oku(ticker)
    if edf.empty:
        return sonuc

    sur_col = _surpriz_sutununu_bul(edf)
    tah_col, rap_col = _eps_sutunlari(edf)

    fiyat["mom20"] = fiyat["Close"] / fiyat["Close"].shift(20) - 1.0

    for kazanc_zamani, satir in edf.iterrows():
        try:
            kd = pd.Timestamp(kazanc_zamani).tz_localize(None).normalize()
        except Exception:
            continue
        if kd < pd.Timestamp(_BASLANGIC) or kd > pd.Timestamp(_BITIS):
            continue

        sur_ham = None
        if sur_col is not None and sur_col in edf.columns:
            sur_ham = satir.get(sur_col)
        if sur_ham is None or (isinstance(sur_ham, float) and math.isnan(float(sur_ham))):
            if tah_col and rap_col and tah_col in satir.index and rap_col in satir.index:
                try:
                    tah = float(satir[tah_col])
                    rap = float(satir[rap_col])
                    if math.isfinite(tah) and math.isfinite(rap) and abs(tah) > 1e-12:
                        sur_ham = (rap - tah) / abs(tah)
                except (TypeError, ValueError):
                    pass

        sy = _surpriz_yuzdeye_cevir(sur_ham)
        if sy is None or not (5.0 < sy < 15.0):
            continue

        i = _kazanc_gunu_indeksi(fiyat, kd)
        if i is None:
            continue
        mom = float(fiyat["mom20"].iloc[i]) if i < len(fiyat) else float("nan")
        if not math.isfinite(mom) or mom <= 0.0:
            continue
        giris_ix = i + 1
        cikis_ix = i + 6
        if cikis_ix >= len(fiyat):
            continue
        o_g = float(fiyat["Open"].iloc[giris_ix])
        c_c = float(fiyat["Close"].iloc[cikis_ix])
        if not (math.isfinite(o_g) and math.isfinite(c_c)) or o_g <= 0:
            continue
        getiri = (c_c / o_g - 1.0) * 100.0
        kovas = _surpriz_kovasi(sy)
        sonuc.append(
            Islem(
                ticker=ticker,
                kazanc_tarihi=str(kd.date()),
                surpriz_yuzde=round(sy, 6),
                giris_fiyat=o_g,
                cikis_fiyat=c_c,
                getiri_yuzde=round(getiri, 6),
                yil=int(kd.year),
                surpriz_kovasi=kovas,
                giris_tarihi=str(pd.Timestamp(fiyat.index[giris_ix]).date()),
                cikis_tarihi=str(pd.Timestamp(fiyat.index[cikis_ix]).date()),
            )
        )
    return sonuc


def _max_bes_pozisyon_kirp(islemler: List[Islem]) -> List[Islem]:
    """Ayni anda en fazla 5 acik pozisyon olacak sekilde islemleri kirpar."""
    sirali = sorted(
        islemler,
        key=lambda x: (
            pd.Timestamp(x.giris_tarihi),
            -x.surpriz_yuzde,
            x.ticker,
        ),
    )
    aktif_cikislar: List[pd.Timestamp] = []
    secilen: List[Islem] = []
    for tr in sirali:
        giris = pd.Timestamp(tr.giris_tarihi)
        aktif_cikislar = [c for c in aktif_cikislar if c >= giris]
        if len(aktif_cikislar) >= 5:
            continue
        secilen.append(tr)
        aktif_cikislar.append(pd.Timestamp(tr.cikis_tarihi))
    return secilen


def _okunan_tickerlar() -> List[str]:
    if not _TICKER_DOSYA.exists():
        print(f"Hata: ticker dosyasi yok: {_TICKER_DOSYA}", file=sys.stderr)
        return []
    satirlar = [
        x.strip().upper()
        for x in _TICKER_DOSYA.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    return satirlar


def _sharpe_islem_bazli(getiriler_yuzde: List[float]) -> Optional[float]:
    if len(getiriler_yuzde) < 2:
        return None
    a = np.array(getiriler_yuzde, dtype=float) / 100.0
    s = float(np.std(a, ddof=1))
    if s < 1e-12:
        return None
    return float(np.mean(a) / s)


def _dict_islem_getirileri(islemler: List[Dict[str, Any]]) -> List[float]:
    out: List[float] = []
    for x in islemler:
        try:
            out.append(float(x.get("getiri_yuzde", 0.0)))
        except (TypeError, ValueError):
            continue
    return out


def _t_test_sifir_ortalama(getiriler_yuzde: List[float]) -> Dict[str, Any]:
    n = len(getiriler_yuzde)
    if n < 2:
        return {"n": n, "t_istat": None, "p_value": None, "anlamli_mi": False}
    a = np.array(getiriler_yuzde, dtype=float) / 100.0
    ort = float(np.mean(a))
    s = float(np.std(a, ddof=1))
    if s < 1e-12:
        return {"n": n, "t_istat": None, "p_value": None, "anlamli_mi": False}
    t_istat = ort / (s / math.sqrt(n))
    # Iki kuyruk p-degeri (normal yaklasim)
    p_val = float(math.erfc(abs(t_istat) / math.sqrt(2.0)))
    return {
        "n": n,
        "t_istat": float(t_istat),
        "p_value": p_val,
        "anlamli_mi": bool(p_val < 0.05),
    }


def _yila_gore_breakdown_dict(islemler: List[Dict[str, Any]]) -> Dict[str, Any]:
    yillik: Dict[int, List[float]] = defaultdict(list)
    for x in islemler:
        try:
            y = int(x.get("yil"))
            r = float(x.get("getiri_yuzde", 0.0))
            yillik[y].append(r)
        except (TypeError, ValueError):
            continue
    out: Dict[str, Any] = {}
    for y in (2020, 2021, 2022, 2023, 2024):
        g = yillik.get(y, [])
        out[str(y)] = {
            "trade_sayisi": len(g),
            "win_rate_pct": float(100.0 * sum(1 for v in g if v > 0) / len(g)) if g else None,
            "ortalama_getiri_pct": float(np.mean(g)) if g else None,
            "sharpe_islem_bazli": _sharpe_islem_bazli(g),
        }
    return out


def _surpriz_breakdown_dict(islemler: List[Dict[str, Any]]) -> Dict[str, Any]:
    gruplar: Dict[str, List[float]] = defaultdict(list)
    for x in islemler:
        try:
            s = float(x.get("surpriz_yuzde", 0.0))
            r = float(x.get("getiri_yuzde", 0.0))
        except (TypeError, ValueError):
            continue
        if 0.0 < s <= 5.0:
            gruplar["kucuk_0_5"].append(r)
        elif 5.0 < s <= 15.0:
            gruplar["orta_5_15"].append(r)
        elif s > 15.0:
            gruplar["buyuk_15_ustu"].append(r)
    out: Dict[str, Any] = {}
    for ad in ("kucuk_0_5", "orta_5_15", "buyuk_15_ustu"):
        g = gruplar.get(ad, [])
        out[ad] = {
            "trade_sayisi": len(g),
            "win_rate_pct": float(100.0 * sum(1 for v in g if v > 0) / len(g)) if g else None,
            "ortalama_getiri_pct": float(np.mean(g)) if g else None,
        }
    return out


def _maliyet_etkisi(getiriler_yuzde: List[float], round_trip_maliyet_pct: float = 0.2) -> Dict[str, Any]:
    maliyetli = [float(x) - float(round_trip_maliyet_pct) for x in getiriler_yuzde]
    n = len(maliyetli)
    return {
        "maliyet_pct": float(round_trip_maliyet_pct),
        "trade_sayisi": n,
        "win_rate_pct": float(100.0 * sum(1 for v in maliyetli if v > 0) / n) if n else None,
        "ortalama_getiri_pct": float(np.mean(maliyetli)) if n else None,
        "sharpe_islem_bazli": _sharpe_islem_bazli(maliyetli),
    }


def _breakdown_hesapla_json(islemler: List[Dict[str, Any]]) -> Dict[str, Any]:
    getiriler = _dict_islem_getirileri(islemler)
    return {
        "yil_bazli": _yila_gore_breakdown_dict(islemler),
        "surpriz_buyuklugu": _surpriz_breakdown_dict(islemler),
        "istatistiksel_test": _t_test_sifir_ortalama(getiriler),
        "maliyet_etkisi": _maliyet_etkisi(getiriler, round_trip_maliyet_pct=0.2),
    }


def _kovaya_ozet(islemler: List[Islem]) -> Dict[str, Any]:
    gruplar: Dict[str, List[float]] = defaultdict(list)
    for i in islemler:
        gruplar[i.surpriz_kovasi].append(i.getiri_yuzde)
    out: Dict[str, Any] = {}
    for ad, etiket in (
        ("kucuk_0_5", "kucuk_surpriz_0_5_pct"),
        ("orta_5_15", "orta_surpriz_5_15_pct"),
        ("buyuk_15_ustu", "buyuk_surpriz_15_pct_ustu"),
    ):
        g = gruplar.get(ad, [])
        out[etiket] = {
            "islem_sayisi": len(g),
            "ortalama_getiri_pct": float(np.mean(g)) if g else None,
            "medyan_getiri_pct": float(np.median(g)) if g else None,
        }
    return out


def _yila_gore_ozet(islemler: List[Islem]) -> Dict[str, Any]:
    yillik: Dict[int, List[float]] = defaultdict(list)
    for i in islemler:
        yillik[i.yil].append(i.getiri_yuzde)
    out: Dict[str, Any] = {}
    for y in (2020, 2021, 2022, 2023, 2024):
        g = yillik.get(y, [])
        out[str(y)] = {
            "islem_sayisi": len(g),
            "ortalama_getiri_pct": float(np.mean(g)) if g else None,
            "medyan_getiri_pct": float(np.median(g)) if g else None,
            "kazanma_orani_pct": float(100.0 * sum(1 for x in g if x > 0) / len(g))
            if g
            else None,
        }
    return out


def _tablo_yaz(ozet: Dict[str, Any]) -> None:
    try:
        from rich.console import Console
        from rich.table import Table

        konsol = Console()
        t = Table(title="Kazanç sürprizi drift — özet")
        t.add_column("Metrik", style="cyan")
        t.add_column("Deger", style="green")
        t.add_row("Toplam islem", str(ozet.get("toplam_islem", 0)))
        t.add_row("Kazanma orani (%)", f"{ozet.get('kazanma_orani_pct', 0):.2f}")
        t.add_row("Ortalama getiri / islem (%)", f"{ozet.get('ortalama_getiri_pct', 0):.4f}")
        t.add_row("Medyan getiri / islem (%)", f"{ozet.get('medyan_getiri_pct', 0):.4f}")
        st = ozet.get("sharpe_islem_bazli")
        t.add_row("Sharpe (islem bazli, basit)", "—" if st is None else f"{st:.4f}")
        konsol.print(t)

        t2 = Table(title="Sürpriz kovası")
        t2.add_column("Kova", style="cyan")
        t2.add_column("N", justify="right")
        t2.add_column("Ort getiri %", justify="right")
        t2.add_column("Medyan %", justify="right")
        for ad, bas in (
            ("kucuk_surpriz_0_5_pct", "0% - 5%"),
            ("orta_surpriz_5_15_pct", "5% - 15%"),
            ("buyuk_surpriz_15_pct_ustu", "> 15%"),
        ):
            b = ozet.get("surpriz_kovalari", {}).get(ad, {})
            t2.add_row(
                bas,
                str(b.get("islem_sayisi", 0)),
                "—" if b.get("ortalama_getiri_pct") is None else f"{b['ortalama_getiri_pct']:.4f}",
                "—" if b.get("medyan_getiri_pct") is None else f"{b['medyan_getiri_pct']:.4f}",
            )
        konsol.print(t2)

        t3 = Table(title="Yıl bazlı")
        t3.add_column("Yil", style="cyan")
        t3.add_column("N", justify="right")
        t3.add_column("Kazanma %", justify="right")
        t3.add_column("Ort getiri %", justify="right")
        for y in ("2020", "2021", "2022", "2023", "2024"):
            b = ozet.get("yil_bazli", {}).get(y, {})
            t3.add_row(
                y,
                str(b.get("islem_sayisi", 0)),
                "—" if b.get("kazanma_orani_pct") is None else f"{b['kazanma_orani_pct']:.2f}",
                "—" if b.get("ortalama_getiri_pct") is None else f"{b['ortalama_getiri_pct']:.4f}",
            )
        konsol.print(t3)

        bd = ozet.get("breakdown", {})
        yb = bd.get("yil_bazli", {})
        if yb:
            t4 = Table(title="Yil bazli (breakdown)")
            t4.add_column("Yil", style="cyan")
            t4.add_column("Trade", justify="right")
            t4.add_column("Win %", justify="right")
            t4.add_column("Ort getiri %", justify="right")
            t4.add_column("Sharpe", justify="right")
            for y in ("2020", "2021", "2022", "2023", "2024"):
                r = yb.get(y, {})
                t4.add_row(
                    y,
                    str(r.get("trade_sayisi", 0)),
                    "—" if r.get("win_rate_pct") is None else f"{r['win_rate_pct']:.2f}",
                    "—" if r.get("ortalama_getiri_pct") is None else f"{r['ortalama_getiri_pct']:.4f}",
                    "—" if r.get("sharpe_islem_bazli") is None else f"{r['sharpe_islem_bazli']:.4f}",
                )
            konsol.print(t4)

        sb = bd.get("surpriz_buyuklugu", {})
        if sb:
            t5 = Table(title="Surpriz buyuklugu (breakdown)")
            t5.add_column("Grup", style="cyan")
            t5.add_column("Trade", justify="right")
            t5.add_column("Win %", justify="right")
            t5.add_column("Ort getiri %", justify="right")
            for key, ad in (
                ("kucuk_0_5", "kucuk (0-5)"),
                ("orta_5_15", "orta (5-15)"),
                ("buyuk_15_ustu", "buyuk (>15)"),
            ):
                r = sb.get(key, {})
                t5.add_row(
                    ad,
                    str(r.get("trade_sayisi", 0)),
                    "—" if r.get("win_rate_pct") is None else f"{r['win_rate_pct']:.2f}",
                    "—" if r.get("ortalama_getiri_pct") is None else f"{r['ortalama_getiri_pct']:.4f}",
                )
            konsol.print(t5)

        tt = bd.get("istatistiksel_test", {})
        mc = bd.get("maliyet_etkisi", {})
        if tt or mc:
            t6 = Table(title="Ek testler")
            t6.add_column("Metrik", style="cyan")
            t6.add_column("Deger", style="green")
            t6.add_row("t-istat", "—" if tt.get("t_istat") is None else f"{tt['t_istat']:.4f}")
            t6.add_row("p-value", "—" if tt.get("p_value") is None else f"{tt['p_value']:.6f}")
            t6.add_row("Anlamli mi (p<0.05)", str(bool(tt.get("anlamli_mi", False))))
            t6.add_row("Maliyet (round-trip %)", "—" if mc.get("maliyet_pct") is None else f"{mc['maliyet_pct']:.3f}")
            t6.add_row("Maliyetli win %", "—" if mc.get("win_rate_pct") is None else f"{mc['win_rate_pct']:.2f}")
            t6.add_row("Maliyetli Sharpe", "—" if mc.get("sharpe_islem_bazli") is None else f"{mc['sharpe_islem_bazli']:.4f}")
            konsol.print(t6)
    except ImportError:
        print("=== Kazanç sürprizi drift — özet ===")
        print(f"Toplam islem: {ozet.get('toplam_islem', 0)}")
        print(f"Kazanma orani (%): {ozet.get('kazanma_orani_pct', 0):.2f}")
        print(f"Ortalama getiri / islem (%): {ozet.get('ortalama_getiri_pct', 0):.4f}")
        print(f"Medyan getiri / islem (%): {ozet.get('medyan_getiri_pct', 0):.4f}")
        st = ozet.get("sharpe_islem_bazli")
        print(f"Sharpe (islem bazli): {st if st is not None else '—'}")
        print("\nSurpriz kovalari:", json.dumps(ozet.get("surpriz_kovalari", {}), indent=2, ensure_ascii=True))
        print("\nYil bazli:", json.dumps(ozet.get("yil_bazli", {}), indent=2, ensure_ascii=True))
        print("\nBreakdown:", json.dumps(ozet.get("breakdown", {}), indent=2, ensure_ascii=True))


def main() -> None:
    tickerlar = _okunan_tickerlar()
    if not tickerlar:
        sys.exit(1)

    tum: List[Islem] = []
    for j, tk in enumerate(tickerlar):
        try:
            parca = _tek_ticker_islemler(tk)
            tum.extend(parca)
        except Exception:
            pass
        if j % 10 == 9:
            time.sleep(0.3)

    tum = _max_bes_pozisyon_kirp(tum)
    getiriler = [x.getiri_yuzde for x in tum]
    toplam = len(tum)
    kazan = sum(1 for x in getiriler if x > 0)

    ozet: Dict[str, Any] = {
        "donem": {"baslangic": _BASLANGIC, "bitis": _BITIS},
        "kurallar": {
            "sinyal": "0.05 < eps_surpriz < 0.15 ve momentum20 > 0",
            "giris": "T+1 acilis",
            "cikis": "T+6 kapanis",
            "pozisyon": "esit agirlik, ayni anda max 5 hisse",
        },
        "toplam_islem": toplam,
        "kazanma_orani_pct": float(100.0 * kazan / toplam) if toplam else 0.0,
        "ortalama_getiri_pct": float(np.mean(getiriler)) if getiriler else 0.0,
        "medyan_getiri_pct": float(np.median(getiriler)) if getiriler else 0.0,
        "sharpe_islem_bazli": _sharpe_islem_bazli(getiriler),
        "surpriz_kovalari": _kovaya_ozet(tum),
        "yil_bazli": _yila_gore_ozet(tum),
        "islemler": [asdict(x) for x in tum],
    }

    _CIKTI_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(_CIKTI_JSON, "w", encoding="utf-8") as f:
        json.dump(ozet, f, indent=2, ensure_ascii=False)

    with open(_CIKTI_JSON, "r", encoding="utf-8") as f:
        kayit = json.load(f)
    islemler_json = kayit.get("islemler", [])
    kayit["breakdown"] = _breakdown_hesapla_json(islemler_json)
    with open(_CIKTI_JSON, "w", encoding="utf-8") as f:
        json.dump(kayit, f, indent=2, ensure_ascii=False)

    _tablo_yaz(kayit)
    print(f"\nJSON kaydedildi: {_CIKTI_JSON}")


if __name__ == "__main__":
    main()
