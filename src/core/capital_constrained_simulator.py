# -*- coding: utf-8 -*-
"""
Sermaye ve slot kısıtlı günlük portföy simülasyonu.

- Giriş: aynı bar kapanış veya ertesi bar açılış (lookahead azaltma).
- Filtreler: min skor, dist_to_sma20, SMA50 eğimi, sektör tavanı, korelasyon tavanı.
- Çıkış: ATR TP/SL, max_hold, isteğe bağlı trailing stop; time_based_exit_only ile yalnız süre/loser_cut.
- baseline_random_entry: sinyal yerine rastgele giriş (aynı çıkış kuralları) — alpha testi.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from config.paths import PROJECT_ROOT


@dataclass
class AcikPozisyon:
    """Tek long pozisyon."""

    ticker: str
    entry_iloc: int
    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    tp: float
    initial_sl: float
    max_exit_iloc: int
    atr_entry: Optional[float] = None
    score_at_entry: Optional[float] = None
    highest_close: float = 0.0


@dataclass
class SimulasyonSonucu:
    """Simülatör çıktıları."""

    islemler: List[Dict[str, Any]] = field(default_factory=list)
    gunluk_tarih: List[pd.Timestamp] = field(default_factory=list)
    gunluk_equity: List[float] = field(default_factory=list)
    gunluk_getiri: List[float] = field(default_factory=list)
    gunluk_es_zamanli: List[int] = field(default_factory=list)
    max_es_zamanli: int = 0
    ort_es_zamanli: float = 0.0


def _tarih_bul(df: pd.DataFrame, gun: pd.Timestamp) -> Optional[int]:
    hedef = pd.Timestamp(gun).normalize()
    norm = pd.DatetimeIndex(df.index).normalize()
    esles = np.where(norm == hedef)[0]
    if len(esles) == 0:
        return None
    return int(esles[0])


def _tp_sl_hesapla(
    entry_price: float,
    atr: float,
    cfg: Dict[str, Any],
) -> Tuple[float, float]:
    use_atr = bool(cfg.get("use_atr_exit", True))
    atr_k = float(cfg.get("atr_k", 1.5))
    r_mult = float(cfg.get("R", cfg.get("reward_R", 2.0)))
    if use_atr and np.isfinite(atr) and atr > 0:
        risk = atr * atr_k
        return entry_price + risk * r_mult, entry_price - risk
    tp = entry_price * (1.0 + float(cfg.get("take_profit_pct", 0.02)))
    sl = entry_price * (1.0 + float(cfg.get("stop_loss_pct", 0.02)))
    return tp, sl


def _slot_dolarlari(
    adaylar: List[Tuple[str, float, float]],
    equity: float,
    max_pos: int,
    method: str,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    n = len(adaylar)
    if n == 0 or equity <= 0 or max_pos <= 0:
        return {}
    taban = equity / float(max_pos)
    cikti: Dict[str, float] = {}
    ps = (cfg or {}).get("position_sizing") or {}
    kirp_alt = float(ps.get("vol_clip_low", 0.25))
    kirp_ust = float(ps.get("vol_clip_high", 4.0))
    if method != "volatility":
        for tk, _, _ in adaylar:
            cikti[tk] = taban
        return cikti
    atrs = [a[1] for a in adaylar if np.isfinite(a[1]) and a[1] > 0]
    if not atrs:
        for tk, _, _ in adaylar:
            cikti[tk] = taban
        return cikti
    med = float(np.median(atrs))
    for tk, atr, _ in adaylar:
        if not np.isfinite(atr) or atr <= 0:
            olcek = 1.0
        else:
            olcek = med / atr
        olcek = float(np.clip(olcek, kirp_alt, kirp_ust))
        cikti[tk] = taban * olcek
    return cikti


def _giris_tarihi_izinli(cfg: Dict[str, Any], gun: pd.Timestamp) -> bool:
    ts = pd.Timestamp(gun).normalize()
    es, ee = cfg.get("entry_start"), cfg.get("entry_end")
    if es is not None and ts < pd.Timestamp(es).normalize():
        return False
    if ee is not None and ts > pd.Timestamp(ee).normalize():
        return False
    return True


def _sektor_haritasi(cfg: Dict[str, Any]) -> Dict[str, str]:
    yol = cfg.get("sector_map_path")
    p = Path(yol) if yol else PROJECT_ROOT / "data" / "ticker_categories.csv"
    if not p.exists():
        return {}
    try:
        from src.utils import load_ticker_categories

        return load_ticker_categories(p)
    except Exception:  # pylint: disable=broad-except
        return {}


def _sinyal_filtreleri(
    df: pd.DataFrame,
    ix_sig: int,
    skor: float,
    cfg: Dict[str, Any],
) -> bool:
    """Ek kalite filtreleri (sinyal satırı üzerinde)."""
    sf = cfg.get("signal_filters") or {}
    if not isinstance(sf, dict) or not sf:
        return True
    min_sk = sf.get("min_score")
    if min_sk is not None and skor < float(min_sk):
        return False
    max_dist = sf.get("max_dist_to_sma20_atr")
    if max_dist is not None and "dist_to_sma20" in df.columns:
        d = float(df["dist_to_sma20"].iloc[ix_sig])
        if np.isfinite(d) and d > float(max_dist):
            return False
    min_slope = sf.get("min_sma50_slope")
    if min_slope is not None and "SMA50" in df.columns and "ATR14" in df.columns:
        lb = int(sf.get("sma50_slope_lookback", 5))
        if ix_sig >= lb:
            sma = df["SMA50"]
            atr = df["ATR14"].replace(0, np.nan)
            egim = (float(sma.iloc[ix_sig]) - float(sma.iloc[ix_sig - lb])) / float(atr.iloc[ix_sig])
            if np.isfinite(egim) and egim < float(min_slope):
                return False
    return True


def _korelasyon_cok_yuksek(
    tk_aday: str,
    aciklar: List[AcikPozisyon],
    veri: Dict[str, pd.DataFrame],
    bitis_gunu: pd.Timestamp,
    cfg: Dict[str, Any],
) -> bool:
    esik = cfg.get("corr_max")
    if esik is None:
        return False
    L = int(cfg.get("corr_lookback", 60))
    df_a = veri[tk_aday]
    ia = _tarih_bul(df_a, bitis_gunu)
    if ia is None or ia < 2:
        return False
    for p in aciklar:
        df_b = veri[p.ticker]
        ib = _tarih_bul(df_b, bitis_gunu)
        if ib is None or ib < 2:
            continue
        a0 = max(1, ia - L + 1)
        b0 = max(1, ib - L + 1)
        ra = df_a["Close"].pct_change().iloc[a0 : ia + 1].dropna().values
        rb = df_b["Close"].pct_change().iloc[b0 : ib + 1].dropna().values
        n = min(len(ra), len(rb))
        if n < 15:
            continue
        c = np.corrcoef(ra[-n:], rb[-n:])[0, 1]
        if np.isfinite(c) and c > float(esik):
            return True
    return False


def _efektif_sl(
    p: AcikPozisyon,
    close_px: float,
    satir: pd.Series,
    cfg: Dict[str, Any],
) -> float:
    """Trailing dahil güncel stop seviyesi."""
    p.highest_close = max(p.highest_close, close_px)
    if not bool(cfg.get("use_trailing_stop", False)):
        return float(p.initial_sl)
    k = float(cfg.get("trail_atr_k", 1.0))
    atr_t = float(satir.get("ATR14", float("nan")))
    if not np.isfinite(atr_t) or atr_t <= 0:
        return max(p.initial_sl, p.highest_close - 1e-9)
    iz_surukleme = p.highest_close - atr_t * k
    return max(p.initial_sl, iz_surukleme)


def sermaye_kisitli_calistir(
    veri: Dict[str, pd.DataFrame],
    cfg: Dict[str, Any],
) -> SimulasyonSonucu:
    baslangic = float(cfg.get("capital", 100_000.0))
    max_pos = int(cfg.get("max_positions", 5))
    top_k = int(cfg.get("top_k", 10))
    max_hold = int(cfg.get("max_hold", 30))
    sizing_method = str((cfg.get("position_sizing") or {}).get("method") or "equal").lower()
    entry_next_open = str(cfg.get("entry_timing", "same_bar_close")).lower() in (
        "next_bar_open",
        "next_open",
        "ertesi_acilis",
    )
    rastgele_giris = bool(cfg.get("baseline_random_entry", False))
    tohum = int(cfg.get("random_seed", 42))
    rng = np.random.default_rng(tohum)

    max_sektor = cfg.get("max_per_sector")

    sektor_map = _sektor_haritasi(cfg)

    nakit = baslangic
    pozisyonlar: List[AcikPozisyon] = []
    kapanan: List[Dict[str, Any]] = []

    tum_gunler: set = set()
    for df in veri.values():
        tum_gunler.update(pd.DatetimeIndex(df.index).normalize())
    gun_sirasi = sorted(tum_gunler)

    gunluk_equity: List[float] = []
    gunluk_tarih: List[pd.Timestamp] = []
    gunluk_getiri: List[float] = []
    es_zamanli_kayit: List[int] = []

    def portfoy_degeri(fiyat_gunu: pd.Timestamp) -> float:
        top = nakit
        g = pd.Timestamp(fiyat_gunu).normalize()
        for p in pozisyonlar:
            df = veri[p.ticker]
            ix = _tarih_bul(df, g)
            if ix is None:
                continue
            px = float(df["Close"].iloc[ix])
            top += p.shares * px
        return top

    equity_onceki = baslangic

    for gun in gun_sirasi:
        eq_gun_basi = equity_onceki

        # --- Çıkışlar ---
        kalan: List[AcikPozisyon] = []
        for p in pozisyonlar:
            df = veri[p.ticker]
            ix = _tarih_bul(df, gun)
            if ix is None:
                kalan.append(p)
                continue
            satir = df.iloc[ix]
            low = float(satir["Low"])
            high = float(satir["High"])
            close_px = float(satir["Close"])
            sl_eff = _efektif_sl(p, close_px, satir, cfg)
            sebep = None
            cikis_fiyat = close_px
            bar_farki = ix - p.entry_iloc
            erken_kes = int(cfg.get("loser_cut_bars", 0) or 0)
            sadece_zaman = bool(cfg.get("time_based_exit_only", False))
            if sadece_zaman:
                if (
                    erken_kes > 0
                    and bar_farki >= erken_kes
                    and close_px <= p.entry_price
                ):
                    sebep = "loser_cut_erken"
                    cikis_fiyat = close_px
                elif ix >= p.max_exit_iloc:
                    sebep = "max_hold"
                    cikis_fiyat = close_px
            else:
                if (
                    erken_kes > 0
                    and bar_farki >= erken_kes
                    and close_px <= p.entry_price
                ):
                    sebep = "loser_cut_erken"
                    cikis_fiyat = close_px
                elif low <= sl_eff:
                    sebep = "stop_loss"
                    cikis_fiyat = float(sl_eff)
                elif high >= p.tp:
                    sebep = "take_profit"
                    cikis_fiyat = p.tp
                elif ix >= p.max_exit_iloc:
                    sebep = "max_hold"
                    cikis_fiyat = close_px
            if sebep:
                hasilat = p.shares * cikis_fiyat
                nakit += hasilat
                ret = cikis_fiyat / p.entry_price - 1.0
                kapanan.append(
                    {
                        "ticker": p.ticker,
                        "entry_date": str(p.entry_date.date()),
                        "exit_date": str(pd.Timestamp(gun).date()),
                        "entry_price": p.entry_price,
                        "exit_price": cikis_fiyat,
                        "return_pct": ret,
                        "exit_reason": sebep,
                        "score_at_entry": p.score_at_entry,
                        "atr_entry": p.atr_entry,
                        "tp_seviye": p.tp,
                        "sl_seviye": sl_eff,
                        "shares": p.shares,
                    }
                )
            else:
                kalan.append(p)
        pozisyonlar = kalan

        # --- Yeni girişler ---
        bos_slot = max_pos - len(pozisyonlar)
        if bos_slot > 0 and _giris_tarihi_izinli(cfg, gun):
            acik_semboller: Set[str] = {p.ticker for p in pozisyonlar}
            sektor_say = defaultdict(int)
            for p in pozisyonlar:
                sektor_say[sektor_map.get(p.ticker, "bilinmiyor")] += 1

            ham_adaylar: List[Tuple[str, float, float, int, int]] = []
            # (ticker, atr_giris, skor, ix_entry, ix_signal)

            for tk, df in veri.items():
                if tk in acik_semboller:
                    continue
                ix_e = _tarih_bul(df, gun)
                if ix_e is None:
                    continue
                if entry_next_open:
                    if ix_e < 1:
                        continue
                    ix_s = ix_e - 1
                else:
                    ix_s = ix_e

                if rastgele_giris:
                    sk_f = float(rng.random())
                    sig_ok = True
                else:
                    try:
                        sig = int(df["signal"].iloc[ix_s])
                    except (TypeError, ValueError):
                        sig = 1 if float(df["signal"].iloc[ix_s]) == 1.0 else 0
                    sig_ok = sig == 1
                    sk = df["score"].iloc[ix_s]
                    try:
                        sk_f = float(sk)
                    except (TypeError, ValueError):
                        sk_f = 0.0
                    if sk_f != sk_f:
                        sk_f = 0.0

                if not sig_ok:
                    continue
                if not rastgele_giris and not _sinyal_filtreleri(df, ix_s, sk_f, cfg):
                    continue

                if entry_next_open:
                    entry = float(df["Open"].iloc[ix_e])
                else:
                    entry = float(df["Close"].iloc[ix_e])
                if not np.isfinite(entry) or entry <= 0:
                    continue
                atr_e = float(df["ATR14"].iloc[ix_e]) if "ATR14" in df.columns else float("nan")
                zaman_cikis = bool(cfg.get("time_based_exit_only", False))
                if bool(cfg.get("use_atr_exit", True)) and not zaman_cikis:
                    if not np.isfinite(atr_e) or atr_e <= 0:
                        continue
                elif not np.isfinite(atr_e) or atr_e <= 0:
                    atr_e = 1.0

                ham_adaylar.append((tk, atr_e, sk_f, ix_e, ix_s))

            ham_adaylar.sort(key=lambda x: -x[2])
            havuz = ham_adaylar[:top_k]

            secilmis: List[Tuple[str, float, float, int, int]] = []
            for tup in havuz:
                tk = tup[0]
                if len(secilmis) >= bos_slot:
                    break
                se = sektor_map.get(tk, "bilinmiyor")
                if max_sektor is not None and sektor_say[se] >= int(max_sektor):
                    continue
                _tk, _a, _s, _ixe, ix_s = tup
                gun_sinyal = pd.Timestamp(veri[tk].index[ix_s]).normalize()
                if _korelasyon_cok_yuksek(tk, pozisyonlar, veri, gun_sinyal, cfg):
                    continue
                secilmis.append(tup)
                sektor_say[se] += 1

            eq_giris_oncesi = portfoy_degeri(gun)
            aday_kisa = [(t[0], t[1], t[2]) for t in secilmis]
            dolar_map = _slot_dolarlari(
                aday_kisa, eq_giris_oncesi, max_pos, sizing_method, cfg
            )

            for tk, atr_e, sk_f, ix_e, _ix_s in secilmis:
                if len(pozisyonlar) >= max_pos:
                    break
                df = veri[tk]
                if entry_next_open:
                    entry = float(df["Open"].iloc[ix_e])
                else:
                    entry = float(df["Close"].iloc[ix_e])
                if not np.isfinite(entry) or entry <= 0:
                    continue

                hedef_usd = dolar_map.get(tk, eq_giris_oncesi / max_pos)
                hedef_usd = min(hedef_usd, nakit * 0.999)
                mx_agirlik = cfg.get("max_position_weight_pct")
                if mx_agirlik is not None and eq_giris_oncesi > 0:
                    ust_usd = float(mx_agirlik) * eq_giris_oncesi
                    hedef_usd = min(hedef_usd, ust_usd)
                if hedef_usd < 1e-6:
                    continue
                lot = hedef_usd / entry
                maliyet = lot * entry
                if maliyet > nakit:
                    continue

                tp, sl0 = _tp_sl_hesapla(entry, atr_e, cfg)
                max_exit_iloc = min(ix_e + max_hold, len(df) - 1)

                nakit -= maliyet
                poz = AcikPozisyon(
                    ticker=tk,
                    entry_iloc=ix_e,
                    entry_date=pd.Timestamp(gun).normalize(),
                    entry_price=entry,
                    shares=lot,
                    tp=tp,
                    initial_sl=sl0,
                    max_exit_iloc=max_exit_iloc,
                    atr_entry=atr_e if np.isfinite(atr_e) else None,
                    score_at_entry=sk_f,
                    highest_close=entry,
                )
                pozisyonlar.append(poz)

        eq_son = portfoy_degeri(gun)
        if eq_gun_basi > 0:
            gunluk_getiri.append(eq_son / eq_gun_basi - 1.0)
        else:
            gunluk_getiri.append(0.0)
        gunluk_equity.append(eq_son)
        gunluk_tarih.append(pd.Timestamp(gun).normalize())
        es_zamanli_kayit.append(len(pozisyonlar))
        equity_onceki = eq_son

    if pozisyonlar:
        for p in list(pozisyonlar):
            df = veri[p.ticker]
            if df.empty:
                continue
            close_px = float(df["Close"].iloc[-1])
            son_gun = pd.DatetimeIndex(df.index).normalize()[-1]
            hasilat = p.shares * close_px
            nakit += hasilat
            ret = close_px / p.entry_price - 1.0
            kapanan.append(
                {
                    "ticker": p.ticker,
                    "entry_date": str(p.entry_date.date()),
                    "exit_date": str(son_gun.date()),
                    "entry_price": p.entry_price,
                    "exit_price": close_px,
                    "return_pct": ret,
                    "exit_reason": "veri_sonu",
                    "score_at_entry": p.score_at_entry,
                    "atr_entry": p.atr_entry,
                    "tp_seviye": p.tp,
                    "sl_seviye": p.initial_sl,
                    "shares": p.shares,
                }
            )
        pozisyonlar.clear()
        if gunluk_equity:
            onceki = gunluk_equity[-2] if len(gunluk_equity) >= 2 else baslangic
            gunluk_equity[-1] = float(nakit)
            if onceki > 0:
                gunluk_getiri[-1] = float(nakit) / onceki - 1.0
            equity_onceki = float(nakit)

    max_es = max(es_zamanli_kayit) if es_zamanli_kayit else 0
    ort_es = float(np.mean(es_zamanli_kayit)) if es_zamanli_kayit else 0.0

    return SimulasyonSonucu(
        islemler=kapanan,
        gunluk_tarih=gunluk_tarih,
        gunluk_equity=gunluk_equity,
        gunluk_getiri=gunluk_getiri,
        gunluk_es_zamanli=es_zamanli_kayit,
        max_es_zamanli=max_es,
        ort_es_zamanli=ort_es,
    )
