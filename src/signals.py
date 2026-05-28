"""
Sinyal mantığının tek kaynak noktası.

Breakout, volume_spike, trend_confirmation, rsi_oversold hesaplaması ve
strateji moduna göre giriş koşulu burada tanımlanır.
Scanner ve backtest bu modülü kullanır; kural tekrarı kaldırıldı.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config.settings import DATA_SETTINGS

# alpha_pead_v1: kazanç etkinliği yok; fiyat/hacim ile olay sonrası momentum proksi
PEAD_V1_GAP_MIN_PCT = 2.0
PEAD_V1_GAP_MAX_PCT = 8.0
PEAD_V1_VOLUME_RATIO_MIN = 1.3
PEAD_V1_STRONG_DAY_MIN_PCT = 2.0
# Günlük aralıkta kapanış: close >= bu oran * (high-low) + low (üst bölgeye yakın kapanış)
PEAD_V1_FOLLOW_THROUGH_FRAC = 0.7
# pead_score sabit eşik yerine backtest’te günlük sıralama / yüzdelik dilim (bkz. backtest.apply_pead_v1_score_ranking)
PEAD_V1_SCORE_RANK_MODE = "top_n"  # "top_n" | "percentile" | "none"
PEAD_V1_SCORE_TOP_N_PER_DAY = 10
PEAD_V1_SCORE_CANDIDATE_PERCENTILE = 80.0
# True iken kapanış getirisi (önceki kapanışa göre) >= PEAD_V1_STRONG_DAY_MIN_PCT zorunlu
PEAD_V1_REQUIRE_STRONG_DAY = False


def _pead_v1_fail_all() -> Dict[str, Any]:
    """PEAD alt koşulları tamamı reddedildiğinde tek tip sözlük."""
    return {
        "pead_gap_ok": False,
        "pead_vol_ratio_ok": False,
        "pead_close_above_prev_close_ok": False,
        "pead_strong_day_ok": False,
        "pead_spy_regime_ok": False,
        "pead_follow_through_ok": False,
        "pead_score": None,
        "pead_score_ok": False,
        "pead_v1_entry": False,
    }


def compute_pead_v1_score_from_row(row: pd.Series) -> Optional[float]:
    """
    pead_score = (gap_pct / 5) * (volume_ratio / 2) * follow_through_fraction
    follow_through_fraction: gün içi aralıkta kapanış konumu (close - low) / (high - low).
    """
    prev_close = row.get("PrevClose")
    if prev_close is None or (isinstance(prev_close, (float, int)) and pd.isna(prev_close)):
        return None
    pc = float(prev_close)
    if pc <= 0:
        return None
    gap_pct = 0.0
    o = row.get("Open")
    if o is not None and pd.notna(o) and float(o) > pc:
        gap_pct = (float(o) - pc) / pc * 100.0
    vr = row.get("volume_ratio")
    if vr is None or pd.isna(vr):
        return None
    vr_f = float(vr)
    hi = row.get("High")
    lo = row.get("Low")
    c = row.get("Close")
    if hi is None or lo is None or c is None:
        return None
    if pd.isna(hi) or pd.isna(lo) or pd.isna(c):
        return None
    hi_f, lo_f, c_f = float(hi), float(lo), float(c)
    rng = hi_f - lo_f
    if rng <= 0:
        follow_ft = 1.0
    else:
        follow_ft = (c_f - lo_f) / rng
    score = (gap_pct / 5.0) * (vr_f / 2.0) * follow_ft
    return float(score)


def _pead_v1_follow_through_ok(row: pd.Series) -> bool:
    """close >= PEAD_V1_FOLLOW_THROUGH_FRAC * (high - low) + low"""
    hi = row.get("High")
    lo = row.get("Low")
    c = row.get("Close")
    if hi is None or lo is None or c is None:
        return False
    if pd.isna(hi) or pd.isna(lo) or pd.isna(c):
        return False
    hi_f, lo_f, c_f = float(hi), float(lo), float(c)
    rng = hi_f - lo_f
    if rng <= 0:
        return True
    threshold = PEAD_V1_FOLLOW_THROUGH_FRAC * rng + lo_f
    return c_f >= threshold


def _pead_v1_components_from_row(row: pd.Series) -> Dict[str, Any]:
    """
    Çekirdek: gap bandı, hacim oranı, önceki kapanış üstü kapanış.
    Kalite: SPY rejimi (load_strategy_data zenginleştirmesi), gap üst sınırı, gün içi üst bölge kapanışı.
    """
    prev_close = row.get("PrevClose")
    if prev_close is None or (isinstance(prev_close, (float, int)) and pd.isna(prev_close)):
        return _pead_v1_fail_all()
    pc = float(prev_close)
    if pc <= 0:
        return _pead_v1_fail_all()

    gap_ok = False
    o = row.get("Open")
    if o is not None and pd.notna(o) and float(o) > pc:
        gap_pct = (float(o) - pc) / pc * 100.0
        gap_ok = PEAD_V1_GAP_MIN_PCT <= gap_pct <= PEAD_V1_GAP_MAX_PCT

    vol_ok = False
    vr = row.get("volume_ratio")
    if vr is not None and pd.notna(vr):
        vol_ok = float(vr) >= PEAD_V1_VOLUME_RATIO_MIN

    c = row.get("Close")
    above_prev_close_ok = False
    if c is not None and pd.notna(c):
        above_prev_close_ok = float(c) > pc

    strong_day_ok = True
    if PEAD_V1_REQUIRE_STRONG_DAY:
        if c is not None and pd.notna(c):
            day_ret_pct = (float(c) - pc) / pc * 100.0
            strong_day_ok = day_ret_pct >= PEAD_V1_STRONG_DAY_MIN_PCT
        else:
            strong_day_ok = False

    spy_regime_ok = False
    if "pead_spy_regime_ok" in row.index:
        v = row.get("pead_spy_regime_ok")
        spy_regime_ok = bool(v) if v is not None and not (isinstance(v, (float, int)) and pd.isna(v)) else False
    follow_ok = _pead_v1_follow_through_ok(row)

    score_opt = compute_pead_v1_score_from_row(row)
    skor_hesaplandi = (
        score_opt is not None
        and not (isinstance(score_opt, float) and pd.isna(score_opt))
    )

    core = gap_ok and vol_ok and above_prev_close_ok and strong_day_ok
    entry = core and spy_regime_ok and follow_ok
    return {
        "pead_gap_ok": gap_ok,
        "pead_vol_ratio_ok": vol_ok,
        "pead_close_above_prev_close_ok": above_prev_close_ok,
        "pead_strong_day_ok": strong_day_ok,
        "pead_spy_regime_ok": spy_regime_ok,
        "pead_follow_through_ok": follow_ok,
        "pead_score": score_opt,
        "pead_score_ok": skor_hesaplandi,
        "pead_v1_entry": entry,
    }


def count_pead_v1_signals_in_data(
    data_by_ticker: Dict[str, pd.DataFrame],
    volume_spike_multiplier: Optional[float] = None,
) -> int:
    """Tüm ticker/bar için pead_v1_entry True olan bar sayısı (debug)."""
    n = 0
    for _, df in data_by_ticker.items():
        if df is None or df.empty:
            continue
        for i in range(len(df)):
            raw = compute_raw_signals_from_row(
                df.iloc[i],
                volume_spike_multiplier=volume_spike_multiplier,
            )
            if raw.get("pead_v1_entry"):
                n += 1
    return n


def _breakout_volume_entry_base(
    breakout: bool,
    volume_spike: bool,
    trend_confirmation: bool,
    require_volume_spike: bool,
) -> bool:
    """
    breakout_volume_* modları için ortak giriş çekirdeği.
    require_volume_spike True iken: breakout AND volume_spike (trend tek başına yetmez).
    False iken (geri uyum): breakout AND (volume_spike OR trend_confirmation).
    """
    if require_volume_spike:
        return breakout and volume_spike
    return breakout and (volume_spike or trend_confirmation)


def compute_raw_signals_from_row(
    row: pd.Series,
    volume_spike_multiplier: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Tek bir satır (DataFrame row) için ham sinyalleri hesaplar.

    Beklenen kolonlar: Close, Volume, SMA20, SMA50, RSI14, PrevHigh20, PrevAvgVolume20.
    Eşikler config (DATA_SETTINGS) ile uyumludur:
    - breakout: Close > PrevHigh20
    - volume_spike: Volume > volume_spike_multiplier × PrevAvgVolume20 (PrevAvgVolume20 > 0 ise)
    - rsi_oversold: RSI14 < 30
    - trend_confirmation: SMA20 > SMA50
    - alpha_pead_v1: pead_v1_entry (GapUp%, volume_ratio, close > önceki kapanış; opsiyonel güçlü gün)
    """
    breakout = False
    if pd.notna(row.get("PrevHigh20")):
        close = float(row["Close"])
        breakout = close > float(row["PrevHigh20"])

    multiplier = (
        volume_spike_multiplier
        if volume_spike_multiplier is not None
        else DATA_SETTINGS.volume_spike_multiplier
    )
    avg_volume20 = (
        float(row["PrevAvgVolume20"])
        if pd.notna(row.get("PrevAvgVolume20"))
        else None
    )
    volume_spike = False
    if avg_volume20 is not None and avg_volume20 > 0 and pd.notna(row.get("Volume")):
        volume_spike = float(row["Volume"]) > multiplier * avg_volume20

    rsi14 = float(row["RSI14"]) if pd.notna(row.get("RSI14")) else None
    rsi_oversold = bool(rsi14 is not None and rsi14 < 30)

    sma20 = float(row["SMA20"]) if pd.notna(row.get("SMA20")) else None
    sma50 = float(row["SMA50"]) if pd.notna(row.get("SMA50")) else None
    trend_confirmation = bool(sma20 is not None and sma50 is not None and sma20 > sma50)
    close_val = float(row["Close"]) if pd.notna(row.get("Close")) else None
    price_above_sma50 = bool(close_val is not None and sma50 is not None and close_val > sma50)

    # breakout_volume_low_vol: mevcut 20g volatilite, son 60g medyanın üstünde değil
    vol20 = row.get("Vol20")
    vol20_med = row.get("Vol20Median60")
    low_vol_ok = False
    if pd.notna(vol20) and pd.notna(vol20_med) and float(vol20_med) > 0:
        low_vol_ok = float(vol20) <= float(vol20_med)

    # breakout_volume_semis_cycle: SMH > SMA200 (deneyde experiment_runner tarafından eklenir)
    semis_cycle_bull = bool(row.get("semis_cycle_bull", False) is True)
    # breakout_volume_momentum_exit_smh50: SMH > SMA50 (experiment_runner tarafından eklenir)
    smh_above_sma50 = bool(row.get("smh_above_sma50", False) is True)
    # breakout_volume_momentum_exit_spy200: SPY > SMA200 (experiment_runner tarafından eklenir)
    spy_above_sma200 = bool(row.get("spy_above_sma200", False) is True)

    # alpha_v1: kolon yoksa True (eski modlar etkilenmesin); kolon varsa değer kullanılır
    def _pass3(key: str) -> bool:
        if key not in row.index:
            return True
        v = row.get(key)
        if v is None or (isinstance(v, (float, int)) and pd.isna(v)):
            return False
        return bool(v)

    market_spy_above_sma50 = _pass3("market_spy_above_sma50")
    vol_tradeable = _pass3("vol_tradeable")
    alpha_quality_pass = _pass3("alpha_quality_pass")

    pead = _pead_v1_components_from_row(row)

    out: Dict[str, Any] = {
        "breakout": breakout,
        "volume_spike": volume_spike,
        "rsi_oversold": rsi_oversold,
        "trend_confirmation": trend_confirmation,
        "price_above_sma50": price_above_sma50,
        "low_vol_ok": low_vol_ok,
        "semis_cycle_bull": semis_cycle_bull,
        "smh_above_sma50": smh_above_sma50,
        "spy_above_sma200": spy_above_sma200,
        "market_spy_above_sma50": market_spy_above_sma50,
        "vol_tradeable": vol_tradeable,
        "alpha_quality_pass": alpha_quality_pass,
    }
    out.update(pead)
    return out


def entry_condition_met(
    breakout: bool,
    volume_spike: bool,
    trend_confirmation: bool,
    strategy_mode: str,
    price_above_sma50: bool = False,
    breakout_confirmed: bool = False,
    low_vol_ok: bool = False,
    semis_cycle_bull: bool = False,
    smh_above_sma50: bool = False,
    spy_above_sma200: bool = False,
    market_spy_above_sma50: bool = True,
    vol_tradeable: bool = True,
    alpha_quality_pass: bool = True,
    pead_v1_entry: bool = False,
    require_volume_spike: bool = True,
) -> bool:
    """
    Seçilen strateji moduna göre giriş koşulunun sağlanıp sağlanmadığını döndürür.

    Modlar (config.settings.VALID_STRATEGY_MODES ile uyumlu):
    - breakout_only: sadece breakout
    - breakout_and_trend: breakout ve trend_confirmation
    - breakout_and_volume: breakout ve volume_spike
    - volume_and_trend: volume_spike ve trend_confirmation
    - breakout_volume_trend: breakout + volume + trend_confirmation + price_above_sma50
    - breakout_volume_confirmed: breakout + volume + breakout_confirmed (next bar close above level)
    - breakout_volume_low_vol: breakout + volume + low_vol_ok (vol not abnormally high)
    - breakout_volume_semis_cycle: breakout + volume + semis_cycle_bull (SMH > SMA200)
    - breakout_volume_trailing_stop / atr_stop / momentum_exit: giriş çekirdeği require_volume_spike'a bağlı
      (varsayılan: breakout + volume_spike; trend yalnız başına yetmez)
    - breakout_volume_momentum_exit_semis_cycle / smh50 / spy200: aynı çekirdek + sektör/endeks şartı
    - breakout_volume_momentum_exit_alpha_v1: çekirdek + SPY>SMA50 + vol bandı + RS/momentum kalite
    - alpha_pead_v1: yalnızca PEAD-proksi sinyal (gap + volume_ratio + önceki tepe üstü kapanış)
    - require_volume_spike: baseline signals.require_volume_spike ile uyumlu; False ise eski OR-trend gevşetmesi
    """
    mode = (strategy_mode or "").strip().lower()
    if mode == "alpha_pead_v1":
        return bool(pead_v1_entry)
    if mode == "breakout_only":
        return breakout
    if mode == "breakout_and_trend":
        return breakout and trend_confirmation
    if mode == "breakout_and_volume":
        return breakout and volume_spike
    if mode in ("breakout_volume_trailing_stop", "breakout_volume_atr_stop", "breakout_volume_momentum_exit"):
        return _breakout_volume_entry_base(
            breakout, volume_spike, trend_confirmation, require_volume_spike
        )
    if mode == "breakout_volume_momentum_exit_semis_cycle":
        return (
            _breakout_volume_entry_base(
                breakout, volume_spike, trend_confirmation, require_volume_spike
            )
            and semis_cycle_bull
        )
    if mode == "breakout_volume_momentum_exit_smh50":
        return (
            _breakout_volume_entry_base(
                breakout, volume_spike, trend_confirmation, require_volume_spike
            )
            and smh_above_sma50
        )
    if mode == "breakout_volume_momentum_exit_spy200":
        return (
            _breakout_volume_entry_base(
                breakout, volume_spike, trend_confirmation, require_volume_spike
            )
            and spy_above_sma200
        )
    if mode == "breakout_volume_momentum_exit_alpha_v1":
        return (
            _breakout_volume_entry_base(
                breakout, volume_spike, trend_confirmation, require_volume_spike
            )
            and market_spy_above_sma50
            and vol_tradeable
            and alpha_quality_pass
        )
    if mode == "volume_and_trend":
        return volume_spike and trend_confirmation
    if mode == "breakout_volume_trend":
        return breakout and volume_spike and trend_confirmation and price_above_sma50
    if mode == "breakout_volume_confirmed":
        return breakout and volume_spike and breakout_confirmed
    if mode == "breakout_volume_low_vol":
        return breakout and volume_spike and low_vol_ok
    if mode == "breakout_volume_semis_cycle":
        return breakout and volume_spike and semis_cycle_bull
    # Bilinmeyen mod: üçü birden (mevcut backtest varsayılanı)
    return breakout and volume_spike and trend_confirmation


def check_pead_signal(
    ticker: str,
    signal_date: date,
    price_data: pd.DataFrame,
    earnings_surprise: float,
    vix_value: float,
    params: dict,
) -> dict:
    """
    PEAD sinyal kontrolü.
    Döndürür:
      {
        "signal": True/False,
        "surprise": float,
        "mom20": float,
        "vix": float,
        "reason": str
      }
    """
    out = {
        "signal": False,
        "surprise": None,
        "mom20": None,
        "vix": None,
        "reason": "",
    }
    try:
        sur = float(earnings_surprise)
        vix = float(vix_value)
    except (TypeError, ValueError):
        out["reason"] = "invalid_inputs"
        return out
    out["surprise"] = sur
    out["vix"] = vix

    min_sur = float(params.get("min_earnings_surprise_pct", 5.0))
    mom_min = float(params.get("momentum_20d_min", -10.0))
    mom_max = float(params.get("momentum_20d_max", 0.0))
    vix_th = float(params.get("vix_threshold", 20.0))

    if vix >= vix_th:
        out["reason"] = "vix_filter"
        return out
    if sur <= min_sur:
        out["reason"] = "low_surprise"
        return out
    if price_data is None or price_data.empty or "Close" not in price_data.columns:
        out["reason"] = "missing_price_data"
        return out
    idx = pd.to_datetime(price_data.index).tz_localize(None).normalize()
    sdt = pd.Timestamp(signal_date).normalize()
    pos = idx.get_indexer([sdt])[0]
    if pos < 20:
        out["reason"] = "insufficient_history"
        return out
    close_now = float(price_data["Close"].iloc[pos - 1])
    close_20 = float(price_data["Close"].iloc[pos - 20])
    if close_20 <= 0:
        out["reason"] = "invalid_close_20"
        return out
    mom20 = (close_now / close_20 - 1.0) * 100.0
    out["mom20"] = mom20
    if not (mom_min < mom20 <= mom_max):
        out["reason"] = "momentum_filter"
        return out
    out["signal"] = True
    out["reason"] = "ok"
    return out


# Çok katmanlı PEAD (strategy_tiers) ile aynı momentum tanımı; yüzde getiri.
PEAD_TIER_ORDER: Tuple[str, ...] = ("pead_high", "pead_medium", "pead_low")

PEAD_TIER_TO_CONFIDENCE: Dict[str, str] = {
    "pead_high": "high",
    "pead_medium": "medium",
    "pead_low": "low",
}


def compute_pead_momentum_pct(signal_date: date, price_data: pd.DataFrame) -> Optional[float]:
    """
    check_pead_signal ile aynı 20 günlük momentum (yüzde).
    Veri yetersizse None.
    """
    if price_data is None or price_data.empty or "Close" not in price_data.columns:
        return None
    idx = pd.to_datetime(price_data.index).tz_localize(None).normalize()
    sdt = pd.Timestamp(signal_date).normalize()
    pos = idx.get_indexer([sdt])[0]
    if pos < 20:
        return None
    close_now = float(price_data["Close"].iloc[pos - 1])
    close_20 = float(price_data["Close"].iloc[pos - 20])
    if close_20 <= 0:
        return None
    return (close_now / close_20 - 1.0) * 100.0


def _tier_scalar_to_percent(val: Any) -> float:
    """
    YAML'deki oran (ör. 0.05, -0.10) veya doğrudan yüzde (5.0, -10.0) birimini yüzde puana çevirir.
    earnings_data / check_pead_signal ile uyumlu (sürpriz ve mom yüzde).
    """
    v = float(val)
    if v == 0.0:
        return 0.0
    if -1.0 <= v <= 1.0:
        return v * 100.0
    return v


def tier_surprise_momentum_ok(
    sur_pct: float,
    mom20_pct: Optional[float],
    tier: Dict[str, Any],
) -> bool:
    """Sürpriz + momentum eşikleri (VIX hariç)."""
    if mom20_pct is None:
        return False
    smin_raw = tier.get("surprise_min", 0.0)
    smin = _tier_scalar_to_percent(smin_raw)
    if float(smin_raw) == 0.0:
        if sur_pct <= 0.0:
            return False
    else:
        if sur_pct <= smin:
            return False
    mm = _tier_scalar_to_percent(tier.get("mom20_min", -10.0))
    mx = _tier_scalar_to_percent(tier.get("mom20_max", 0.0))
    return bool(mm < mom20_pct <= mx)


def tier_vix_ok(vix_opt: Optional[float], tier: Dict[str, Any]) -> bool:
    """Tier VIX tavanı: vix_max yoksa VIX kısıtı uygulanmaz."""
    vmax = tier.get("vix_max", None)
    if vmax is None:
        return True
    if vix_opt is None:
        return False
    return float(vix_opt) < float(vmax)


def tier_matches_pead(
    sur_pct: float,
    mom20_pct: Optional[float],
    vix_opt: Optional[float],
    tier: Dict[str, Any],
) -> bool:
    """Tek bir strategy_tiers alt bloğu için tam PEAD eşleşmesi."""
    if not tier_surprise_momentum_ok(sur_pct, mom20_pct, tier):
        return False
    return tier_vix_ok(vix_opt, tier)


def count_pead_vix_blocks_per_tier(
    sur_pct: float,
    mom20_pct: Optional[float],
    vix_opt: Optional[float],
    strategy_tiers: Dict[str, Any],
) -> Dict[str, int]:
    """
    Sürpriz+momentum tier'i geçer ama VIX yüzünden o tier reddedilen ticker sayımı (tier başına).
    """
    say: Dict[str, int] = {k: 0 for k in PEAD_TIER_ORDER}
    for tier_key in PEAD_TIER_ORDER:
        tier = strategy_tiers.get(tier_key)
        if not isinstance(tier, dict):
            continue
        if not tier_surprise_momentum_ok(sur_pct, mom20_pct, tier):
            continue
        if tier_vix_ok(vix_opt, tier):
            continue
        say[tier_key] += 1
    return say


def resolve_pead_tier(
    signal_date: date,
    price_data: pd.DataFrame,
    earnings_surprise_pct: float,
    vix_opt: Optional[float],
    strategy_tiers: Dict[str, Any],
    mom20_precalc: Optional[float] = None,
) -> Optional[Tuple[str, str, float, float]]:
    """
    En yüksek güven tier'ından başlayarak ilk eşleşeni döndürür.
    Dönüş: (tier_key, confidence_level, weight_multiplier, mom20_pct)
    """
    mom20 = mom20_precalc if mom20_precalc is not None else compute_pead_momentum_pct(signal_date, price_data)
    if mom20 is None:
        return None
    sur = float(earnings_surprise_pct)
    for tier_key in PEAD_TIER_ORDER:
        tier = strategy_tiers.get(tier_key)
        if not isinstance(tier, dict):
            continue
        if tier_matches_pead(sur, mom20, vix_opt, tier):
            conf = PEAD_TIER_TO_CONFIDENCE.get(tier_key, tier_key.replace("pead_", ""))
            w = float(tier.get("weight_multiplier", 1.0))
            return (tier_key, conf, w, mom20)
    return None


# --- Fiyat tabanlı ikinci alpha katmanı (PEAD'den bağımsız) ---

PRICE_SIGNAL_BREAKOUT = "breakout_continuation"
PRICE_SIGNAL_PULLBACK = "pullback_reversal"
PRICE_SIGNAL_MEAN_REV = "mean_reversion_bounce"

# Öncelik: düşük sayı = önce seçilir (breakout > pullback > mean_reversion)
_PRICE_PRIORITY: Dict[str, int] = {
    PRICE_SIGNAL_BREAKOUT: 1,
    PRICE_SIGNAL_PULLBACK: 2,
    PRICE_SIGNAL_MEAN_REV: 3,
}


def detect_price_signals(
    df: pd.DataFrame,
    signal_date: Optional[date] = None,
    volume_multiplier: float = 1.2,
    rsi_oversold_max: float = 30.0,
) -> List[Dict[str, Any]]:
    """
    OHLCV + göstergeli DataFrame üzerinde günlük fiyat sinyalleri.

    Dönüş: 0 veya 1 öğe (aynı gün için tek en yüksek öncelikli sinyal).
    Her öğe: strategy_type, signal_subtype, confidence_level.
    """
    if df is None or df.empty or "Close" not in df.columns or "Volume" not in df.columns:
        return []

    idx = pd.to_datetime(df.index).tz_localize(None).normalize()
    if signal_date is None:
        pos = len(idx) - 1
    else:
        sdt = pd.Timestamp(signal_date).normalize()
        pos = int(idx.get_indexer([sdt])[0])
    if pos < 0 or pos < 20:
        return []

    close_s = df["Close"]
    vol_s = df["Volume"]
    c_now = float(close_s.iloc[pos])
    c_prev = float(close_s.iloc[pos - 1])

    def _avg_vol_20() -> Optional[float]:
        sl = vol_s.iloc[pos - 20 : pos]
        if len(sl) < 20:
            return None
        m = float(sl.mean())
        return m if m > 0 else None

    def _vol_spike() -> bool:
        av = _avg_vol_20()
        if av is None:
            return False
        return float(vol_s.iloc[pos]) > float(volume_multiplier) * av

    avg_v = _avg_vol_20()
    vol_ok_pullback = avg_v is not None and float(vol_s.iloc[pos]) > float(volume_multiplier) * avg_v

    open_col = df["Open"] if "Open" in df.columns else None
    yesil = False
    if open_col is not None and pd.notna(open_col.iloc[pos]):
        yesil = float(open_col.iloc[pos]) < c_now
    else:
        yesil = c_now > c_prev

    # 3 gün üst üste düşüş (kapanışlar azalıyor), ardından bugün yukarı
    uc_gun_asagi = False
    if pos >= 4:
        c4 = float(close_s.iloc[pos - 4])
        c3 = float(close_s.iloc[pos - 3])
        c2 = float(close_s.iloc[pos - 2])
        c1 = float(close_s.iloc[pos - 1])
        uc_gun_asagi = c3 < c4 and c2 < c3 and c1 < c2
    pullback_ok = (
        uc_gun_asagi
        and yesil
        and c_now > c_prev
        and vol_ok_pullback
    )

    prev_high = df.get("PrevHigh20")
    prev_avg_vol = df.get("PrevAvgVolume20")
    breakout_ok = False
    if (
        prev_high is not None
        and pd.notna(prev_high.iloc[pos])
        and prev_avg_vol is not None
        and pd.notna(prev_avg_vol.iloc[pos])
        and float(prev_avg_vol.iloc[pos]) > 0
    ):
        ph = float(prev_high.iloc[pos])
        pav = float(prev_avg_vol.iloc[pos])
        breakout_ok = c_now > ph and float(vol_s.iloc[pos]) > float(volume_multiplier) * pav
    elif pos >= 20:
        roll_mx = float(close_s.iloc[pos - 20 : pos].max())
        breakout_ok = c_now > roll_mx and _vol_spike()

    rsi_col = df.get("RSI14")
    rsi_ok = False
    if rsi_col is not None and pd.notna(rsi_col.iloc[pos]):
        rsi_ok = float(rsi_col.iloc[pos]) < float(rsi_oversold_max)
    mean_rev_ok = rsi_ok and c_now > c_prev and yesil

    adaylar: List[Tuple[int, Dict[str, Any]]] = []
    if breakout_ok:
        adaylar.append(
            (
                _PRICE_PRIORITY[PRICE_SIGNAL_BREAKOUT],
                {
                    "strategy_type": "price_action",
                    "signal_subtype": PRICE_SIGNAL_BREAKOUT,
                    "confidence_level": "medium",
                },
            )
        )
    if pullback_ok:
        adaylar.append(
            (
                _PRICE_PRIORITY[PRICE_SIGNAL_PULLBACK],
                {
                    "strategy_type": "price_action",
                    "signal_subtype": PRICE_SIGNAL_PULLBACK,
                    "confidence_level": "medium",
                },
            )
        )
    if mean_rev_ok:
        adaylar.append(
            (
                _PRICE_PRIORITY[PRICE_SIGNAL_MEAN_REV],
                {
                    "strategy_type": "price_action",
                    "signal_subtype": PRICE_SIGNAL_MEAN_REV,
                    "confidence_level": "low",
                },
            )
        )
    if not adaylar:
        return []
    adaylar.sort(key=lambda x: x[0])
    kazanan = adaylar[0][1]
    return [kazanan]
