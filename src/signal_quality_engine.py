from __future__ import annotations

"""
Sinyal Kalite Motoru (v1).

Amaç:
- Günlük / araştırma sinyallerini, mevcut indikatör ve filtre kolonlarını kullanarak
  basit ama pratik bir kalite skoru ile derecelendirmek.
- Gürültülü / zayıf setupları işaretleyip (ve tercihen eleyip) portföy katmanına
  daha seçici bir sinyal akışı sağlamak.

Notlar:
- Bu sürüm MLİ kullanmaz, tamamen deterministik ve açıklanabilir kurallara dayanır.
- Var olan kolonları (breakout_strength, volume_ratio, trend_strength,
  market_regime_pass, relative_strength_pass vb.) yeniden kullanır.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import pandas as pd


QUALITY_HIGH = "HIGH"
QUALITY_MEDIUM = "MEDIUM"
QUALITY_LOW = "LOW"


@dataclass
class SignalQualityConfig:
    """Sinyal kalite motorunun temel ayarları."""

    use_filter: bool = True
    min_quality_score: float = 0.5
    # Sert ret kuralları
    hard_reject_on_regime_fail: bool = True
    hard_reject_on_relative_strength_fail: bool = True
    min_volume_ratio: float = 1.5
    min_trend_strength: float = 1.0
    min_breakout_strength: float = 0.0


def _safe_float(val: Any) -> float:
    try:
        if val is None:
            return float("nan")
        return float(val)
    except Exception:  # noqa: BLE001
        return float("nan")


def _score_volume_quality(volume_ratio: float, cfg: SignalQualityConfig) -> Tuple[float, List[str]]:
    """Hacim kalitesi: volume_ratio'ya göre 0–1 arası skor ve uyarılar."""
    reasons: List[str] = []
    vr = volume_ratio
    if pd.isna(vr):
        return 0.0, ["volume_ratio_yok"]
    if vr < cfg.min_volume_ratio:
        reasons.append("yetersiz_hacim_spike")
    if vr >= 3.0:
        score = 1.0
    elif vr >= 2.0:
        score = 0.8
    elif vr >= cfg.min_volume_ratio:
        score = 0.5
    else:
        score = 0.1
    return score, reasons


def _score_breakout_quality(breakout_strength: float, cfg: SignalQualityConfig) -> Tuple[float, List[str]]:
    """
    Breakout kalitesi:
    - Küçük ama anlamlı kırılmalar pozitif.
    - Aşırı gap / aşırı uzak kırılmalar için ceza.
    """
    reasons: List[str] = []
    bs = breakout_strength
    if pd.isna(bs):
        return 0.0, ["breakout_strength_yok"]
    if bs <= cfg.min_breakout_strength:
        reasons.append("breakout_yok_veya_negatif")
        return 0.0, reasons

    # Temel pozitiflik
    if bs >= 0.03:
        base = 1.0
    elif bs >= 0.015:
        base = 0.7
    else:
        base = 0.4

    # Aşırı gap cezası (örneğin >8% üstü)
    if bs >= 0.08:
        base -= 0.3
        reasons.append("asiri_gap_breakout")
    return max(base, 0.0), reasons


def _score_trend_health(trend_strength: float, cfg: SignalQualityConfig) -> Tuple[float, List[str]]:
    """
    Trend sağlığı:
    - trend_strength ~ Close / SMA50 oranı olarak beklenir.
    """
    reasons: List[str] = []
    ts = trend_strength
    if pd.isna(ts):
        return 0.0, ["trend_strength_yok"]
    if ts < cfg.min_trend_strength:
        reasons.append("fiyat_sma50_altinda")
        return 0.0, reasons
    if ts >= 1.08:
        return 1.0, reasons
    if ts >= 1.04:
        return 0.8, reasons
    if ts >= 1.02:
        return 0.6, reasons
    return 0.4, reasons


def _score_regime_and_relative_strength(
    market_regime_pass: bool, relative_strength_pass: bool, cfg: SignalQualityConfig
) -> Tuple[float, List[str], List[str]]:
    """
    Rejim ve göreli güç:
    - Her ikisi de True ise güçlü bağlam (1.0).
    - Sadece biri True ise orta bağlam (0.5–0.7).
    - İkisi de False ise zayıf (0.0).
    """
    reject_reasons: List[str] = []
    soft_reasons: List[str] = []
    if not market_regime_pass and cfg.hard_reject_on_regime_fail:
        reject_reasons.append("piyasa_rejimi_uygunsuz")
    if not relative_strength_pass and cfg.hard_reject_on_relative_strength_fail:
        reject_reasons.append("goreli_guc_filtre_basarisiz")

    if market_regime_pass and relative_strength_pass:
        score = 1.0
    elif market_regime_pass or relative_strength_pass:
        score = 0.6
        if not market_regime_pass:
            soft_reasons.append("rejim_zayif_ama_rs_pozitif")
        else:
            soft_reasons.append("rejim_pozitif_ama_rs_zayif")
    else:
        score = 0.2
        soft_reasons.append("rejim_ve_rs_zayif")
    return score, reject_reasons, soft_reasons


def _bucket_from_score(score: float) -> str:
    if pd.isna(score):
        return QUALITY_LOW
    if score >= 0.8:
        return QUALITY_HIGH
    if score >= 0.5:
        return QUALITY_MEDIUM
    return QUALITY_LOW


def score_signals(df: pd.DataFrame, cfg: SignalQualityConfig | None = None) -> pd.DataFrame:
    """
    Verilen sinyal DataFrame'i için kalite skorlarını hesaplar.

    Beklenen kolonlar (hepsi zorunlu değildir, yoksa skorlar kısmen 0 olur):
    - breakout_strength
    - volume_ratio
    - trend_strength
    - market_regime_pass
    - relative_strength_pass
    """
    if df.empty:
        return df.copy()
    cfg = cfg or SignalQualityConfig()

    rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        breakout_strength = _safe_float(row.get("breakout_strength"))
        volume_ratio = _safe_float(row.get("volume_ratio"))
        trend_strength = _safe_float(row.get("trend_strength"))
        market_regime_pass = bool(row.get("market_regime_pass", True))
        relative_strength_pass = bool(row.get("relative_strength_pass", True))

        vol_score, vol_reasons = _score_volume_quality(volume_ratio, cfg)
        brk_score, brk_reasons = _score_breakout_quality(breakout_strength, cfg)
        trend_score, trend_reasons = _score_trend_health(trend_strength, cfg)
        ctx_score, hard_reject_reasons, soft_ctx_reasons = _score_regime_and_relative_strength(
            market_regime_pass, relative_strength_pass, cfg
        )

        # Ağırlıklı ortalama — deterministik, sade
        # Bağlam biraz daha ağır basıyor, ardından breakout ve hacim.
        score_components = {
            "ctx": ctx_score,
            "breakout": brk_score,
            "volume": vol_score,
            "trend": trend_score,
        }
        quality_score = (
            0.35 * ctx_score
            + 0.25 * brk_score
            + 0.25 * vol_score
            + 0.15 * trend_score
        )

        # Ret kuralları
        reject_reasons: List[str] = list(hard_reject_reasons)
        if volume_ratio < cfg.min_volume_ratio:
            reject_reasons.append("hacim_kalitesi_dusuk")
        if trend_strength < cfg.min_trend_strength:
            reject_reasons.append("trend_kalitesi_zayif")
        if breakout_strength <= cfg.min_breakout_strength:
            reject_reasons.append("breakout_yetersiz")

        all_soft_reasons: List[str] = []
        all_soft_reasons.extend(vol_reasons)
        all_soft_reasons.extend(brk_reasons)
        all_soft_reasons.extend(trend_reasons)
        all_soft_reasons.extend(soft_ctx_reasons)

        bucket = _bucket_from_score(quality_score)

        enriched = dict(row)
        enriched.update(
            {
                "quality_score": float(quality_score),
                "quality_bucket": bucket,
                "quality_ctx_score": float(ctx_score),
                "quality_breakout_score": float(brk_score),
                "quality_volume_score": float(vol_score),
                "quality_trend_score": float(trend_score),
                "quality_soft_reasons": ";".join(sorted(set(all_soft_reasons))) if all_soft_reasons else "",
                "quality_raw_components": score_components,
                "quality_raw_reject_reasons": ";".join(sorted(set(reject_reasons))) if reject_reasons else "",
            }
        )
        rows.append(enriched)

    return pd.DataFrame(rows, columns=list(rows[0].keys()))


def apply_signal_quality_filter(
    df: pd.DataFrame,
    cfg: SignalQualityConfig | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Skor hesaplar, opsiyonel olarak düşük kalite sinyalleri eler ve özet istatistik döner.

    Döndürür:
    - accepted_df: filtre sonrası kullanılacak sinyaller
    - rejected_df: elenen sinyaller
    - stats: metrikler (toplam, ortalama skor, ret nedenleri vb.)
    """
    if df.empty:
        return df.copy(), df.copy(), {
            "total_signals": 0,
            "accepted_signals": 0,
            "rejected_signals": 0,
            "avg_quality_score_all": None,
            "avg_quality_score_accepted": None,
            "reject_reasons_counts": {},
            "config": {},
        }

    cfg = cfg or SignalQualityConfig()
    scored = score_signals(df, cfg)

    if not cfg.use_filter:
        accepted_df = scored
        rejected_df = scored.iloc[0:0].copy()
    else:
        reject_flag = []
        for _, row in scored.iterrows():
            reasons: List[str] = []
            raw_reasons = str(row.get("quality_raw_reject_reasons", "") or "")
            if raw_reasons:
                reasons.extend([r for r in raw_reasons.split(";") if r])
            score_val = _safe_float(row.get("quality_score"))
            if score_val < cfg.min_quality_score:
                reasons.append("toplam_kalite_skoru_yetersiz")
            reject_flag.append(bool(reasons))
        scored = scored.assign(reject_flag=reject_flag)
        accepted_df = scored[~scored["reject_flag"]].copy()
        rejected_df = scored[scored["reject_flag"]].copy()

    # İstatistikler
    total = len(scored)
    acc = len(accepted_df)
    rej = len(rejected_df)
    avg_all = float(scored["quality_score"].mean()) if "quality_score" in scored.columns else None
    avg_acc = float(accepted_df["quality_score"].mean()) if acc > 0 else None

    reason_counts: Dict[str, int] = {}
    if not rejected_df.empty:
        for raw in rejected_df.get("quality_raw_reject_reasons", []):
            if not raw:
                continue
            for r in str(raw).split(";"):
                r = r.strip()
                if not r:
                    continue
                reason_counts[r] = reason_counts.get(r, 0) + 1
        # Ek olarak toplam_skor_eşiği retleri
        for _, row in rejected_df.iterrows():
            score_val = _safe_float(row.get("quality_score"))
            if score_val < cfg.min_quality_score:
                reason_counts["toplam_kalite_skoru_yetersiz"] = reason_counts.get(
                    "toplam_kalite_skoru_yetersiz", 0
                ) + 1

    stats = {
        "total_signals": int(total),
        "accepted_signals": int(acc),
        "rejected_signals": int(rej),
        "avg_quality_score_all": avg_all,
        "avg_quality_score_accepted": avg_acc,
        "reject_reasons_counts": reason_counts,
        "config": {
            "use_filter": cfg.use_filter,
            "min_quality_score": cfg.min_quality_score,
            "min_volume_ratio": cfg.min_volume_ratio,
            "min_trend_strength": cfg.min_trend_strength,
            "min_breakout_strength": cfg.min_breakout_strength,
            "hard_reject_on_regime_fail": cfg.hard_reject_on_regime_fail,
            "hard_reject_on_relative_strength_fail": cfg.hard_reject_on_relative_strength_fail,
        },
    }

    return accepted_df, rejected_df, stats


def evaluate_signal_quality(
    df: pd.DataFrame,
    use_filter: bool = True,
    min_quality_score: float = 0.5,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Dış arayüz için basit sarmalayıcı.

    Örnek:
    accepted, rejected, stats = evaluate_signal_quality(df, use_filter=True, min_quality_score=0.6)
    """
    cfg = SignalQualityConfig(use_filter=use_filter, min_quality_score=min_quality_score)
    return apply_signal_quality_filter(df, cfg)

