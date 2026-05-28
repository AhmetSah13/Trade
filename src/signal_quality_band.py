# -*- coding: utf-8 -*-
"""
Sinyal kalite bandı (core / expand / watch / reject) — kabul etiketi.

- Kalite skoru ve tier bilgisinden deterministik band atar.
- risk_engine ve unified_decision_engine girdi olarak kullanır; edge motoruna dokunmaz.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

BAND_CORE = "core"
BAND_EXPAND = "expand"
BAND_WATCH = "watch"
BAND_REJECT = "reject"


def merge_signal_quality_band_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """
    baseline config birleştirmesi.

    Geriye uyumluluk:
    - Eski ad: `signal_quality_band` bloğu ve `expand_observe_only`
    - Yeni ad: `signal_quality_bands` bloğu ve `expand_execution_enabled`
    """
    out: Dict[str, Any] = {
        # Admission etiketi kontrolü
        "enabled": False,
        # Expand yürütme kontrolü
        # İlk fazda varsayılan: expand yürütülmez (observe-only / kapalı).
        "expand_execution_enabled": False,
        # Artifact yazım gürültüsünü azaltmak için (mevcut CSV kolonu yine yazılır)
        "write_band_to_artifacts": True,
        # Thresholdler — muhafazakâr başlangıç
        "core_min_quality_score": 0.65,
        "expand_min_quality_score": 0.50,
        "watch_floor_quality_score": 0.35,
        "reject_floor_quality_score": 0.25,
        # Expand için hedef sermaye çarpanı
        "expand_multiplier": 0.35,
        "expand_global_reduce_multiplier": 0.5,
        "expand_min_position_risk_multiplier": 0.5,
        "reject_expand_when_probation": True,
        "reject_expand_when_risk_missing": True,
        # Geriye uyumluluk: risk_engine için eski param adı
        "expand_observe_only": True,

        # Dinamik expand (faz 3)
        "dynamic_expand_enabled": False,
        "dynamic_global_allow_factor": 1.0,
        "dynamic_global_reduce_factor": 0.5,
        "dynamic_min_final_expand_multiplier": 0.0,
        "dynamic_max_final_expand_multiplier": 0.35,
        "dynamic_risk_pressure_enabled": True,
        "dynamic_risk_pressure_throttle_high_threshold": 0.7,
        "dynamic_risk_pressure_normal_factor": 1.0,
        "dynamic_risk_pressure_high_factor": 0.5,
        "dynamic_drawdown_pressure_enabled": True,
        "dynamic_drawdown_pressure_elevated_threshold": 0.15,
        "dynamic_drawdown_pressure_normal_factor": 1.0,
        "dynamic_drawdown_pressure_elevated_factor": 0.5,
        # Performance basıncı: kod iskeleti var, varsayılan kapalı
        "dynamic_performance_pressure_enabled": False,
        "dynamic_performance_pressure_weak_threshold": 0.0,
        "dynamic_performance_pressure_normal_factor": 1.0,
        "dynamic_performance_pressure_weak_factor": 0.6,
        "dynamic_performance_pressure_no_data_factor": 1.0,

        # Adaptive expand (faz 4): kurallı base üretimi.
        # Not: Core davranışı etkilenmez; sadece `expand` bandı için base'yi değiştirir.
        "adaptive_expand_enabled": False,
        "adaptive_expand_default_base_multiplier": 0.35,
        "adaptive_expand_min_multiplier": 0.20,
        "adaptive_expand_max_multiplier": 0.60,
        "adaptive_expand_step_up": 0.05,
        "adaptive_expand_step_down": 0.05,
        "adaptive_expand_sufficient_trade_count": 10,
        "adaptive_expand_strong_avg_return_threshold": 0.01,
        "adaptive_expand_weak_avg_return_threshold": -0.005,
        "adaptive_expand_strong_win_rate_threshold": 0.55,
        "adaptive_expand_weak_win_rate_threshold": 0.45,
        "adaptive_expand_no_data_policy": "keep_default",
    }

    if not isinstance(user, Mapping):
        return out

    # Yeni anahtarları al (düz anahtarlar)
    for k, v in user.items():
        if v is None:
            continue
        if k in ("expand_execution_enabled", "write_band_to_artifacts"):
            out[k] = bool(v)
        elif k == "expand_observe_only":
            out["expand_observe_only"] = bool(v)
        else:
            out[k] = v

    # dynamic_expand alt bloğu
    de = user.get("dynamic_expand") if isinstance(user.get("dynamic_expand"), Mapping) else None
    if isinstance(de, Mapping):
        if de.get("enabled") is not None:
            out["dynamic_expand_enabled"] = bool(de.get("enabled"))
        if de.get("global_allow_factor") is not None:
            out["dynamic_global_allow_factor"] = de.get("global_allow_factor")
        if de.get("global_reduce_factor") is not None:
            out["dynamic_global_reduce_factor"] = de.get("global_reduce_factor")
        if de.get("min_final_expand_multiplier") is not None:
            out["dynamic_min_final_expand_multiplier"] = de.get("min_final_expand_multiplier")
        if de.get("max_final_expand_multiplier") is not None:
            out["dynamic_max_final_expand_multiplier"] = de.get("max_final_expand_multiplier")

        rp = de.get("risk_pressure") if isinstance(de.get("risk_pressure"), Mapping) else None
        if isinstance(rp, Mapping):
            if rp.get("enabled") is not None:
                out["dynamic_risk_pressure_enabled"] = bool(rp.get("enabled"))
            if rp.get("throttle_high_threshold") is not None:
                out["dynamic_risk_pressure_throttle_high_threshold"] = rp.get("throttle_high_threshold")
            if rp.get("normal_factor") is not None:
                out["dynamic_risk_pressure_normal_factor"] = rp.get("normal_factor")
            if rp.get("high_factor") is not None:
                out["dynamic_risk_pressure_high_factor"] = rp.get("high_factor")

        dp = de.get("drawdown_pressure") if isinstance(de.get("drawdown_pressure"), Mapping) else None
        if isinstance(dp, Mapping):
            if dp.get("enabled") is not None:
                out["dynamic_drawdown_pressure_enabled"] = bool(dp.get("enabled"))
            if dp.get("elevated_threshold") is not None:
                out["dynamic_drawdown_pressure_elevated_threshold"] = dp.get("elevated_threshold")
            if dp.get("normal_factor") is not None:
                out["dynamic_drawdown_pressure_normal_factor"] = dp.get("normal_factor")
            if dp.get("elevated_factor") is not None:
                out["dynamic_drawdown_pressure_elevated_factor"] = dp.get("elevated_factor")

        pp = de.get("performance_pressure") if isinstance(de.get("performance_pressure"), Mapping) else None
        if isinstance(pp, Mapping):
            if pp.get("enabled") is not None:
                out["dynamic_performance_pressure_enabled"] = bool(pp.get("enabled"))
            if pp.get("weak_threshold") is not None:
                out["dynamic_performance_pressure_weak_threshold"] = pp.get("weak_threshold")
            if pp.get("normal_factor") is not None:
                out["dynamic_performance_pressure_normal_factor"] = pp.get("normal_factor")
            if pp.get("weak_factor") is not None:
                out["dynamic_performance_pressure_weak_factor"] = pp.get("weak_factor")
            if pp.get("no_data_factor") is not None:
                out["dynamic_performance_pressure_no_data_factor"] = pp.get("no_data_factor")

    # adaptive_expand alt bloğu
    ae = user.get("adaptive_expand") if isinstance(user, Mapping) else None
    if isinstance(ae, Mapping):
        if ae.get("enabled") is not None:
            out["adaptive_expand_enabled"] = bool(ae.get("enabled"))
        if ae.get("default_base_multiplier") is not None:
            out["adaptive_expand_default_base_multiplier"] = float(ae.get("default_base_multiplier"))
        if ae.get("min_multiplier") is not None:
            out["adaptive_expand_min_multiplier"] = float(ae.get("min_multiplier"))
        if ae.get("max_multiplier") is not None:
            out["adaptive_expand_max_multiplier"] = float(ae.get("max_multiplier"))
        if ae.get("step_up") is not None:
            out["adaptive_expand_step_up"] = float(ae.get("step_up"))
        if ae.get("step_down") is not None:
            out["adaptive_expand_step_down"] = float(ae.get("step_down"))
        if ae.get("sufficient_trade_count") is not None:
            out["adaptive_expand_sufficient_trade_count"] = int(ae.get("sufficient_trade_count"))
        if ae.get("strong_avg_return_threshold") is not None:
            out["adaptive_expand_strong_avg_return_threshold"] = float(ae.get("strong_avg_return_threshold"))
        if ae.get("weak_avg_return_threshold") is not None:
            out["adaptive_expand_weak_avg_return_threshold"] = float(ae.get("weak_avg_return_threshold"))
        if ae.get("strong_win_rate_threshold") is not None:
            out["adaptive_expand_strong_win_rate_threshold"] = float(ae.get("strong_win_rate_threshold"))
        if ae.get("weak_win_rate_threshold") is not None:
            out["adaptive_expand_weak_win_rate_threshold"] = float(ae.get("weak_win_rate_threshold"))
        if ae.get("no_data_policy") is not None:
            out["adaptive_expand_no_data_policy"] = str(ae.get("no_data_policy"))

    # Öncelik: expand_observe_only legacy iken, yeni expand_execution_enabled üstündür.
    if "expand_execution_enabled" in user and user.get("expand_execution_enabled") is not None:
        out["expand_observe_only"] = not bool(out.get("expand_execution_enabled"))
    elif "expand_observe_only" in user and user.get("expand_observe_only") is not None:
        out["expand_execution_enabled"] = not bool(out.get("expand_observe_only"))
    else:
        out["expand_execution_enabled"] = not bool(out.get("expand_observe_only"))

    return out


def _tier_num(row: Mapping[str, Any]) -> int:
    t = row.get("tier")
    if t is None or (isinstance(t, float) and pd.isna(t)):
        return 1
    try:
        return int(float(t))
    except (TypeError, ValueError):
        return 1


def _safe_qs(row: Mapping[str, Any]) -> float:
    # Geriye uyumluluk: bazı pipeline'larda kalite skoru `quality_score` yerine
    # `score` veya `ranking_score` kolonlarında bulunabilir.
    v = row.get("quality_score")
    if v is None or (isinstance(v, float) and pd.isna(v)):
        v = row.get("score")
    if v is None or (isinstance(v, float) and pd.isna(v)):
        v = row.get("ranking_score")
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def classify_row_signal_quality_band(row: Mapping[str, Any], cfg: Mapping[str, Any]) -> tuple[str, float, str]:
    """
    Tek satır için band ve çarpan döndürür: (band, multiplier, not).

    Tier 3 / watchlist → watch (yürütülemez).
    Tier 2 → expand.
    Tier 1 + enabled false → core (mevcut davranış korunur).
    Tier 1 + enabled true → skor eşiklerine göre core/expand/watch/reject.
    """
    cfg = merge_signal_quality_band_config(cfg)
    expand_mult = float(cfg.get("expand_multiplier", 0.35))
    expand_mult = max(0.0, min(1.0, expand_mult))

    st = str(row.get("strategy_type") or "").lower()
    ti = _tier_num(row)
    if ti >= 3 or st == "watchlist":
        return BAND_WATCH, 0.0, "tier3_veya_watchlist"
    if ti == 2:
        return BAND_EXPAND, expand_mult, "tier2_kosullu"

    # Tier 1
    if not bool(cfg.get("enabled", False)):
        return BAND_CORE, 1.0, "band_kapali_varsayilan_core"

    qs = _safe_qs(row)
    core_min = float(cfg.get("core_min_quality_score", 0.65))
    exp_min = float(cfg.get("expand_min_quality_score", 0.5))
    wf = float(cfg.get("watch_floor_quality_score", 0.35))
    rf = float(cfg.get("reject_floor_quality_score", 0.25))

    if pd.isna(qs):
        return BAND_REJECT, 0.0, "quality_score_yok"

    if qs >= core_min:
        return BAND_CORE, 1.0, f"qs>={core_min}"
    if qs >= exp_min:
        return BAND_EXPAND, expand_mult, f"{exp_min}<=qs<{core_min}"
    if qs >= wf:
        return BAND_WATCH, 0.0, f"{wf}<=qs<{exp_min}"
    if qs >= rf:
        return BAND_REJECT, 0.0, f"{rf}<=qs<{wf}"
    return BAND_REJECT, 0.0, f"qs<{rf}"


def assign_signal_quality_bands_to_dataframe(df: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
    """DataFrame'e signal_quality_band ve signal_band_multiplier kolonlarını ekler."""
    # Yeni/Eski config anahtar adlarını tolere eder.
    cfg_user = (
        params.get("signal_quality_bands")
        if isinstance(params.get("signal_quality_bands"), Mapping)
        else params.get("signal_quality_band")
    )
    cfg = merge_signal_quality_band_config(cfg_user)
    if df is None or df.empty:
        return df

    bands: List[str] = []
    mults: List[float] = []
    notes: List[str] = []
    for _, row in df.iterrows():
        b, m, n = classify_row_signal_quality_band(row.to_dict(), cfg)
        bands.append(b)
        mults.append(m)
        notes.append(n)

    out = df.copy()
    out["signal_quality_band"] = bands
    out["signal_band_multiplier"] = mults
    out["signal_quality_band_note"] = notes
    return out


def summarize_signal_quality_bands(df: pd.DataFrame) -> Dict[str, Any]:
    """CSV sonrası özet sayımlar (JSON artefakt için)."""
    if df is None or df.empty or "signal_quality_band" not in df.columns:
        return {
            "core": 0,
            "expand": 0,
            "watch": 0,
            "reject": 0,
            "rows": 0,
        }
    vc = df["signal_quality_band"].astype(str).str.lower().value_counts(dropna=False)
    return {
        "core": int(vc.get(BAND_CORE, 0)),
        "expand": int(vc.get(BAND_EXPAND, 0)),
        "watch": int(vc.get(BAND_WATCH, 0)),
        "reject": int(vc.get(BAND_REJECT, 0)),
        "rows": int(len(df)),
    }


def row_executable_for_risk(row: Mapping[str, Any], *, expand_observe_only: bool) -> tuple[bool, str]:
    """
    risk_engine onay kararı için: watch/reject ve (isteğe bağlı) expand gözlem modunda elenir.
    Kolon yoksa geriye uyumlu: yürütülebilir kabul.
    """
    b = str(row.get("signal_quality_band") or "").strip().lower()
    if not b:
        return True, ""
    if b in (BAND_WATCH, BAND_REJECT):
        return False, f"SIGNAL_QUALITY_BAND_{b.upper()}"
    if b == BAND_EXPAND and expand_observe_only:
        return False, "SIGNAL_QUALITY_BAND_EXPAND_OBSERVE_ONLY"
    return True, ""


__all__ = [
    "BAND_CORE",
    "BAND_EXPAND",
    "BAND_WATCH",
    "BAND_REJECT",
    "merge_signal_quality_band_config",
    "classify_row_signal_quality_band",
    "assign_signal_quality_bands_to_dataframe",
    "summarize_signal_quality_bands",
    "row_executable_for_risk",
]
