# -*- coding: utf-8 -*-
"""
Monitoring metrik geçmişinden kural tabanlı edge / ölçek kararı desteği.
Execution veya risk pipeline'ına müdahale etmez; yalnızca analiz raporu üretir.
"""

from __future__ import annotations

import csv
import json
import logging
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .monitoring_snapshot import DEFAULT_REPORTS_DIR, _safe_float, _safe_int

logger = logging.getLogger(__name__)

DEFAULT_HISTORY_DAYS = 30
DEFAULT_EDGE_POLICY: Dict[str, Any] = {
    "min_days_required": 10,
    "do_not_trade_edge_score_min": 0.12,
    # scale koşulları
    "scale_edge_score_min": 0.48,
    "scale_consistency_min": 0.48,
    "scale_risk_score_max": 0.42,
    # small_capital koşulları
    "small_cap_risk_score_min": 0.58,
    "small_cap_edge_score_min_when_risk_high": 0.22,
    "small_cap_edge_score_min_when_risk_ok": 0.28,
    "small_cap_risk_score_max_when_edge_mid": 0.55,
    "small_cap_edge_score_min_simple": 0.35,
}
EDGE_DECISION_LOG_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "days_analyzed",
    "edge_score",
    "edge_quality",
    "consistency_score",
    "risk_score",
    "overall_status",
    "confidence",
)

__all__ = [
    "load_monitoring_metrics_history",
    "compute_edge_metrics",
    "compute_edge_score",
    "compute_consistency_score",
    "compute_risk_score",
    "derive_edge_quality",
    "derive_overall_status",
    "derive_overall_status_with_details",
    "compute_confidence",
    "build_trend_analysis",
    "build_regime_notes",
    "derive_edge_warnings",
    "derive_edge_recommendations",
    "build_edge_decision_report",
    "render_edge_decision_markdown",
    "append_edge_decision_log_csv",
    "write_edge_decision_artifacts",
    "write_edge_decision_safe",
]


def _merge_tuning_cfg(tuning_cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "enabled": False,
        "mode": "conservative",
        "allow_softening_of_do_not_trade": False,
        # None => preset kullan (mode'a göre)
        "score_threshold_delta": None,
        "confirmation_requirement_delta": None,
        "soften_missing_data_blocks": False,
    }
    if isinstance(tuning_cfg, Mapping):
        out.update(dict(tuning_cfg))
    return out


def _preset_deltas(mode: str) -> Dict[str, Any]:
    m = str(mode or "").strip().lower()
    if m == "moderate":
        return {"score_threshold_delta": -0.03, "confirmation_requirement_delta": 0}
    # conservative
    return {"score_threshold_delta": -0.01, "confirmation_requirement_delta": 0}


def apply_edge_policy_tuning(
    *,
    base_policy: Mapping[str, Any],
    tuning_cfg: Optional[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Edge politikasını güvenli şekilde ayarlar.
    Varsayılan: tuning kapalı → birebir aynı davranış.
    """
    pol = dict(base_policy or {})
    t = _merge_tuning_cfg(tuning_cfg)
    if not bool(t.get("enabled")):
        return pol, {"enabled": False, "mode": str(t.get("mode") or "conservative"), "applied": {}}

    mode = str(t.get("mode") or "conservative")
    deltas = _preset_deltas(mode)
    # Kullanıcı delta verirse override eder
    if t.get("score_threshold_delta") is not None:
        deltas["score_threshold_delta"] = float(t.get("score_threshold_delta") or 0.0)
    if t.get("confirmation_requirement_delta") is not None:
        try:
            deltas["confirmation_requirement_delta"] = int(t.get("confirmation_requirement_delta") or 0)
        except (TypeError, ValueError):
            deltas["confirmation_requirement_delta"] = 0

    applied: Dict[str, Any] = {}

    # do_not_trade softening: explicit flag olmadan uygulanmaz
    if bool(t.get("allow_softening_of_do_not_trade")):
        base_thr = float(pol.get("do_not_trade_edge_score_min", 0.12))
        new_thr = max(0.0, min(1.0, base_thr + float(deltas.get("score_threshold_delta") or 0.0)))
        pol["do_not_trade_edge_score_min"] = new_thr
        applied["do_not_trade_edge_score_min"] = {"base": base_thr, "new": new_thr}

    # min_days: sadece rapor davranışı; BLOCK üretmez (paper_only'a iter). Yine de explicit ve küçük kalır.
    base_days = int(pol.get("min_days_required", 10))
    dd = int(deltas.get("confirmation_requirement_delta") or 0)
    if dd != 0:
        new_days = max(1, base_days + dd)
        pol["min_days_required"] = new_days
        applied["min_days_required"] = {"base": base_days, "new": new_days}

    return pol, {"enabled": True, "mode": mode, "applied": applied}


def derive_overall_status_with_details(
    edge_score: float,
    consistency_score: float,
    risk_score: float,
    days_count: int,
    *,
    base_min_days_required: int = 10,
    tuning_cfg: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    derive_overall_status ile aynı kural sırası; ek olarak hangi kuralın tetiklediğini ve kullanılan eşikleri döndürür.
    """
    base_policy = dict(DEFAULT_EDGE_POLICY)
    base_policy["min_days_required"] = int(base_min_days_required)
    pol, tuning = apply_edge_policy_tuning(base_policy=base_policy, tuning_cfg=tuning_cfg)

    min_days_required = int(pol.get("min_days_required", 10))
    do_not_trade_thr = float(pol.get("do_not_trade_edge_score_min", 0.12))

    details: Dict[str, Any] = {
        "overall_status": None,
        "rule_fired": None,
        "thresholds_used": {
            "min_days_required": min_days_required,
            "do_not_trade_edge_score_min": do_not_trade_thr,
            "scale_edge_score_min": float(pol.get("scale_edge_score_min", 0.48)),
            "scale_consistency_min": float(pol.get("scale_consistency_min", 0.48)),
            "scale_risk_score_max": float(pol.get("scale_risk_score_max", 0.42)),
            "small_cap_risk_score_min": float(pol.get("small_cap_risk_score_min", 0.58)),
            "small_cap_edge_score_min_when_risk_high": float(pol.get("small_cap_edge_score_min_when_risk_high", 0.22)),
            "small_cap_edge_score_min_when_risk_ok": float(pol.get("small_cap_edge_score_min_when_risk_ok", 0.28)),
            "small_cap_risk_score_max_when_edge_mid": float(pol.get("small_cap_risk_score_max_when_edge_mid", 0.55)),
            "small_cap_edge_score_min_simple": float(pol.get("small_cap_edge_score_min_simple", 0.35)),
        },
        "comparisons": {
            "days_count": int(days_count),
            "edge_score": float(edge_score),
            "consistency_score": float(consistency_score),
            "risk_score": float(risk_score),
        },
        "tuning": tuning,
    }

    if int(days_count) < min_days_required:
        details["overall_status"] = "paper_only"
        details["rule_fired"] = "min_days_required_not_met"
        return details

    if float(edge_score) < do_not_trade_thr:
        details["overall_status"] = "do_not_trade"
        details["rule_fired"] = "edge_score_below_do_not_trade_threshold"
        return details

    if (
        float(edge_score) >= float(pol.get("scale_edge_score_min", 0.48))
        and float(consistency_score) >= float(pol.get("scale_consistency_min", 0.48))
        and float(risk_score) <= float(pol.get("scale_risk_score_max", 0.42))
    ):
        details["overall_status"] = "scale"
        details["rule_fired"] = "scale_all_thresholds_met"
        return details

    if float(risk_score) >= float(pol.get("small_cap_risk_score_min", 0.58)) and float(edge_score) >= float(
        pol.get("small_cap_edge_score_min_when_risk_high", 0.22)
    ):
        details["overall_status"] = "small_capital"
        details["rule_fired"] = "risk_high_but_edge_ok_small_capital"
        return details

    if float(edge_score) >= float(pol.get("small_cap_edge_score_min_when_risk_ok", 0.28)) and float(risk_score) <= float(
        pol.get("small_cap_risk_score_max_when_edge_mid", 0.55)
    ):
        details["overall_status"] = "small_capital"
        details["rule_fired"] = "edge_mid_and_risk_ok_small_capital"
        return details

    if float(edge_score) >= float(pol.get("small_cap_edge_score_min_simple", 0.35)):
        details["overall_status"] = "small_capital"
        details["rule_fired"] = "edge_high_enough_small_capital"
        return details

    details["overall_status"] = "paper_only"
    details["rule_fired"] = "default_paper_only"
    return details


def load_monitoring_metrics_history(
    path: Optional[Path] = None,
    *,
    max_rows: int = DEFAULT_HISTORY_DAYS,
) -> List[Dict[str, Any]]:
    """monitoring_key_metrics.csv dosyasından son N satırı kronolojik sırayla döndürür."""
    pth = Path(path) if path else DEFAULT_REPORTS_DIR / "monitoring_key_metrics.csv"
    if not pth.exists() or pth.stat().st_size == 0:
        return []
    try:
        with pth.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except OSError as exc:
        logger.debug("load_monitoring_metrics_history: %s", exc)
        return []
    if not rows:
        return []
    if len(rows) > max_rows:
        rows = rows[-max_rows:]
    return [dict(r) for r in rows]


def _col_float(row: Mapping[str, Any], key: str) -> Optional[float]:
    v = row.get(key)
    if v is None or v == "":
        return None
    return _safe_float(v)


def _col_int(row: Mapping[str, Any], key: str) -> int:
    return _safe_int(row.get(key), 0)


def _series(rows: Sequence[Mapping[str, Any]], key: str) -> List[float]:
    out: List[float] = []
    for r in rows:
        v = _col_float(r, key)
        if v is not None:
            out.append(float(v))
    return out


def compute_edge_metrics(history_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Geçmiş satırlardan özet metrikler; forward alanlar varsa doldurulur."""
    rows = list(history_rows or [])
    n = len(rows)
    t1 = [_col_int(r, "tier1_count") for r in rows]
    sel = [_col_int(r, "selected_position_count") for r in rows]
    caps = _series(rows, "total_allocated_capital")
    th = _series(rows, "throttle_multiplier")
    thr = _series(rows, "recommended_min_breakout_strength")
    online_g = _series(rows, "online_global_threshold")

    # İsteğe bağlı forward outcome sütunları (CSV’ye ileride eklenebilir)
    ret5 = _series(rows, "avg_ret_5d")
    wr5 = _series(rows, "win_rate_5d")
    dd5 = _series(rows, "avg_drawdown_5d")
    has_forward = (
        n >= 2
        and len(ret5) >= 2
        and len(wr5) >= 2
        and len(dd5) >= 2
    )

    def _mean(xs: List[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    def _std(xs: List[float]) -> float:
        if len(xs) < 2:
            return 0.0
        return float(statistics.pstdev(xs))

    avg_t1 = _mean([float(x) for x in t1]) if t1 else 0.0
    std_t1 = _std([float(x) for x in t1]) if len(t1) > 1 else 0.0
    tier1_stability = std_t1 / max(avg_t1, 1e-6)

    avg_sel = _mean([float(x) for x in sel]) if sel else 0.0
    std_sel = _std([float(x) for x in sel]) if len(sel) > 1 else 0.0
    trade_frequency_stability = 1.0 / (1.0 + std_sel) if sel else 0.0

    avg_cap = _mean(caps) if caps else 0.0
    avg_throttle = _mean(th) if th else 1.0
    std_throttle = _std(th) if len(th) > 1 else 0.0

    tops = [str(r.get("top_strategy_by_weight") or "").strip() for r in rows]
    non_empty = [x for x in tops if x]
    uniq = len(set(non_empty))
    strategy_concentration = 1.0 - (uniq / max(len(non_empty), 1)) if non_empty else 0.0

    threshold_drift = 0.0
    if len(thr) >= 2:
        threshold_drift = float(thr[-1] - thr[0])

    out: Dict[str, Any] = {
        "days_count": n,
        "avg_tier1_per_day": avg_t1,
        "tier1_count_std": std_t1,
        "tier1_stability": tier1_stability,
        "avg_selected_positions": avg_sel,
        "selected_position_std": std_sel,
        "trade_frequency_stability": trade_frequency_stability,
        "avg_capital_usage": avg_cap,
        "avg_throttle": avg_throttle,
        "std_throttle": std_throttle,
        "strategy_concentration_avg": strategy_concentration,
        "threshold_drift": threshold_drift,
        "online_global_last": online_g[-1] if online_g else None,
        "recommended_threshold_last": thr[-1] if thr else None,
        "has_forward_metrics": has_forward,
    }
    if has_forward:
        out["avg_ret_5d"] = _mean(ret5)
        out["win_rate_5d"] = _mean(wr5)
        out["avg_drawdown_5d"] = _mean(dd5)
    else:
        out["avg_ret_5d"] = None
        out["win_rate_5d"] = None
        out["avg_drawdown_5d"] = None
    return out


def compute_edge_score(metrics: Mapping[str, Any]) -> float:
    """0–1 aralığına sıkıştırılmış edge skoru."""
    if bool(metrics.get("has_forward_metrics")):
        ar = _safe_float(metrics.get("avg_ret_5d"), 0.0) or 0.0
        wr = _safe_float(metrics.get("win_rate_5d"), 0.0) or 0.0
        dd = _safe_float(metrics.get("avg_drawdown_5d"), 0.0) or 0.0
        den = 1.0 + abs(dd)
        raw = (ar * wr) / den if den > 0 else 0.0
        # Tipik aralıkları 0–1 bandına taşı
        scaled = raw * 25.0
        return max(0.0, min(1.0, scaled))

    avg_sel = float(metrics.get("avg_selected_positions") or 0.0)
    cap = float(metrics.get("avg_capital_usage") or 0.0)
    thr = float(metrics.get("avg_throttle") or 0.0)
    conc = float(metrics.get("strategy_concentration_avg") or 0.0)
    term_sel = max(0.0, min(1.0, avg_sel / 5.0))
    term_cap = max(0.0, min(1.0, cap))
    term_thr = max(0.0, min(1.0, thr))
    term_div = max(0.0, min(1.0, 1.0 - conc))
    raw = term_sel * term_cap * term_thr * term_div
    return max(0.0, min(1.0, raw))


def _merge_edge_score_missing_policy_cfg(cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "enabled": False,
        "cap_usage_missing_mode": "neutral",  # neutral | partial_penalty | keep_zero
        "selected_positions_missing_mode": "neutral",  # neutral | partial_penalty | keep_zero
        "neutral_value": 0.5,
        "partial_penalty_value": 0.25,
    }
    if isinstance(cfg, Mapping):
        out.update(dict(cfg))
    return out


def compute_edge_score_with_details(
    metrics: Mapping[str, Any],
    *,
    missing_data_policy: Optional[Mapping[str, Any]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """
    edge_score + explainability.
    Varsayılan: compute_edge_score ile birebir.
    """
    # forward metrik varsa aynen koru
    if bool(metrics.get("has_forward_metrics")):
        s = float(compute_edge_score(metrics))
        return s, {
            "missing_inputs": [],
            "missing_data_policy_enabled": bool(_merge_edge_score_missing_policy_cfg(missing_data_policy).get("enabled")),
            "missing_data_fallback_applied": False,
        }

    cfg = _merge_edge_score_missing_policy_cfg(missing_data_policy)

    avg_sel = float(metrics.get("avg_selected_positions") or 0.0)
    cap = float(metrics.get("avg_capital_usage") or 0.0)
    thr = float(metrics.get("avg_throttle") or 0.0)
    conc = float(metrics.get("strategy_concentration_avg") or 0.0)

    term_sel = max(0.0, min(1.0, avg_sel / 5.0))
    term_cap = max(0.0, min(1.0, cap))
    term_thr = max(0.0, min(1.0, thr))
    term_div = max(0.0, min(1.0, 1.0 - conc))

    missing_inputs: list[str] = []
    applied: Dict[str, Any] = {}
    fallback_applied = False

    def _fallback(mode: str) -> float:
        m = str(mode or "").strip().lower()
        if m == "partial_penalty":
            return float(cfg.get("partial_penalty_value") or 0.25)
        if m == "neutral":
            return float(cfg.get("neutral_value") or 0.5)
        # keep_zero
        return 0.0

    if bool(cfg.get("enabled")):
        # 0 değerlerini "missing" gibi değerlendir (deadlock kırma)
        if cap == 0.0:
            missing_inputs.append("avg_capital_usage")
            fb = _fallback(cfg.get("cap_usage_missing_mode"))
            term_cap = max(0.0, min(1.0, float(fb)))
            applied["avg_capital_usage"] = {"mode": cfg.get("cap_usage_missing_mode"), "fallback": term_cap}
            fallback_applied = fallback_applied or (term_cap != 0.0)
        if avg_sel == 0.0:
            missing_inputs.append("avg_selected_positions")
            fb2 = _fallback(cfg.get("selected_positions_missing_mode"))
            term_sel = max(0.0, min(1.0, float(fb2)))
            applied["avg_selected_positions"] = {"mode": cfg.get("selected_positions_missing_mode"), "fallback": term_sel}
            fallback_applied = fallback_applied or (term_sel != 0.0)

    raw = term_sel * term_cap * term_thr * term_div
    score = max(0.0, min(1.0, raw))
    details = {
        "missing_inputs": list(missing_inputs),
        "missing_data_policy_enabled": bool(cfg.get("enabled")),
        "missing_data_fallback_applied": bool(fallback_applied),
        "fallbacks_applied": applied,
        "terms": {
            "term_sel": term_sel,
            "term_cap": term_cap,
            "term_thr": term_thr,
            "term_div": term_div,
        },
    }
    return float(score), details


def compute_consistency_score(metrics: Mapping[str, Any]) -> float:
    tier1_cv = float(metrics.get("tier1_stability") or 0.0)
    th_std = float(metrics.get("std_throttle") or 0.0)
    raw = 1.0 / (1.0 + tier1_cv + th_std)
    return max(0.0, min(1.0, raw))


def compute_risk_score(metrics: Mapping[str, Any]) -> float:
    avg_th = float(metrics.get("avg_throttle") or 1.0)
    conc = float(metrics.get("strategy_concentration_avg") or 0.0)
    dd = abs(_safe_float(metrics.get("avg_drawdown_5d"), 0.0) or 0.0)
    raw = (1.0 - max(0.0, min(1.0, avg_th))) + min(1.0, dd) + min(1.0, conc)
    return max(0.0, min(1.0, raw / 3.0))


def _merge_risk_missing_policy_cfg(cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "enabled": False,
        "mode": "zero",  # zero | neutral | partial_penalty
        "neutral_score": 0.5,
        "partial_penalty_score": 0.25,
        "require_minimum_present_inputs": 1,
        "preserve_hard_veto": True,
        "preserve_explicit_block_flags": True,
    }
    if isinstance(cfg, Mapping):
        out.update(dict(cfg))
    return out


def _detect_missing_risk_inputs(metrics: Mapping[str, Any]) -> list[str]:
    missing: list[str] = []
    for k in ("avg_throttle", "strategy_concentration_avg", "avg_drawdown_5d"):
        v = metrics.get(k)
        if v is None or v == "":
            missing.append(k)
    return missing


def _is_hard_risk_veto(metrics: Mapping[str, Any]) -> bool:
    # Edge metric kaynağında normalde veto bilgisi yok; ancak test/ileri genişleme için destek.
    return bool(metrics.get("hard_risk_veto")) or bool(metrics.get("risk_engine_halt")) or bool(metrics.get("trading_control_paused"))


def compute_risk_score_with_details(
    metrics: Mapping[str, Any],
    *,
    missing_data_policy: Optional[Mapping[str, Any]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """
    risk_score + explainability.
    Varsayılan davranış: compute_risk_score ile birebir.
    """
    base = float(compute_risk_score(metrics))
    cfg = _merge_risk_missing_policy_cfg(missing_data_policy)
    missing_inputs = _detect_missing_risk_inputs(metrics)
    present_inputs = 3 - len(missing_inputs)
    hard_veto = _is_hard_risk_veto(metrics)

    details: Dict[str, Any] = {
        "missing_inputs": list(missing_inputs),
        "missing_data_policy_enabled": bool(cfg.get("enabled")),
        "missing_data_policy_mode": str(cfg.get("mode") or "zero"),
        "missing_data_fallback_applied": False,
        "fallback_score_used": None,
        "hard_veto_preserved": bool(hard_veto) if bool(cfg.get("preserve_hard_veto", True)) else False,
        "require_minimum_present_inputs": int(cfg.get("require_minimum_present_inputs") or 1),
        "present_inputs_count": int(present_inputs),
    }

    if not bool(cfg.get("enabled")):
        return base, details

    if bool(cfg.get("preserve_hard_veto", True)) and hard_veto:
        return base, details

    # Missing-data-induced softening only if insufficient inputs
    req = int(cfg.get("require_minimum_present_inputs") or 1)
    if present_inputs < req:
        mode = str(cfg.get("mode") or "zero").strip().lower()
        if mode == "neutral":
            fb = float(cfg.get("neutral_score") or 0.5)
        elif mode == "partial_penalty":
            fb = float(cfg.get("partial_penalty_score") or 0.25)
        else:
            fb = base  # zero mode: keep current behavior

        details["missing_data_fallback_applied"] = True if mode in ("neutral", "partial_penalty") else False
        details["fallback_score_used"] = float(fb) if details["missing_data_fallback_applied"] else None
        return float(fb), details

    return base, details


def derive_edge_quality(edge_score: float) -> str:
    if edge_score < 0.1:
        return "none"
    if edge_score < 0.3:
        return "weak"
    if edge_score < 0.6:
        return "moderate"
    return "strong"


def derive_overall_status(
    edge_score: float,
    consistency_score: float,
    risk_score: float,
    days_count: int,
    *,
    min_days_required: int = 10,
) -> str:
    """Kural tabanlı genel durum; öncelik sırası sabit."""
    if days_count < min_days_required:
        return "paper_only"
    if edge_score < 0.12:
        return "do_not_trade"
    if (
        edge_score >= 0.48
        and consistency_score >= 0.48
        and risk_score <= 0.42
    ):
        return "scale"
    if risk_score >= 0.58 and edge_score >= 0.22:
        return "small_capital"
    if edge_score >= 0.28 and risk_score <= 0.55:
        return "small_capital"
    if edge_score >= 0.35:
        return "small_capital"
    return "paper_only"


def compute_confidence(
    days_count: int,
    consistency_score: float,
    *,
    adaptive_confidence: Optional[float] = None,
) -> float:
    base = min(1.0, days_count / 30.0) * consistency_score
    if adaptive_confidence is not None:
        ac = max(0.0, min(1.0, float(adaptive_confidence)))
        base = max(0.0, min(1.0, base * (0.5 + 0.5 * ac)))
    return max(0.0, min(1.0, base))


def _trend_label(last: float, prev_avg: float) -> str:
    if prev_avg <= 0:
        return "stabil"
    if last > prev_avg * 1.08:
        return "artan"
    if last < prev_avg * 0.92:
        return "azalan"
    return "stabil"


def build_trend_analysis(history_rows: Sequence[Mapping[str, Any]], metrics: Mapping[str, Any]) -> Dict[str, Any]:
    rows = list(history_rows or [])
    if len(rows) < 2:
        return {
            "tier1_trend": "yetersiz_veri",
            "throttle_trend": "yetersiz_veri",
            "capital_usage_trend": "yetersiz_veri",
            "threshold_trend": "yetersiz_veri",
            "son_karsilastirma": "son değer ile önceki dönem ortalaması",
        }

    def _last_vs_prev_avg(key: str) -> str:
        vals = [_col_float(r, key) for r in rows]
        nums = [v for v in vals if v is not None]
        if len(nums) < 2:
            return "stabil"
        last = nums[-1]
        prev = nums[:-1]
        tail = prev[-5:] if len(prev) >= 5 else prev
        avg_prev = sum(tail) / len(tail)
        return _trend_label(last, avg_prev)

    return {
        "tier1_trend": _last_vs_prev_avg("tier1_count"),
        "throttle_trend": _last_vs_prev_avg("throttle_multiplier"),
        "capital_usage_trend": _last_vs_prev_avg("total_allocated_capital"),
        "threshold_trend": _last_vs_prev_avg("recommended_min_breakout_strength"),
        "threshold_drift_ilk_son": float(metrics.get("threshold_drift") or 0.0),
    }


def build_regime_notes(
    history_rows: Sequence[Mapping[str, Any]],
    metrics: Mapping[str, Any],
) -> List[str]:
    """CSV’de rejim sütunu yoksa eşik ve online drift üzerinden kısa notlar."""
    notes: List[str] = []
    rows = list(history_rows or [])
    og = _safe_float(metrics.get("online_global_last"))
    rec = _safe_float(metrics.get("recommended_threshold_last"))
    if og is not None and rec is not None:
        if og > rec + 0.01:
            notes.append("Online global eşik, önerilen breakout eşiğinin üzerinde; seçicilik artmış olabilir.")
        elif og < rec - 0.01:
            notes.append("Online global eşik önerilenin altında; gevşeme veya hızlı uyum söz konusu olabilir.")
        else:
            notes.append("Online ve önerilen eşik hizalı görünüyor.")
    drift = float(metrics.get("threshold_drift") or 0.0)
    if drift > 0.02:
        notes.append("Önerilen eşik ilk günlere göre yukarı kaymış; sistem seçicileşiyor olabilir.")
    elif drift < -0.02:
        notes.append("Önerilen eşik aşağı kaymış; daha toleranslı giriş aralığı söz konusu olabilir.")
    if not notes and rows:
        notes.append("Rejim bazlı ayrı sütun yok; yalnızca özet eşik trendi kullanıldı.")
    return notes


def derive_edge_warnings(metrics: Mapping[str, Any]) -> List[str]:
    w: List[str] = []
    n = int(metrics.get("days_count") or 0)
    if n < 5:
        w.append("Yeterli günlük veri yok; sonuçlar düşük güvenle yorumlanmalı.")
    if float(metrics.get("avg_throttle") or 1.0) < 0.65:
        w.append("Throttle sürekli düşük; risk kısıtı baskın.")
    if float(metrics.get("strategy_concentration_avg") or 0.0) > 0.55:
        w.append("Strateji yoğunlaşması yüksek.")
    if float(metrics.get("avg_selected_positions") or 0.0) < 0.5 and n >= 5:
        w.append("Seçilen pozisyon sayısı çok düşük.")
    if float(metrics.get("tier1_stability") or 0.0) > 0.8:
        w.append("Tier 1 üretimi dalgalı; tutarlılık riski var.")
    return w


def derive_edge_recommendations(
    overall_status: str,
    metrics: Mapping[str, Any],
    edge_quality: str,
) -> List[str]:
    rec: List[str] = []
    if overall_status == "do_not_trade":
        rec.append("Canlı işlem önerilmez; paper trading ve gözlemle devam edin.")
        rec.append("Risk parametrelerini ve evren filtresini gözden geçirin.")
    elif overall_status == "paper_only":
        rec.append("Paper tradinge devam edin; daha fazla günlük veri toplayın.")
    elif overall_status == "small_capital":
        rec.append("Küçük sermaye ile sınırlı test veya paper ile doğrulama yapın.")
        rec.append("Adaptive eşikleri ani değiştirmeyin; gözlem penceresini koruyun.")
        if edge_quality in ("weak", "moderate"):
            rec.append("Strategy weight limitlerini sıkılaştırmayı değerlendirin.")
    elif overall_status == "scale":
        rec.append("Metrikler uygun görünüyor; ölçek artışı kademeli planlanabilir.")
        rec.append("Yine de sermaye ve risk limitlerini kurumsal çerçevede güncel tutun.")
    else:
        rec.append("Paper tradinge devam edin.")
    if float(metrics.get("std_throttle") or 0.0) > 0.12:
        rec.append("Throttle dalgalı; equity ve getiri serisini doğrulayın.")
    return rec


def augment_edge_warnings_with_execution_realism(
    warnings: List[str],
    execution_summary: Optional[Mapping[str, Any]],
) -> List[str]:
    """Edge raporuna yürütüm gerçekçiliği notları ekler; overall_status değiştirilmez."""
    out = list(warnings)
    if not execution_summary:
        return out
    ex = execution_summary
    if not bool(ex.get("realism_enabled")):
        return out
    fr = _safe_float(ex.get("realism_fill_rate"))
    if fr is not None and fr < 0.75:
        out.append("Execution realism: tahsis ile gerçekleşen sermaye arasında belirgin fark olabilir.")
    sl = _safe_float(ex.get("realism_avg_slippage_bps"))
    if sl is not None and sl > 22.0:
        out.append("Yürütüm maliyeti (slipaj) yüksek; edge kağıt üstünden daha zayıf olabilir.")
    req = _safe_float(ex.get("total_allocated_capital"))
    fil = _safe_float(ex.get("realism_total_filled_capital"))
    if req is not None and fil is not None and req > 1e-9 and (fil / req) < 0.7:
        out.append("Doldurulan sermaye oranı düşük; likidite vekil metriklerini takip edin.")
    return out


def build_edge_decision_report(
    *,
    history_rows: List[Dict[str, Any]],
    min_days_required: int = 10,
    adaptive_confidence: Optional[float] = None,
    execution_summary: Optional[Mapping[str, Any]] = None,
    tuning_cfg: Optional[Mapping[str, Any]] = None,
    risk_score_missing_data_policy: Optional[Mapping[str, Any]] = None,
    edge_score_missing_data_policy: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    metrics = compute_edge_metrics(history_rows)
    days = int(metrics.get("days_count") or 0)
    edge, edge_details = compute_edge_score_with_details(metrics, missing_data_policy=edge_score_missing_data_policy)
    consistency = compute_consistency_score(metrics)
    risk, risk_details = compute_risk_score_with_details(metrics, missing_data_policy=risk_score_missing_data_policy)
    quality = derive_edge_quality(edge)
    det = derive_overall_status_with_details(
        edge,
        consistency,
        risk,
        days,
        base_min_days_required=min_days_required,
        tuning_cfg=tuning_cfg,
    )
    overall = str(det.get("overall_status") or "")
    try:
        det["risk_score_details"] = dict(risk_details)
    except Exception:  # noqa: BLE001
        det["risk_score_details"] = None
    try:
        det["edge_score_details"] = dict(edge_details)
    except Exception:  # noqa: BLE001
        det["edge_score_details"] = None
    try:
        det["edge_score_missing_data_policy"] = dict(edge_score_missing_data_policy) if isinstance(edge_score_missing_data_policy, Mapping) else None
    except Exception:  # noqa: BLE001
        det["edge_score_missing_data_policy"] = None
    conf = compute_confidence(days, consistency, adaptive_confidence=adaptive_confidence)
    trend = build_trend_analysis(history_rows, metrics)
    regime = build_regime_notes(history_rows, metrics)
    warnings = derive_edge_warnings(metrics)
    if days < min_days_required:
        warnings = list(dict.fromkeys(warnings + ["Analiz için minimum gün sayısı henüz dolmadı."]))
    recommendations = derive_edge_recommendations(overall, metrics, quality)
    if execution_summary:
        warnings = augment_edge_warnings_with_execution_realism(warnings, execution_summary)

    return {
        "edge_score": round(edge, 6),
        "edge_quality": quality,
        "consistency_score": round(consistency, 6),
        "risk_score": round(risk, 6),
        "overall_status": overall,
        "confidence": round(conf, 6),
        "metrics": metrics,
        "trend_analysis": trend,
        "regime_notes": regime,
        "warnings": warnings,
        "recommendations": recommendations,
        "decision_details": det,
    }


def render_edge_decision_markdown(report: Mapping[str, Any]) -> str:
    rm = report.get("metrics") or {}
    dd = report.get("decision_details") or {}
    rule = (dd or {}).get("rule_fired")
    tuning = (dd or {}).get("tuning") or {}
    lines = [
        "# Edge karar raporu",
        "",
        "## Durum",
        "",
        f"- **genel durum:** {report.get('overall_status', '—')}",
        f"- **kural:** {rule or '—'}",
        f"- **tuning:** {('enabled' if bool(tuning.get('enabled')) else 'disabled')} / {tuning.get('mode', '—')}",
        "",
        "## Edge skoru",
        "",
        f"- **edge_score:** {report.get('edge_score')}",
        f"- **edge_quality:** {report.get('edge_quality')}",
        "",
        "## Tutarlılık",
        "",
        f"- **consistency_score:** {report.get('consistency_score')}",
        "",
        "## Risk",
        "",
        f"- **risk_score:** {report.get('risk_score')}",
        "",
        "## Güven",
        "",
        f"- **confidence:** {report.get('confidence')}",
        "",
        "## Metrikler",
        "",
    ]
    for k in sorted(rm.keys()):
        lines.append(f"- **{k}:** {rm.get(k)}")
    lines.extend(["", "## Trend analizi", ""])
    ta = report.get("trend_analysis") or {}
    for k in sorted(ta.keys()):
        lines.append(f"- **{k}:** {ta.get(k)}")
    lines.extend(["", "## Rejim notları", ""])
    for n in report.get("regime_notes") or []:
        lines.append(f"- {n}")
    if not report.get("regime_notes"):
        lines.append("- —")
    lines.extend(["", "## Uyarılar", ""])
    for w in report.get("warnings") or []:
        lines.append(f"- {w}")
    if not report.get("warnings"):
        lines.append("- —")
    lines.extend(["", "## Öneriler", ""])
    for r in report.get("recommendations") or []:
        lines.append(f"- {r}")
    if not report.get("recommendations"):
        lines.append("- —")
    return "\n".join(lines)


def append_edge_decision_log_csv(
    report: Mapping[str, Any],
    *,
    run_id: str,
    path: Optional[Path] = None,
) -> Path:
    pth = Path(path) if path else DEFAULT_REPORTS_DIR / "edge_decision_log.csv"
    pth.parent.mkdir(parents=True, exist_ok=True)
    m = report.get("metrics") or {}
    row = {
        "run_id": run_id,
        "days_analyzed": m.get("days_count", 0),
        "edge_score": report.get("edge_score", ""),
        "edge_quality": report.get("edge_quality", ""),
        "consistency_score": report.get("consistency_score", ""),
        "risk_score": report.get("risk_score", ""),
        "overall_status": report.get("overall_status", ""),
        "confidence": report.get("confidence", ""),
    }
    write_header = not pth.exists() or pth.stat().st_size == 0
    with pth.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(EDGE_DECISION_LOG_COLUMNS), extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in EDGE_DECISION_LOG_COLUMNS})
    return pth


def write_edge_decision_artifacts(
    report: Mapping[str, Any],
    *,
    run_id: str,
    reports_dir: Optional[Path] = None,
    write_csv: bool = True,
) -> Dict[str, Optional[str]]:
    base = Path(reports_dir) if reports_dir else DEFAULT_REPORTS_DIR
    base.mkdir(parents=True, exist_ok=True)
    jp = base / "edge_decision.json"
    mp = base / "edge_decision.md"
    out: Dict[str, Optional[str]] = {"json": str(jp), "markdown": str(mp), "csv": None}
    payload = dict(report)
    payload["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    payload["run_id"] = run_id
    with jp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    mp.write_text(render_edge_decision_markdown(report), encoding="utf-8")
    if write_csv:
        cp = append_edge_decision_log_csv(report, run_id=run_id, path=base / "edge_decision_log.csv")
        out["csv"] = str(cp)
    return out


def write_edge_decision_safe(
    *,
    reports_dir: Optional[Path] = None,
    history_path: Optional[Path] = None,
    max_history_rows: int = DEFAULT_HISTORY_DAYS,
    min_days_required: int = 10,
    adaptive_confidence: Optional[float] = None,
    run_id: Optional[str] = None,
    snapshot: Optional[Mapping[str, Any]] = None,
) -> None:
    """Monitoring geçmişinden edge raporu üretir; hata ana akışı bozmaz."""
    try:
        base = Path(reports_dir) if reports_dir else DEFAULT_REPORTS_DIR
        hp = Path(history_path) if history_path else base / "monitoring_key_metrics.csv"
        hist = load_monitoring_metrics_history(hp, max_rows=max_history_rows)
        ac = adaptive_confidence
        rid = run_id
        if snapshot:
            rm = snapshot.get("run_metadata") or {}
            if rid is None:
                rid = str(rm.get("run_id") or "") or None
            if ac is None:
                ad = snapshot.get("adaptive_summary") or {}
                ac = _safe_float(ad.get("adaptive_confidence"))
        es = snapshot.get("execution_summary") if snapshot else None
        report = build_edge_decision_report(
            history_rows=hist,
            min_days_required=min_days_required,
            adaptive_confidence=ac,
            execution_summary=es,
        )
        if not rid and hist:
            rid = str(hist[-1].get("run_id") or "")
        if not rid:
            rid = datetime.now(timezone.utc).strftime("edge_%Y%m%d_%H%M%S")
        write_edge_decision_artifacts(
            report,
            run_id=rid,
            reports_dir=base,
            write_csv=True,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Edge decision raporu üretilemedi: %s", exc)
