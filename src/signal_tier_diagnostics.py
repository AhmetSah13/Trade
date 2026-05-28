# -*- coding: utf-8 -*-
"""
Sinyal tier özeti, telemetry ve Tier 2 promotion analizi (yürütme kararı üretmez).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from statistics import median
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

TIER_1 = 1
TIER_2 = 2
TIER_3 = 3

# Tier 2 promotion adayı için eşikler (kolay ayar)
PROMOTION_TIER2_MIN_COUNT = 20
PROMOTION_WIN_RATE_GAP_MIN = -0.08
PROMOTION_TIER2_MIN_AVG_RET_5D = 0.0
PROMOTION_TIER2_MAX_AVG_DRAWDOWN_5D = -0.30


def _safe_int_tier(v: Any, default: int = 0) -> int:
    try:
        if v is None:
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _finite_floats(vals: Iterable[Any]) -> List[float]:
    out: List[float] = []
    for x in vals:
        try:
            if x is None:
                continue
            if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
                continue
            f = float(x)
            if math.isnan(f) or math.isinf(f):
                continue
            out.append(f)
        except (TypeError, ValueError):
            continue
    return out


def _avg(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _median_safe(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return float(median(vals))


def _win_rate(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    w = sum(1 for v in vals if v > 0.0)
    return float(w / len(vals))


def _failed_gates_from_signal(s: Mapping[str, Any]) -> List[str]:
    fg = s.get("failed_gates")
    if fg is None:
        return []
    if isinstance(fg, str):
        try:
            parsed = json.loads(fg)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return []
        return []
    if isinstance(fg, (list, tuple)):
        return [str(x) for x in fg]
    return []


def _tier_subset(signals: Sequence[Mapping[str, Any]], tier: int) -> List[Mapping[str, Any]]:
    return [s for s in signals if _safe_int_tier(s.get("tier"), TIER_1) == tier]


def _tier_stats(sub: List[Mapping[str, Any]]) -> Dict[str, Any]:
    if not sub:
        return {
            "count": 0,
            "avg_ranking_score": None,
            "avg_breakout_strength": None,
            "avg_volume_ratio": None,
            "avg_trend_strength": None,
            "avg_rs_score": None,
        }
    return {
        "count": len(sub),
        "avg_ranking_score": _avg(_finite_floats(s.get("ranking_score") for s in sub)),
        "avg_breakout_strength": _avg(_finite_floats(s.get("breakout_strength") for s in sub)),
        "avg_volume_ratio": _avg(_finite_floats(s.get("volume_ratio") for s in sub)),
        "avg_trend_strength": _avg(_finite_floats(s.get("trend_strength") for s in sub)),
        "avg_rs_score": _avg(_finite_floats(s.get("rs_score") for s in sub)),
    }


def _forward_block_for_tier(sub: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """ret_1d/3d/5d/10d istatistikleri (yalnız sonuç doluysa anlamlı)."""
    r1 = _finite_floats(s.get("ret_1d") for s in sub)
    r3 = _finite_floats(s.get("ret_3d") for s in sub)
    r5 = _finite_floats(s.get("ret_5d") for s in sub)
    r10 = _finite_floats(s.get("ret_10d") for s in sub)
    mu5 = _finite_floats(s.get("max_upside_5d") for s in sub)
    md5 = _finite_floats(s.get("max_drawdown_5d") for s in sub)
    if not r1 and not r3 and not r5 and not r10:
        return {}
    return {
        "avg_ret_1d": _avg(r1),
        "median_ret_1d": _median_safe(r1),
        "win_rate_1d": _win_rate(r1),
        "avg_ret_3d": _avg(r3),
        "median_ret_3d": _median_safe(r3),
        "win_rate_3d": _win_rate(r3),
        "avg_ret_5d": _avg(r5),
        "median_ret_5d": _median_safe(r5),
        "win_rate_5d": _win_rate(r5),
        "avg_ret_10d": _avg(r10),
        "median_ret_10d": _median_safe(r10),
        "win_rate_10d": _win_rate(r10),
        "avg_max_upside_5d": _avg(mu5),
        "avg_max_drawdown_5d": _avg(md5),
    }


def summarize_signal_tiers(signals: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Tier sayıları, tier bazlı ortalamalar, reason / failed_gate sayıları,
    outcome doluysa forward özetleri.
    """
    t1 = _tier_subset(signals, TIER_1)
    t2 = _tier_subset(signals, TIER_2)
    t3 = _tier_subset(signals, TIER_3)

    tier2_reason_counts = dict(Counter(str(s.get("tier_reason", "")) for s in t2))
    tier3_reason_counts = dict(Counter(str(s.get("tier_reason", "")) for s in t3))

    fg_parts: List[str] = []
    for s in t2 + t3:
        fg_parts.extend(_failed_gates_from_signal(s))
    failed_gate_counts = dict(Counter(fg_parts))

    by_tier = {
        "1": _tier_stats(t1),
        "2": {**_tier_stats(t2), "reason_counts": tier2_reason_counts},
        "3": {**_tier_stats(t3), "reason_counts": tier3_reason_counts},
    }

    forward_t2 = _forward_block_for_tier(t2)
    forward_t3 = _forward_block_for_tier(t3)
    has_forward = bool(forward_t2 or forward_t3)

    out: Dict[str, Any] = {
        "total_count": len(signals),
        "tier1_count": len(t1),
        "tier2_count": len(t2),
        "tier3_count": len(t3),
        "tier2_reason_counts": tier2_reason_counts,
        "tier3_reason_counts": tier3_reason_counts,
        "failed_gate_counts": failed_gate_counts,
        "by_tier": by_tier,
    }
    if has_forward:
        out["forward"] = {"tier2": forward_t2, "tier3": forward_t3}
    return out


def analyze_tier2_promotion_readiness(
    tier1_signals: List[Dict[str, Any]],
    tier2_signals: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Tier 2’nin ileride küçük boyut / manuel onay için uygunluğuna dair offline metrikler.
    Yürütme kararı üretmez.
    """
    r5_t1 = _finite_floats(s.get("ret_5d") for s in tier1_signals)
    r5_t2 = _finite_floats(s.get("ret_5d") for s in tier2_signals)
    md5_t1 = _finite_floats(s.get("max_drawdown_5d") for s in tier1_signals)
    md5_t2 = _finite_floats(s.get("max_drawdown_5d") for s in tier2_signals)

    t1_wr = _win_rate(r5_t1)
    t2_wr = _win_rate(r5_t2)
    t1_ret = _avg(r5_t1)
    t2_ret = _avg(r5_t2)
    t1_dd = _avg(md5_t1)
    t2_dd = _avg(md5_t2)

    ret_gap = None
    if t1_ret is not None and t2_ret is not None:
        ret_gap = float(t2_ret - t1_ret)
    wr_gap = None
    if t1_wr is not None and t2_wr is not None:
        wr_gap = float(t2_wr - t1_wr)
    dd_gap = None
    if t1_dd is not None and t2_dd is not None:
        dd_gap = float(t2_dd - t1_dd)

    n2 = len(tier2_signals)
    promotion_candidate = False
    if n2 >= PROMOTION_TIER2_MIN_COUNT and t2_wr is not None and t1_wr is not None and t2_ret is not None:
        wr_ok = (t2_wr - t1_wr) > PROMOTION_WIN_RATE_GAP_MIN
        ret_ok = t2_ret >= PROMOTION_TIER2_MIN_AVG_RET_5D
        dd_ok = t2_dd is None or t2_dd >= PROMOTION_TIER2_MAX_AVG_DRAWDOWN_5D
        promotion_candidate = bool(wr_ok and ret_ok and dd_ok)

    return {
        "tier1_count": len(tier1_signals),
        "tier2_count": n2,
        "tier1_avg_ret_5d": t1_ret,
        "tier2_avg_ret_5d": t2_ret,
        "tier1_win_rate_5d": t1_wr,
        "tier2_win_rate_5d": t2_wr,
        "tier1_avg_max_drawdown_5d": t1_dd,
        "tier2_avg_max_drawdown_5d": t2_dd,
        "ret_gap_5d": ret_gap,
        "win_rate_gap_5d": wr_gap,
        "drawdown_gap_5d": dd_gap,
        "promotion_candidate": promotion_candidate,
        "thresholds": {
            "min_tier2_count": PROMOTION_TIER2_MIN_COUNT,
            "win_rate_gap_min": PROMOTION_WIN_RATE_GAP_MIN,
            "tier2_min_avg_ret_5d": PROMOTION_TIER2_MIN_AVG_RET_5D,
            "tier2_max_avg_drawdown_5d": PROMOTION_TIER2_MAX_AVG_DRAWDOWN_5D,
        },
    }


def _neg_score_field(x: Any) -> float:
    v = _finite_floats([x])
    return -v[0] if v else 0.0


def candidate_table_sort_key(s: Mapping[str, Any]) -> Tuple[float, float, float, float, str]:
    """Tier alt kümesinde: ranking_score, breakout_strength, volume_ratio, trend_strength azalan."""
    return (
        _neg_score_field(s.get("ranking_score")),
        _neg_score_field(s.get("breakout_strength")),
        _neg_score_field(s.get("volume_ratio")),
        _neg_score_field(s.get("trend_strength")),
        str(s.get("ticker", "")),
    )


def sort_tier_candidates(signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aynı tier içi sıralama: ranking_score, breakout_strength, volume_ratio, trend_strength azalan."""
    return sorted(signals, key=candidate_table_sort_key)
