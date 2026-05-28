# -*- coding: utf-8 -*-
"""
Tier 2 gölge portföy: yürütme yok; yalnızca tanılama ve offline kıyaslama.

Gerçek emir, PortfolioEngine veya paper pipeline bu modülü kullanmaz.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from .signal_tier_diagnostics import sort_tier_candidates

TIER_1 = 1
TIER_2 = 2

SHADOW_BUCKET = "tier2_shadow"

# Seçim için gerekli outcome alanları (require_forward_outcomes=True)
_REQUIRED_RET_KEYS = ("ret_1d", "ret_3d", "ret_5d", "ret_10d")


def normalize_signal_date_key(signal_date: Any) -> str:
    """Gruplama için tarih anahtarı (YYYY-MM-DD)."""
    try:
        ts = pd.Timestamp(signal_date)
        if getattr(ts, "tzinfo", None) is not None:
            ts = ts.tz_convert("UTC")
        return str(ts.normalize().date())
    except Exception:  # noqa: BLE001
        return "_unknown"


def _safe_int_tier(v: Any) -> int:
    try:
        if v is None:
            return 0
        return int(v)
    except (TypeError, ValueError):
        return 0


def _is_finite_float(x: Any) -> bool:
    try:
        if x is None:
            return False
        f = float(x)
        return not (math.isnan(f) or math.isinf(f))
    except (TypeError, ValueError):
        return False


def _row_has_required_outcomes(s: Mapping[str, Any]) -> bool:
    return all(_is_finite_float(s.get(k)) for k in _REQUIRED_RET_KEYS)


def _group_signals_by_date(signals: Sequence[Mapping[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    out: Dict[str, List[Mapping[str, Any]]] = {}
    for s in signals:
        k = normalize_signal_date_key(s.get("signal_date"))
        out.setdefault(k, []).append(s)
    return out


def build_tier2_shadow_positions(
    *,
    signals: List[Dict[str, Any]],
    max_positions: int = 5,
    dedupe_against_tier1: bool = True,
) -> List[Dict[str, Any]]:
    """
    Aynı signal_date içinde Tier 2 adaylarından en iyi max_positions kadar seçer.
    Karışık tarih gelirse güne göre gruplanır; çıktı tüm günlerin seçilenlerinin birleşimidir.
    """
    if not signals or max_positions <= 0:
        return []

    by_date = _group_signals_by_date(signals)
    selected_all: List[Dict[str, Any]] = []

    for _dk, day_signals in sorted(by_date.items(), key=lambda x: x[0]):
        t1_tickers = {
            str(s.get("ticker", ""))
            for s in day_signals
            if _safe_int_tier(s.get("tier")) == TIER_1 and s.get("ticker")
        }
        t2 = [
            dict(s)
            for s in day_signals
            if _safe_int_tier(s.get("tier")) == TIER_2 and s.get("ticker")
        ]
        if dedupe_against_tier1:
            t2 = [s for s in t2 if str(s.get("ticker", "")) not in t1_tickers]

        ranked = sort_tier_candidates(t2)
        picked = ranked[: int(max_positions)]
        n = len(picked)
        w = (1.0 / float(n)) if n > 0 else 0.0
        for i, row in enumerate(picked, start=1):
            row["shadow_selected"] = True
            row["shadow_weight"] = float(w)
            row["shadow_bucket"] = SHADOW_BUCKET
            row["shadow_rank"] = int(i)
            selected_all.append(row)

    return selected_all


def _weighted_horizon_mean(
    positions: Sequence[Mapping[str, Any]],
    ret_key: str,
) -> Optional[float]:
    """Eşit ağırlık; eksik ret için satır dışı bırakıp kalanlar üzerinden yeniden normalize."""
    vals: List[float] = []
    for p in positions:
        v = p.get(ret_key)
        if _is_finite_float(v):
            vals.append(float(v))
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _weighted_horizon_mean_strict_equal(
    positions: Sequence[Mapping[str, Any]],
    ret_key: str,
) -> Optional[float]:
    """Tüm pozisyonlarda değer varsa eşit ağırlıklı ortalama; biri eksikse None."""
    if not positions:
        return None
    vals: List[float] = []
    for p in positions:
        v = p.get(ret_key)
        if not _is_finite_float(v):
            return None
        vals.append(float(v))
    return float(sum(vals) / len(vals))


def _avg_field(positions: Sequence[Mapping[str, Any]], key: str) -> Optional[float]:
    xs = [float(p[key]) for p in positions if _is_finite_float(p.get(key))]
    if not xs:
        return None
    return float(sum(xs) / len(xs))


def simulate_tier2_shadow_portfolio(
    *,
    signals: List[Dict[str, Any]],
    max_positions: int = 5,
    selection_mode: str = "top_n",
    sizing_mode: str = "equal_weight",
    require_forward_outcomes: bool = True,
    dedupe_against_tier1: bool = True,
) -> Dict[str, Any]:
    """
    Tier 2 gölge seçimi + portföy düzeyinde outcome özetleri (yürütme yok).
    """
    _ = selection_mode  # API uyumu; yalnızca top_n
    _ = sizing_mode

    empty = {
        "total_tier2_candidates": 0,
        "total_tier2_after_dedupe": 0,
        "selected_count": 0,
        "skipped_due_to_missing_outcomes": 0,
        "selection_mode": str(selection_mode),
        "sizing_mode": str(sizing_mode),
        "max_positions": int(max_positions),
        "selected_positions": [],
        "portfolio_ret_1d": None,
        "portfolio_ret_3d": None,
        "portfolio_ret_5d": None,
        "portfolio_ret_10d": None,
        "portfolio_avg_max_upside_5d": None,
        "portfolio_avg_max_drawdown_5d": None,
        "portfolio_avg_max_upside_10d": None,
        "portfolio_avg_max_drawdown_10d": None,
        "selected_avg_ranking_score": None,
        "selected_avg_breakout_strength": None,
        "selected_avg_volume_ratio": None,
        "selected_avg_trend_strength": None,
        "selected_avg_rs_score": None,
    }

    tier2_all = [dict(s) for s in signals if _safe_int_tier(s.get("tier")) == TIER_2]
    empty["total_tier2_candidates"] = len(tier2_all)
    if not tier2_all:
        return empty

    by_date = _group_signals_by_date(signals)
    skipped_total = 0
    after_dedupe_total = 0
    selected_flat: List[Dict[str, Any]] = []

    for _dk, day_signals in sorted(by_date.items(), key=lambda x: x[0]):
        t1_tickers = {
            str(s.get("ticker", ""))
            for s in day_signals
            if _safe_int_tier(s.get("tier")) == TIER_1 and s.get("ticker")
        }
        pool = [
            dict(s)
            for s in day_signals
            if _safe_int_tier(s.get("tier")) == TIER_2 and s.get("ticker")
        ]
        if dedupe_against_tier1:
            pool = [s for s in pool if str(s.get("ticker", "")) not in t1_tickers]

        after_dedupe_total += len(pool)

        if require_forward_outcomes:
            eligible = [s for s in pool if _row_has_required_outcomes(s)]
            skipped_total += max(0, len(pool) - len(eligible))
        else:
            eligible = list(pool)

        ranked = sort_tier_candidates(eligible)
        picked = ranked[: int(max_positions)] if max_positions > 0 else []
        n = len(picked)
        w = (1.0 / float(n)) if n > 0 else 0.0
        for i, row in enumerate(picked, start=1):
            row["shadow_selected"] = True
            row["shadow_weight"] = float(w)
            row["shadow_bucket"] = SHADOW_BUCKET
            row["shadow_rank"] = int(i)
            selected_flat.append(row)

    out = dict(empty)
    out["total_tier2_after_dedupe"] = int(after_dedupe_total)
    out["skipped_due_to_missing_outcomes"] = int(skipped_total)
    out["selected_positions"] = selected_flat
    out["selected_count"] = len(selected_flat)

    pos = selected_flat
    if require_forward_outcomes and pos:
        out["portfolio_ret_1d"] = _weighted_horizon_mean_strict_equal(pos, "ret_1d")
        out["portfolio_ret_3d"] = _weighted_horizon_mean_strict_equal(pos, "ret_3d")
        out["portfolio_ret_5d"] = _weighted_horizon_mean_strict_equal(pos, "ret_5d")
        out["portfolio_ret_10d"] = _weighted_horizon_mean_strict_equal(pos, "ret_10d")
    elif pos:
        out["portfolio_ret_1d"] = _weighted_horizon_mean(pos, "ret_1d")
        out["portfolio_ret_3d"] = _weighted_horizon_mean(pos, "ret_3d")
        out["portfolio_ret_5d"] = _weighted_horizon_mean(pos, "ret_5d")
        out["portfolio_ret_10d"] = _weighted_horizon_mean(pos, "ret_10d")

    out["portfolio_avg_max_upside_5d"] = _avg_field(pos, "max_upside_5d")
    out["portfolio_avg_max_drawdown_5d"] = _avg_field(pos, "max_drawdown_5d")
    out["portfolio_avg_max_upside_10d"] = _avg_field(pos, "max_upside_10d")
    out["portfolio_avg_max_drawdown_10d"] = _avg_field(pos, "max_drawdown_10d")

    out["selected_avg_ranking_score"] = _avg_field(pos, "ranking_score")
    out["selected_avg_breakout_strength"] = _avg_field(pos, "breakout_strength")
    out["selected_avg_volume_ratio"] = _avg_field(pos, "volume_ratio")
    out["selected_avg_trend_strength"] = _avg_field(pos, "trend_strength")
    out["selected_avg_rs_score"] = _avg_field(pos, "rs_score")

    return out


def compare_tier1_vs_tier2_shadow(
    *,
    tier1_signals: List[Dict[str, Any]],
    tier2_shadow_positions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Tier 1 sinyal listesi ile Tier 2 gölge seçimi outcome kıyası (dolum gerektirmez)."""

    def _avg_ret(sigs: Sequence[Mapping[str, Any]], key: str = "ret_5d") -> Optional[float]:
        xs = [float(s[key]) for s in sigs if _is_finite_float(s.get(key))]
        if not xs:
            return None
        return float(sum(xs) / len(xs))

    def _win_rate(sigs: Sequence[Mapping[str, Any]], key: str = "ret_5d") -> Optional[float]:
        xs = [float(s[key]) for s in sigs if _is_finite_float(s.get(key))]
        if not xs:
            return None
        return float(sum(1 for v in xs if v > 0.0) / len(xs))

    def _avg_dd(sigs: Sequence[Mapping[str, Any]]) -> Optional[float]:
        xs = [float(s["max_drawdown_5d"]) for s in sigs if _is_finite_float(s.get("max_drawdown_5d"))]
        if not xs:
            return None
        return float(sum(xs) / len(xs))

    t1r = _avg_ret(tier1_signals)
    t2r = _avg_ret(tier2_shadow_positions)
    t1w = _win_rate(tier1_signals)
    t2w = _win_rate(tier2_shadow_positions)
    t1d = _avg_dd(tier1_signals)
    t2d = _avg_dd(tier2_shadow_positions)

    return {
        "tier1_count": len(tier1_signals),
        "tier2_shadow_count": len(tier2_shadow_positions),
        "tier1_avg_ret_5d": t1r,
        "tier2_shadow_avg_ret_5d": t2r,
        "tier1_win_rate_5d": t1w,
        "tier2_shadow_win_rate_5d": t2w,
        "tier1_avg_max_drawdown_5d": t1d,
        "tier2_shadow_avg_max_drawdown_5d": t2d,
        "ret_gap_5d": (float(t2r - t1r) if t1r is not None and t2r is not None else None),
        "win_rate_gap_5d": (float(t2w - t1w) if t1w is not None and t2w is not None else None),
        "drawdown_gap_5d": (float(t2d - t1d) if t1d is not None and t2d is not None else None),
    }


def apply_shadow_fields_to_tier2_signals(
    tier2_signals: List[Dict[str, Any]],
    shadow_selected: List[Dict[str, Any]],
) -> None:
    """tier2_signals öğelerine yerinde shadow_* alanlarını yazar (seçilmeyen False/None)."""
    keymap: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for p in shadow_selected:
        k = (normalize_signal_date_key(p.get("signal_date")), str(p.get("ticker", "")))
        keymap[k] = p

    for s in tier2_signals:
        k = (normalize_signal_date_key(s.get("signal_date")), str(s.get("ticker", "")))
        if k in keymap:
            p = keymap[k]
            s["shadow_selected"] = True
            s["shadow_weight"] = p.get("shadow_weight")
            s["shadow_bucket"] = p.get("shadow_bucket")
            s["shadow_rank"] = p.get("shadow_rank")
        else:
            s["shadow_selected"] = False
            s["shadow_weight"] = None
            s["shadow_bucket"] = None
            s["shadow_rank"] = None
