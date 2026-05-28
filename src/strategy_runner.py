# -*- coding: utf-8 -*-
"""
Çoklu strateji çalıştırma: her profil için ayrı build_signals, birleştirme ve meta ağırlık.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from .structural_filter_research import FilterConfig
from .strategy_performance import (
    compute_strategy_metrics,
    meta_score_from_metrics,
    softmax_weights,
)
from .strategy_risk_budget import compute_strategy_risk_budgets, merge_strategy_risk_budget_config


def merge_meta_strategy_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """meta_strategy bayrağı ve varsayılanlar."""
    out: Dict[str, Any] = {"enabled": False}
    if isinstance(user, Mapping):
        out.update(dict(user))
    return out


def _norm_signal_date_key(val: Any) -> str:
    try:
        return pd.Timestamp(val).normalize().date().isoformat()
    except Exception:  # noqa: BLE001
        return str(val)


def merge_signals_by_ticker_best_rank(
    per_strategy: Mapping[str, Sequence[Mapping[str, Any]]],
) -> List[Dict[str, Any]]:
    """
    Aynı (ticker, signal_date) için en yüksek ranking_score kazanır.
    """
    best: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for strat_name, sigs in per_strategy.items():
        for s in sigs:
            d = dict(s)
            tk = str(d.get("ticker", ""))
            dk = _norm_signal_date_key(d.get("signal_date"))
            key = (tk, dk)
            rs = float(d.get("ranking_score") or 0.0)
            if key not in best:
                d["meta_strategy_name"] = strat_name
                best[key] = d
                continue
            cur = float(best[key].get("ranking_score") or 0.0)
            if rs > cur:
                d["meta_strategy_name"] = strat_name
                best[key] = d
    return list(best.values())


def run_strategy(
    *,
    strategy_profile: Mapping[str, Any],
    market_data: Mapping[str, Any],
    global_config: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """
    Tek strateji profili: global_config ile config_overrides birleştirilir,
    build_signals_for_effective_date çağrılır.
    """
    overrides = dict(strategy_profile.get("config_overrides") or {})
    gb = dict(global_config)
    gb.update(overrides)

    cfg = gb["cfg"]
    if not isinstance(cfg, FilterConfig):
        raise TypeError("global_config['cfg'] FilterConfig olmalıdır")

    from .daily_signal_generator import build_signals_for_effective_date

    sigs: List[Dict[str, Any]] = build_signals_for_effective_date(
        dict(market_data),
        cfg,
        gb["effective_date"],
        str(gb.get("strategy_mode", "breakout_volume_momentum_exit_alpha_v1")),
        str(gb.get("ranking_mode", "combined_score")),
        bool(gb.get("require_volume_spike", True)),
        gb.get("volume_spike_multiplier"),
        gb.get("min_breakout_strength"),
        bool(gb.get("debug_bypass_structural", False)),
        bool(gb.get("include_watchlist_tier3", True)),
        bool(gb.get("include_tier2_conditional", True)),
        bool(gb.get("include_forward_outcomes", False)),
        gb.get("adaptive_thresholds_config"),
        gb.get("adaptive_debug"),
        gb.get("regime_adaptive_config"),
        gb.get("regime_thresholds_debug"),
        gb.get("online_thresholds"),
    )
    name = str(strategy_profile.get("name", "unnamed"))
    out: List[Dict[str, Any]] = []
    for s in sigs:
        d = dict(s)
        d["meta_strategy_name"] = name
        out.append(d)
    return out


def run_multi_strategy_day(
    *,
    market_data: Mapping[str, Any],
    cfg: FilterConfig,
    effective_date: pd.Timestamp,
    strategies: Sequence[Mapping[str, Any]],
    global_build: Mapping[str, Any],
) -> Tuple[
    List[Dict[str, Any]],
    Dict[str, Dict[str, Any]],
    Dict[str, float],
    Optional[Dict[str, Any]],
]:
    """
    Etkin stratejileri sırayla çalıştırır, metrik + softmax ağırlık üretir, sinyalleri birleştirir.

    Dönüş: (merged_signals, performance_by_strategy, weights_by_strategy, strategy_risk_budget_snapshot)
    strategy_risk_budget_snapshot: strategy_risk_budget.enabled iken dolu; değilse None.
    """
    enabled = [dict(s) for s in strategies if bool(s.get("enabled", False))]
    if not enabled:
        return [], {}, {}, None

    per_name: Dict[str, List[Dict[str, Any]]] = {}
    perf: Dict[str, Dict[str, Any]] = {}

    for sp in enabled:
        nm = str(sp["name"])
        raw = run_strategy(
            strategy_profile=sp,
            market_data=market_data,
            global_config=global_build,
        )
        per_name[nm] = raw
        perf[nm] = compute_strategy_metrics(raw)

    names = [str(s["name"]) for s in enabled]
    scores = []
    for s in enabled:
        nm = str(s["name"])
        base = meta_score_from_metrics(perf.get(nm) or {})
        w_prior = float(s.get("weight", 1.0))
        scores.append(base * w_prior)

    sw = softmax_weights(scores)
    weights = {names[i]: sw[i] for i in range(len(names))}
    budget_snap: Optional[Dict[str, Any]] = None
    srb = global_build.get("strategy_risk_budget") if isinstance(global_build, Mapping) else None
    srb_merged = merge_strategy_risk_budget_config(srb if isinstance(srb, dict) else None)
    if srb_merged.get("enabled"):
        weights, budget_snap = compute_strategy_risk_budgets(
            strategy_performance=perf,
            config=srb_merged,
        )
        if not weights:
            sw = softmax_weights(scores)
            weights = {names[i]: sw[i] for i in range(len(names))}
            budget_snap = {
                "enabled": True,
                "weights": dict(weights),
                "smoothed": False,
                "fallback": "empty_risk_budget",
            }

    merged = merge_signals_by_ticker_best_rank(per_name)
    from .daily_signal_generator import _sort_signals_by_tier_and_score

    merged = _sort_signals_by_tier_and_score(merged)
    return merged, perf, weights, budget_snap


def tag_tier1_meta_capital(
    signals: List[Dict[str, Any]],
    weights: Mapping[str, float],
    total_capital: float,
    tier1_value: int = 1,
    *,
    strategy_risk_budget_enabled: bool = False,
) -> None:
    """Tier 1 satırlarına meta_strategy_weight ve meta_allocated_capital yazar (yerinde)."""
    for s in signals:
        if int(s.get("tier", 0)) != tier1_value:
            continue
        nm = str(s.get("meta_strategy_name") or "")
        if not nm or nm not in weights:
            continue
        w = float(weights[nm])
        s["meta_strategy_weight"] = w
        s["meta_allocated_capital"] = float(total_capital) * w
        if strategy_risk_budget_enabled:
            s["strategy_weight"] = w
            s["strategy_allocated_capital"] = float(total_capital) * w
