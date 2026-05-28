# -*- coding: utf-8 -*-
"""
Drawdown ve yakın getiriye göre risk çarpanı (0..1); açıklanabilir kurallar.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = ["merge_risk_throttle_config", "compute_risk_throttle"]


def merge_risk_throttle_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """baseline / params risk_throttle birleştirmesi."""
    out: Dict[str, Any] = {
        "enabled": False,
        "mode": "drawdown_and_returns",
        "max_drawdown_limit": 0.08,
        "drawdown_reduction_floor": 0.35,
        "lookback_trades": 20,
        "min_recent_avg_return": -0.002,
        "recovery_avg_return": 0.003,
        "apply_to_tier2_probation": False,
    }
    if isinstance(user, Mapping):
        out.update(dict(user))
    return out


def _drawdown_from_equity_curve(curve: Sequence[float]) -> float:
    """(son_equity / running_peak) - 1; peak yoksa 0."""
    if not curve or len(curve) < 2:
        return 0.0
    peak = float(curve[0])
    for x in curve:
        fx = float(x)
        if math.isnan(fx) or math.isinf(fx):
            continue
        if fx > peak:
            peak = fx
    last = float(curve[-1])
    if peak <= 0:
        return 0.0
    return (last / peak) - 1.0


def _recent_avg_return(returns: Sequence[float], lookback: int) -> float:
    if not returns or lookback <= 0:
        return 0.0
    tail = list(returns)[-min(lookback, len(returns)) :]
    if not tail:
        return 0.0
    s = 0.0
    for x in tail:
        try:
            s += float(x)
        except (TypeError, ValueError):
            continue
    return s / float(len(tail))


def compute_risk_throttle(
    *,
    equity_curve: Optional[List[float]] = None,
    recent_returns: Optional[List[float]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    0..1 throttle_multiplier üretir; selection değiştirmez, yalnızca deploy edilen sermaye ölçeği için.
    """
    cfg = merge_risk_throttle_config(config)
    mode = str(cfg.get("mode", "drawdown_and_returns"))
    floor = float(cfg.get("drawdown_reduction_floor", 0.35))
    limit = float(cfg.get("max_drawdown_limit", 0.08))
    lookback = int(cfg.get("lookback_trades", 20))
    min_rr = float(cfg.get("min_recent_avg_return", -0.002))
    rec_rr = float(cfg.get("recovery_avg_return", 0.003))

    ec = list(equity_curve or [])
    rr = list(recent_returns or [])
    dd = _drawdown_from_equity_curve(ec)
    recent_avg = _recent_avg_return(rr, lookback)

    base: Dict[str, Any] = {
        "enabled": bool(cfg.get("enabled")),
        "throttle_multiplier": 1.0,
        "current_drawdown": float(dd),
        "max_drawdown_limit": float(limit),
        "recent_avg_return": float(recent_avg),
        "mode": mode,
        "throttle_reason": "disabled",
    }

    if not cfg.get("enabled"):
        base["throttle_reason"] = "disabled"
        return base

    if len(ec) < 2 and len(rr) == 0:
        base["throttle_multiplier"] = 1.0
        base["throttle_reason"] = "insufficient_history"
        return base

    dd_abs = abs(float(dd))
    breach = len(ec) >= 2 and dd_abs >= limit - 1e-12

    if breach:
        mult = floor
        reason = "drawdown_limit_breached"
    elif len(rr) > 0 and recent_avg < min_rr:
        mult = max(floor, 0.65)
        reason = "recent_returns_weak"
    elif recent_avg >= rec_rr:
        mult = 1.0
        reason = "normal_risk"
    else:
        mult = 0.85
        reason = "cautious_mode"

    base["throttle_multiplier"] = float(mult)
    base["throttle_reason"] = reason
    return base
