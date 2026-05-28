# -*- coding: utf-8 -*-
"""
Bar / sinyal satırından basit piyasa rejimi (mevcut kolonlar; yeni indikatör yok).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Union


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except (TypeError, ValueError):
        return None


def detect_market_regime(*, row: Mapping[str, Any]) -> str:
    """
    Rejim: bull | bear | sideways.

    Kurallar (rs_score tanıda tutulur; kural setinde kullanılmaz):
    - bull: market_spy_above_sma50 ve trend_strength > 0.6
    - bear: market_spy_above_sma50 değil ve trend_strength < 0.4
    - aksi: sideways
    """
    raw_spy = row.get("market_spy_above_sma50")
    if raw_spy is None:
        spy_ok = True
    else:
        spy_ok = bool(raw_spy)

    ts = _safe_float(row.get("trend_strength"))
    if ts is None:
        ts = 0.5

    if spy_ok and ts > 0.6:
        return "bull"
    if not spy_ok and ts < 0.4:
        return "bear"
    return "sideways"


def regime_features_from_bar(
    row: Union[Mapping[str, Any], Any],
    rs: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """DataFrame satırı + ham sinyal sözlüğü → detect_market_regime girişi."""
    rs = rs or {}
    spy = row.get("market_spy_above_sma50") if hasattr(row, "get") else None
    if spy is None:
        spy = rs.get("market_spy_above_sma50", True)
    ts = row.get("trend_strength") if hasattr(row, "get") else None
    rsv = row.get("rs_score") if hasattr(row, "get") else None
    return {
        "market_spy_above_sma50": spy,
        "trend_strength": ts,
        "rs_score": rsv,
    }
