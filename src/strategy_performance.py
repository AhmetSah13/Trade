# -*- coding: utf-8 -*-
"""
Strateji bazlı sinyal performans özetleri (ileri outcome kolonları gerekir).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except (TypeError, ValueError):
        return None


def compute_strategy_metrics(signals: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """
    Sinyal listesi üzerinde özet metrikler.

    - avg_ret_5d: geçerli ret_5d ortalaması
    - win_rate_5d: ret_5d > 0 oranı
    - avg_drawdown: max_drawdown_5d ortalaması (genelde negatif)
    - signal_count: toplam sinyal sayısı
    - valid_outcome_count: hem ret hem drawdown dolu sayısı
    """
    rets: List[float] = []
    dds: List[float] = []
    for s in signals:
        r = _safe_float(s.get("ret_5d"))
        d = _safe_float(s.get("max_drawdown_5d"))
        if r is None:
            continue
        rets.append(float(r))
        if d is not None:
            dds.append(float(d))

    n = len(signals)
    if not rets:
        return {
            "avg_ret_5d": None,
            "win_rate_5d": None,
            "avg_drawdown": None,
            "signal_count": n,
            "valid_outcome_count": 0,
        }

    avg_ret = float(sum(rets) / len(rets))
    wr = float(sum(1 for x in rets if x > 0.0) / len(rets))
    avg_dd = float(sum(dds) / len(dds)) if dds else None

    return {
        "avg_ret_5d": avg_ret,
        "win_rate_5d": wr,
        "avg_drawdown": avg_dd,
        "signal_count": n,
        "valid_outcome_count": len(rets),
    }


def meta_score_from_metrics(m: Mapping[str, Any]) -> float:
    """score = avg_ret_5d * win_rate_5d / (1 + abs(avg_drawdown))"""
    ar = _safe_float(m.get("avg_ret_5d")) or 0.0
    wr = _safe_float(m.get("win_rate_5d")) or 0.0
    add = _safe_float(m.get("avg_drawdown"))
    if add is None:
        add = 0.0
    denom = 1.0 + abs(float(add))
    if denom <= 0:
        return 0.0
    return float(ar) * float(wr) / denom


def softmax_weights(scores: Sequence[float]) -> List[float]:
    """Numerik güvenli softmax; boş liste → []."""
    if not scores:
        return []
    m = max(scores)
    exps = [math.exp(float(s) - m) for s in scores]
    t = sum(exps)
    if t <= 0 or math.isnan(t):
        n = len(scores)
        return [1.0 / n] * n if n else []
    return [float(e) / t for e in exps]
