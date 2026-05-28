# -*- coding: utf-8 -*-
"""
Meta-strateji için performansa dayalı strateji risk bütçesi (softmax + min/max + yumuşatma).
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from .strategy_performance import softmax_weights

logger = logging.getLogger(__name__)

__all__ = [
    "merge_strategy_risk_budget_config",
    "compute_strategy_risk_budgets",
]


def merge_strategy_risk_budget_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "enabled": False,
        "min_strategy_weight": 0.1,
        "max_strategy_weight": 0.7,
        "smoothing_alpha": 0.4,
        "state_path": "data/strategy_weights_state.json",
    }
    if isinstance(user, Mapping):
        out.update(dict(user))
    return out


def _base_score(m: Mapping[str, Any]) -> float:
    """avg_ret_5d * win_rate_5d / (1 + abs(avg_drawdown))"""
    try:
        ar = float(m.get("avg_ret_5d") or 0.0)
    except (TypeError, ValueError):
        ar = 0.0
    try:
        wr = float(m.get("win_rate_5d") or 0.0)
    except (TypeError, ValueError):
        wr = 0.0
    add = m.get("avg_drawdown")
    if add is None:
        dd = 0.0
    else:
        try:
            dd = float(add)
        except (TypeError, ValueError):
            dd = 0.0
    denom = 1.0 + abs(dd)
    if denom <= 0:
        return 0.0
    return float(ar) * float(wr) / denom


def _project_root() -> Path:
    from config.paths import BASELINE_CONFIG

    return Path(BASELINE_CONFIG).resolve().parent.parent


def _resolved_state_path(cfg: Mapping[str, Any]) -> Path:
    rel = str(cfg.get("state_path", "data/strategy_weights_state.json"))
    return (_project_root() / rel).resolve()


def _load_weights_state(path: Path) -> Dict[str, float]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        w = data.get("weights")
        if not isinstance(w, dict):
            return {}
        out: Dict[str, float] = {}
        for k, v in w.items():
            try:
                out[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
        return out
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as e:
        logger.warning("strategy_weights_state okunamadı: %s", e)
        return {}


def _save_weights_state(path: Path, weights: Mapping[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({"weights": dict(weights)}, f, ensure_ascii=False, indent=2)


def compute_strategy_risk_budgets(
    *,
    strategy_performance: Dict[str, Dict[str, Any]],
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Her strateji için 0..1 ağırlık (softmax → min/max → normalize → yumuşatma → normalize).
    """
    cfg = merge_strategy_risk_budget_config(config)
    if not cfg.get("enabled"):
        return {}, {"enabled": False, "weights": {}, "smoothed": False}

    names = list(strategy_performance.keys())
    if not names:
        return {}, {"enabled": True, "weights": {}, "smoothed": False}

    adj_scores: list[float] = []
    for nm in names:
        m = strategy_performance.get(nm) or {}
        base = _base_score(m)
        try:
            sc = int(m.get("signal_count") or 0)
        except (TypeError, ValueError):
            sc = 0
        factor = min(1.0, float(sc) / 30.0)
        adj_scores.append(base * factor)

    sw = softmax_weights(adj_scores)
    if not sw or len(sw) != len(names):
        n = len(names)
        sw = [1.0 / float(n)] * n if n else []

    raw_w = {names[i]: float(sw[i]) for i in range(len(names))}

    try:
        mn = float(cfg.get("min_strategy_weight", 0.1))
        mx = float(cfg.get("max_strategy_weight", 0.7))
    except (TypeError, ValueError):
        mn, mx = 0.1, 0.7
    if mn > mx:
        mn, mx = mx, mn

    clipped = {n: min(mx, max(mn, raw_w[n])) for n in names}
    ssum = float(sum(clipped.values()))
    if ssum <= 1e-15 or math.isnan(ssum):
        n = len(names)
        clipped = {names[i]: 1.0 / float(n) for i in range(n)}
    else:
        clipped = {n: clipped[n] / ssum for n in names}

    try:
        alpha = float(cfg.get("smoothing_alpha", 0.4))
    except (TypeError, ValueError):
        alpha = 0.4
    alpha = max(0.0, min(1.0, alpha))

    path = _resolved_state_path(cfg)
    old_map = _load_weights_state(path)
    smoothed: Dict[str, float] = {}
    for n in names:
        nw = float(clipped[n])
        prev = float(old_map.get(n, nw))
        smoothed[n] = alpha * nw + (1.0 - alpha) * prev

    s2 = float(sum(smoothed.values()))
    if s2 <= 1e-15 or math.isnan(s2):
        n = len(names)
        smoothed = {names[i]: 1.0 / float(n) for i in range(n)}
    else:
        smoothed = {n: smoothed[n] / s2 for n in names}

    _save_weights_state(path, smoothed)

    snap: Dict[str, Any] = {
        "enabled": True,
        "weights": dict(smoothed),
        "smoothed": True,
        "state_path": str(path),
    }
    return smoothed, snap
