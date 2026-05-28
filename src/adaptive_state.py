# -*- coding: utf-8 -*-
"""
Çevrimiçi (rolling) adaptif eşik durumu: geçmiş sinyal günleri, yumuşatma ve kalıcılık.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .adaptive_thresholds import compute_regime_adaptive_thresholds

STATE_VERSION = 1


def merge_adaptive_online_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """baseline / params adaptive_online birleştirmesi."""
    out: Dict[str, Any] = {
        "enabled": False,
        "state_path": "data/adaptive_state.json",
        "max_history_days": 60,
        "smoothing_alpha": 0.3,
    }
    if isinstance(user, Mapping):
        out.update(dict(user))
    return out


def _jsonify(obj: Any) -> Any:
    """JSON uyumlu tipler (Timestamp, numpy, NaN)."""
    try:
        import numpy as np  # type: ignore[import]
    except Exception:  # noqa: BLE001
        np = None  # type: ignore[assignment]
    try:
        import pandas as pd
    except Exception:  # noqa: BLE001
        pd = None  # type: ignore[assignment]

    if pd is not None and isinstance(obj, pd.Timestamp):
        if obj is pd.NaT:
            return None
        return obj.isoformat()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if np is not None and isinstance(obj, getattr(np, "generic", ())):  # type: ignore[arg-type]
        try:
            return obj.item()
        except Exception:  # noqa: BLE001
            return str(obj)
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    return obj


def _day_key(as_of_date: Any) -> str:
    import pandas as pd

    return pd.Timestamp(as_of_date).normalize().date().isoformat()


class AdaptiveThresholdState:
    """Günlük sinyal geçmişi + son yumuşatılmış eşik paketi."""

    def __init__(self, max_history_days: int = 60) -> None:
        self.history: List[Dict[str, Any]] = []
        self.max_history_days = max(1, int(max_history_days))
        self.last_thresholds: Optional[Dict[str, Any]] = None

    def add_day(self, signals: List[Mapping[str, Any]], as_of_date: Any) -> None:
        """Aynı takvim günü varsa üzerine yazar; pencere dışını atar."""
        d = _day_key(as_of_date)
        serial = [_jsonify(dict(s)) for s in signals]
        replaced = False
        for i, bucket in enumerate(self.history):
            if bucket.get("date") == d:
                self.history[i] = {"date": d, "signals": serial}
                replaced = True
                break
        if not replaced:
            self.history.append({"date": d, "signals": serial})
        cap = self.max_history_days
        if len(self.history) > cap:
            self.history = self.history[-cap:]

    def get_history(self) -> List[Dict[str, Any]]:
        """Tüm günlerdeki sinyalleri tek listede döndürür."""
        acc: List[Dict[str, Any]] = []
        for bucket in self.history:
            for s in bucket.get("signals") or []:
                if isinstance(s, dict):
                    acc.append(dict(s))
        return acc

    def history_day_count(self) -> int:
        return len(self.history)


def save_adaptive_state(state: AdaptiveThresholdState, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": STATE_VERSION,
        "max_history_days": state.max_history_days,
        "history": _jsonify(state.history),
        "last_thresholds": _jsonify(state.last_thresholds),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_adaptive_state(
    path: Path,
    *,
    max_history_days: Optional[int] = None,
) -> AdaptiveThresholdState:
    """Bozuk veya eksik dosyada yeni durum döner."""
    path = Path(path)
    default_cap = int(max_history_days) if max_history_days is not None else 60
    st = AdaptiveThresholdState(max_history_days=default_cap)
    if not path.is_file():
        return st
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return st
    if not isinstance(raw, dict):
        return st
    cap = raw.get("max_history_days", default_cap)
    try:
        st.max_history_days = max(1, int(cap))
    except (TypeError, ValueError):
        st.max_history_days = default_cap
    if max_history_days is not None:
        st.max_history_days = max(1, int(max_history_days))
    hist = raw.get("history")
    if isinstance(hist, list):
        st.history = hist
    lt = raw.get("last_thresholds")
    if isinstance(lt, dict):
        st.last_thresholds = lt
    if len(st.history) > st.max_history_days:
        st.history = st.history[-st.max_history_days :]
    return st


def _smooth_and_clamp(
    raw_new: Optional[float],
    prev_smooth: Optional[float],
    baseline: float,
    alpha: float,
    max_adjustment: float,
) -> float:
    """İlk güncellemede ham değer; sonra EMA + önceki yumuşak değere göre sıkıştırma."""
    a = float(alpha)
    a = max(0.0, min(1.0, a))
    ma = float(max_adjustment)
    if ma < 0:
        ma = 0.0
    if raw_new is None and prev_smooth is None:
        return float(baseline)
    if raw_new is None:
        return float(prev_smooth)  # type: ignore[arg-type]
    rn = float(raw_new)
    if prev_smooth is None:
        return rn
    ps = float(prev_smooth)
    blended = a * rn + (1.0 - a) * ps
    lo = ps - ma
    hi = ps + ma
    return max(lo, min(hi, blended))


def _prev_rec(prev_pkg: Optional[Mapping[str, Any]], segment: str) -> Optional[float]:
    if not prev_pkg or not isinstance(prev_pkg, Mapping):
        return None
    blk = prev_pkg.get(segment)
    if not isinstance(blk, Mapping):
        return None
    v = blk.get("smoothed_min_breakout_strength")
    if v is None:
        v = blk.get("recommended_min_breakout_strength")
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def update_online_thresholds(
    *,
    state: AdaptiveThresholdState,
    today_signals: List[Mapping[str, Any]],
    adaptive_config: Mapping[str, Any],
    regime_config: Mapping[str, Any],
    baseline_min_breakout_strength: Optional[float],
    as_of_date: Any,
    smoothing_alpha: float = 0.3,
) -> Dict[str, Any]:
    """
    1) Bugünü geçmişe ekler.
    2) Rolling geçmişte compute_regime_adaptive_thresholds çalıştırır.
    3) Önerileri yumuşatır ve max_adjustment ile sıkıştırır.
    """
    state.add_day(list(today_signals), as_of_date)
    history = state.get_history()
    baseline = float(baseline_min_breakout_strength) if baseline_min_breakout_strength is not None else 0.0

    try:
        lookback = int(adaptive_config.get("lookback_days", 30))
        min_samples = int(adaptive_config.get("min_samples", 50))
        min_per_reg = int(regime_config.get("min_samples_per_regime", 20))
        max_adj = float(adaptive_config.get("max_adjustment", 0.1))
        target_metric = str(adaptive_config.get("target_metric", "ret_5d"))
        conf_floor = float(adaptive_config.get("confidence_floor", 0.3))
    except (TypeError, ValueError):
        lookback, min_samples, min_per_reg = 30, 50, 20
        max_adj, target_metric, conf_floor = 0.1, "ret_5d", 0.3

    raw_pkg = compute_regime_adaptive_thresholds(
        signals=history,
        lookback_days=lookback,
        min_samples=min_samples,
        min_samples_per_regime=min_per_reg,
        baseline_min_breakout_strength=baseline_min_breakout_strength,
        target_metric=target_metric,
        max_adjustment=max_adj,
        as_of_date=as_of_date,
        confidence_floor=conf_floor,
    )

    prev_full = state.last_thresholds
    segments = ("global", "bull", "bear", "sideways")
    new_pkg: Dict[str, Any] = {}
    for seg in segments:
        blk = raw_pkg.get(seg)
        if not isinstance(blk, dict):
            blk = {}
        blk_copy = deepcopy(blk)
        raw_rec = blk_copy.get("recommended_min_breakout_strength")
        try:
            raw_rec_f = float(raw_rec) if raw_rec is not None else None
        except (TypeError, ValueError):
            raw_rec_f = None
        prev_s = _prev_rec(prev_full, seg)
        smooth = _smooth_and_clamp(raw_rec_f, prev_s, baseline, smoothing_alpha, max_adj)
        blk_copy["recommended_min_breakout_strength"] = smooth
        blk_copy["smoothed_min_breakout_strength"] = smooth
        blk_copy["smoothing_applied"] = prev_s is not None
        new_pkg[seg] = blk_copy

    state.last_thresholds = new_pkg
    return new_pkg
