# -*- coding: utf-8 -*-
"""
Geçmiş sinyal outcome’larına göre min_breakout_strength önerisi (Tier 1 edge’i ayrı korunur).

Varsayılan kapalı; yalnızca çağıran etkinleştirir.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

TIER_1 = 1
TIER_2 = 2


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


def _safe_int_tier(v: Any) -> int:
    try:
        if v is None:
            return 0
        return int(v)
    except (TypeError, ValueError):
        return 0


def pd_ts_normalize(ts: Any) -> Any:
    import pandas as pd

    t = pd.Timestamp(ts)
    if getattr(t, "tzinfo", None) is not None:
        t = t.tz_convert("UTC")
    return t.normalize()


def filter_signals_by_lookback(
    signals: Sequence[Mapping[str, Any]],
    *,
    as_of_date: Any,
    lookback_days: int,
) -> List[Dict[str, Any]]:
    """as_of_date’e göre son lookback_days iş günü penceresine düşen sinyaller."""
    import pandas as pd
    from pandas.tseries.offsets import BDay

    end = pd.Timestamp(as_of_date).normalize()
    if getattr(end, "tzinfo", None) is not None:
        end = end.tz_convert("UTC").normalize()
    start = end - BDay(max(1, int(lookback_days)))
    out: List[Dict[str, Any]] = []
    for s in signals:
        try:
            sd = pd.Timestamp(s.get("signal_date")).normalize()
            if getattr(sd, "tzinfo", None) is not None:
                sd = sd.tz_convert("UTC").normalize()
        except Exception:  # noqa: BLE001
            continue
        if start <= sd <= end:
            out.append(dict(s))
    return out


def _rows_with_valid_outcomes(
    rows: Sequence[Mapping[str, Any]],
    ret_key: str,
    dd_key: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        bs = _safe_float(r.get("breakout_strength"))
        ret = _safe_float(r.get(ret_key))
        dd = _safe_float(r.get(dd_key))
        if bs is None or ret is None or dd is None:
            continue
        out.append(dict(r))
    return out


def _metrics_at_threshold(
    rows: Sequence[Mapping[str, Any]],
    threshold: float,
    ret_key: str,
    dd_key: str,
) -> Tuple[Optional[float], Optional[float], Optional[float], int]:
    """threshold üstü satırlarda avg_ret, win_rate, avg_dd, count."""
    sel = []
    for r in rows:
        bs = _safe_float(r.get("breakout_strength"))
        if bs is None:
            continue
        if float(bs) < float(threshold):
            continue
        ret = _safe_float(r.get(ret_key))
        dd = _safe_float(r.get(dd_key))
        if ret is None or dd is None:
            continue
        sel.append((float(ret), float(dd)))
    n = len(sel)
    if n == 0:
        return None, None, None, 0
    rets = [x[0] for x in sel]
    dds = [x[1] for x in sel]
    avg_ret = float(sum(rets) / n)
    win_rate = float(sum(1 for x in rets if x > 0.0) / n)
    avg_dd = float(sum(dds) / n)
    return avg_ret, win_rate, avg_dd, n


def _score_sharpe_like(avg_ret: float, win_rate: float, avg_dd: float) -> float:
    return float(avg_ret * win_rate - abs(avg_dd))


def _grid_thresholds(rows: Sequence[Mapping[str, Any]]) -> List[float]:
    xs = [_safe_float(r.get("breakout_strength")) for r in rows]
    xs = [x for x in xs if x is not None]
    if not xs:
        return list(np.linspace(0.0, 1.0, 20))
    lo, hi = float(min(xs)), float(max(xs))
    if hi <= lo:
        return [lo]
    lin = np.linspace(0.0, 1.0, 20)
    pct = np.quantile(xs, np.linspace(0.05, 0.95, 12))
    merged = sorted(set(float(x) for x in np.unique(np.concatenate([lin, pct]))))
    return merged


def _optimize_threshold_for_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    ret_key: str,
    dd_key: str,
) -> Tuple[Optional[float], float, Dict[str, Any], List[Tuple[float, float]]]:
    """
    Döndürür: (best_threshold, best_score, metric_summary_at_best, scored_list for stability)
    scored_list: (threshold, score) geçerli grid noktaları
    """
    valid = _rows_with_valid_outcomes(rows, ret_key, dd_key)
    if len(valid) < 3:
        return None, float("-inf"), {}, []

    grid = _grid_thresholds(valid)
    scored: List[Tuple[float, float]] = []
    best_t: Optional[float] = None
    best_score = float("-inf")
    best_summary: Dict[str, Any] = {}

    for t in grid:
        ar, wr, add, cnt = _metrics_at_threshold(valid, t, ret_key, dd_key)
        if ar is None or wr is None or add is None or cnt < 3:
            continue
        sc = _score_sharpe_like(ar, wr, add)
        scored.append((float(t), float(sc)))
        if sc > best_score:
            best_score = sc
            best_t = float(t)
            best_summary = {
                "avg_ret_5d": ar,
                "win_rate_5d": wr,
                "avg_max_drawdown_5d": add,
                "count_at_threshold": cnt,
                "target_ret_key": ret_key,
                "drawdown_key": dd_key,
            }

    return best_t, best_score, best_summary, scored


def _confidence_from_samples_and_gap(
    sample_size: int,
    min_samples: int,
    best_score: float,
    second_best: float,
) -> float:
    if min_samples <= 0:
        return 0.0
    dens = min(1.0, float(sample_size) / float(2 * min_samples))
    denom = abs(best_score) + 1e-9
    gap = (best_score - second_best) / denom if second_best > float("-inf") else 0.0
    gap = float(max(0.0, min(1.0, gap)))
    conf = dens * (0.5 + 0.5 * gap)
    return float(min(1.0, max(0.0, conf)))


def compute_adaptive_thresholds(
    *,
    signals: List[Dict[str, Any]],
    lookback_days: int = 30,
    min_samples: int = 50,
    baseline_min_breakout_strength: Optional[float] = None,
    target_metric: str = "ret_5d",
    max_adjustment: float = 0.1,
    optimization_mode: str = "maximize_sharpe_like",
    as_of_date: Optional[Any] = None,
    confidence_floor: float = 0.3,
) -> Dict[str, Any]:
    """
    Tier 1 + Tier 2 geçmiş sinyalleri üzerinde grid araması; öneriyi baseline’a klip’ler.

    target_metric: ret_5d (varsayılan) veya ret_10d vb. (dd eşlemesi max_drawdown_5d / 10d).
    """
    _ = optimization_mode
    ret_key = str(target_metric) if target_metric in ("ret_5d", "ret_10d", "ret_3d", "ret_1d") else "ret_5d"
    dd_map = {
        "ret_5d": "max_drawdown_5d",
        "ret_10d": "max_drawdown_10d",
        "ret_3d": "max_drawdown_3d",
        "ret_1d": "max_drawdown_3d",
    }
    dd_key = dd_map.get(ret_key, "max_drawdown_5d")

    ref = as_of_date
    if ref is None and signals:
        try:
            ref = max(
                pd_ts_normalize(s.get("signal_date")) for s in signals if s.get("signal_date") is not None
            )
        except Exception:  # noqa: BLE001
            ref = None

    windowed = (
        filter_signals_by_lookback(signals, as_of_date=ref, lookback_days=lookback_days) if ref is not None else list(signals)
    )

    def _seg(tier_vals: Tuple[int, ...]) -> List[Dict[str, Any]]:
        return [dict(s) for s in windowed if _safe_int_tier(s.get("tier")) in tier_vals]

    tier1_rows = _seg((TIER_1,))
    tier2_rows = _seg((TIER_2,))
    combined_rows = _seg((TIER_1, TIER_2))

    def _run(name: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        bt, bs, summ, scored = _optimize_threshold_for_rows(rows, ret_key=ret_key, dd_key=dd_key)
        second = float("-inf")
        if len(scored) >= 2:
            ordered = sorted(scored, key=lambda x: x[1], reverse=True)
            second = ordered[1][1] if len(ordered) > 1 else float("-inf")
        return {
            "segment": name,
            "best_threshold_raw": bt,
            "best_score": bs,
            "metric_summary": summ,
            "sample_size": len(_rows_with_valid_outcomes(rows, ret_key, dd_key)),
            "scored_grid_points": len(scored),
            "second_best_score": second,
        }

    a1 = _run("tier1", tier1_rows)
    a2 = _run("tier2", tier2_rows)
    ac = _run("combined", combined_rows)

    sample_size = int(ac["sample_size"])
    baseline = baseline_min_breakout_strength
    best_raw = ac.get("best_threshold_raw")
    best_score = float(ac.get("best_score") or float("-inf"))
    second_best = float(ac.get("second_best_score") or float("-inf"))

    fallback_payload = {
        "recommended_min_breakout_strength": float(baseline) if baseline is not None else 0.0,
        "baseline_min_breakout_strength": baseline,
        "sample_size": sample_size,
        "metric_summary": ac.get("metric_summary") or {},
        "confidence": 0.0,
        "analysis_tier1": a1,
        "analysis_tier2": a2,
        "analysis_combined": ac,
        "used_fallback": True,
        "fallback_reason": None,
    }

    if baseline is None:
        fb = dict(fallback_payload)
        fb["fallback_reason"] = "baseline_none"
        return fb

    if sample_size < int(min_samples):
        fb = dict(fallback_payload)
        fb["recommended_min_breakout_strength"] = float(baseline)
        fb["fallback_reason"] = "insufficient_samples"
        return fb

    if best_raw is None:
        fb = dict(fallback_payload)
        fb["recommended_min_breakout_strength"] = float(baseline)
        fb["fallback_reason"] = "no_valid_grid"
        return fb

    lo = float(baseline) - float(max_adjustment)
    hi = float(baseline) + float(max_adjustment)
    clipped = float(max(lo, min(hi, float(best_raw))))

    conf = _confidence_from_samples_and_gap(sample_size, int(min_samples), best_score, second_best)

    if conf < float(confidence_floor):
        return {
            "recommended_min_breakout_strength": float(baseline),
            "baseline_min_breakout_strength": float(baseline),
            "sample_size": sample_size,
            "metric_summary": ac.get("metric_summary") or {},
            "confidence": float(conf),
            "analysis_tier1": a1,
            "analysis_tier2": a2,
            "analysis_combined": ac,
            "used_fallback": True,
            "fallback_reason": "low_confidence",
            "clipped_candidate": clipped,
        }

    return {
        "recommended_min_breakout_strength": clipped,
        "baseline_min_breakout_strength": float(baseline),
        "sample_size": sample_size,
        "metric_summary": ac.get("metric_summary") or {},
        "confidence": float(conf),
        "analysis_tier1": a1,
        "analysis_tier2": a2,
        "analysis_combined": ac,
        "used_fallback": False,
        "fallback_reason": None,
        "raw_best_threshold": float(best_raw),
    }


def get_effective_threshold(
    *,
    regime: str,
    thresholds: Mapping[str, Any],
    baseline_min_breakout_strength: float,
    fallback_to_global: bool = True,
) -> float:
    """
    Rejim paketinden uygulanacak eşik: önce ilgili rejim (used_fallback değilse),
    sonra isteğe bağlı global öneri, son çare baseline.
    """
    rk = str(regime).lower()
    if rk not in ("bull", "bear", "sideways"):
        rk = "sideways"
    loc = thresholds.get(rk)
    if isinstance(loc, Mapping) and not bool(loc.get("used_fallback")):
        v = loc.get("recommended_min_breakout_strength")
        if v is not None:
            return float(v)
    g = thresholds.get("global")
    if fallback_to_global and isinstance(g, Mapping):
        gv = g.get("recommended_min_breakout_strength")
        if gv is not None:
            return float(gv)
    return float(baseline_min_breakout_strength)


def compute_regime_adaptive_thresholds(
    *,
    signals: List[Dict[str, Any]],
    lookback_days: int = 30,
    min_samples: int = 50,
    min_samples_per_regime: int = 20,
    baseline_min_breakout_strength: Optional[float] = None,
    target_metric: str = "ret_5d",
    max_adjustment: float = 0.1,
    optimization_mode: str = "maximize_sharpe_like",
    as_of_date: Optional[Any] = None,
    confidence_floor: float = 0.3,
) -> Dict[str, Any]:
    """
    Global adaptif sonuç ile bull / bear / sideways için ayrı ayrı compute_adaptive_thresholds.
    Rejim, sinyal sözlüğündeki market_spy_above_sma50 ve trend_strength alanlarından türetilir.
    """
    global_out = compute_adaptive_thresholds(
        signals=signals,
        lookback_days=lookback_days,
        min_samples=min_samples,
        baseline_min_breakout_strength=baseline_min_breakout_strength,
        target_metric=target_metric,
        max_adjustment=max_adjustment,
        optimization_mode=optimization_mode,
        as_of_date=as_of_date,
        confidence_floor=confidence_floor,
    )

    from .regime_detection import detect_market_regime

    ref = as_of_date
    if ref is None and signals:
        try:
            ref = max(
                pd_ts_normalize(s.get("signal_date"))
                for s in signals
                if s.get("signal_date") is not None
            )
        except Exception:  # noqa: BLE001
            ref = None

    windowed: List[Dict[str, Any]]
    if ref is not None:
        windowed = filter_signals_by_lookback(signals, as_of_date=ref, lookback_days=lookback_days)
    else:
        windowed = [dict(s) for s in signals]

    per: Dict[str, Dict[str, Any]] = {}
    for label in ("bull", "bear", "sideways"):
        sub = [dict(s) for s in windowed if detect_market_regime(row=s) == label]
        per[label] = compute_adaptive_thresholds(
            signals=sub,
            lookback_days=lookback_days,
            min_samples=int(min_samples_per_regime),
            baseline_min_breakout_strength=baseline_min_breakout_strength,
            target_metric=target_metric,
            max_adjustment=max_adjustment,
            optimization_mode=optimization_mode,
            as_of_date=ref,
            confidence_floor=confidence_floor,
        )

    return {
        "global": global_out,
        "bull": per["bull"],
        "bear": per["bear"],
        "sideways": per["sideways"],
    }
