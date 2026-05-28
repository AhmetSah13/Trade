# -*- coding: utf-8 -*-
"""
Capacity Pressure Analysis (analytics layer)

Amaç:
- MAX_POSITIONS_REACHED / portfolio_capacity_reject baskısını sayısal analiz etmek
- "max_positions artırılmalı mı, yoksa selection/cutoff mı iyileşmeli?" sorusuna veri temelli cevap üretmek

Default kaynaklar:
- reports/execution_outcome_evaluation_dataset.csv
- reports/execution_outcome_evaluation_summary.json
- reports/risk_reject_audit.csv (opsiyonel)

Çıktılar:
- reports/capacity_pressure_analysis.json
- reports/capacity_pressure_analysis.md

Not:
Bu modül trading logic'i değiştirmez. Fail-safe çalışır: eksik dosya/kolon varsa raporu yine üretir.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


ASSESS_CAP_TOO_TIGHT = "capacity_constraint_may_be_too_tight"
ASSESS_CAP_REASONABLE = "current_capacity_selection_looks_reasonable"
ASSESS_INSUFFICIENT = "insufficient_data"


def _now_utc_iso() -> str:
    return datetime.utcnow().replace(tzinfo=timezone.utc).isoformat()


def load_optional_csv(path: Path) -> pd.DataFrame:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
    except OSError:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def load_optional_json(path: Path) -> Dict[str, Any]:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return {}
    except OSError:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _safe_series(df: pd.DataFrame, col: str) -> pd.Series:
    if df is None or df.empty or col not in df.columns:
        return pd.Series(dtype=object)
    return df[col]


def _to_str(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype=str)
    return series.fillna("NA").astype(str)


def _to_num(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(series, errors="coerce")


def _mean_or_none(series: pd.Series) -> Optional[float]:
    s = _to_num(series).dropna()
    if s.empty:
        return None
    return float(s.mean())


def _median_or_none(series: pd.Series) -> Optional[float]:
    s = _to_num(series).dropna()
    if s.empty:
        return None
    return float(s.median())


def _positive_rate(series: pd.Series) -> Optional[float]:
    s = _to_num(series).dropna()
    if s.empty:
        return None
    return float((s > 0).sum() / len(s))


def _top_counts(series: pd.Series, *, top_n: int = 10) -> Dict[str, int]:
    s = _to_str(series).astype(str).str.strip()
    s = s[s != ""]
    if s.empty:
        return {}
    vc = s.value_counts().head(top_n)
    return {str(k): int(v) for k, v in vc.to_dict().items()}


def identify_capacity_rejects(df: pd.DataFrame) -> pd.Series:
    """
    Capacity reject tanımı (deterministik):
    - risk_reject_class == portfolio_capacity_reject
      veya
    - normalized_risk_reason == max_positions_reached
    """
    if df is None or df.empty:
        return pd.Series(dtype=bool)
    m = pd.Series(False, index=df.index)
    if "risk_reject_class" in df.columns:
        m = m | (_to_str(df["risk_reject_class"]) == "portfolio_capacity_reject")
    if "normalized_risk_reason" in df.columns:
        m = m | (_to_str(df["normalized_risk_reason"]).str.lower() == "max_positions_reached")
    return m.fillna(False).astype(bool)


def _risk_approve_mask(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty or "risk_decision" not in df.columns:
        return pd.Series(False, index=df.index if df is not None else None, dtype=bool)
    return _to_str(df["risk_decision"]).str.upper().fillna("NA") == "APPROVE"


def _safe_examples(df: pd.DataFrame, *, limit: int = 10) -> List[Dict[str, Any]]:
    cols = [
        "ticker",
        "signal_date",
        "strategy_name",
        "ranking_score",
        "realized_return",
        "forward_return_1d",
        "forward_return_3d",
        "forward_return_5d",
        "normalized_risk_reason",
        "risk_reject_class",
    ]
    out: List[Dict[str, Any]] = []
    if df is None or df.empty:
        return out
    use_cols = [c for c in cols if c in df.columns]
    sub = df[use_cols].head(int(limit))
    for _, r in sub.iterrows():
        out.append({c: r.get(c) for c in use_cols})
    return out


def build_capacity_pressure_overview(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty:
        return {
            "capacity_reject_rows": 0,
            "approve_rows": 0,
            "not_reject_rows": 0,
            "capacity_reject_rate": 0.0,
            "distinct_signal_dates_with_capacity_rejects": 0,
            "distinct_tickers_rejected_for_capacity": 0,
            "most_common_capacity_reason_counts": {},
        }
    cap_m = identify_capacity_rejects(df)
    app_m = _risk_approve_mask(df)
    reject_m = _to_str(_safe_series(df, "risk_decision")).str.upper() == "REJECT" if "risk_decision" in df.columns else pd.Series(False, index=df.index)

    total = int(len(df))
    cap_n = int(cap_m.sum())
    app_n = int(app_m.sum())
    not_reject_n = int((~reject_m.fillna(False)).sum())
    rate = float(cap_n / total) if total else 0.0

    cap_df = df[cap_m].copy()
    return {
        "capacity_reject_rows": cap_n,
        "approve_rows": app_n,
        "not_reject_rows": not_reject_n,
        "capacity_reject_rate": rate,
        "distinct_signal_dates_with_capacity_rejects": int(_to_str(_safe_series(cap_df, "signal_date")).nunique()) if "signal_date" in cap_df.columns else 0,
        "distinct_tickers_rejected_for_capacity": int(_to_str(_safe_series(cap_df, "ticker")).nunique()) if "ticker" in cap_df.columns else 0,
        "most_common_capacity_reason_counts": _top_counts(_safe_series(cap_df, "normalized_risk_reason"), top_n=10) if "normalized_risk_reason" in cap_df.columns else {},
    }


def build_daily_capacity_pressure(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or "signal_date" not in df.columns:
        return {
            "by_signal_date": {},
            "days_with_highest_capacity_pressure": [],
            "days_where_capacity_rejects_outperformed_approvals": [],
        }
    cap_m = identify_capacity_rejects(df)
    app_m = _risk_approve_mask(df)
    exec_m = _safe_series(df, "has_execution").fillna(False).astype(bool) if "has_execution" in df.columns else pd.Series(False, index=df.index)

    dates = _to_str(df["signal_date"])
    by_day: Dict[str, Any] = {}
    for d in sorted(dates.unique()):
        sub = df[dates == d].copy()
        if sub.empty:
            continue
        sub_cap = sub[cap_m.loc[sub.index]] if not cap_m.empty else pd.DataFrame()
        sub_app = sub[app_m.loc[sub.index]] if not app_m.empty else pd.DataFrame()
        sub_exec_count = int(exec_m.loc[sub.index].sum()) if isinstance(exec_m, pd.Series) else 0

        by_day[d] = {
            "candidate_count": int(len(sub)),
            "approve_count": int(len(sub_app)),
            "capacity_reject_count": int(len(sub_cap)),
            "executed_count": int(sub_exec_count),
            "avg_ranking_score_approved": _mean_or_none(_safe_series(sub_app, "ranking_score")) if "ranking_score" in sub_app.columns else None,
            "avg_ranking_score_capacity_rejected": _mean_or_none(_safe_series(sub_cap, "ranking_score")) if "ranking_score" in sub_cap.columns else None,
            "avg_realized_return_approved": _mean_or_none(_safe_series(sub_app, "realized_return")) if "realized_return" in sub_app.columns else None,
            "avg_realized_return_capacity_rejected": _mean_or_none(_safe_series(sub_cap, "realized_return")) if "realized_return" in sub_cap.columns else None,
        }

    items = [(k, int(v.get("capacity_reject_count", 0)), int(v.get("candidate_count", 0))) for k, v in by_day.items()]
    items.sort(key=lambda x: (x[1], x[2]), reverse=True)
    top_pressure = [{"signal_date": k, "capacity_reject_count": c, "candidate_count": n} for k, c, n in items[:10] if c > 0]

    outperf: List[Dict[str, Any]] = []
    for k, v in by_day.items():
        cap_rr = v.get("avg_realized_return_capacity_rejected")
        app_rr = v.get("avg_realized_return_approved")
        if cap_rr is None or app_rr is None:
            continue
        if float(cap_rr) > float(app_rr):
            outperf.append(
                {
                    "signal_date": k,
                    "avg_realized_return_capacity_rejected": float(cap_rr),
                    "avg_realized_return_approved": float(app_rr),
                    "capacity_reject_count": int(v.get("capacity_reject_count", 0)),
                    "approve_count": int(v.get("approve_count", 0)),
                }
            )
    outperf.sort(key=lambda x: (x["avg_realized_return_capacity_rejected"] - x["avg_realized_return_approved"]), reverse=True)

    return {
        "by_signal_date": by_day,
        "days_with_highest_capacity_pressure": out_pressure if (out_pressure := top_pressure) else [],
        "days_where_capacity_rejects_outperformed_approvals": outperf[:10],
    }


def compare_approved_vs_capacity_rejected(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty:
        return {"assessment": ASSESS_INSUFFICIENT, "reasoning": ["Veri yok."]}
    cap_m = identify_capacity_rejects(df)
    app_m = _risk_approve_mask(df)
    cap = df[cap_m].copy()
    app = df[app_m].copy()

    def group_stats(sub: pd.DataFrame) -> Dict[str, Any]:
        return {
            "row_count": int(len(sub)),
            "avg_ranking_score": _mean_or_none(_safe_series(sub, "ranking_score")) if "ranking_score" in sub.columns else None,
            "median_ranking_score": _median_or_none(_safe_series(sub, "ranking_score")) if "ranking_score" in sub.columns else None,
            "avg_realized_return": _mean_or_none(_safe_series(sub, "realized_return")) if "realized_return" in sub.columns else None,
            "median_realized_return": _median_or_none(_safe_series(sub, "realized_return")) if "realized_return" in sub.columns else None,
            "positive_realized_return_rate": _positive_rate(_safe_series(sub, "realized_return")) if "realized_return" in sub.columns else None,
            "avg_forward_return_1d": _mean_or_none(_safe_series(sub, "forward_return_1d")) if "forward_return_1d" in sub.columns else None,
            "avg_forward_return_3d": _mean_or_none(_safe_series(sub, "forward_return_3d")) if "forward_return_3d" in sub.columns else None,
            "avg_forward_return_5d": _mean_or_none(_safe_series(sub, "forward_return_5d")) if "forward_return_5d" in sub.columns else None,
        }

    app_stats = group_stats(app)
    cap_stats = group_stats(cap)

    reasoning: List[str] = []
    if app_stats["row_count"] < 2 or cap_stats["row_count"] < 2:
        return {
            "approved_group_stats": app_stats,
            "capacity_rejected_group_stats": cap_stats,
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["Gruplarda örneklem yetersiz; kesin yorum için veri az."],
        }

    app_rr = app_stats.get("avg_realized_return")
    cap_rr = cap_stats.get("avg_realized_return")
    if app_rr is not None and cap_rr is not None:
        reasoning.append(f"Avg realized_return: APPROVE={app_rr:.4f}, CAPACITY_REJECT={cap_rr:.4f}.")

    if app_rr is not None and cap_rr is not None and float(cap_rr) >= float(app_rr):
        assessment = ASSESS_CAP_TOO_TIGHT
        reasoning.append("Capacity-reject outcome APPROVE'a yakın/üstte; kapasite kısıtı fazla sıkı olabilir.")
    elif app_rr is not None and cap_rr is not None and float(app_rr) > float(cap_rr) + 0.005:
        assessment = ASSESS_CAP_REASONABLE
        reasoning.append("APPROVE belirgin daha iyi; mevcut kapasite seçimi makul görünüyor olabilir.")
    else:
        assessment = ASSESS_INSUFFICIENT
        reasoning.append("Fark net değil; daha fazla veri gerekebilir.")

    return {
        "approved_group_stats": app_stats,
        "capacity_rejected_group_stats": cap_stats,
        "assessment": assessment,
        "reasoning": reasoning,
    }


def analyze_cutoff_quality(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or "ranking_score" not in df.columns or "signal_date" not in df.columns:
        return {
            "lowest_ranked_approved_examples": [],
            "highest_ranked_capacity_rejected_examples": [],
            "capacity_rejected_above_approved_cutoff_count": 0,
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["ranking_score veya signal_date yok; cutoff analizi yapılamıyor."],
        }
    cap_m = identify_capacity_rejects(df)
    app_m = _risk_approve_mask(df)
    dates = _to_str(df["signal_date"])
    rk = _to_num(df["ranking_score"])

    above = 0
    for d in dates.unique():
        day_idx = df.index[dates == d]
        if len(day_idx) == 0:
            continue
        app_idx = [i for i in day_idx if bool(app_m.loc[i])]
        cap_idx = [i for i in day_idx if bool(cap_m.loc[i])]
        if not app_idx or not cap_idx:
            continue
        app_min = rk.loc[app_idx].dropna()
        cap_scores = rk.loc[cap_idx].dropna()
        if app_min.empty or cap_scores.empty:
            continue
        cutoff = float(app_min.min())
        above += int((cap_scores > cutoff).sum())

    app = df[app_m].copy()
    cap = df[cap_m].copy()
    app["_rk"] = _to_num(_safe_series(app, "ranking_score"))
    cap["_rk"] = _to_num(_safe_series(cap, "ranking_score"))

    lowest_app = app.sort_values("_rk", ascending=True).head(10)
    highest_cap = cap.sort_values("_rk", ascending=False).head(10)

    reasoning = [f"capacity_rejected_above_approved_cutoff_count={int(above)}."]
    if above > 0:
        assessment = ASSESS_CAP_TOO_TIGHT
        reasoning.append("Bazı capacity reject adayları aynı gün APPROVE cutoff'un üzerinde; selection/cutoff baskısı var gibi.")
    else:
        assessment = ASSESS_CAP_REASONABLE
        reasoning.append("Capacity reject adayları cutoff'un üzerinde görünmüyor; cutoff daha tutarlı olabilir.")

    return {
        "lowest_ranked_approved_examples": _safe_examples(lowest_app, limit=10),
        "highest_ranked_capacity_rejected_examples": _safe_examples(highest_cap, limit=10),
        "capacity_rejected_above_approved_cutoff_count": int(above),
        "assessment": assessment,
        "reasoning": reasoning,
    }


def simulate_capacity_increase(df: pd.DataFrame, *, plus_k: int) -> Dict[str, Any]:
    if df is None or df.empty or "signal_date" not in df.columns or "ranking_score" not in df.columns:
        return {
            "additional_candidates": 0,
            "additional_candidates_stats": {},
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["signal_date veya ranking_score yok; simülasyon yapılamıyor."],
        }
    cap_m = identify_capacity_rejects(df)
    dates = _to_str(df["signal_date"])
    rk = _to_num(df["ranking_score"])

    chosen_idx: List[int] = []
    for d in dates.unique():
        idx = df.index[(dates == d) & cap_m]
        if len(idx) == 0:
            continue
        sub = pd.DataFrame({"idx": list(idx), "rk": rk.loc[idx].values}).dropna()
        if sub.empty:
            continue
        sub = sub.sort_values("rk", ascending=False).head(int(plus_k))
        chosen_idx.extend([int(x) for x in sub["idx"].tolist()])

    add = df.loc[chosen_idx].copy() if chosen_idx else pd.DataFrame()
    stats = {
        "row_count": int(len(add)),
        "avg_ranking_score": _mean_or_none(_safe_series(add, "ranking_score")) if "ranking_score" in add.columns else None,
        "avg_realized_return": _mean_or_none(_safe_series(add, "realized_return")) if "realized_return" in add.columns else None,
        "positive_realized_return_rate": _positive_rate(_safe_series(add, "realized_return")) if "realized_return" in add.columns else None,
        "avg_forward_return_1d": _mean_or_none(_safe_series(add, "forward_return_1d")) if "forward_return_1d" in add.columns else None,
        "avg_forward_return_3d": _mean_or_none(_safe_series(add, "forward_return_3d")) if "forward_return_3d" in add.columns else None,
        "avg_forward_return_5d": _mean_or_none(_safe_series(add, "forward_return_5d")) if "forward_return_5d" in add.columns else None,
    }

    reasoning: List[str] = []
    if stats["row_count"] == 0:
        return {
            "additional_candidates": 0,
            "additional_candidates_stats": stats,
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["Capacity reject yok veya +k aday seçilemedi."],
        }

    rr = stats.get("avg_realized_return")
    if rr is not None and float(rr) > 0:
        assessment = ASSESS_CAP_TOO_TIGHT
        reasoning.append("Ek adayların ortalama realized_return pozitif; +k capacity denemesi umut verici olabilir.")
    else:
        assessment = ASSESS_CAP_REASONABLE
        reasoning.append("Ek adayların ortalama realized_return pozitif değil; capacity artışı riskli olabilir.")

    return {
        "additional_candidates": int(stats["row_count"]),
        "additional_candidates_stats": stats,
        "assessment": assessment,
        "reasoning": reasoning,
    }


def analyze_concentration(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty:
        return {}
    cap = df[identify_capacity_rejects(df)].copy()
    if cap.empty:
        return {
            "ticker_frequency_among_capacity_rejects": {},
            "strategy_frequency_among_capacity_rejects": {},
            "same_day_duplicate_ticker_counts": {},
        }
    out: Dict[str, Any] = {}
    if "ticker" in cap.columns:
        out["ticker_frequency_among_capacity_rejects"] = _top_counts(_safe_series(cap, "ticker"), top_n=20)
    else:
        out["ticker_frequency_among_capacity_rejects"] = {}
    if "strategy_name" in cap.columns:
        out["strategy_frequency_among_capacity_rejects"] = _top_counts(_safe_series(cap, "strategy_name"), top_n=20)
    else:
        out["strategy_frequency_among_capacity_rejects"] = {}
    if "ticker" in cap.columns and "signal_date" in cap.columns:
        key = _to_str(cap["signal_date"]) + "|" + _to_str(cap["ticker"])
        vc = key.value_counts()
        dup = vc[vc > 1].head(20)
        out["same_day_duplicate_ticker_counts"] = {str(k): int(v) for k, v in dup.to_dict().items()}
    else:
        out["same_day_duplicate_ticker_counts"] = {}
    if "sector" in cap.columns:
        out["sector_frequency_among_capacity_rejects"] = _top_counts(_safe_series(cap, "sector"), top_n=20)
    if "market_regime" in cap.columns:
        out["market_regime_breakdown"] = _top_counts(_safe_series(cap, "market_regime"), top_n=10)
    return out


def build_top_missed_opportunities(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    cap = df[identify_capacity_rejects(df)].copy()
    if cap.empty:
        return []
    cap["_rk"] = _to_num(_safe_series(cap, "ranking_score")) if "ranking_score" in cap.columns else pd.Series([0.0] * len(cap), index=cap.index)
    cap["_rr"] = _to_num(_safe_series(cap, "realized_return")) if "realized_return" in cap.columns else pd.Series([0.0] * len(cap), index=cap.index)
    cap["_f5"] = _to_num(_safe_series(cap, "forward_return_5d")) if "forward_return_5d" in cap.columns else pd.Series([0.0] * len(cap), index=cap.index)
    cap["_f3"] = _to_num(_safe_series(cap, "forward_return_3d")) if "forward_return_3d" in cap.columns else pd.Series([0.0] * len(cap), index=cap.index)

    cap["_priority"] = cap["_rk"].fillna(0) * 1.0 + (cap["_rr"].fillna(0) > 0).astype(int) * 1000 + (cap["_f5"].fillna(0) > 0).astype(int) * 100 + (cap["_f3"].fillna(0) > 0).astype(int) * 10
    cap = cap.sort_values("_priority", ascending=False).head(10)
    return _safe_examples(cap, limit=10)


def build_recommended_actions(
    *,
    approved_vs: Dict[str, Any],
    plus_1: Dict[str, Any],
    plus_2: Dict[str, Any],
    concentration: Dict[str, Any],
    daily: Dict[str, Any],
) -> List[Dict[str, Any]]:
    actions: List[Dict[str, Any]] = []
    p = 1

    plus1_assess = plus_1.get("assessment")
    plus2_assess = plus_2.get("assessment")
    comp_assess = approved_vs.get("assessment")

    if plus1_assess == ASSESS_CAP_TOO_TIGHT and plus2_assess != ASSESS_CAP_TOO_TIGHT:
        actions.append(
            {
                "priority": p,
                "action": "consider_small_max_positions_increase",
                "why": "+1 simülasyonu umut verici; +2 aynı ölçüde güçlü görünmüyor.",
                "evidence": [
                    f"plus_1.additional_candidates={plus_1.get('additional_candidates')}",
                    f"plus_1.avg_realized_return={plus_1.get('additional_candidates_stats', {}).get('avg_realized_return')}",
                    f"plus_2.assessment={plus2_assess}",
                ],
            }
        )
        p += 1
    elif plus1_assess == ASSESS_CAP_REASONABLE and comp_assess == ASSESS_CAP_REASONABLE:
        actions.append(
            {
                "priority": p,
                "action": "do_not_increase_capacity_yet",
                "why": "Counterfactual ve grup karşılaştırması, capacity artışının kalite getirmediğini ima ediyor.",
                "evidence": [f"plus_1.assessment={plus1_assess}", f"approved_vs.assessment={comp_assess}"],
            }
        )
        p += 1

    if comp_assess == ASSESS_CAP_TOO_TIGHT:
        actions.append(
            {
                "priority": p,
                "action": "test_plus_one_capacity_in_paper_trading",
                "why": "Capacity-reject adaylarının outcome'u APPROVE'a yakın/üstte görünüyor; kontrollü +1 test rasyonel.",
                "evidence": approved_vs.get("reasoning", [])[:2],
            }
        )
        p += 1

    dup = concentration.get("same_day_duplicate_ticker_counts") or {}
    if isinstance(dup, dict) and len(dup) > 0:
        actions.append(
            {
                "priority": p,
                "action": "investigate_same_day_candidate_concentration",
                "why": "Aynı gün aynı ticker/benzer aday yoğunluğu kapasiteyi dolduruyor olabilir.",
                "evidence": [f"same_day_duplicate_ticker_keys={min(len(dup), 20)}"],
            }
        )
        p += 1

    outperf = daily.get("days_where_capacity_rejects_outperformed_approvals") or []
    if isinstance(outperf, list) and len(outperf) > 0:
        actions.append(
            {
                "priority": p,
                "action": "improve_ranking_cutoff_selection",
                "why": "Bazı günlerde capacity-reject adaylar onaylananlardan daha iyi görünüyor; cutoff/selection iyileştirilebilir.",
                "evidence": [f"outperformed_days={len(outperf)}"],
            }
        )
        p += 1

    # forward return coverage uyarısı (varsa)
    add_stats = plus_1.get("additional_candidates_stats") or {}
    if add_stats.get("avg_forward_return_5d") is None:
        actions.append(
            {
                "priority": p,
                "action": "keep_capacity_constant_until_more_forward_returns",
                "why": "Forward return alanları eksik/yetersiz; capacity kararını güçlendirmek için daha fazla outcome toplanmalı.",
                "evidence": ["plus_1.avg_forward_return_5d is None"],
            }
        )
        p += 1

    return actions[:6]


def build_top_takeaways(payload: Dict[str, Any]) -> List[str]:
    es = payload.get("executive_summary") or {}
    ov = payload.get("capacity_pressure_overview") or {}
    cmpx = payload.get("approved_vs_capacity_rejected_comparison") or {}
    plus1 = (payload.get("counterfactual_capacity_simulation") or {}).get("plus_1") or {}
    takeaways: List[str] = []

    takeaways.append(
        f"Capacity reject oranı: {ov.get('capacity_reject_rate', 0.0):.2%} (capacity_reject_rows={ov.get('capacity_reject_rows', 0)} / total_rows={es.get('total_rows', 0)})."
    )
    takeaways.append(f"Approved vs capacity-rejected assessment: {cmpx.get('assessment', ASSESS_INSUFFICIENT)}.")
    takeaways.append(
        f"+1 counterfactual: additional_candidates={plus1.get('additional_candidates', 0)}, assessment={plus1.get('assessment', ASSESS_INSUFFICIENT)}."
    )
    return takeaways[:3]


def build_capacity_pressure_analysis(
    *,
    dataset_df: pd.DataFrame,
    summary_json: Dict[str, Any],
    risk_reject_audit_df: pd.DataFrame,
) -> Dict[str, Any]:
    df = dataset_df if dataset_df is not None else pd.DataFrame()
    cap_m = identify_capacity_rejects(df) if df is not None else pd.Series(dtype=bool)
    app_m = _risk_approve_mask(df) if df is not None else pd.Series(dtype=bool)

    total_rows = int(len(df)) if df is not None else 0
    cap_rows = int(cap_m.sum()) if isinstance(cap_m, pd.Series) else 0
    app_rows = int(app_m.sum()) if isinstance(app_m, pd.Series) else 0
    cap_rate = float(cap_rows / total_rows) if total_rows else 0.0

    payload: Dict[str, Any] = {
        "generated_at_utc": _now_utc_iso(),
        "inputs": {
            "dataset_rows": total_rows,
            "summary_present": bool(summary_json),
            "risk_reject_audit_rows": int(len(risk_reject_audit_df)) if risk_reject_audit_df is not None else 0,
        },
        "executive_summary": {
            "total_rows": total_rows,
            "capacity_reject_rows": cap_rows,
            "approve_rows": app_rows,
            "capacity_reject_rate": cap_rate,
            "top_takeaways": [],
        },
        "capacity_pressure_overview": build_capacity_pressure_overview(df),
        "daily_capacity_pressure": build_daily_capacity_pressure(df),
        "approved_vs_capacity_rejected_comparison": compare_approved_vs_capacity_rejected(df),
        "cutoff_quality_analysis": analyze_cutoff_quality(df),
        "counterfactual_capacity_simulation": {
            "plus_1": simulate_capacity_increase(df, plus_k=1),
            "plus_2": simulate_capacity_increase(df, plus_k=2),
        },
        "concentration_analysis": analyze_concentration(df),
        "top_missed_opportunities": build_top_missed_opportunities(df),
        "recommended_actions": [],
    }

    payload["executive_summary"]["top_takeaways"] = build_top_takeaways(payload)
    payload["recommended_actions"] = build_recommended_actions(
        approved_vs=payload.get("approved_vs_capacity_rejected_comparison") or {},
        plus_1=(payload.get("counterfactual_capacity_simulation") or {}).get("plus_1") or {},
        plus_2=(payload.get("counterfactual_capacity_simulation") or {}).get("plus_2") or {},
        concentration=payload.get("concentration_analysis") or {},
        daily=payload.get("daily_capacity_pressure") or {},
    )
    payload["extra_notes"] = {
        "summary_keys_present": sorted(list((summary_json or {}).keys()))[:50],
        "risk_reject_audit_present": bool(risk_reject_audit_df is not None and not risk_reject_audit_df.empty),
    }
    return payload


def render_markdown_report(payload: Dict[str, Any]) -> str:
    es = payload.get("executive_summary") or {}
    ov = payload.get("capacity_pressure_overview") or {}
    daily = payload.get("daily_capacity_pressure") or {}
    compx = payload.get("approved_vs_capacity_rejected_comparison") or {}
    cutoff = payload.get("cutoff_quality_analysis") or {}
    cf = payload.get("counterfactual_capacity_simulation") or {}
    conc = payload.get("concentration_analysis") or {}
    missed = payload.get("top_missed_opportunities") or []
    actions = payload.get("recommended_actions") or []

    lines: List[str] = []
    lines.append("# Capacity Pressure Analysis")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append(f"- total_rows: **{es.get('total_rows', 0)}**")
    lines.append(f"- capacity_reject_rows: **{es.get('capacity_reject_rows', 0)}** (rate: **{es.get('capacity_reject_rate', 0.0):.2%}**)")
    lines.append(f"- approve_rows: **{es.get('approve_rows', 0)}**")
    for t in es.get("top_takeaways", []) or []:
        lines.append(f"- {t}")
    lines.append("")

    lines.append("## Daily Capacity Pressure")
    top_days = daily.get("days_with_highest_capacity_pressure") or []
    if top_days:
        lines.append("En yüksek capacity baskısı günleri (top 10):")
        for it in top_days[:10]:
            lines.append(f"- {it.get('signal_date')}: capacity_reject_count={it.get('capacity_reject_count')}, candidate_count={it.get('candidate_count')}")
    else:
        lines.append("Gün bazlı veri yetersiz veya signal_date yok.")
    outperf = daily.get("days_where_capacity_rejects_outperformed_approvals") or []
    if outperf:
        lines.append("")
        lines.append("Capacity-reject adayların APPROVE'lardan daha iyi göründüğü günler (top 10):")
        for it in outperf[:10]:
            lines.append(
                f"- {it.get('signal_date')}: avg_rr(cap_reject)={it.get('avg_realized_return_capacity_rejected')}, avg_rr(approve)={it.get('avg_realized_return_approved')}"
            )
    lines.append("")

    lines.append("## Approved vs Capacity-Rejected")
    lines.append(f"- Assessment: **{compx.get('assessment', ASSESS_INSUFFICIENT)}**")
    for r in (compx.get("reasoning") or [])[:4]:
        lines.append(f"- {r}")
    lines.append("")

    lines.append("## Cutoff Quality")
    lines.append(f"- Assessment: **{cutoff.get('assessment', ASSESS_INSUFFICIENT)}**")
    for r in (cutoff.get("reasoning") or [])[:3]:
        lines.append(f"- {r}")
    lines.append("")

    lines.append("## Counterfactual: +1 / +2 Capacity")
    plus1 = cf.get("plus_1") or {}
    plus2 = cf.get("plus_2") or {}
    lines.append(f"- +1: additional_candidates={plus1.get('additional_candidates', 0)}, assessment=**{plus1.get('assessment', ASSESS_INSUFFICIENT)}**")
    lines.append(f"- +2: additional_candidates={plus2.get('additional_candidates', 0)}, assessment=**{plus2.get('assessment', ASSESS_INSUFFICIENT)}**")
    lines.append("")

    lines.append("## Concentration Patterns")
    tf = conc.get("ticker_frequency_among_capacity_rejects") or {}
    if tf:
        top = list(tf.items())[:10]
        lines.append("Capacity-reject tickers (top 10): " + ", ".join([f"{k}={v}" for k, v in top]))
    else:
        lines.append("Concentration kırılımı için yeterli kolon/veri yok.")
    lines.append("")

    lines.append("## Top Missed Opportunities")
    if missed:
        for it in missed[:10]:
            lines.append(
                f"- {it.get('signal_date')} {it.get('ticker')}: ranking_score={it.get('ranking_score')}, realized_return={it.get('realized_return')}, fwd_5d={it.get('forward_return_5d')}"
            )
    else:
        lines.append("Öne çıkan missed opportunity bulunamadı (veya veri yok).")
    lines.append("")

    lines.append("## Recommended Actions")
    if actions:
        for a in actions:
            lines.append(f"- **P{a.get('priority')}** `{a.get('action')}`: {a.get('why')}")
    else:
        lines.append("Öneri üretmek için veri yetersiz.")

    lines.append("")
    lines.append("## Capacity Pressure Overview (kısa)")
    lines.append(f"- distinct_signal_dates_with_capacity_rejects: **{ov.get('distinct_signal_dates_with_capacity_rejects', 0)}**")
    lines.append(f"- distinct_tickers_rejected_for_capacity: **{ov.get('distinct_tickers_rejected_for_capacity', 0)}**")
    lines.append("")
    return "\n".join(lines)


def write_reports(*, payload: Dict[str, Any], reports_dir: Path) -> Dict[str, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "capacity_pressure_analysis.json"
    md_path = reports_dir / "capacity_pressure_analysis.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(payload), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def load_inputs(*, reports_dir: Path) -> Dict[str, Any]:
    dataset_path = reports_dir / "execution_outcome_evaluation_dataset.csv"
    summary_path = reports_dir / "execution_outcome_evaluation_summary.json"
    audit_path = reports_dir / "risk_reject_audit.csv"
    return {
        "dataset_df": load_optional_csv(dataset_path),
        "summary_json": load_optional_json(summary_path),
        "risk_reject_audit_df": load_optional_csv(audit_path),
        "paths": {"dataset": dataset_path, "summary": summary_path, "audit": audit_path},
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=str, default="reports")
    args = parser.parse_args(argv)

    reports_dir = Path(args.reports_dir)
    inputs = load_inputs(reports_dir=reports_dir)
    payload = build_capacity_pressure_analysis(
        dataset_df=inputs["dataset_df"],
        summary_json=inputs["summary_json"],
        risk_reject_audit_df=inputs["risk_reject_audit_df"],
    )
    payload["input_paths"] = {k: str(v) for k, v in inputs.get("paths", {}).items()}
    out = write_reports(payload=payload, reports_dir=reports_dir)
    logger.info("capacity pressure reports written: %s", {k: str(v) for k, v in out.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

