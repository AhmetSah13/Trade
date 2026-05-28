# -*- coding: utf-8 -*-
"""
Execution outcome analysis report (evaluation layer).

Bu modül trading davranışını değiştirmez.
Mevcut evaluator çıktılarının üstüne karar destek raporu üretir:
- reports/execution_outcome_analysis_report.json
- reports/execution_outcome_analysis_report.md
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


ASSESS_HELPFUL = "helpful"
ASSESS_TOO_STRICT = "too_strict"
ASSESS_MIXED = "mixed"
ASSESS_INSUFFICIENT = "insufficient_data"

ASSESS_RANK_USEFUL = "ranking_score_looks_useful"
ASSESS_RANK_UNCLEAR = "ranking_score_signal_unclear"

ASSESS_FEAT_BLOCKER = "feature_coverage_blocks_edge_analysis"


def _now_utc() -> str:
    return datetime.utcnow().replace(tzinfo=timezone.utc).isoformat()


def load_dataset(path: Path) -> pd.DataFrame:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
    except OSError:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def load_summary(path: Path) -> Dict[str, Any]:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return {}
    except OSError:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _to_str_series(df: pd.DataFrame, col: str) -> pd.Series:
    if df is None or df.empty or col not in df.columns:
        return pd.Series(dtype=str)
    return df[col].fillna("NA").astype(str)


def _to_bool_series(df: pd.DataFrame, col: str) -> pd.Series:
    if df is None or df.empty or col not in df.columns:
        return pd.Series(dtype=bool)
    # pandas bool/str karışımı olabiliyor
    s = df[col]
    if s.dtype == bool:
        return s.fillna(False)
    return s.map(lambda v: True if str(v).strip().lower() in ("true", "1", "yes", "y", "t") else False)


def safe_numeric_stats(series: pd.Series) -> Dict[str, Any]:
    s = pd.to_numeric(series, errors="coerce") if series is not None else pd.Series(dtype=float)
    s = s.dropna()
    if s.empty:
        return {"non_null_count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "non_null_count": int(len(s)),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "min": float(s.min()),
        "max": float(s.max()),
    }


def _group_numeric_stats(df: pd.DataFrame, group_col: str, value_col: str) -> Dict[str, Any]:
    if df is None or df.empty or group_col not in df.columns or value_col not in df.columns:
        return {}
    out: Dict[str, Any] = {}
    g = _to_str_series(df, group_col)
    for key, idx in g.groupby(g).groups.items():
        sub = df.loc[list(idx)]
        out[str(key)] = {"count": int(len(sub)), **safe_numeric_stats(sub[value_col])}
    return out


def _group_execution_rate(df: pd.DataFrame, group_col: str, executed_col: str = "has_execution") -> Dict[str, Any]:
    if df is None or df.empty or group_col not in df.columns or executed_col not in df.columns:
        return {}
    out: Dict[str, Any] = {}
    g = _to_str_series(df, group_col)
    ex = _to_bool_series(df, executed_col)
    for key, idx in g.groupby(g).groups.items():
        sub_ex = ex.loc[list(idx)]
        row_count = int(len(sub_ex))
        executed_count = int(sub_ex.fillna(False).astype(bool).sum())
        out[str(key)] = {
            "row_count": row_count,
            "executed_count": executed_count,
            "execution_rate": float(executed_count / row_count) if row_count > 0 else 0.0,
        }
    return out


def _top_counts_from_dict(d: Mapping[str, Any], *, top_n: int = 5) -> List[Dict[str, Any]]:
    items: List[Tuple[str, int]] = []
    for k, v in (d or {}).items():
        try:
            items.append((str(k), int(v)))
        except Exception:  # noqa: BLE001
            continue
    items.sort(key=lambda x: x[1], reverse=True)
    return [{"name": k, "count": c} for k, c in items[:top_n]]


def _mean_if_available(stats: Mapping[str, Any]) -> Optional[float]:
    try:
        m = stats.get("mean")
        if m is None:
            return None
        return float(m)
    except Exception:  # noqa: BLE001
        return None


def _assess_gate_helpfulness(
    *,
    approve_exec_rate: Optional[float],
    reject_exec_rate: Optional[float],
    approve_mean_return: Optional[float],
    reject_mean_return: Optional[float],
    min_rows_each: int,
    approve_rows: int,
    reject_rows: int,
) -> Tuple[str, List[str]]:
    reasoning: List[str] = []
    if approve_rows < min_rows_each or reject_rows < min_rows_each:
        reasoning.append("Gruplarda örneklem yetersiz; kesin yorum için veri az görünüyor.")
        return ASSESS_INSUFFICIENT, reasoning

    if approve_exec_rate is not None and reject_exec_rate is not None:
        reasoning.append(f"Execution rate: APPROVE={approve_exec_rate:.2%}, REJECT={reject_exec_rate:.2%}.")
    if approve_mean_return is not None and reject_mean_return is not None:
        reasoning.append(f"Mean return: APPROVE={approve_mean_return:.4f}, REJECT={reject_mean_return:.4f}.")

    # Heuristic: approve daha çok execute oluyor + return daha iyi -> helpful
    if (
        approve_exec_rate is not None
        and reject_exec_rate is not None
        and approve_exec_rate >= reject_exec_rate + 0.10
        and approve_mean_return is not None
        and reject_mean_return is not None
        and approve_mean_return > reject_mean_return
    ):
        reasoning.append("APPROVE grubu hem daha çok yürütülüyor hem de return daha iyi görünüyor; gate faydalı olabilir.")
        return ASSESS_HELPFUL, reasoning

    # Heuristic: reject return approve kadar iyi veya daha iyi -> too strict
    if (
        approve_mean_return is not None
        and reject_mean_return is not None
        and reject_mean_return >= approve_mean_return
    ):
        reasoning.append("REJECT grubunun return'leri en az APPROVE kadar iyi görünüyor; gate fazla sert olabilir.")
        return ASSESS_TOO_STRICT, reasoning

    reasoning.append("Sinyaller karışık görünüyor; gate etkisi net değil.")
    return ASSESS_MIXED, reasoning


def assess_risk_gate(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or "risk_decision" not in df.columns:
        return {
            "row_count_by_status": {},
            "execution_rate_by_status": {},
            "realized_return_by_status": {},
            "forward_return_by_status": {},
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["risk_decision alanı yok veya veri boş."],
            "includes_portfolio_capacity_rejects": False,
            "portfolio_capacity_reject_count": 0,
            "true_risk_reject_count": 0,
            "assessment_scope_note": "",
        }
    # Capacity reject ayrımı: risk_reject_class (analytics enrichment) varsa REJECT analizini temizle.
    cap_cnt = 0
    true_cnt = 0
    includes_cap = False
    if "risk_reject_class" in df.columns and "risk_decision" in df.columns:
        rdc = _to_str_series(df, "risk_reject_class")
        rd = _to_str_series(df, "risk_decision")
        cap_cnt = int(((rd == "REJECT") & (rdc == "portfolio_capacity_reject")).sum())
        true_cnt = int(((rd == "REJECT") & (rdc == "true_risk_reject")).sum())
        includes_cap = cap_cnt > 0

    scope_note = ""
    if includes_cap:
        scope_note = (
            "MAX_POSITIONS_REACHED satırları true risk strictness değerlendirmesinden hariç tutuldu; "
            "bunlar portfolio capacity/slot kısıtı olarak yorumlanmalıdır."
        )

    # True risk strictness değerlendirmesi için filtrelenmiş DF
    df_eval = df.copy()
    if "risk_reject_class" in df_eval.columns:
        m = ~((df_eval.get("risk_decision").astype(str).str.upper() == "REJECT") & (df_eval.get("risk_reject_class").astype(str) == "portfolio_capacity_reject"))
        df_eval = df_eval[m].copy()

    # Eğer REJECT'lerin tamamı capacity ise: true risk için insufficient_data
    if "risk_reject_class" in df.columns and true_cnt == 0 and cap_cnt > 0:
        row_counts = _to_str_series(df, "risk_decision").value_counts().to_dict()
        ex = _group_execution_rate(df, "risk_decision")
        rr = _group_numeric_stats(df, "risk_decision", "realized_return")
        f5 = _group_numeric_stats(df, "risk_decision", "forward_return_5d") if "forward_return_5d" in df.columns else {}
        return {
            "row_count_by_status": {str(k): int(v) for k, v in row_counts.items()},
            "execution_rate_by_status": ex,
            "realized_return_by_status": rr,
            "forward_return_by_status": {"forward_return_5d": f5},
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": [
                "REJECT satırlarının tamamı portfolio_capacity_reject görünüyor; true risk threshold strictness için veri yok.",
            ],
            "includes_portfolio_capacity_rejects": includes_cap,
            "portfolio_capacity_reject_count": cap_cnt,
            "true_risk_reject_count": true_cnt,
            "assessment_scope_note": scope_note,
        }
    row_counts = _to_str_series(df_eval, "risk_decision").value_counts().to_dict()
    ex = _group_execution_rate(df_eval, "risk_decision")
    rr = _group_numeric_stats(df_eval, "risk_decision", "realized_return")
    f5 = _group_numeric_stats(df_eval, "risk_decision", "forward_return_5d") if "forward_return_5d" in df_eval.columns else {}

    approve_rows = int(row_counts.get("APPROVE", 0))
    reject_rows = int(row_counts.get("REJECT", 0))
    approve_exec = ex.get("APPROVE", {}).get("execution_rate")
    reject_exec = ex.get("REJECT", {}).get("execution_rate")
    approve_mean = _mean_if_available(rr.get("APPROVE", {}))
    reject_mean = _mean_if_available(rr.get("REJECT", {}))

    assessment, reasoning = _assess_gate_helpfulness(
        approve_exec_rate=approve_exec,
        reject_exec_rate=reject_exec,
        approve_mean_return=approve_mean,
        reject_mean_return=reject_mean,
        min_rows_each=2,
        approve_rows=approve_rows,
        reject_rows=reject_rows,
    )

    return {
        "row_count_by_status": {str(k): int(v) for k, v in row_counts.items()},
        "execution_rate_by_status": ex,
        "realized_return_by_status": rr,
        "forward_return_by_status": {"forward_return_5d": f5},
        "assessment": assessment,
        "reasoning": reasoning,
        "includes_portfolio_capacity_rejects": includes_cap,
        "portfolio_capacity_reject_count": cap_cnt,
        "true_risk_reject_count": true_cnt,
        "assessment_scope_note": scope_note,
    }


def assess_position_gate(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or "position_decision_status" not in df.columns:
        return {
            "row_count_by_status": {},
            "execution_rate_by_status": {},
            "realized_return_by_status": {},
            "forward_return_by_status": {},
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["position_decision_status alanı yok veya veri boş."],
        }
    row_counts = _to_str_series(df, "position_decision_status").value_counts().to_dict()
    ex = _group_execution_rate(df, "position_decision_status")
    rr = _group_numeric_stats(df, "position_decision_status", "realized_return")
    f5 = _group_numeric_stats(df, "position_decision_status", "forward_return_5d") if "forward_return_5d" in df.columns else {}

    reduce_rows = int(row_counts.get("REDUCE", 0))
    allow_rows = int(row_counts.get("ALLOW", 0))
    reduce_mean = _mean_if_available(rr.get("REDUCE", {}))
    allow_mean = _mean_if_available(rr.get("ALLOW", {}))

    reasoning: List[str] = []
    if reduce_rows < 2:
        return {
            "row_count_by_status": {str(k): int(v) for k, v in row_counts.items()},
            "execution_rate_by_status": ex,
            "realized_return_by_status": rr,
            "forward_return_by_status": {"forward_return_5d": f5},
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["REDUCE grubunda örneklem yetersiz; yorum için veri az."],
        }

    if reduce_mean is not None:
        reasoning.append(f"Mean realized_return (REDUCE)={reduce_mean:.4f}.")
    if allow_mean is not None:
        reasoning.append(f"Mean realized_return (ALLOW)={allow_mean:.4f}.")

    # Heuristic: REDUCE return güçlü görünüyorsa -> too_strict
    if reduce_mean is not None and allow_mean is not None and reduce_mean >= allow_mean:
        reasoning.append("REDUCE grubunun return'leri ALLOW kadar iyi görünüyor; position gate fazla sert olabilir.")
        assessment = ASSESS_TOO_STRICT
    elif reduce_mean is not None and reduce_mean < 0:
        reasoning.append("REDUCE grubunda return zayıf/negatif; position gate faydalı görünüyor olabilir.")
        assessment = ASSESS_HELPFUL
    else:
        reasoning.append("Position gate etkisi karışık; net bir ayrım görünmüyor.")
        assessment = ASSESS_MIXED

    return {
        "row_count_by_status": {str(k): int(v) for k, v in row_counts.items()},
        "execution_rate_by_status": ex,
        "realized_return_by_status": rr,
        "forward_return_by_status": {"forward_return_5d": f5},
        "assessment": assessment,
        "reasoning": reasoning,
    }


def assess_unified_gate(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or "unified_status" not in df.columns:
        return {
            "row_count_by_status": {},
            "execution_rate_by_status": {},
            "realized_return_by_status": {},
            "forward_return_by_status": {},
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["unified_status alanı yok veya veri boş."],
        }
    row_counts = _to_str_series(df, "unified_status").value_counts().to_dict()
    ex = _group_execution_rate(df, "unified_status")
    rr = _group_numeric_stats(df, "unified_status", "realized_return")
    f5 = _group_numeric_stats(df, "unified_status", "forward_return_5d") if "forward_return_5d" in df.columns else {}

    # Heuristic: BLOCK varsa ve return kötü ise helpful; yoksa mixed
    reasoning: List[str] = []
    block_rows = int(row_counts.get("BLOCK", 0))
    if block_rows < 2:
        reasoning.append("BLOCK örneklemi yok/az; unified gate için kesin yorum zor.")
        return {
            "row_count_by_status": {str(k): int(v) for k, v in row_counts.items()},
            "execution_rate_by_status": ex,
            "realized_return_by_status": rr,
            "forward_return_by_status": {"forward_return_5d": f5},
            "assessment": ASSESS_MIXED,
            "reasoning": reasoning,
        }

    block_mean = _mean_if_available(rr.get("BLOCK", {}))
    allow_mean = _mean_if_available(rr.get("ALLOW", {}))
    reduce_mean = _mean_if_available(rr.get("REDUCE", {}))
    if block_mean is not None:
        reasoning.append(f"Mean realized_return (BLOCK)={block_mean:.4f}.")
    if allow_mean is not None:
        reasoning.append(f"Mean realized_return (ALLOW)={allow_mean:.4f}.")
    if reduce_mean is not None:
        reasoning.append(f"Mean realized_return (REDUCE)={reduce_mean:.4f}.")

    if block_mean is not None and allow_mean is not None and block_mean < allow_mean:
        reasoning.append("BLOCK grubunda return daha kötü görünüyor; unified gate faydalı olabilir.")
        assessment = ASSESS_HELPFUL
    else:
        reasoning.append("Unified gate etkisi net değil; karışık görünüyor.")
        assessment = ASSESS_MIXED

    return {
        "row_count_by_status": {str(k): int(v) for k, v in row_counts.items()},
        "execution_rate_by_status": ex,
        "realized_return_by_status": rr,
        "forward_return_by_status": {"forward_return_5d": f5},
        "assessment": assessment,
        "reasoning": reasoning,
    }


def assess_ranking_score(df: pd.DataFrame, summary: Mapping[str, Any]) -> Dict[str, Any]:
    bucket_col = "ranking_score_bucket"
    if df is None or df.empty or bucket_col not in df.columns:
        return {
            "bucket_counts": dict(summary.get("ranking_score_bucket_counts") or {}),
            "realized_return_by_bucket": dict(summary.get("realized_return_by_ranking_score_bucket") or {}),
            "forward_return_1d_by_bucket": dict(summary.get("forward_return_1d_by_ranking_score_bucket") or {}),
            "forward_return_3d_by_bucket": dict(summary.get("forward_return_3d_by_ranking_score_bucket") or {}),
            "forward_return_5d_by_bucket": dict(summary.get("forward_return_5d_by_ranking_score_bucket") or {}),
            "execution_rate_by_bucket": dict(summary.get("execution_rate_by_ranking_score_bucket") or {}),
            "best_bucket_by_realized_return": None,
            "best_bucket_by_forward_return_5d": None,
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["ranking_score_bucket alanı yok veya veri boş."],
        }

    rr = _group_numeric_stats(df, bucket_col, "realized_return")
    f5 = _group_numeric_stats(df, bucket_col, "forward_return_5d") if "forward_return_5d" in df.columns else {}
    ex = _group_execution_rate(df, bucket_col)
    counts = _to_str_series(df, bucket_col).value_counts().to_dict()

    # Best buckets (mean)
    best_rr = None
    best_f5 = None
    try:
        best_rr = max(((k, _mean_if_available(v)) for k, v in rr.items()), key=lambda x: (x[1] is not None, x[1] or -1e9))[0]
    except Exception:  # noqa: BLE001
        best_rr = None
    try:
        best_f5 = max(((k, _mean_if_available(v)) for k, v in f5.items()), key=lambda x: (x[1] is not None, x[1] or -1e9))[0]
    except Exception:  # noqa: BLE001
        best_f5 = None

    # Assessment: üst bucket'lar artış trendi gösteriyor mu?
    ordered = ["<=20", "21-40", "41-60", "61-80", "81+"]
    means: List[Optional[float]] = []
    for b in ordered:
        means.append(_mean_if_available(rr.get(b, {})))
    non_null_means = [m for m in means if m is not None]
    reasoning: List[str] = []
    if len(non_null_means) < 2:
        return {
            "bucket_counts": {str(k): int(v) for k, v in counts.items()},
            "realized_return_by_bucket": rr,
            "forward_return_1d_by_bucket": dict(summary.get("forward_return_1d_by_ranking_score_bucket") or {}),
            "forward_return_3d_by_bucket": dict(summary.get("forward_return_3d_by_ranking_score_bucket") or {}),
            "forward_return_5d_by_bucket": f5,
            "execution_rate_by_bucket": ex,
            "best_bucket_by_realized_return": best_rr,
            "best_bucket_by_forward_return_5d": best_f5,
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["Bucket bazında yeterli numeric return verisi yok; ranking_score için yorum yetersiz."],
        }

    # Basit trend: son mean ilk mean'den büyükse ve genel artış gözleniyorsa "useful"
    first = next((m for m in means if m is not None), None)
    last = next((m for m in reversed(means) if m is not None), None)
    if first is not None and last is not None and last > first:
        reasoning.append("Üst ranking bucket'larda realized_return ortalaması artıyor gibi görünüyor.")
        assessment = ASSESS_RANK_USEFUL
    else:
        reasoning.append("Ranking bucket'lar boyunca net bir artış trendi görünmüyor.")
        assessment = ASSESS_RANK_UNCLEAR

    return {
        "bucket_counts": {str(k): int(v) for k, v in counts.items()},
        "realized_return_by_bucket": rr,
        "forward_return_1d_by_bucket": dict(summary.get("forward_return_1d_by_ranking_score_bucket") or {}),
        "forward_return_3d_by_bucket": dict(summary.get("forward_return_3d_by_ranking_score_bucket") or {}),
        "forward_return_5d_by_bucket": f5,
        "execution_rate_by_bucket": ex,
        "best_bucket_by_realized_return": best_rr,
        "best_bucket_by_forward_return_5d": best_f5,
        "assessment": assessment,
        "reasoning": reasoning,
    }


def assess_blocker_quality(df: pd.DataFrame) -> Dict[str, Any]:
    blockers = ["unified_block", "risk_reject", "position_reduce", "no_execution_unknown_gate", "not_blocked"]
    details = ["portfolio_capacity_reject", "true_risk_reject"]
    if df is None or df.empty or "primary_blocker" not in df.columns:
        return {
            "by_blocker": {},
            "by_blocker_detail": {},
            "best_blocker_to_relax_candidate": None,
            "worst_blocker_to_relax_candidate": None,
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["primary_blocker alanı yok veya veri boş."],
        }

    out: Dict[str, Any] = {}
    for b in blockers:
        sub = df[df["primary_blocker"].astype(str) == b] if "primary_blocker" in df.columns else pd.DataFrame()
        ex_rate = float(_to_bool_series(sub, "has_execution").sum() / len(sub)) if len(sub) > 0 and "has_execution" in sub.columns else 0.0
        out[b] = {
            "row_count": int(len(sub)),
            "execution_rate": ex_rate,
            "realized_return_stats": safe_numeric_stats(sub["realized_return"]) if "realized_return" in sub.columns else safe_numeric_stats(pd.Series(dtype=float)),
            "forward_return_1d_stats": safe_numeric_stats(sub["forward_return_1d"]) if "forward_return_1d" in sub.columns else safe_numeric_stats(pd.Series(dtype=float)),
            "forward_return_3d_stats": safe_numeric_stats(sub["forward_return_3d"]) if "forward_return_3d" in sub.columns else safe_numeric_stats(pd.Series(dtype=float)),
            "forward_return_5d_stats": safe_numeric_stats(sub["forward_return_5d"]) if "forward_return_5d" in sub.columns else safe_numeric_stats(pd.Series(dtype=float)),
        }

    out_detail: Dict[str, Any] = {}
    if "primary_blocker_detail" in df.columns:
        for d in details:
            sub = df[df["primary_blocker_detail"].astype(str) == d].copy()
            ex_rate = float(_to_bool_series(sub, "has_execution").sum() / len(sub)) if len(sub) > 0 and "has_execution" in sub.columns else 0.0
            out_detail[d] = {
                "row_count": int(len(sub)),
                "execution_rate": ex_rate,
                "realized_return_stats": safe_numeric_stats(sub["realized_return"]) if "realized_return" in sub.columns else safe_numeric_stats(pd.Series(dtype=float)),
            }

    # Relax candidate heuristic: yüksek mean realized_return ama execution_rate düşük olan blocker
    best = None
    worst = None
    try:
        scored = []
        for b, v in out.items():
            mean_rr = v.get("realized_return_stats", {}).get("mean")
            rr = float(mean_rr) if mean_rr is not None else None
            scored.append((b, rr, float(v.get("execution_rate") or 0.0), int(v.get("row_count") or 0)))
        # best relax: rr yüksek, exec düşük, row_count>=2
        cand = [x for x in scored if x[3] >= 2 and x[1] is not None]
        if cand:
            cand.sort(key=lambda x: (x[1], -x[2]), reverse=True)
            best = cand[0][0]
            cand.sort(key=lambda x: (x[1], x[2]))
            worst = cand[0][0]
    except Exception:  # noqa: BLE001
        best = None
        worst = None

    reasoning: List[str] = []
    if best:
        reasoning.append(f"Relax adayı (heuristic): {best} grubunda return umut verici görünüyor olabilir.")
    if worst:
        reasoning.append(f"Relax edilmemesi gereken (heuristic): {worst} düşük kaliteli sinyalleri filtreliyor olabilir.")
    if not reasoning:
        reasoning.append("Blocker kalite analizi için veri yetersiz veya net ayrışma yok.")
        assessment = ASSESS_INSUFFICIENT
    else:
        assessment = ASSESS_MIXED

    return {
        "by_blocker": out,
        "by_blocker_detail": out_detail,
        "best_blocker_to_relax_candidate": best,
        "worst_blocker_to_relax_candidate": worst,
        "assessment": assessment,
        "reasoning": reasoning,
    }


def assess_execution_vs_no_execution(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or "has_execution" not in df.columns:
        return {"assessment": ASSESS_INSUFFICIENT, "reasoning": ["has_execution alanı yok veya veri boş."]}
    executed = df[df["has_execution"].fillna(False).astype(bool)]
    non_exec = df[~df["has_execution"].fillna(False).astype(bool)]
    ex_stats = safe_numeric_stats(executed["realized_return"]) if "realized_return" in df.columns else safe_numeric_stats(pd.Series(dtype=float))
    ne_stats = safe_numeric_stats(non_exec["realized_return"]) if "realized_return" in df.columns else safe_numeric_stats(pd.Series(dtype=float))
    reasoning: List[str] = []
    ex_mean = ex_stats.get("mean")
    ne_mean = ne_stats.get("mean")
    if ex_mean is None or ne_mean is None:
        return {
            "executed_group_stats": {"row_count": int(len(executed)), "realized_return_stats": ex_stats},
            "non_executed_group_stats": {"row_count": int(len(non_exec)), "realized_return_stats": ne_stats},
            "assessment": ASSESS_INSUFFICIENT,
            "reasoning": ["Execution vs no-execution için yeterli realized_return verisi yok."],
        }
    if float(ex_mean) > float(ne_mean):
        reasoning.append("Execution açılan grubun realized_return ortalaması daha iyi görünüyor.")
        assessment = ASSESS_HELPFUL
    elif float(ne_mean) >= float(ex_mean):
        reasoning.append("Execution açılmayan grupta da benzer/iyi return görülebiliyor; bazı iyi adaylar boğuluyor olabilir.")
        assessment = ASSESS_MIXED
    else:
        assessment = ASSESS_MIXED
    return {
        "executed_group_stats": {"row_count": int(len(executed)), "realized_return_stats": ex_stats},
        "non_executed_group_stats": {"row_count": int(len(non_exec)), "realized_return_stats": ne_stats},
        "assessment": assessment,
        "reasoning": reasoning,
    }


def assess_feature_coverage(summary: Mapping[str, Any]) -> Dict[str, Any]:
    feat_cov = summary.get("feature_coverage") if isinstance(summary.get("feature_coverage"), Mapping) else {}
    available = sorted(list(feat_cov.keys()))
    missing_zero: List[str] = []
    critical_missing: List[str] = []
    for k, v in feat_cov.items():
        try:
            ratio = float((v or {}).get("coverage_ratio"))
        except Exception:  # noqa: BLE001
            ratio = 0.0
        if ratio <= 0.0:
            missing_zero.append(str(k))
    critical = ["breakout_strength", "volume_ratio", "trend_strength"]
    for c in critical:
        if c in missing_zero or c not in available:
            critical_missing.append(c)

    reasoning: List[str] = []
    if critical_missing:
        reasoning.append(f"Kritik feature coverage eksik/0: {', '.join(critical_missing)}.")
        assessment = ASSESS_FEAT_BLOCKER
    elif missing_zero:
        reasoning.append(f"Coverage 0 olan feature'lar var: {', '.join(sorted(missing_zero))}.")
        assessment = ASSESS_MIXED
    else:
        reasoning.append("Kritik feature coverage yeterli görünüyor.")
        assessment = ASSESS_HELPFUL

    return {
        "available_features": available,
        "missing_or_zero_coverage_features": sorted(list(set(missing_zero))),
        "critical_missing_features": critical_missing,
        "assessment": assessment,
        "reasoning": reasoning,
    }


def build_recommended_actions(analysis: Mapping[str, Any]) -> List[Dict[str, Any]]:
    actions: List[Dict[str, Any]] = []
    exec_sum = analysis.get("executive_summary") if isinstance(analysis.get("executive_summary"), Mapping) else {}
    gate = analysis.get("gate_effectiveness") if isinstance(analysis.get("gate_effectiveness"), Mapping) else {}
    feat = analysis.get("feature_coverage_assessment") if isinstance(analysis.get("feature_coverage_assessment"), Mapping) else {}
    blockers = analysis.get("blocker_quality_analysis") if isinstance(analysis.get("blocker_quality_analysis"), Mapping) else {}

    dominant = exec_sum.get("dominant_blockers") if isinstance(exec_sum.get("dominant_blockers"), list) else []
    dominant_names = [d.get("name") for d in dominant if isinstance(d, Mapping)]

    # 1) Feature coverage kritik eksikse önce onu düzelt
    if feat.get("assessment") == ASSESS_FEAT_BLOCKER:
        actions.append(
            {
                "priority": 1,
                "action": "restore_signal_feature_coverage",
                "why": "Kritik feature coverage eksik/0; feature→outcome korelasyon analizi bloklanıyor.",
                "evidence": feat.get("reasoning") or [],
            }
        )

    # 2) Risk gate helpful/too_strict
    risk_gate = gate.get("risk_gate") if isinstance(gate.get("risk_gate"), Mapping) else {}
    # True risk reject yoksa "inspect_risk_rejection_rules" önceliği yükseltilmemeli.
    true_risk_reject_count = int(risk_gate.get("true_risk_reject_count") or 0)
    cap_reject_count = int(risk_gate.get("portfolio_capacity_reject_count") or 0)
    if cap_reject_count > 0 and true_risk_reject_count == 0:
        actions.append(
            {
                "priority": 2 if actions else 1,
                "action": "inspect_capacity_constraints",
                "why": "REJECT satırları portfolio capacity (MAX_POSITIONS_REACHED) kaynaklı görünüyor; bu risk threshold strictness değil.",
                "evidence": [risk_gate.get("assessment_scope_note")] if risk_gate.get("assessment_scope_note") else [],
            }
        )
        actions.append(
            {
                "priority": 3 if len(actions) >= 2 else 2,
                "action": "separate_capacity_from_risk_analytics",
                "why": "Risk gate analizinin yanıltıcı olmaması için capacity reject'leri risk strictness'ten ayrı takip et.",
                "evidence": ["portfolio_capacity_reject_count=" + str(cap_reject_count)],
            }
        )
    elif risk_gate.get("assessment") == ASSESS_TOO_STRICT and true_risk_reject_count > 0:
        actions.append(
            {
                "priority": 2 if actions else 1,
                "action": "inspect_risk_rejection_rules",
                "why": "Risk REJECT grubunda outcome kalitesi iyi görünüyor olabilir; risk gate fazla sert olabilir.",
                "evidence": risk_gate.get("reasoning") or [],
            }
        )
    elif risk_gate.get("assessment") == ASSESS_HELPFUL:
        actions.append(
            {
                "priority": 2 if actions else 1,
                "action": "do_not_relax_risk_yet",
                "why": "Risk APPROVE grubu daha iyi görünüyor; risk gate şu aşamada faydalı olabilir.",
                "evidence": risk_gate.get("reasoning") or [],
            }
        )

    # 3) Position gate
    pos_gate = gate.get("position_gate") if isinstance(gate.get("position_gate"), Mapping) else {}
    if pos_gate.get("assessment") == ASSESS_TOO_STRICT:
        actions.append(
            {
                "priority": 3 if len(actions) >= 2 else (2 if actions else 1),
                "action": "inspect_position_sizing",
                "why": "Position REDUCE grubunda outcome güçlü görünüyor olabilir; sizing/cap tavanı iyi adayları boğuyor olabilir.",
                "evidence": pos_gate.get("reasoning") or [],
            }
        )

    # 4) Dominant blockers
    if "risk_reject" in dominant_names and "position_reduce" in dominant_names:
        actions.append(
            {
                "priority": 4 if len(actions) >= 3 else (3 if len(actions) >= 2 else 2),
                "action": "analyze_reduced_high_score_signals",
                "why": "Ana blocker'lar risk_reject ve position_reduce; hangi segmentlerin umut verdiğini ayırmak gerekiyor.",
                "evidence": ["dominant_blockers=" + ",".join([str(x) for x in dominant_names])],
            }
        )

    # 5) Blocker relax candidate
    best_relax = blockers.get("best_blocker_to_relax_candidate")
    if best_relax:
        actions.append(
            {
                "priority": 5 if len(actions) >= 4 else (4 if len(actions) >= 3 else 3),
                "action": "targeted_relaxation_experiment",
                "why": f"Heuristic olarak relax adayı blocker: {best_relax}.",
                "evidence": blockers.get("reasoning") or [],
            }
        )

    # 6) Default: max_positions artırma uyarısı (kalite/coverage netleşmeden)
    actions.append(
        {
            "priority": 99,
            "action": "delay_max_positions_increase_until_quality_check",
            "why": "Kalite/coverage ve gate analizleri netleşmeden kapasite artırımı hatalı pozitiflere büyüteç olabilir.",
            "evidence": [],
        }
    )

    # priority sırasına göre
    actions.sort(key=lambda x: int(x.get("priority", 9999)))
    # 3-6 arası sınırla (99 fallback dahil)
    return actions[:6]


def _build_top_takeaways(analysis: Mapping[str, Any]) -> List[str]:
    out: List[str] = []
    exec_sum = analysis.get("executive_summary") if isinstance(analysis.get("executive_summary"), Mapping) else {}
    gate = analysis.get("gate_effectiveness") if isinstance(analysis.get("gate_effectiveness"), Mapping) else {}
    feat = analysis.get("feature_coverage_assessment") if isinstance(analysis.get("feature_coverage_assessment"), Mapping) else {}
    rank = analysis.get("ranking_score_analysis") if isinstance(analysis.get("ranking_score_analysis"), Mapping) else {}

    try:
        er = float(exec_sum.get("execution_rate") or 0.0)
        out.append(f"Execution coverage yaklaşık {er:.1%}; execution açılmayan önemli bir kitle var gibi görünüyor.")
    except Exception:  # noqa: BLE001
        pass

    risk_gate = gate.get("risk_gate") if isinstance(gate.get("risk_gate"), Mapping) else {}
    if risk_gate.get("assessment") in (ASSESS_HELPFUL, ASSESS_TOO_STRICT, ASSESS_MIXED, ASSESS_INSUFFICIENT):
        out.append(f"Risk gate değerlendirmesi: {risk_gate.get('assessment')} (heuristic).")

    pos_gate = gate.get("position_gate") if isinstance(gate.get("position_gate"), Mapping) else {}
    if pos_gate.get("assessment") in (ASSESS_HELPFUL, ASSESS_TOO_STRICT, ASSESS_MIXED, ASSESS_INSUFFICIENT):
        out.append(f"Position gate değerlendirmesi: {pos_gate.get('assessment')} (heuristic).")

    if feat.get("assessment") == ASSESS_FEAT_BLOCKER:
        out.append("Kritik feature coverage eksik olduğu için feature→outcome analizi sınırlı görünüyor.")

    if rank.get("assessment") in (ASSESS_RANK_USEFUL, ASSESS_RANK_UNCLEAR, ASSESS_INSUFFICIENT):
        out.append(f"Ranking score sinyali: {rank.get('assessment')} (heuristic).")

    # 3-7
    return out[:7]


def build_analysis_report(
    *,
    dataset_df: pd.DataFrame,
    summary: Mapping[str, Any],
) -> Dict[str, Any]:
    total_rows = int(len(dataset_df)) if dataset_df is not None else 0
    rows_with_execution = int(_to_bool_series(dataset_df, "has_execution").sum()) if "has_execution" in dataset_df.columns else int(_to_bool_series(dataset_df, "execution_created").sum())
    execution_rate = float(rows_with_execution / total_rows) if total_rows > 0 else 0.0

    blocker_counts = summary.get("blocker_counts") if isinstance(summary.get("blocker_counts"), Mapping) else {}
    dominant_blockers = _top_counts_from_dict(blocker_counts, top_n=5)

    analysis: Dict[str, Any] = {
        "generated_at_utc": _now_utc(),
        "executive_summary": {
            "total_rows": total_rows,
            "rows_with_execution": rows_with_execution,
            "execution_rate": execution_rate,
            "dominant_blockers": dominant_blockers,
            "top_takeaways": [],
        },
        "gate_effectiveness": {
            "risk_gate": assess_risk_gate(dataset_df),
            "unified_gate": assess_unified_gate(dataset_df),
            "position_gate": assess_position_gate(dataset_df),
        },
        "ranking_score_analysis": assess_ranking_score(dataset_df, summary),
        "blocker_quality_analysis": assess_blocker_quality(dataset_df),
        "execution_vs_no_execution_analysis": assess_execution_vs_no_execution(dataset_df),
        "feature_coverage_assessment": assess_feature_coverage(summary),
        "recommended_actions": [],
    }

    analysis["executive_summary"]["top_takeaways"] = _build_top_takeaways(analysis)
    analysis["recommended_actions"] = build_recommended_actions(analysis)
    return analysis


def render_markdown_report(analysis: Mapping[str, Any]) -> str:
    es = analysis.get("executive_summary") if isinstance(analysis.get("executive_summary"), Mapping) else {}
    gate = analysis.get("gate_effectiveness") if isinstance(analysis.get("gate_effectiveness"), Mapping) else {}
    rank = analysis.get("ranking_score_analysis") if isinstance(analysis.get("ranking_score_analysis"), Mapping) else {}
    blk = analysis.get("blocker_quality_analysis") if isinstance(analysis.get("blocker_quality_analysis"), Mapping) else {}
    exv = analysis.get("execution_vs_no_execution_analysis") if isinstance(analysis.get("execution_vs_no_execution_analysis"), Mapping) else {}
    feat = analysis.get("feature_coverage_assessment") if isinstance(analysis.get("feature_coverage_assessment"), Mapping) else {}
    recs = analysis.get("recommended_actions") if isinstance(analysis.get("recommended_actions"), list) else []

    lines: List[str] = []
    lines.append("# Execution Outcome Analysis Report")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    try:
        lines.append(
            f"Bu rapor mevcut evaluation dataset üzerinden heuristic bir teşhis üretir. "
            f"Toplam satır: **{es.get('total_rows', 0)}**, execution görülen satır: **{es.get('rows_with_execution', 0)}** "
            f"(oran: **{float(es.get('execution_rate') or 0.0):.1%}**)."
        )
    except Exception:  # noqa: BLE001
        lines.append("Bu rapor mevcut evaluation dataset üzerinden heuristic bir teşhis üretir.")
    dom = es.get("dominant_blockers") if isinstance(es.get("dominant_blockers"), list) else []
    if dom:
        lines.append(f"Dominant blocker'lar: " + ", ".join([f"`{d.get('name')}`({d.get('count')})" for d in dom if isinstance(d, Mapping)]))
    takeaways = es.get("top_takeaways") if isinstance(es.get("top_takeaways"), list) else []
    if takeaways:
        lines.append("")
        for t in takeaways:
            lines.append(f"- {t}")

    lines.append("")
    lines.append("## 2. Gate Effectiveness")
    lines.append("")
    for title, key in (("Risk Gate", "risk_gate"), ("Unified Gate", "unified_gate"), ("Position Gate", "position_gate")):
        g = gate.get(key) if isinstance(gate.get(key), Mapping) else {}
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"Assessment: **{g.get('assessment', ASSESS_INSUFFICIENT)}**")
        if title == "Risk Gate":
            if g.get("assessment_scope_note"):
                lines.append(f"- Not: {g.get('assessment_scope_note')}")
            try:
                lines.append(
                    f"- portfolio_capacity_reject_count={int(g.get('portfolio_capacity_reject_count') or 0)}, "
                    f"true_risk_reject_count={int(g.get('true_risk_reject_count') or 0)}"
                )
            except Exception:  # noqa: BLE001
                pass
        rs = g.get("reasoning") if isinstance(g.get("reasoning"), list) else []
        if rs:
            for r in rs[:3]:
                lines.append(f"- {r}")
        lines.append("")

    lines.append("## 3. Ranking Score Analysis")
    lines.append("")
    lines.append(f"Assessment: **{rank.get('assessment', ASSESS_INSUFFICIENT)}**")
    rr = rank.get("reasoning") if isinstance(rank.get("reasoning"), list) else []
    for r in rr[:3]:
        lines.append(f"- {r}")
    lines.append("")

    lines.append("## 4. Blocker Quality Analysis")
    lines.append("")
    lines.append(f"Assessment: **{blk.get('assessment', ASSESS_INSUFFICIENT)}**")
    br = blk.get("reasoning") if isinstance(blk.get("reasoning"), list) else []
    for r in br[:3]:
        lines.append(f"- {r}")
    lines.append("")

    lines.append("## 5. Execution vs No Execution")
    lines.append("")
    lines.append(f"Assessment: **{exv.get('assessment', ASSESS_INSUFFICIENT)}**")
    er = exv.get("reasoning") if isinstance(exv.get("reasoning"), list) else []
    for r in er[:3]:
        lines.append(f"- {r}")
    lines.append("")

    lines.append("## 6. Feature Coverage")
    lines.append("")
    lines.append(f"Assessment: **{feat.get('assessment', ASSESS_INSUFFICIENT)}**")
    fr = feat.get("reasoning") if isinstance(feat.get("reasoning"), list) else []
    for r in fr[:3]:
        lines.append(f"- {r}")
    lines.append("")

    lines.append("## 7. Recommended Actions")
    lines.append("")
    for a in recs:
        if not isinstance(a, Mapping):
            continue
        pr = a.get("priority")
        act = a.get("action")
        why = a.get("why")
        lines.append(f"- **P{pr}** `#{act}`: {why}")
    lines.append("")
    return "\n".join(lines)


def write_execution_outcome_analysis_report(
    *,
    reports_dir: Path | str = "reports",
    dataset_path: Optional[Path | str] = None,
    summary_path: Optional[Path | str] = None,
) -> Tuple[Path, Path, Dict[str, Any]]:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    ds_path = Path(dataset_path) if dataset_path is not None else (reports_dir / "execution_outcome_evaluation_dataset.csv")
    sm_path = Path(summary_path) if summary_path is not None else (reports_dir / "execution_outcome_evaluation_summary.json")

    df = load_dataset(ds_path)
    summary = load_summary(sm_path)

    if df.empty and not ds_path.exists():
        logger.warning("Dataset bulunamadı: %s", ds_path)
    if not summary and not sm_path.exists():
        logger.warning("Summary bulunamadı: %s", sm_path)

    analysis = build_analysis_report(dataset_df=df, summary=summary or {})
    out_json = reports_dir / "execution_outcome_analysis_report.json"
    out_md = reports_dir / "execution_outcome_analysis_report.md"

    out_json.write_text(json.dumps(analysis, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    out_md.write_text(render_markdown_report(analysis), encoding="utf-8")
    return out_json, out_md, analysis


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Execution/outcome analysis report üretir (evaluation layer).")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--dataset-path", default=None)
    p.add_argument("--summary-path", default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    write_execution_outcome_analysis_report(
        reports_dir=args.reports_dir,
        dataset_path=args.dataset_path,
        summary_path=args.summary_path,
    )


if __name__ == "__main__":
    main()

