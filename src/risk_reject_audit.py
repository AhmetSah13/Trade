# -*- coding: utf-8 -*-
"""
Risk REJECT audit (evaluation layer).

Kaynak: reports/execution_outcome_evaluation_dataset.csv
Çıktı:
- reports/risk_reject_audit.csv
- reports/risk_reject_audit_summary.json

Trading davranışını değiştirmez.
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


def _now_utc() -> str:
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


def _norm_upper(v: Any) -> Optional[str]:
    if v is None:
        return None
    try:
        s = str(v).strip()
    except Exception:  # noqa: BLE001
        return None
    return s.upper() if s else None


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce") if series is not None else pd.Series(dtype=float)


def _mean(series: pd.Series) -> Optional[float]:
    s = _num(series).dropna()
    if s.empty:
        return None
    return float(s.mean())


def _count_positive(series: pd.Series) -> int:
    s = _num(series).dropna()
    if s.empty:
        return 0
    return int((s > 0).sum())


def _value_counts(series: pd.Series) -> Dict[str, int]:
    if series is None:
        return {}
    s = series.dropna().astype(str).str.strip()
    s = s[s != ""]
    if s.empty:
        return {}
    vc = s.value_counts()
    return {str(k): int(v) for k, v in vc.to_dict().items()}


def _ensure_cols(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            out[c] = None
    return out


def _suspicious_score(row: Mapping[str, Any]) -> float:
    """Sıralama: yüksek ranking + pozitif realized + pozitif 5d."""
    try:
        rk = float(row.get("ranking_score") or 0.0)
    except Exception:  # noqa: BLE001
        rk = 0.0
    rr = row.get("realized_return")
    f5 = row.get("forward_return_5d")
    try:
        rr_v = float(rr) if rr is not None and rr == rr else 0.0
    except Exception:  # noqa: BLE001
        rr_v = 0.0
    try:
        f5_v = float(f5) if f5 is not None and f5 == f5 else 0.0
    except Exception:  # noqa: BLE001
        f5_v = 0.0
    score = rk
    if rr_v > 0:
        score += 1000.0 + rr_v * 100.0
    if f5_v > 0:
        score += 500.0 + f5_v * 50.0
    return float(score)


def build_risk_reject_audit(
    *,
    reports_dir: Path | str = "reports",
    dataset_path: Optional[Path | str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    reports_dir = Path(reports_dir)
    ds_path = Path(dataset_path) if dataset_path is not None else (reports_dir / "execution_outcome_evaluation_dataset.csv")
    df = load_optional_csv(ds_path)
    if df.empty:
        audit_cols = [
            "ticker",
            "signal_date",
            "ranking_score",
            "ranking_score_bucket",
            "risk_decision",
            "normalized_risk_reason",
            "risk_reject_class",
            "is_portfolio_capacity_reject",
            "is_true_risk_reject",
            "unified_status",
            "position_decision_status",
            "primary_blocker",
            "has_execution",
            "realized_return",
            "forward_return_1d",
            "forward_return_3d",
            "forward_return_5d",
            "breakout_strength",
            "volume_ratio",
            "trend_strength",
        ]
        empty_df = pd.DataFrame(columns=audit_cols)
        summary = {
            "generated_at_utc": _now_utc(),
            "total_reject_rows": 0,
            "reject_reason_counts": {},
            "reject_rows_with_positive_realized_return": 0,
            "reject_rows_with_positive_forward_return_1d": 0,
            "reject_rows_with_positive_forward_return_3d": 0,
            "reject_rows_with_positive_forward_return_5d": 0,
            "avg_realized_return_reject": None,
            "avg_realized_return_approve": None,
            "avg_forward_return_1d_reject": None,
            "avg_forward_return_1d_approve": None,
            "avg_forward_return_3d_reject": None,
            "avg_forward_return_3d_approve": None,
            "avg_forward_return_5d_reject": None,
            "avg_forward_return_5d_approve": None,
            "high_score_reject_counts": {},
            "high_score_reject_return_stats": {},
            "top_suspicious_rejects": [],
            "portfolio_capacity_reject_rows": 0,
            "true_risk_reject_rows": 0,
            "avg_realized_return_portfolio_capacity_reject": None,
            "avg_realized_return_true_risk_reject": None,
            "positive_realized_return_portfolio_capacity_reject_rows": 0,
            "positive_realized_return_true_risk_reject_rows": 0,
            "top_suspicious_portfolio_capacity_rejects": [],
            "top_suspicious_true_risk_rejects": [],
            "note": "MAX_POSITIONS_REACHED satırları gerçek risk threshold strictness kanıtı olarak değerlendirilmemelidir (portfolio capacity).",
        }
        return empty_df, summary

    # normalize enums
    if "risk_decision" in df.columns:
        df["risk_decision"] = df["risk_decision"].map(_norm_upper)
    if "unified_status" in df.columns:
        df["unified_status"] = df["unified_status"].map(_norm_upper)
    if "position_decision_status" in df.columns:
        df["position_decision_status"] = df["position_decision_status"].map(_norm_upper)

    # required columns for output
    out_cols = [
        "ticker",
        "signal_date",
        "ranking_score",
        "ranking_score_bucket",
        "risk_decision",
        "normalized_risk_reason",
        "risk_reject_class",
        "is_portfolio_capacity_reject",
        "is_true_risk_reject",
        "unified_status",
        "position_decision_status",
        "primary_blocker",
        "has_execution",
        "realized_return",
        "forward_return_1d",
        "forward_return_3d",
        "forward_return_5d",
        "breakout_strength",
        "volume_ratio",
        "trend_strength",
    ]
    df = _ensure_cols(df, out_cols + ["ranking_score"])

    rej = df[df["risk_decision"].astype(str) == "REJECT"].copy()
    rej_out = rej[out_cols].copy() if not rej.empty else pd.DataFrame(columns=out_cols)

    # summary: approve vs reject karşılaştırması
    app = df[df["risk_decision"].astype(str) == "APPROVE"].copy() if "risk_decision" in df.columns else pd.DataFrame()

    reject_reason_counts = _value_counts(rej.get("normalized_risk_reason")) if "normalized_risk_reason" in rej.columns else {}

    # positive counts
    pos_rr = _count_positive(rej.get("realized_return")) if "realized_return" in rej.columns else 0
    pos_f1 = _count_positive(rej.get("forward_return_1d")) if "forward_return_1d" in rej.columns else 0
    pos_f3 = _count_positive(rej.get("forward_return_3d")) if "forward_return_3d" in rej.columns else 0
    pos_f5 = _count_positive(rej.get("forward_return_5d")) if "forward_return_5d" in rej.columns else 0

    # means
    avg_rr_rej = _mean(rej.get("realized_return")) if "realized_return" in df.columns else None
    avg_rr_app = _mean(app.get("realized_return")) if "realized_return" in df.columns else None
    avg_f1_rej = _mean(rej.get("forward_return_1d")) if "forward_return_1d" in df.columns else None
    avg_f1_app = _mean(app.get("forward_return_1d")) if "forward_return_1d" in df.columns else None
    avg_f3_rej = _mean(rej.get("forward_return_3d")) if "forward_return_3d" in df.columns else None
    avg_f3_app = _mean(app.get("forward_return_3d")) if "forward_return_3d" in df.columns else None
    avg_f5_rej = _mean(rej.get("forward_return_5d")) if "forward_return_5d" in df.columns else None
    avg_f5_app = _mean(app.get("forward_return_5d")) if "forward_return_5d" in df.columns else None

    # high-score reject counts
    high_bucket_counts: Dict[str, int] = {}
    if not rej.empty and "ranking_score_bucket" in rej.columns:
        for b in ("61-80", "81+"):
            high_bucket_counts[b] = int((rej["ranking_score_bucket"].astype(str) == b).sum())

    # high-score reject return stats
    high_stats: Dict[str, Any] = {}
    if not rej.empty:
        mask_high = False
        if "ranking_score" in rej.columns:
            mask_high = _num(rej["ranking_score"]).fillna(-1.0) >= 61.0
        sub_high = rej[mask_high] if isinstance(mask_high, pd.Series) else pd.DataFrame()
        high_stats = {
            "row_count": int(len(sub_high)),
            "realized_return_stats": {
                "mean": _mean(sub_high.get("realized_return")) if "realized_return" in sub_high.columns else None
            },
            "forward_return_5d_stats": {
                "mean": _mean(sub_high.get("forward_return_5d")) if "forward_return_5d" in sub_high.columns else None
            },
        }

    # suspicious rejects
    suspicious = rej.copy()
    if not suspicious.empty:
        rk = _num(suspicious.get("ranking_score")).fillna(-1.0)
        cond = rk >= 61.0
        if "realized_return" in suspicious.columns:
            cond = cond | (_num(suspicious["realized_return"]).fillna(0.0) > 0)
        if "forward_return_3d" in suspicious.columns:
            cond = cond | (_num(suspicious["forward_return_3d"]).fillna(0.0) > 0)
        if "forward_return_5d" in suspicious.columns:
            cond = cond | (_num(suspicious["forward_return_5d"]).fillna(0.0) > 0)
        suspicious = suspicious[cond].copy()

    top_suspicious: List[Dict[str, Any]] = []
    if not suspicious.empty:
        suspicious["_score"] = suspicious.apply(lambda r: _suspicious_score(r), axis=1)
        suspicious = suspicious.sort_values("_score", ascending=False).head(10)
        for _, r in suspicious.iterrows():
            top_suspicious.append(
                {
                    "ticker": r.get("ticker"),
                    "signal_date": r.get("signal_date"),
                    "ranking_score": r.get("ranking_score"),
                    "ranking_score_bucket": r.get("ranking_score_bucket"),
                    "normalized_risk_reason": r.get("normalized_risk_reason"),
                    "realized_return": r.get("realized_return"),
                    "forward_return_3d": r.get("forward_return_3d"),
                    "forward_return_5d": r.get("forward_return_5d"),
                }
            )

    # Split: portfolio_capacity_reject vs true_risk_reject (analytics-only)
    cap_rej = rej[rej.get("risk_reject_class").astype(str) == "portfolio_capacity_reject"].copy() if not rej.empty and "risk_reject_class" in rej.columns else pd.DataFrame()
    true_rej = rej[rej.get("risk_reject_class").astype(str) == "true_risk_reject"].copy() if not rej.empty and "risk_reject_class" in rej.columns else pd.DataFrame()

    cap_rows = int(len(cap_rej)) if isinstance(cap_rej, pd.DataFrame) else 0
    true_rows = int(len(true_rej)) if isinstance(true_rej, pd.DataFrame) else 0
    cap_avg_rr = _mean(cap_rej.get("realized_return")) if cap_rows and "realized_return" in cap_rej.columns else None
    true_avg_rr = _mean(true_rej.get("realized_return")) if true_rows and "realized_return" in true_rej.columns else None
    cap_pos_rr = _count_positive(cap_rej.get("realized_return")) if cap_rows and "realized_return" in cap_rej.columns else 0
    true_pos_rr = _count_positive(true_rej.get("realized_return")) if true_rows and "realized_return" in true_rej.columns else 0

    # Top suspicious per class (reuse deterministic rule)
    def _top_susp(df_in: pd.DataFrame) -> List[Dict[str, Any]]:
        if df_in is None or df_in.empty:
            return []
        sub = df_in.copy()
        rk = _num(sub.get("ranking_score")).fillna(-1.0)
        cond = rk >= 61.0
        if "realized_return" in sub.columns:
            cond = cond | (_num(sub["realized_return"]).fillna(0.0) > 0)
        if "forward_return_3d" in sub.columns:
            cond = cond | (_num(sub["forward_return_3d"]).fillna(0.0) > 0)
        if "forward_return_5d" in sub.columns:
            cond = cond | (_num(sub["forward_return_5d"]).fillna(0.0) > 0)
        sub = sub[cond].copy()
        if sub.empty:
            return []
        sub["_score"] = sub.apply(lambda r: _suspicious_score(r), axis=1)
        sub = sub.sort_values("_score", ascending=False).head(10)
        out_l: List[Dict[str, Any]] = []
        for _, r in sub.iterrows():
            out_l.append(
                {
                    "ticker": r.get("ticker"),
                    "signal_date": r.get("signal_date"),
                    "ranking_score": r.get("ranking_score"),
                    "ranking_score_bucket": r.get("ranking_score_bucket"),
                    "normalized_risk_reason": r.get("normalized_risk_reason"),
                    "realized_return": r.get("realized_return"),
                    "forward_return_3d": r.get("forward_return_3d"),
                    "forward_return_5d": r.get("forward_return_5d"),
                }
            )
        return out_l

    summary = {
        "generated_at_utc": _now_utc(),
        "total_reject_rows": int(len(rej_out)),
        "reject_reason_counts": reject_reason_counts,
        "reject_rows_with_positive_realized_return": int(pos_rr),
        "reject_rows_with_positive_forward_return_1d": int(pos_f1),
        "reject_rows_with_positive_forward_return_3d": int(pos_f3),
        "reject_rows_with_positive_forward_return_5d": int(pos_f5),
        "avg_realized_return_reject": avg_rr_rej,
        "avg_realized_return_approve": avg_rr_app,
        "avg_forward_return_1d_reject": avg_f1_rej,
        "avg_forward_return_1d_approve": avg_f1_app,
        "avg_forward_return_3d_reject": avg_f3_rej,
        "avg_forward_return_3d_approve": avg_f3_app,
        "avg_forward_return_5d_reject": avg_f5_rej,
        "avg_forward_return_5d_approve": avg_f5_app,
        "high_score_reject_counts": high_bucket_counts,
        "high_score_reject_return_stats": high_stats,
        "top_suspicious_rejects": top_suspicious,
        "portfolio_capacity_reject_rows": cap_rows,
        "true_risk_reject_rows": true_rows,
        "avg_realized_return_portfolio_capacity_reject": cap_avg_rr,
        "avg_realized_return_true_risk_reject": true_avg_rr,
        "positive_realized_return_portfolio_capacity_reject_rows": int(cap_pos_rr),
        "positive_realized_return_true_risk_reject_rows": int(true_pos_rr),
        "top_suspicious_portfolio_capacity_rejects": _top_susp(cap_rej),
        "top_suspicious_true_risk_rejects": _top_susp(true_rej),
        "note": "MAX_POSITIONS_REACHED kaynaklı satırlar true risk strictness kanıtı olarak kullanılmamalıdır; bu satırlar portfolio capacity/slot kısıtıdır.",
    }
    return rej_out, summary


def write_risk_reject_audit_artifacts(
    *,
    reports_dir: Path | str = "reports",
    dataset_path: Optional[Path | str] = None,
) -> Tuple[Path, Path]:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    df, summary = build_risk_reject_audit(reports_dir=reports_dir, dataset_path=dataset_path)
    out_csv = reports_dir / "risk_reject_audit.csv"
    out_json = reports_dir / "risk_reject_audit_summary.json"
    df.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    logger.info("risk_reject_audit yazıldı: %s (satır=%s)", out_csv, len(df))
    logger.info("risk_reject_audit_summary yazıldı: %s", out_json)
    return out_csv, out_json


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Risk REJECT audit raporu üretir (evaluation layer).")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--dataset-path", default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    write_risk_reject_audit_artifacts(reports_dir=args.reports_dir, dataset_path=args.dataset_path)


if __name__ == "__main__":
    main()

