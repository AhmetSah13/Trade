# -*- coding: utf-8 -*-
"""
Günlük karar destek raporu üretimi.

Trading davranışını değiştirmez; mevcut artefaktlardan tek bir karar özeti çıkarır.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
    except OSError:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return {}
    except OSError:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _safe_num(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        out = float(v)
        if pd.isna(out):
            return None
        return out
    except Exception:
        return None


def _to_date_str_list(df: pd.DataFrame, col: str) -> List[str]:
    if df.empty or col not in df.columns:
        return []
    d = pd.to_datetime(df[col], errors="coerce").dt.strftime("%Y-%m-%d")
    return sorted({x for x in d.dropna().astype(str).tolist() if x})


def _filter_for_signal_date(df: pd.DataFrame, signal_date: Any) -> pd.DataFrame:
    if df.empty or signal_date is None or "signal_date" not in df.columns:
        return df
    dates = set(signal_date) if isinstance(signal_date, list) else {str(signal_date)}
    s = pd.to_datetime(df["signal_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    return df[s.isin(dates)]


def _run_status_from_daily_summary(daily_summary: Mapping[str, Any]) -> str:
    st = str(daily_summary.get("overall_status", "")).strip().upper()
    if st in {"SUCCESS", "FAILED", "WARNING"}:
        return st
    return "UNKNOWN"


def _extract_step_statuses(daily_summary: Mapping[str, Any]) -> Dict[str, str]:
    wanted = [
        "data_update",
        "data_integrity_guard",
        "signal_generation",
        "risk_checks",
        "unified_decision",
        "execution_simulation",
        "paper_trading",
        "monitoring",
    ]
    by_name = {
        str(s.get("step_name")): str(s.get("status"))
        for s in (daily_summary.get("steps") or [])
        if isinstance(s, Mapping)
    }
    return {k: by_name.get(k, "UNKNOWN") for k in wanted}


def _pick_signal_date(
    latest_signals_df: pd.DataFrame,
    evaluator_df: pd.DataFrame,
    warnings: List[str],
) -> Any:
    dates = _to_date_str_list(latest_signals_df, "signal_date")
    if not dates:
        dates = _to_date_str_list(evaluator_df, "signal_date")
    if not dates:
        return None
    if len(dates) == 1:
        return dates[0]
    warnings.append(f"Birden fazla signal_date tespit edildi: {dates}")
    return dates


def _load_inputs(
    state_dir: Path,
    reports_dir: Path,
    daily_run_dir: Path,
) -> Tuple[Dict[str, Any], List[str]]:
    missing_inputs: List[str] = []

    def _csv(name: str, path: Path) -> pd.DataFrame:
        df = _read_csv(path)
        if df.empty:
            missing_inputs.append(f"{name}:{path}")
        return df

    def _js(name: str, path: Path) -> Dict[str, Any]:
        obj = _read_json(path)
        if not obj:
            missing_inputs.append(f"{name}:{path}")
        return obj

    payload = {
        "daily_run_summary": _js("daily_run_summary", daily_run_dir / "daily_run_summary.json"),
        "data_integrity_report": _js("data_integrity_report", daily_run_dir / "data_integrity_report.json"),
        "latest_signals": _csv("latest_signals", state_dir / "latest_signals.csv"),
        "latest_risk_checks": _csv("latest_risk_checks", state_dir / "latest_risk_checks.csv"),
        "order_log": _csv("order_log", state_dir / "order_log.csv"),
        "execution_log": _csv("execution_log", state_dir / "execution_log.csv"),
        "signal_outcomes": _csv("signal_outcomes", state_dir / "signal_outcomes.csv"),
        "bundle_health": _js("bundle_health", reports_dir / "evaluator_bundle_health.json"),
        "eval_dataset": _csv("eval_dataset", reports_dir / "execution_outcome_evaluation_dataset.csv"),
        "eval_summary": _js("eval_summary", reports_dir / "execution_outcome_evaluation_summary.json"),
        "cutoff_audit": _js("cutoff_audit", reports_dir / "risk_cutoff_boundary_audit.json"),
        "unified_decision": _js("unified_decision", reports_dir / "unified_decision.json"),
        "unified_position_decisions": _csv("unified_position_decisions", reports_dir / "unified_position_decisions.csv"),
        "capacity_pressure_analysis": _read_json(reports_dir / "capacity_pressure_analysis.json"),
        "risk_reject_audit_summary": _read_json(reports_dir / "risk_reject_audit_summary.json"),
        "multi_run_capacity_report": _read_json(reports_dir / "multi_run_capacity_pressure_backtest_report.json"),
    }

    # Opsiyonel dosyalar missing_inputs listesinde zorunlu gibi görünmesin.
    for optional_key in (
        "capacity_pressure_analysis",
        "risk_reject_audit_summary",
        "multi_run_capacity_report",
    ):
        if not payload.get(optional_key):
            missing_inputs.append(f"optional:{optional_key}")

    return payload, missing_inputs


def _build_signal_summary(
    latest_signals: pd.DataFrame,
    latest_risk_checks: pd.DataFrame,
    eval_dataset: pd.DataFrame,
    signal_date: Any,
) -> Dict[str, Any]:
    def _for_date(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or signal_date is None:
            return df
        if "signal_date" not in df.columns:
            return df
        if isinstance(signal_date, list):
            dates = set(signal_date)
        else:
            dates = {str(signal_date)}
        s = pd.to_datetime(df["signal_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        return df[s.isin(dates)]

    sig = _for_date(latest_signals)
    risk = _for_date(latest_risk_checks)
    ev = _for_date(eval_dataset)

    approved = risk[risk.get("decision", pd.Series(dtype=str)).astype(str).str.upper() == "APPROVE"] if not risk.empty else pd.DataFrame()
    rejected = risk[risk.get("decision", pd.Series(dtype=str)).astype(str).str.upper() == "REJECT"] if not risk.empty else pd.DataFrame()

    capacity_reject_count = 0
    true_risk_reject_count = 0
    if not ev.empty:
        if "is_portfolio_capacity_reject" in ev.columns:
            capacity_reject_count = int(
                ev["is_portfolio_capacity_reject"].fillna(False).astype(str).str.lower().isin(["true", "1"]).sum()
            )
        if "is_true_risk_reject" in ev.columns:
            true_risk_reject_count = int(
                ev["is_true_risk_reject"].fillna(False).astype(str).str.lower().isin(["true", "1"]).sum()
            )

    deduped_count = 0
    representative_count = 0
    if "dedupe_status" in risk.columns:
        ds = risk["dedupe_status"].astype(str)
        deduped_count = int((ds == "deduped_by_ticker").sum())
        representative_count = int((ds == "selected_as_ticker_representative").sum())

    def _top_rows(df: pd.DataFrame, top_n: int = 5) -> List[Dict[str, Any]]:
        if df.empty:
            return []
        out = df.copy()
        if "ranking_score" in out.columns:
            out["__rk"] = pd.to_numeric(out["ranking_score"], errors="coerce")
            out = out.sort_values("__rk", ascending=False)
        cols = [c for c in ["ticker", "signal_date", "ranking_score", "decision", "reason", "dedupe_status"] if c in out.columns]
        rows = []
        for _, r in out.head(top_n).iterrows():
            rows.append(
                {
                    "ticker": r.get("ticker"),
                    "signal_date": r.get("signal_date"),
                    "ranking_score": _safe_num(r.get("ranking_score")),
                    "risk_decision": r.get("decision"),
                    "reason": r.get("reason"),
                    "dedupe_status": r.get("dedupe_status"),
                }
            )
        return rows

    return {
        "latest_signal_count": int(len(sig)),
        "approved_count": int(len(approved)),
        "rejected_count": int(len(rejected)),
        "portfolio_capacity_reject_count": int(capacity_reject_count),
        "true_risk_reject_count": int(true_risk_reject_count),
        "deduped_by_ticker_count": int(deduped_count),
        "selected_representative_count": int(representative_count),
        "top_approved": _top_rows(approved, top_n=5),
        "top_rejected": _top_rows(rejected, top_n=5),
    }


def _build_trading_readiness(
    *,
    step_statuses: Mapping[str, str],
    data_integrity_report: Mapping[str, Any],
    bundle_health: Mapping[str, Any],
    signal_summary: Mapping[str, Any],
    latest_signals_dates: Sequence[str],
    eval_dataset_dates: Sequence[str],
    cutoff_audit: Mapping[str, Any],
    warnings: List[str],
) -> Dict[str, Any]:
    reasons: List[str] = []
    blockers: List[str] = []
    caution_warnings: List[str] = []

    data_status = str(data_integrity_report.get("overall_status") or data_integrity_report.get("status") or "").upper()
    bundle_status = str(bundle_health.get("status") or "").lower()
    dates_with_violation = int(cutoff_audit.get("dates_with_violation") or 0)

    for st_name in ("signal_generation", "risk_checks", "unified_decision", "execution_simulation"):
        if str(step_statuses.get(st_name, "UNKNOWN")).upper() == "FAILED":
            blockers.append(f"{st_name} başarısız")

    if data_status in {"BROKEN", "FAILED"}:
        blockers.append("data_integrity sağlıksız")
    if bundle_status == "mixed_state_detected":
        blockers.append("bundle health mixed_state_detected")
    if not latest_signals_dates:
        blockers.append("latest_signals boş veya signal_date yok")
    if latest_signals_dates and eval_dataset_dates and set(latest_signals_dates) != set(eval_dataset_dates):
        blockers.append("latest_signals ve evaluator dataset signal_date uyuşmuyor")

    if bundle_status == "warning":
        caution_warnings.append("bundle health warning")
    if dates_with_violation > 0:
        caution_warnings.append(f"cutoff boundary ihlali var (gün={dates_with_violation})")
    if int(signal_summary.get("approved_count", 0)) <= 0:
        caution_warnings.append("APPROVE sinyal yok")

    if blockers:
        status = "NO"
        confidence = "high"
        reasons.append("Kritik blokajlar nedeniyle işlem readiness NO")
    elif caution_warnings:
        status = "CAUTION"
        confidence = "medium"
        reasons.append("Kritik blokaj yok ancak uyarılar var")
    else:
        status = "YES"
        confidence = "medium"
        reasons.append("Temel health ve step kontrolleri olumlu")

    warnings.extend(caution_warnings)
    return {
        "status": status,
        "confidence": confidence,
        "reasons": reasons,
        "blockers": blockers,
        "warnings": caution_warnings,
    }


def build_daily_decision_report(
    *,
    state_dir: Path | str = Path("outputs") / "paper_trading_pipeline",
    reports_dir: Path | str = "reports",
    daily_run_dir: Path | str = Path("outputs") / "daily_run",
) -> Dict[str, Any]:
    state_dir = Path(state_dir)
    reports_dir = Path(reports_dir)
    daily_run_dir = Path(daily_run_dir)
    warnings: List[str] = []

    payload, missing_inputs = _load_inputs(state_dir, reports_dir, daily_run_dir)
    daily_summary = payload["daily_run_summary"]
    latest_signals = payload["latest_signals"]
    latest_risk_checks = payload["latest_risk_checks"]
    eval_dataset = payload["eval_dataset"]
    eval_summary = payload["eval_summary"]
    bundle_health = payload["bundle_health"]
    data_integrity_report = payload["data_integrity_report"]
    cutoff_audit = payload["cutoff_audit"]

    latest_signals_dates = _to_date_str_list(latest_signals, "signal_date")
    eval_dataset_dates = _to_date_str_list(eval_dataset, "signal_date")
    signal_date = _pick_signal_date(latest_signals, eval_dataset, warnings)
    step_statuses = _extract_step_statuses(daily_summary)
    run_status = _run_status_from_daily_summary(daily_summary)

    signal_summary = _build_signal_summary(
        latest_signals=latest_signals,
        latest_risk_checks=latest_risk_checks,
        eval_dataset=eval_dataset,
        signal_date=signal_date,
    )

    risk_capacity_summary = {
        "risk_decision_counts": eval_summary.get("risk_decision_counts", {}),
        "risk_reject_class_counts": eval_summary.get("risk_reject_class_counts", {}),
        "primary_blocker_counts": eval_summary.get("blocker_counts", {}),
        "primary_blocker_detail_counts": eval_summary.get("primary_blocker_detail_counts", {}),
        "capacity_reject_rate": None,
        "max_positions_reached_count": int(
            latest_risk_checks.get("reason", pd.Series(dtype=str)).astype(str).str.upper().eq("MAX_POSITIONS_REACHED").sum()
        )
        if not latest_risk_checks.empty and "reason" in latest_risk_checks.columns
        else 0,
        "notes": [],
    }
    total_eval = _safe_num(eval_summary.get("total_rows"))
    cap_count = _safe_num((eval_summary.get("risk_reject_class_counts") or {}).get("portfolio_capacity_reject"))
    if total_eval and total_eval > 0 and cap_count is not None:
        risk_capacity_summary["capacity_reject_rate"] = float(cap_count / total_eval)

    order_df = _filter_for_signal_date(payload["order_log"], signal_date)
    order_count = int(len(order_df)) if not order_df.empty else 0
    exec_df = _filter_for_signal_date(payload["execution_log"], signal_date)
    execution_count = int(len(exec_df)) if not exec_df.empty else 0
    failed_execution_count = int(
        exec_df.get("execution_status", pd.Series(dtype=str))
        .astype(str)
        .str.upper()
        .isin(["FAILED_DATA", "FAILED_LIQUIDITY", "SKIPPED"])
        .sum()
    ) if not exec_df.empty and "execution_status" in exec_df.columns else 0
    filled_execution_count = int(
        exec_df.get("execution_status", pd.Series(dtype=str)).astype(str).str.upper().isin(["FILLED", "PARTIAL_FILL"]).sum()
    ) if not exec_df.empty and "execution_status" in exec_df.columns else 0
    pending_execution_count = int(
        exec_df.get("execution_status", pd.Series(dtype=str)).astype(str).str.upper().eq("PENDING_NEXT_BAR").sum()
    ) if not exec_df.empty and "execution_status" in exec_df.columns else 0
    execution_status_counts = (
        exec_df["execution_status"].fillna("NA").astype(str).value_counts().to_dict()
        if not exec_df.empty and "execution_status" in exec_df.columns
        else {}
    )
    execution_summary = {
        "order_count": order_count,
        "execution_count": execution_count,
        "filled_execution_count": filled_execution_count,
        "pending_execution_count": pending_execution_count,
        "failed_execution_count": failed_execution_count,
        "has_execution_today": bool(execution_count > 0),
        "execution_status_counts": {str(k): int(v) for k, v in execution_status_counts.items()},
        "notes": [],
    }

    outcomes_df = _filter_for_signal_date(payload["signal_outcomes"], signal_date)
    if signal_date is None or outcomes_df.empty or "signal_date" not in outcomes_df.columns:
        current_cov = None
    else:
        dates = set(signal_date) if isinstance(signal_date, list) else {str(signal_date)}
        out_dates = pd.to_datetime(outcomes_df["signal_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        current_rows = int(out_dates.isin(dates).sum())
        current_cov = float(current_rows / max(1, len(outcomes_df)))

    outcome_status_series = (
        outcomes_df["outcome_status"].fillna("").astype(str).str.strip().str.lower()
        if not outcomes_df.empty and "outcome_status" in outcomes_df.columns
        else pd.Series(dtype=str)
    )
    outcome_available_count = int((outcome_status_series == "realized").sum())
    outcome_pending_count = int((outcome_status_series == "pending").sum())
    outcome_failed_count = int((outcome_status_series == "failed").sum())
    outcome_no_execution_count = int((outcome_status_series == "no_execution").sum())
    current_signal_count = int(signal_summary.get("latest_signal_count") or 0)
    true_missing_outcome_count = max(
        0,
        current_signal_count - (
            outcome_available_count + outcome_pending_count + outcome_failed_count + outcome_no_execution_count
        ),
    )

    outcome_summary = {
        "current_signal_outcome_coverage": current_cov,
        "rows_with_outcomes": int(eval_summary.get("rows_with_outcomes") or 0),
        "rows_with_realized_return": int(eval_summary.get("rows_with_realized_return") or 0),
        "current_signal_count": current_signal_count,
        "filled_execution_count": filled_execution_count,
        "pending_execution_count": pending_execution_count,
        "outcome_available_count": outcome_available_count,
        "outcome_pending_count": outcome_pending_count,
        "outcome_failed_count": outcome_failed_count,
        "outcome_no_execution_count": outcome_no_execution_count,
        "true_missing_outcome_count": true_missing_outcome_count,
        "forward_return_1d_coverage": None,
        "forward_return_3d_coverage": None,
        "forward_return_5d_coverage": None,
        "notes": [],
    }
    total_rows_eval = int(eval_summary.get("total_rows") or 0)
    if total_rows_eval > 0:
        cov = eval_summary.get("coverage") or {}
        outcome_summary["forward_return_1d_coverage"] = float((cov.get("rows_with_forward_return_1d") or 0) / total_rows_eval)
        outcome_summary["forward_return_3d_coverage"] = float((cov.get("rows_with_forward_return_3d") or 0) / total_rows_eval)
        outcome_summary["forward_return_5d_coverage"] = float((cov.get("rows_with_forward_return_5d") or 0) / total_rows_eval)
    if current_cov is not None and current_cov < 0.5:
        outcome_summary["notes"].append("Outcome coverage current signal_date için düşük; canlı karar için temkinli olun.")
    if pending_execution_count > 0:
        outcome_summary["notes"].append("PENDING_NEXT_BAR execution satırları hard fail sayılmadan bekleyen outcome olarak izleniyor.")
    if outcome_pending_count > 0:
        outcome_summary["notes"].append("Future horizon veya close verisi henüz oluşmayan satırlar outcome_pending olarak tutuluyor.")
    if true_missing_outcome_count > 0:
        outcome_summary["notes"].append("Bazı current signal satırları için outcome store eksik veya stale görünüyor.")

    cutoff_status = "unknown"
    cutoff_violation_count = 0
    if cutoff_audit:
        cutoff_violation_count = int(cutoff_audit.get("total_violation_count") or 0)
        cutoff_status = "violation" if cutoff_violation_count > 0 else "no_violation"

    health_summary = {
        "data_integrity_status": data_integrity_report.get("overall_status") or data_integrity_report.get("status") or "unknown",
        "freshness_health": data_integrity_report.get("freshness_health") or data_integrity_report.get("freshness_status") or "unknown",
        "bundle_health_status": bundle_health.get("status", "unknown"),
        "bundle_health_issue_count": int(len(bundle_health.get("issues") or [])) if isinstance(bundle_health.get("issues"), list) else 0,
        "cutoff_boundary_status": cutoff_status,
        "cutoff_boundary_violation_count": cutoff_violation_count,
        "daily_run_steps": step_statuses,
    }

    trading_readiness = _build_trading_readiness(
        step_statuses=step_statuses,
        data_integrity_report=data_integrity_report,
        bundle_health=bundle_health,
        signal_summary=signal_summary,
        latest_signals_dates=latest_signals_dates,
        eval_dataset_dates=eval_dataset_dates,
        cutoff_audit=cutoff_audit,
        warnings=warnings,
    )

    explanations = {
        "why_trading_ready_status": (
            f"Trading readiness={trading_readiness['status']} çünkü blockers={len(trading_readiness['blockers'])}, warnings={len(trading_readiness['warnings'])}."
        ),
        "why_approved_signals": [
            f"APPROVE count={signal_summary.get('approved_count', 0)}",
            f"deduped_by_ticker count={signal_summary.get('deduped_by_ticker_count', 0)}",
        ],
        "why_not_ready_or_caution": trading_readiness["blockers"] + trading_readiness["warnings"],
        "main_risks_today": list((eval_summary.get("blocker_counts") or {}).keys())[:5],
        "next_actions": [
            "Bundle health issue kodlarını temizle.",
            "Outcome coverage current date için artana kadar kapasite değişikliği yapma.",
        ],
    }

    report = {
        "metadata": {
            "generated_at_utc": _now_utc_iso(),
            "state_dir": str(state_dir),
            "reports_dir": str(reports_dir),
            "daily_run_dir": str(daily_run_dir),
            "signal_date": signal_date,
            "run_status": run_status,
        },
        "trading_readiness": trading_readiness,
        "health_summary": health_summary,
        "signal_summary": signal_summary,
        "risk_capacity_summary": risk_capacity_summary,
        "execution_summary": execution_summary,
        "outcome_summary": outcome_summary,
        "explanations": explanations,
        "missing_inputs": missing_inputs,
        "warnings": warnings,
    }
    return report


def _render_md(report: Mapping[str, Any]) -> str:
    meta = report.get("metadata") or {}
    tr = report.get("trading_readiness") or {}
    hs = report.get("health_summary") or {}
    sig = report.get("signal_summary") or {}
    rc = report.get("risk_capacity_summary") or {}
    ex = report.get("execution_summary") or {}
    out = report.get("outcome_summary") or {}
    expl = report.get("explanations") or {}
    warnings = report.get("warnings") or []

    lines: List[str] = [
        "# Daily Decision Report",
        "",
        "## 1. Decision Summary",
        f"- Trading readiness: **{tr.get('status', 'UNKNOWN')}**",
        f"- Signal date: **{meta.get('signal_date', '—')}**",
        f"- Main reason: {((tr.get('reasons') or ['—'])[0])}",
        "",
        "## 2. Health",
        f"- data_integrity_status: **{hs.get('data_integrity_status', 'unknown')}**",
        f"- bundle_health_status: **{hs.get('bundle_health_status', 'unknown')}**",
        f"- bundle_health_issue_count: **{hs.get('bundle_health_issue_count', 0)}**",
        f"- cutoff_boundary_status: **{hs.get('cutoff_boundary_status', 'unknown')}**",
        f"- cutoff_boundary_violation_count: **{hs.get('cutoff_boundary_violation_count', 0)}**",
        "",
        "## 3. Signals",
        f"- latest_signal_count: **{sig.get('latest_signal_count', 0)}**",
        f"- approved_count: **{sig.get('approved_count', 0)}**",
        f"- rejected_count: **{sig.get('rejected_count', 0)}**",
        f"- portfolio_capacity_reject_count: **{sig.get('portfolio_capacity_reject_count', 0)}**",
        f"- deduped_by_ticker_count: **{sig.get('deduped_by_ticker_count', 0)}**",
        "",
        "## 4. Top Approved Candidates",
        "",
        "| ticker | ranking_score | risk_decision | reason | dedupe_status |",
        "|---|---:|---|---|---|",
    ]
    top_approved = sig.get("top_approved") or []
    if top_approved:
        for r in top_approved:
            lines.append(
                f"| {r.get('ticker', '')} | {r.get('ranking_score', '')} | {r.get('risk_decision', '')} | "
                f"{r.get('reason', '')} | {r.get('dedupe_status', '')} |"
            )
    else:
        lines.append("| — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## 5. Risk and Capacity",
            f"- capacity_reject_rate: {rc.get('capacity_reject_rate', '—')}",
            f"- max_positions_reached_count: {rc.get('max_positions_reached_count', 0)}",
            f"- primary_blocker_counts: {rc.get('primary_blocker_counts', {})}",
            "",
            "## 6. Execution",
            f"- order_count: **{ex.get('order_count', 0)}**",
            f"- execution_count: **{ex.get('execution_count', 0)}**",
            f"- failed_execution_count: **{ex.get('failed_execution_count', 0)}**",
            f"- execution_status_counts: {ex.get('execution_status_counts', {})}",
            "",
            "## 7. Outcome Coverage",
            f"- current_signal_outcome_coverage: {out.get('current_signal_outcome_coverage', '—')}",
            f"- rows_with_outcomes: {out.get('rows_with_outcomes', 0)}",
            f"- rows_with_realized_return: {out.get('rows_with_realized_return', 0)}",
            f"- forward_return_1d_coverage: {out.get('forward_return_1d_coverage', '—')}",
            f"- forward_return_3d_coverage: {out.get('forward_return_3d_coverage', '—')}",
            f"- forward_return_5d_coverage: {out.get('forward_return_5d_coverage', '—')}",
            "",
            "## 8. Warnings and Next Actions",
        ]
    )
    for w in warnings:
        lines.append(f"- {w}")
    for a in (expl.get("next_actions") or []):
        lines.append(f"- {a}")
    if not warnings and not (expl.get("next_actions") or []):
        lines.append("- Uyarı yok.")
    return "\n".join(lines) + "\n"


def write_daily_decision_report(
    *,
    state_dir: Path | str = Path("outputs") / "paper_trading_pipeline",
    reports_dir: Path | str = "reports",
    daily_run_dir: Path | str = Path("outputs") / "daily_run",
) -> Tuple[Path, Path, Dict[str, Any]]:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report = build_daily_decision_report(state_dir=state_dir, reports_dir=reports_dir, daily_run_dir=daily_run_dir)

    path_json = reports_dir / "daily_decision_report.json"
    path_md = reports_dir / "daily_decision_report.md"
    path_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    path_md.write_text(_render_md(report), encoding="utf-8")
    return path_json, path_md, report


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Günlük karar destek raporu üretir.")
    p.add_argument("--state-dir", default="outputs/paper_trading_pipeline")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--daily-run-dir", default="outputs/daily_run")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    path_json, path_md, report = write_daily_decision_report(
        state_dir=args.state_dir,
        reports_dir=args.reports_dir,
        daily_run_dir=args.daily_run_dir,
    )
    print(f"Daily decision report JSON: {path_json}")
    print(f"Daily decision report MD: {path_md}")
    print(f"Trading readiness: {((report.get('trading_readiness') or {}).get('status') or 'UNKNOWN')}")


if __name__ == "__main__":
    main()

