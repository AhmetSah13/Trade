# -*- coding: utf-8 -*-
"""
MAX_POSITIONS_REACHED classification trace (evaluation / diagnostics).

Amaç:
- MAX_POSITIONS_REACHED etiketinin nerede üretildiğini ve hangi semantik sınıfa ait olduğunu netleştirmek.
- Static code trace + mevcut run artefaktları ile grounded rapor üretmek.

Çıktı:
- reports/max_positions_classification_trace.json
- reports/max_positions_classification_trace.md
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


def _safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
    except OSError:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _safe_read_json(path: Path) -> Dict[str, Any]:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return {}
    except OSError:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _count_reason(df: pd.DataFrame, *, decision_col: str, reason_col: str, reason: str) -> int:
    if df is None or df.empty or decision_col not in df.columns or reason_col not in df.columns:
        return 0
    dec = df[decision_col].astype(str).str.strip().str.upper()
    rsn = df[reason_col].astype(str).str.strip().str.upper()
    return int(((dec == "REJECT") & (rsn == reason.upper())).sum())


def _build_trace_steps() -> List[Dict[str, Any]]:
    """
    Static trace (code) — satır numarası yerine fonksiyon ve alan isimleri ile.
    """
    steps: List[Dict[str, Any]] = []

    steps.append(
        {
            "stage": "signal_generation",
            "module": "src/daily_signal_generator.py",
            "function": "generate_signals_dataframe / _compose_signal_row / _collect_price_action_rows",
            "input_fields": ["market_data(indicators)"],
            "output_fields": ["latest_signals.csv: ticker, signal_date, ranking_score, breakout_strength, volume_ratio, trend_strength, strategy_name, ..."],
            "logic_summary": "Sinyal satırları üretilir ve latest_signals.csv'ye yazılır (feature'lar burada taşınır).",
            "evidence_type": "code",
            "notes": "",
        }
    )

    steps.append(
        {
            "stage": "risk_check_generation",
            "module": "src/risk_engine.py",
            "function": "write_latest_risk_checks",
            "input_fields": [
                "latest_signals.csv",
                "open_positions.csv (open_n)",
                "max_positions",
                "risk_engine.halt",
            ],
            "output_fields": ["latest_risk_checks.csv: decision, reason, ranking_score, position_weight_assumed, strategy_name"],
            "logic_summary": (
                "slots = max_positions - open_positions_count. "
                "Adaylar ranking_score'a göre sıralanır; approved_left slots kadar APPROVE olur. "
                "slots bittiğinde decision=REJECT ve reason=MAX_POSITIONS_REACHED yazılır."
            ),
            "evidence_type": "code",
            "notes": "Bu mekanizma gerçek risk metriğine dayanmıyor; kapasite/slot kısıtı.",
        }
    )

    steps.append(
        {
            "stage": "risk_artifact_write",
            "module": "src/risk_engine.py",
            "function": "main / out_df.to_csv(state_dir / latest_risk_checks.csv)",
            "input_fields": ["rows_out"],
            "output_fields": ["outputs/<state_dir>/latest_risk_checks.csv"],
            "logic_summary": "Risk satırları CSV olarak persist edilir.",
            "evidence_type": "code",
            "notes": "",
        }
    )

    steps.append(
        {
            "stage": "portfolio_selection",
            "module": "src/portfolio_guardrails.py",
            "function": "evaluate_candidate_trade_guardrails (MAX_POSITIONS_REACHED)",
            "input_fields": ["open_positions_count", "max_positions"],
            "output_fields": ["portfolio_guardrail_checks.csv: decision=BLOCK, reason=MAX_POSITIONS_REACHED"],
            "logic_summary": "Guardrails katmanı da kapasite doluysa MAX_POSITIONS_REACHED üretebilir (policy layer).",
            "evidence_type": "code",
            "notes": "Bu da risk değil, portföy kapasite kısıtı.",
        }
    )

    steps.append(
        {
            "stage": "position_decision",
            "module": "src/unified_decision_engine.py",
            "function": "make_position_level_decisions",
            "input_fields": ["latest_risk_checks.csv (risk_decision, risk_reason)", "latest_signals.csv", "unified_decision.json"],
            "output_fields": ["reports/unified_position_decisions.csv (position_decision_status, reasons, final_capital)"],
            "logic_summary": "Risk satırındaki decision/reason, pozisyon kararlarına etki eder (REJECT risk -> position REJECT).",
            "evidence_type": "code",
            "notes": "",
        }
    )

    steps.append(
        {
            "stage": "dataset_join",
            "module": "src/execution_outcome_evaluator.py",
            "function": "build_execution_outcome_evaluation_dataset",
            "input_fields": ["latest_signals.csv", "latest_risk_checks.csv", "unified_position_decisions.csv", "execution_log.csv", "signal_outcomes.csv"],
            "output_fields": ["execution_outcome_evaluation_dataset.csv (risk_decision, normalized_risk_reason, primary_blocker, ...)"],
            "logic_summary": "Risk decision/reason dataset'e taşınır; analysis modülleri risk_gate olarak yorumlayabilir.",
            "evidence_type": "code",
            "notes": "Etiket semantik olarak kapasite olsa bile 'risk_decision=REJECT' şeklinde görünür.",
        }
    )

    steps.append(
        {
            "stage": "execution_filtering",
            "module": "src/daily_pipeline_runner.py + src/unified_decision_engine.py",
            "function": "filter_positions_by_unified_decision",
            "input_fields": ["position_decisions", "approved_signals(risk_df merge)"],
            "output_fields": ["approved_override (execution_simulator)"],
            "logic_summary": "Position REJECT veya final_capital<=0 ise execution'a gönderilmez.",
            "evidence_type": "code",
            "notes": "",
        }
    )

    return steps


def build_trace_report(
    *,
    reports_dir: Path,
    state_dir: Path,
) -> Dict[str, Any]:
    risk_df = _safe_read_csv(state_dir / "latest_risk_checks.csv")
    guard_df = _safe_read_csv(state_dir / "portfolio_guardrail_checks.csv")
    eval_df = _safe_read_csv(reports_dir / "execution_outcome_evaluation_dataset.csv")

    n_risk_maxpos = _count_reason(risk_df, decision_col="decision", reason_col="reason", reason="MAX_POSITIONS_REACHED")
    n_guard_maxpos = 0
    if not guard_df.empty and "decision" in guard_df.columns and "reason" in guard_df.columns:
        dec = guard_df["decision"].astype(str).str.strip().str.upper()
        rsn = guard_df["reason"].astype(str).str.strip().str.upper()
        n_guard_maxpos = int(((dec == "BLOCK") & (rsn == "MAX_POSITIONS_REACHED")).sum())

    # dataset'te risk_reject reason
    n_eval_risk_reject_maxpos = 0
    if not eval_df.empty and "risk_decision" in eval_df.columns and "normalized_risk_reason" in eval_df.columns:
        dec = eval_df["risk_decision"].astype(str).str.strip().str.upper()
        rsn = eval_df["normalized_risk_reason"].astype(str).str.strip().str.lower()
        n_eval_risk_reject_maxpos = int(((dec == "REJECT") & (rsn == "max_positions_reached")).sum())

    # Root classification decision
    # Kod kanıtı: risk_engine MAX_POSITIONS_REACHED üretimi slots tükenmesine bağlı → kapasite.
    actual_semantic = "portfolio_capacity"
    confidence = "high"
    short_reason = (
        "MAX_POSITIONS_REACHED, src/risk_engine.write_latest_risk_checks içinde "
        "slots=max_positions-open_positions_count tükendiğinde REJECT reason olarak üretiliyor; "
        "bu gerçek risk metriği değil, kapasite/slot seçim kısıtı."
    )

    # label mismatch
    mismatch_present = True
    current_label = "risk_reject"
    suggested_label = "portfolio_capacity_reject"

    return {
        "generated_at_utc": _now_utc(),
        "root_classification": {
            "current_label": current_label,
            "actual_semantic_class": actual_semantic,
            "confidence": confidence,
            "short_reason": short_reason,
        },
        "trace_steps": _build_trace_steps(),
        "grounded_artifact_evidence": {
            "latest_risk_checks_max_positions_reached_reject_rows": n_risk_maxpos,
            "portfolio_guardrail_checks_max_positions_reached_block_rows": n_guard_maxpos,
            "evaluation_dataset_risk_reject_max_positions_reached_rows": n_eval_risk_reject_maxpos,
            "paths": {
                "latest_risk_checks_csv": str(state_dir / "latest_risk_checks.csv"),
                "portfolio_guardrail_checks_csv": str(state_dir / "portfolio_guardrail_checks.csv"),
                "evaluation_dataset_csv": str(reports_dir / "execution_outcome_evaluation_dataset.csv"),
            },
        },
        "label_mismatch_analysis": {
            "is_label_mismatch_present": mismatch_present,
            "current_label": current_label,
            "suggested_label": suggested_label,
            "why_mismatch_matters": (
                "Risk gate analizleri 'REJECT' kararını gerçek risk threshold gibi yorumlayabilir; "
                "oysa bu etiket kapasite/slot kısıtı. Bu, risk_gate_assessment ve risk_reject_audit "
                "çıktılarında yanlış 'risk too strict' sinyali üretebilir."
            ),
            "downstream_analytics_impacted": [
                "risk_gate_assessment",
                "risk_reject_audit",
                "execution_outcome_analysis_report",
            ],
        },
        "recommended_refactor": {
            "should_refactor_labels": True,
            "minimal_change_option": {
                "summary": (
                    "Trading logic bozulmadan analytics tarafında mapping yap: "
                    "risk_decision==REJECT ve risk_reason==MAX_POSITIONS_REACHED ise blocker sınıfını "
                    "'portfolio_capacity' olarak raporla (risk_reject değil)."
                ),
                "where": [
                    "src/risk_reject_audit.py (classification mapping)",
                    "src/execution_outcome_analysis_report.py (risk gate assessment'te max_positions_reached hariç tut veya ayrı say)",
                ],
            },
            "better_semantic_option": {
                "summary": (
                    "Domain model temizliği: risk_engine içinde MAX_POSITIONS_REACHED üretilmesini "
                    "'risk_decision' yerine ayrı bir 'capacity_decision/selection_decision' alanına taşı. "
                    "latest_risk_checks.csv şemasını genişletmek yerine, yeni bir artifact veya kolon ile ayır."
                ),
                "migration_effect": "Evaluator join + audit + analysis modülleri yeni alanı okuyacak şekilde güncellenir.",
            },
            "backward_compatibility_notes": (
                "Option A yalnız analytics değiştirir (en düşük risk). "
                "Option B semantik olarak doğru ama CSV şeması / downstream bekleyen modüller için migration ister."
            ),
        },
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    rc = report.get("root_classification") if isinstance(report.get("root_classification"), Mapping) else {}
    lm = report.get("label_mismatch_analysis") if isinstance(report.get("label_mismatch_analysis"), Mapping) else {}
    ev = report.get("grounded_artifact_evidence") if isinstance(report.get("grounded_artifact_evidence"), Mapping) else {}
    rr = report.get("recommended_refactor") if isinstance(report.get("recommended_refactor"), Mapping) else {}

    lines: List[str] = []
    lines.append("# Max Positions Classification Trace")
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    lines.append(
        f"**{rc.get('actual_semantic_class','unclear')}** (confidence={rc.get('confidence','low')}): {rc.get('short_reason','')}"
    )
    lines.append("")
    lines.append("## Where the label originates")
    lines.append("")
    lines.append("- `src/risk_engine.py` → `write_latest_risk_checks`: slots tükendiğinde `decision=REJECT`, `reason=MAX_POSITIONS_REACHED`.")
    lines.append("- `src/portfolio_guardrails.py`: kapasite doluysa `decision=BLOCK`, `reason=MAX_POSITIONS_REACHED` (guardrail).")
    lines.append("")
    lines.append("## Why the current label is misleading or correct")
    lines.append("")
    lines.append(f"- Label mismatch present: **{bool(lm.get('is_label_mismatch_present'))}**")
    lines.append(f"- Current label: `{lm.get('current_label','')}` → Suggested label: `{lm.get('suggested_label','')}`")
    lines.append(f"- Why it matters: {lm.get('why_mismatch_matters','')}")
    lines.append("")
    lines.append("## Grounded evidence (current run)")
    lines.append("")
    lines.append(f"- latest_risk_checks MAX_POSITIONS_REACHED REJECT rows: **{ev.get('latest_risk_checks_max_positions_reached_reject_rows', 0)}**")
    lines.append(f"- portfolio_guardrail_checks MAX_POSITIONS_REACHED BLOCK rows: **{ev.get('portfolio_guardrail_checks_max_positions_reached_block_rows', 0)}**")
    lines.append(f"- evaluation_dataset risk_reject+max_positions_reached rows: **{ev.get('evaluation_dataset_risk_reject_max_positions_reached_rows', 0)}**")
    lines.append("")
    lines.append("## Recommended fix")
    lines.append("")
    lines.append("### Option A — Minimal patch (analytics only)")
    opt_a = rr.get("minimal_change_option") if isinstance(rr.get("minimal_change_option"), Mapping) else {}
    lines.append(f"- {opt_a.get('summary','')}")
    lines.append("")
    lines.append("### Option B — Semantic cleanup")
    opt_b = rr.get("better_semantic_option") if isinstance(rr.get("better_semantic_option"), Mapping) else {}
    lines.append(f"- {opt_b.get('summary','')}")
    lines.append("")
    lines.append("## Analytics impact")
    lines.append("")
    impacted = lm.get("downstream_analytics_impacted") if isinstance(lm.get("downstream_analytics_impacted"), list) else []
    if impacted:
        lines.append("- Impacted modules: " + ", ".join([f"`{x}`" for x in impacted]))
    lines.append("")
    lines.append(
        "Net sonuç: **MAX_POSITIONS_REACHED appears to be a portfolio capacity constraint rather than a true risk rejection.**"
    )
    lines.append("")
    return "\n".join(lines)


def write_reports(*, reports_dir: Path, state_dir: Path) -> Tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    rep = build_trace_report(reports_dir=reports_dir, state_dir=state_dir)
    out_json = reports_dir / "max_positions_classification_trace.json"
    out_md = reports_dir / "max_positions_classification_trace.md"
    out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    out_md.write_text(render_markdown(rep), encoding="utf-8")
    logger.info("Trace report yazıldı: %s", out_json)
    logger.info("Trace report yazıldı: %s", out_md)
    return out_json, out_md


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MAX_POSITIONS_REACHED classification trace raporu üretir.")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--state-dir", default="outputs/paper_trading_pipeline")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    write_reports(reports_dir=Path(args.reports_dir), state_dir=Path(args.state_dir))


if __name__ == "__main__":
    main()

