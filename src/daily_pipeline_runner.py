# -*- coding: utf-8 -*-
"""
Daily Pipeline Runner.

Canonical Strategy v2 için günlük operasyonel pipeline'ı tek komutla çalıştırır:
- daily_signal_generator
- paper_trading_tracker
- risk_engine
ve bunların çıktılarından kısa bir günlük özet üretir.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import sys
from datetime import datetime, timezone
import shutil

try:  # pandas bazı ortamlarda kurulu olmayabilir
    import pandas as pd  # type: ignore[import]
except ModuleNotFoundError:  # pragma: no cover - preflight check'te ele alınacak
    pd = None  # type: ignore[assignment]

from .daily_signal_generator import main as run_daily_signals
from .multi_strategy_runner import load_strategies_config, run_multi_strategy_signals
from .paper_trading_tracker import main as run_paper_trading
from .portfolio_engine import run_portfolio_engine
from .portfolio_guardrails import run_portfolio_guardrails
from .portfolio_construction import select_portfolio_signals
from .config_version import generate_config_hash, get_git_commit
from .utils import setup_logging
from .experiment_registry import (
    PIPELINE_MODE_DAILY,
    register_experiment,
)
from .signal_feature_store import build_and_write_signal_feature_snapshot
from .execution_policy import get_execution_policy_short_description
from .trading_control import (
    compute_trading_control_state,
    write_trading_control_state,
    load_trading_control_state,
)
from .live_gate import compute_live_gate_decision, write_live_gate_report, LiveGateDecision, LiveGateMetrics
from .paper_benchmark_analysis import run_paper_benchmark_analysis, write_outputs as write_paper_benchmark_outputs
from .signal_quality_monitor import write_signal_quality_report
from .phase_decision_report import write_phase_decision_report
from .system_status import compute_system_status, write_system_status, render_system_status_report

logger = logging.getLogger(__name__)

def _snapshot_reports_artifacts(*, reports_dir: Path, timestamp_utc: str) -> Dict[str, Any]:
    """
    Pipeline sonrası rapor snapshot'larını saklar.

    Kurallar:
    - trading logic'e dokunmaz
    - dosya yoksa sessiz geçer
    - latest dosyaları korur, overwrite etmez
    - timestamp aynı run içinde deterministik olmalı (caller verir)
    """
    reports_dir = Path(reports_dir)
    history_dir = reports_dir / "history"
    try:
        history_dir.mkdir(parents=True, exist_ok=True)
    except Exception:  # pragma: no cover
        return {"history_dir": str(history_dir), "written": [], "skipped": ["history_dir_create_failed"]}

    # required
    required = [
        ("execution_outcome_evaluation_dataset.csv", f"execution_outcome_evaluation_dataset_{timestamp_utc}.csv"),
        ("execution_outcome_evaluation_summary.json", f"execution_outcome_evaluation_summary_{timestamp_utc}.json"),
    ]
    # optional
    optional = [
        ("execution_outcome_analysis_report.json", f"execution_outcome_analysis_report_{timestamp_utc}.json"),
        ("risk_reject_audit_summary.json", f"risk_reject_audit_summary_{timestamp_utc}.json"),
        ("capacity_pressure_analysis.json", f"capacity_pressure_analysis_{timestamp_utc}.json"),
    ]

    written: list[str] = []
    skipped: list[str] = []

    for src_name, dst_name in required + optional:
        src = reports_dir / src_name
        if not src.exists() or src.stat().st_size == 0:
            skipped.append(src_name)
            continue
        dst = history_dir / dst_name
        if dst.exists():
            # aynı timestamp ile ikinci kez koşarsa overwrite etme
            skipped.append(f"{dst_name}(exists)")
            continue
        try:
            shutil.copy2(src, dst)
            written.append(dst_name)
        except Exception:  # pragma: no cover
            skipped.append(f"{src_name}(copy_failed)")

    return {"history_dir": str(history_dir), "written": written, "skipped": skipped}


def run_risk_engine() -> None:
    """Günlük risk adımı; modül yükleme döngüsünü önlemek için gecikmeli import."""
    from .risk_engine import main as _risk_main

    _risk_main()


def _infer_as_of_date_str(state_dir: Path, fallback: Optional[str] = None) -> Optional[str]:
    """
    Portfolio engine için as_of_date'ı güvenli şekilde türetir.
    Öncelik: daily_portfolio_snapshot.csv -> latest_signals.csv -> fallback -> None
    """
    try:
        snap_path = state_dir / "daily_portfolio_snapshot.csv"
        if snap_path.exists() and snap_path.stat().st_size > 0:
            snap_df = pd.read_csv(snap_path)
            if not snap_df.empty and "date" in snap_df.columns:
                d = pd.to_datetime(snap_df["date"], errors="coerce").iloc[-1]
                if pd.notna(d):
                    return str(pd.Timestamp(d).date())
    except Exception:  # pragma: no cover - savunmacı
        pass
    try:
        sig_path = state_dir / "latest_signals.csv"
        if sig_path.exists() and sig_path.stat().st_size > 0:
            sig_df = pd.read_csv(sig_path)
            if not sig_df.empty and "signal_date" in sig_df.columns:
                d = pd.to_datetime(sig_df["signal_date"], errors="coerce").iloc[0]
                if pd.notna(d):
                    return str(pd.Timestamp(d).date())
    except Exception:  # pragma: no cover
        pass
    if fallback:
        return fallback
    return None


def _read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # pragma: no cover - defensive
        return pd.DataFrame()


def run_portfolio_construction_step(
    state_dir: Path,
    max_positions: int = 5,
    sector_map: Optional[Dict[str, str]] = None,
    max_per_sector: int = 2,
) -> pd.DataFrame:
    """
    Risk APPROVE adaylarından portföy sinyallerini seçer; portfolio_candidate_signals.csv yazar.
    Guardrails bu dosyayı kullanır (varsa).
    """
    state_dir = Path(state_dir)
    sig_df = _read_csv_if_exists(state_dir / "latest_signals.csv")
    risk_df = _read_csv_if_exists(state_dir / "latest_risk_checks.csv")
    if sig_df.empty or risk_df.empty or "decision" not in risk_df.columns:
        return pd.DataFrame()
    approved = risk_df[risk_df["decision"].astype(str).str.strip().str.upper() == "APPROVE"]
    if approved.empty:
        return pd.DataFrame()
    # Merge: approved ticker'ların sinyal satırları
    approved_tickers = set(approved["ticker"].astype(str).tolist())
    sig_approved = sig_df[sig_df["ticker"].astype(str).isin(approved_tickers)]
    if sig_approved.empty:
        return pd.DataFrame()
    selected = select_portfolio_signals(
        sig_approved,
        max_positions=max_positions,
        sector_map=sector_map,
        max_per_sector=max_per_sector,
        ranking_column="ranking_score",
    )
    state_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(state_dir / "portfolio_candidate_signals.csv", index=False)
    return selected


def build_daily_summary(state_dir: Path) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    paper_trading state dosyalarından günlük özet metrikleri çıkarır.
    Döndürür:
    - summary_row: tek günlük özet dict
    - latest_signals_df
    - latest_risk_df
    """
    open_df = _read_csv_if_exists(state_dir / "open_positions.csv")
    hist_df = _read_csv_if_exists(state_dir / "trade_history.csv")
    snap_df = _read_csv_if_exists(state_dir / "daily_portfolio_snapshot.csv")
    sig_df = _read_csv_if_exists(state_dir / "latest_signals.csv")
    risk_df = _read_csv_if_exists(state_dir / "latest_risk_checks.csv")
    guardrail_df = _read_csv_if_exists(state_dir / "portfolio_guardrail_checks.csv")
    order_df = _read_csv_if_exists(state_dir / "order_log.csv")
    exec_df = _read_csv_if_exists(state_dir / "execution_log.csv")
    portfolio_state_df = _read_csv_if_exists(state_dir / "portfolio_state.csv")

    # effective_date: snapshot veya sinyallerden al
    if not snap_df.empty and "date" in snap_df.columns:
        effective_date = pd.to_datetime(snap_df["date"], errors="coerce").iloc[-1]
    elif not sig_df.empty and "signal_date" in sig_df.columns:
        effective_date = pd.to_datetime(sig_df["signal_date"], errors="coerce").iloc[0]
    else:
        effective_date = pd.NaT

    total_signals = len(sig_df) if not sig_df.empty else 0
    open_positions_after = len(open_df) if not open_df.empty else 0
    total_closed_trades = len(hist_df) if not hist_df.empty else 0

    simulated_orders_count = len(order_df) if not order_df.empty else 0
    simulated_fills_count = 0
    simulated_failed_count = 0
    simulated_partial_fill_count = 0
    simulated_liquidity_fail_count = 0
    simulated_commission_total = 0.0
    simulated_notional_total = 0.0
    if not exec_df.empty and "execution_status" in exec_df.columns:
        simulated_fills_count = int((exec_df["execution_status"] == "FILLED").sum())
        simulated_failed_count = int((exec_df["execution_status"] != "FILLED").sum())
        simulated_partial_fill_count = int((exec_df["execution_status"] == "PARTIAL_FILL").sum())
        simulated_liquidity_fail_count = int((exec_df["execution_status"] == "FAILED_LIQUIDITY").sum())
        if "commission_cost" in exec_df.columns:
            simulated_commission_total = float(exec_df["commission_cost"].sum())
        if "notional" in exec_df.columns:
            simulated_notional_total = float(exec_df["notional"].sum())

    approved = 0
    rejected = 0
    if not risk_df.empty and "decision" in risk_df.columns:
        approved = int((risk_df["decision"] == "APPROVE").sum())
        rejected = int((risk_df["decision"] == "REJECT").sum())

    guardrail_allowed_count = 0
    guardrail_blocked_count = 0
    guardrail_reason_breakdown = None
    if not guardrail_df.empty and "guardrail_decision" in guardrail_df.columns:
        guardrail_allowed_count = int((guardrail_df["guardrail_decision"].astype(str).str.strip().str.upper() == "ALLOW").sum())
        guardrail_blocked_count = int((guardrail_df["guardrail_decision"].astype(str).str.strip().str.upper() == "BLOCK").sum())
        if "guardrail_reason" in guardrail_df.columns:
            reason_counts = guardrail_df["guardrail_reason"].value_counts()
            guardrail_reason_breakdown = reason_counts.to_dict()

    # Portfolio metrikleri (portfolio_state.csv varsa; yoksa None)
    portfolio_cash = None
    portfolio_invested = None
    portfolio_equity = None
    portfolio_realized_pnl = None
    portfolio_unrealized_pnl = None
    portfolio_positions_count = None
    portfolio_gross_exposure = None
    portfolio_invested_ratio = None
    portfolio_cash_ratio = None
    portfolio_utilization_ratio = None
    portfolio_largest_position_value = None
    portfolio_largest_position_weight = None
    portfolio_average_position_value = None
    if not portfolio_state_df.empty and len(portfolio_state_df) >= 1:
        row = portfolio_state_df.iloc[0]
        if "cash_balance" in portfolio_state_df.columns:
            portfolio_cash = row.get("cash_balance")
        if "invested_capital" in portfolio_state_df.columns:
            portfolio_invested = row.get("invested_capital")
        if "total_equity" in portfolio_state_df.columns:
            portfolio_equity = row.get("total_equity")
        if "realized_pnl" in portfolio_state_df.columns:
            portfolio_realized_pnl = row.get("realized_pnl")
        if "unrealized_pnl" in portfolio_state_df.columns:
            portfolio_unrealized_pnl = row.get("unrealized_pnl")
        if "open_positions_count" in portfolio_state_df.columns:
            portfolio_positions_count = row.get("open_positions_count")
        if "gross_exposure" in portfolio_state_df.columns:
            portfolio_gross_exposure = row.get("gross_exposure")
        if "invested_ratio" in portfolio_state_df.columns:
            portfolio_invested_ratio = row.get("invested_ratio")
        if "cash_ratio" in portfolio_state_df.columns:
            portfolio_cash_ratio = row.get("cash_ratio")
        if "utilization_ratio" in portfolio_state_df.columns:
            portfolio_utilization_ratio = row.get("utilization_ratio")
        if "largest_position_value" in portfolio_state_df.columns:
            portfolio_largest_position_value = row.get("largest_position_value")
        if "largest_position_weight" in portfolio_state_df.columns:
            portfolio_largest_position_weight = row.get("largest_position_weight")
        if "average_position_value" in portfolio_state_df.columns:
            portfolio_average_position_value = row.get("average_position_value")

    # newly_closed_count / newly_opened_count basitçe 0 olarak tutulur; daha ileri versiyonda difflenecek
    summary_row: Dict[str, Any] = {
        "effective_date": effective_date,
        "requested_date": None,
        "total_signals": total_signals,
        "open_positions_before": None,  # şimdilik dolu değil
        "newly_closed_count": 0,
        "newly_opened_count": approved,
        "approved_signal_count": approved,
        "rejected_signal_count": rejected,
        "simulated_orders_count": simulated_orders_count,
        "simulated_fills_count": simulated_fills_count,
        "simulated_failed_count": simulated_failed_count,
        "simulated_partial_fill_count": simulated_partial_fill_count,
        "simulated_liquidity_fail_count": simulated_liquidity_fail_count,
        "simulated_commission_total": simulated_commission_total,
        "simulated_notional_total": simulated_notional_total,
        "open_positions_after": open_positions_after,
        "total_closed_trades": total_closed_trades,
        "notes": "",
        "portfolio_cash": portfolio_cash,
        "portfolio_invested": portfolio_invested,
        "portfolio_equity": portfolio_equity,
        "portfolio_realized_pnl": portfolio_realized_pnl,
        "portfolio_unrealized_pnl": portfolio_unrealized_pnl,
        "portfolio_positions_count": portfolio_positions_count,
        "portfolio_gross_exposure": portfolio_gross_exposure,
        "portfolio_invested_ratio": portfolio_invested_ratio,
        "portfolio_cash_ratio": portfolio_cash_ratio,
        "portfolio_utilization_ratio": portfolio_utilization_ratio,
        "portfolio_largest_position_value": portfolio_largest_position_value,
        "portfolio_largest_position_weight": portfolio_largest_position_weight,
        "portfolio_average_position_value": portfolio_average_position_value,
        "guardrail_allowed_count": guardrail_allowed_count,
        "guardrail_blocked_count": guardrail_blocked_count,
        "guardrail_reason_breakdown": guardrail_reason_breakdown,
        "signals_found": total_signals,
        "signals_selected": None,
        "signals_filtered_by_sector": None,
        "signals_filtered_by_correlation": None,
        "config_hash": None,
        "git_commit": None,
    }
    candidate_df = _read_csv_if_exists(state_dir / "portfolio_candidate_signals.csv")
    if not candidate_df.empty:
        summary_row["signals_selected"] = len(candidate_df)
    elif not risk_df.empty and "decision" in risk_df.columns:
        summary_row["signals_selected"] = int((risk_df["decision"] == "APPROVE").sum())
    return summary_row, sig_df, risk_df, order_df, exec_df


def write_daily_pipeline_outputs(
    state_dir: Path,
    summary_row: Dict[str, Any],
    sig_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    order_df: pd.DataFrame,
    exec_df: pd.DataFrame,
    output_report: Path,
) -> None:
    """Günlük summary CSV ve Markdown rapor üretir."""
    summary_csv = state_dir / "daily_pipeline_summary.csv"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)

    if summary_csv.exists():
        existing = pd.read_csv(summary_csv)
        new_df = pd.concat([existing, pd.DataFrame([summary_row])], ignore_index=True)
    else:
        new_df = pd.DataFrame([summary_row])
    new_df.to_csv(summary_csv, index=False)

    output_report.parent.mkdir(parents=True, exist_ok=True)

    def _v(val: Any, pct: bool = False) -> str:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return "—"
        if pct:
            try:
                return f"{float(val):.2%}"
            except (TypeError, ValueError):
                return str(val)
        try:
            return f"{float(val):.4f}"
        except (TypeError, ValueError):
            return str(val)

    eff_date = summary_row.get("effective_date")
    eval_date = summary_row.get("evaluation_date")

    # Master summary için ek kaynaklar (graceful + freshness kontrolü)
    def _safe_read_json(path: Path) -> Dict[str, Any]:
        if not path.exists() or path.stat().st_size == 0:
            return {}
        try:
            import json  # local import

            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # pragma: no cover - sadece savunmacı
            return {}

    system_status = _safe_read_json(Path("outputs/system_status.json"))
    live_gate = _safe_read_json(Path("outputs/live_gate_report.json"))
    phase_decision = _safe_read_json(Path("outputs/phase_decision_report.json"))
    signal_quality = _safe_read_json(Path("outputs/signal_quality_report.json"))
    benchmark = _safe_read_json(Path("outputs/paper_benchmark_report.json"))

    def _parse_iso_dt(s: Any) -> Optional[datetime]:
        if s is None:
            return None
        try:
            txt = str(s).strip()
            if not txt or txt == "NOT_AVAILABLE":
                return None
            if txt.endswith("Z"):
                txt = txt[:-1] + "+00:00"
            return datetime.fromisoformat(txt)
        except Exception:  # pragma: no cover
            return None

    run_started = _parse_iso_dt(summary_row.get("run_started_at_utc"))
    stale_or_missing: List[str] = []
    if run_started is not None:
        ss_ts = _parse_iso_dt(system_status.get("generated_at_utc")) if system_status else None
        if not system_status:
            stale_or_missing.append("system_status: missing")
        elif ss_ts is None or ss_ts < run_started:
            stale_or_missing.append("system_status: stale")

        sq_ts = _parse_iso_dt(signal_quality.get("timestamp_utc")) if signal_quality else None
        if not signal_quality:
            stale_or_missing.append("signal_quality: missing")
        elif sq_ts is None or sq_ts < run_started:
            stale_or_missing.append("signal_quality: stale")

        pd_ts = _parse_iso_dt(phase_decision.get("generated_at_utc")) if phase_decision else None
        if not phase_decision:
            stale_or_missing.append("phase_decision: missing")
        elif pd_ts is None or pd_ts < run_started:
            stale_or_missing.append("phase_decision: stale")

        bm_ts = _parse_iso_dt(benchmark.get("generated_at_utc")) if benchmark else None
        if not benchmark:
            stale_or_missing.append("benchmark: missing")
        elif bm_ts is None or bm_ts < run_started:
            stale_or_missing.append("benchmark: stale")

        lg_ts = _parse_iso_dt(live_gate.get("generated_at")) if live_gate else None
        if not live_gate:
            stale_or_missing.append("live_gate: missing")
        elif lg_ts is None or lg_ts < run_started:
            stale_or_missing.append("live_gate: stale")

    operating_mode = system_status.get("operating_mode", "NOT_AVAILABLE") if system_status else "NOT_AVAILABLE"
    lg_status = live_gate.get("live_gate_status", "NOT_AVAILABLE") if live_gate else "NOT_AVAILABLE"
    lg_eligible = live_gate.get("eligible_for_small_live", False) if live_gate else False
    lg_next_action = live_gate.get("recommended_next_action", "NOT_AVAILABLE") if live_gate else "NOT_AVAILABLE"
    lg_metrics = live_gate.get("key_metrics") or {}

    phase1_decision = (phase_decision.get("phase1") or {}).get("decision", "NOT_AVAILABLE") if phase_decision else "NOT_AVAILABLE"
    phase3_decision = (phase_decision.get("phase3") or {}).get("decision", "NOT_AVAILABLE") if phase_decision else "NOT_AVAILABLE"
    paper_excess_vs_spy = (phase_decision.get("phase3") or {}).get("paper_excess_vs_spy", "NOT_AVAILABLE") if phase_decision else "NOT_AVAILABLE"

    sig_metrics = (signal_quality.get("metrics") or {}) if signal_quality else {}
    signal_quality_status = sig_metrics.get("quality_status", "NOT_AVAILABLE")

    paper_cumulative_return = benchmark.get("paper_cumulative_return", "NOT_AVAILABLE") if benchmark else "NOT_AVAILABLE"
    paper_excess_vs_spy_benchmark = benchmark.get("paper_excess_vs_spy", "NOT_AVAILABLE") if benchmark else "NOT_AVAILABLE"
    daily_return_correlation = benchmark.get("daily_return_correlation", "NOT_AVAILABLE") if benchmark else "NOT_AVAILABLE"

    lines: list[str] = [
        "# Daily Pipeline Report (Strategy v2)",
        "",
        "## 1. Master Summary",
        "",
        f"- **operating_mode:** {operating_mode}",
        f"- **live_gate_status:** {lg_status}",
        f"- **eligible_for_small_live:** {lg_eligible}",
        f"- **trading_paused:** {bool(summary_row.get('trading_paused', False))}",
        f"- **execution_skipped_due_to_trading_control:** {bool(summary_row.get('execution_skipped_due_to_trading_control', False))}",
        f"- **manual_override_enabled:** {summary_row.get('manual_override_enabled', False)}",
        f"- **manual_override_forced_trading_paused:** {summary_row.get('manual_override_forced_trading_paused', '—')}",
        f"- **phase1_decision:** {phase1_decision}",
        f"- **phase3_decision:** {phase3_decision}",
        f"- **signal_quality_status:** {signal_quality_status}",
        f"- **paper_cumulative_return:** {paper_cumulative_return}",
        f"- **paper_excess_vs_spy:** {paper_excess_vs_spy}",
        f"- **paper_excess_vs_spy_benchmark:** {paper_excess_vs_spy_benchmark}",
        f"- **daily_return_correlation:** {daily_return_correlation}",
        f"- **live_gate_recommended_next_action:** {lg_next_action}",
        f"- **stale_or_missing_inputs:** {', '.join(stale_or_missing) if stale_or_missing else '—'}",
        "",
        "## 2. Context",
        "",
        "- **canonical_strategy_version:** v2",
        f"- **State dir:** {state_dir}",
        f"- **Evaluation date (requested):** {eval_date if eval_date is not None else '—'}",
        f"- **Effective date:** {eff_date if eff_date is not None else '—'}",
        f"- **config_hash:** {summary_row.get('config_hash') or '—'}",
        f"- **git_commit:** {summary_row.get('git_commit') or '—'}",
        "",
        "### Execution Policy",
        "",
        f"- {get_execution_policy_short_description()}",
        "",
        "## 3. Current Market Regime",
        "",
        f"- **Regime (benchmark):** {summary_row.get('current_market_regime') or '—'}",
        "",
        "## 4. Trading Control Status",
        "",
        f"- **trading_paused:** {bool(summary_row.get('trading_paused', False))}",
        f"- **reason_codes:** {summary_row.get('trading_pause_reason_codes') or '—'}",
        f"- **execution_skipped_due_to_trading_control:** {bool(summary_row.get('execution_skipped_due_to_trading_control', False))}",
        f"- **manual_override_enabled:** {summary_row.get('manual_override_enabled', False)}",
        f"- **manual_override_forced_trading_paused:** {summary_row.get('manual_override_forced_trading_paused', '—')}",
        f"- **manual_override_effective:** {summary_row.get('manual_override_effective', False)}",
        "",
        "## 5. Liquidity Filter Summary",
        "",
        "- Evren seviyesinde likidite filtresi (avg_dollar_volume_20d > 20M, close > 5) sinyal üretiminde uygulanır (daily_signal_generator).",
        "",
        "## 5. Signal Generation Summary",
        "",
        f"- **Total signals (signals_found):** {summary_row.get('total_signals', summary_row.get('signals_found', 0))}",
        f"- **Signals selected (portfolio construction):** {summary_row.get('signals_selected', '—')}",
        f"- **Signals filtered by sector cap:** {summary_row.get('signals_filtered_by_sector', '—')}",
        f"- **Signals filtered by correlation:** {summary_row.get('signals_filtered_by_correlation', '—')}",
        "",
    ]

    if not sig_df.empty:
        top_cols = ["ticker", "ranking_score", "breakout_strength", "volume_ratio", "trend_strength"]
        present_cols = [c for c in top_cols if c in sig_df.columns]
        lines.append("### Top signals")
        header = "| " + " | ".join(present_cols) + " |"
        sep = "|" + "|".join(["---"] * len(present_cols)) + "|"
        lines.append("")
        lines.append(header)
        lines.append(sep)
        top = sig_df.sort_values("ranking_score", ascending=False).head(5)
        for _, r in top.iterrows():
            cells = []
            for c in present_cols:
                val = r[c]
                cells.append(_v(val))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    else:
        lines.append("- Bugün için geçerli sinyal yok.")
        lines.append("")

    lines.extend(
        [
            "## 6. Paper Trading State Update",
            "",
            f"- **Open positions before:** {summary_row.get('open_positions_before', '—')}",
            f"- **Positions closed today:** {summary_row.get('newly_closed_count', 0)}",
            f"- **Positions opened today:** {summary_row.get('newly_opened_count', 0)}",
            f"- **Open positions after update:** {summary_row.get('open_positions_after', 0)}",
            f"- **Total closed trades:** {summary_row.get('total_closed_trades', 0)}",
            "",
        ]
    )

    lines.append("## 7. Risk Evaluation Summary")
    lines.append("")
    if risk_df.empty:
        lines.append("- Bugün için risk kararı üretilmedi (sinyal yok veya state eksik).")
    else:
        lines.append(
            f"- **Approved signals:** {summary_row.get('approved_signal_count', 0)}, "
            f"**Rejected signals:** {summary_row.get('rejected_signal_count', 0)}"
        )
        header = "| ticker | ranking_score | decision | reason |"
        sep = "|---|---|---|---|"
        lines.append("")
        lines.append(header)
        lines.append(sep)
        for _, r in risk_df.iterrows():
            lines.append(
                f"| {r['ticker']} | {_v(r['ranking_score'])} | {r['decision']} | {r['reason']} |"
            )
        # Reason breakdown
        lines.append("")
        lines.append("### Rejection reasons breakdown")
        reason_counts = risk_df["reason"].value_counts()
        for reason, cnt in reason_counts.items():
            lines.append(f"- **{reason}**: {int(cnt)}")
    lines.append("")

    lines.append("## 7. Portfolio Guardrail Summary")
    lines.append("")
    _ga = summary_row.get("guardrail_allowed_count", 0)
    _gb = summary_row.get("guardrail_blocked_count", 0)
    lines.append(f"- **Değerlendirilen (risk onaylı aday):** {_ga + _gb}, **ALLOW:** {_ga}, **BLOCK:** {_gb}")
    breakdown = summary_row.get("guardrail_reason_breakdown")
    if breakdown and isinstance(breakdown, dict):
        lines.append("")
        lines.append("### Blok sebep dağılımı")
        for reason, cnt in breakdown.items():
            lines.append(f"- **{reason}**: {int(cnt)}")
    lines.append("")
    guardrail_df_report = _read_csv_if_exists(state_dir / "portfolio_guardrail_checks.csv")
    if not guardrail_df_report.empty and "ticker" in guardrail_df_report.columns and "guardrail_decision" in guardrail_df_report.columns:
        lines.append("### Guardrail kararları (ilk birkaç)")
        header = "| ticker | guardrail_decision | guardrail_reason | projected_allocation | projected_utilization_ratio |"
        sep = "|---|---|---|---|---|"
        lines.append("")
        lines.append(header)
        lines.append(sep)
        for _, r in guardrail_df_report.head(10).iterrows():
            alloc = r.get("projected_allocation", "")
            util = r.get("projected_utilization_ratio", "")
            lines.append(
                f"| {r.get('ticker')} | {r.get('guardrail_decision', '')} | {r.get('guardrail_reason', '')} | "
                f"{_v(alloc)} | {_v(util, pct=True)} |"
            )
    lines.append("")

    lines.append("## 8. Execution Simulation Summary")
    lines.append("")
    lines.append(
        f"- **Simulated orders:** {summary_row.get('simulated_orders_count', 0)}, "
        f"**FILLED:** {summary_row.get('simulated_fills_count', 0)}, "
        f"**PARTIAL_FILL:** {summary_row.get('simulated_partial_fill_count', 0)}, "
        f"**FAILED/SKIPPED:** {summary_row.get('simulated_failed_count', 0)}"
    )
    lines.append(f"- **FAILED_LIQUIDITY:** {summary_row.get('simulated_liquidity_fail_count', 0)}")
    lines.append(f"- **Total notional (filled):** {_v(summary_row.get('simulated_notional_total'))}")
    lines.append(f"- **Total commission (filled):** {_v(summary_row.get('simulated_commission_total'))}")
    lines.append("")
    if exec_df.empty:
        lines.append("- Bugün için execution kaydı yok.")
    else:
        header = "| ticker | signal_date | intended_execution_date | actual_execution_date | execution_status | fill_price | execution_price_source |"
        sep = "|---|---|---|---|---|---|---|"
        lines.append(header)
        lines.append(sep)
        sample = exec_df.head(10)
        for _, r in sample.iterrows():
            lines.append(
                f"| {r.get('ticker')} | {_v(r.get('signal_date'))} | {_v(r.get('intended_execution_date'))} | "
                f"{_v(r.get('actual_execution_date'))} | {r.get('execution_status', '')} | {_v(r.get('fill_price'))} | "
                f"{r.get('execution_price_source', '')} |"
            )
    lines.append("")

    lines.append("## 9. Portfolio Summary")
    lines.append("")
    def _num(x: Any) -> str:
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return "—"
        try:
            f = float(x)
            if f == int(f):
                return str(int(f))
            return f"{f:.2f}"
        except (TypeError, ValueError):
            return str(x)
    _cash = summary_row.get("portfolio_cash")
    _inv = summary_row.get("portfolio_invested")
    _eq = summary_row.get("portfolio_equity")
    _rpnl = summary_row.get("portfolio_realized_pnl")
    _upnl = summary_row.get("portfolio_unrealized_pnl")
    _npos = summary_row.get("portfolio_positions_count")
    lines.append(f"Cash: {_num(_cash)}")
    lines.append(f"Invested: {_num(_inv)}")
    lines.append(f"Equity: {_num(_eq)}")
    lines.append(f"Realized PnL: {_num(_rpnl)}")
    lines.append(f"Unrealized PnL: {_num(_upnl)}")
    lines.append(f"Open Positions: {_num(_npos)}")
    _gross = summary_row.get("portfolio_gross_exposure")
    _inv_ratio = summary_row.get("portfolio_invested_ratio")
    _cash_ratio = summary_row.get("portfolio_cash_ratio")
    _util = summary_row.get("portfolio_utilization_ratio")
    _largest_val = summary_row.get("portfolio_largest_position_value")
    _largest_w = summary_row.get("portfolio_largest_position_weight")
    lines.append(f"Gross Exposure: {_num(_gross)}")
    lines.append(f"Invested Ratio: {_num(_inv_ratio)}")
    lines.append(f"Cash Ratio: {_num(_cash_ratio)}")
    lines.append(f"Utilization Ratio: {_num(_util)}")
    lines.append(f"Largest Position Value: {_num(_largest_val)}")
    lines.append(f"Largest Position Weight: {_num(_largest_w)}")
    lines.append("")

    lines.append("## 10. Daily Operational Summary")
    lines.append("")
    lines.append(
        f"- Sinyal sayısı: {summary_row.get('total_signals', 0)}, "
        f"onaylanan: {summary_row.get('approved_signal_count', 0)}, "
        f"reddedilen: {summary_row.get('rejected_signal_count', 0)}."
    )
    lines.append(
        f"- Gün sonu açık pozisyon sayısı: {summary_row.get('open_positions_after', 0)}, "
        f"toplam kapanan trade sayısı: {summary_row.get('total_closed_trades', 0)}."
    )
    lines.append("")

    lines.append("## 11. Key File References")
    lines.append("")
    lines.append(f"- `latest_signals.csv` → {state_dir / 'latest_signals.csv'}")
    lines.append(f"- `latest_actions.csv` → {state_dir / 'latest_actions.csv'}")
    lines.append(f"- `latest_risk_checks.csv` → {state_dir / 'latest_risk_checks.csv'}")
    lines.append(f"- `portfolio_guardrail_checks.csv` → {state_dir / 'portfolio_guardrail_checks.csv'}")
    lines.append(f"- `order_log.csv` → {state_dir / 'order_log.csv'}")
    lines.append(f"- `execution_log.csv` → {state_dir / 'execution_log.csv'}")
    lines.append(f"- `open_positions.csv` → {state_dir / 'open_positions.csv'}")
    lines.append(f"- `trade_history.csv` → {state_dir / 'trade_history.csv'}")
    lines.append(f"- `daily_portfolio_snapshot.csv` → {state_dir / 'daily_portfolio_snapshot.csv'}")
    lines.append(f"- `portfolio_state.csv` → {state_dir / 'portfolio_state.csv'}")
    lines.append(f"- `daily_equity_curve.csv` → {state_dir / 'daily_equity_curve.csv'}")
    lines.append(f"- `position_pnl_snapshot.csv` → {state_dir / 'position_pnl_snapshot.csv'}")
    lines.append("")

    with output_report.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Canonical Strategy v2 için günlük pipeline orchestrator.",
    )
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument(
        "--as-of-date",
        type=str,
        default=None,
        help="Pipeline değerlendirme tarihi (YYYY-MM-DD). Boşsa veri setindeki son işlem günü kullanılır.",
    )
    parser.add_argument("--state-dir", type=str, default="outputs/paper_trading")
    parser.add_argument(
        "--output-report",
        type=str,
        default="outputs/paper_trading/state/reports/daily_pipeline_report.md",
    )
    parser.add_argument("--reset-state", action="store_true")
    # Strateji parametreleri opsiyonel olarak burada da eklenebilir; şimdilik canonical defaults kullanılıyor.
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    if pd is None:
        logger.error("daily_pipeline_runner başlatılamadı: pandas paketi yüklü değil. Aktif interpreter: %s", sys.executable)
        print("daily_pipeline_runner çalışmadı: pandas paketi yüklü değil.")
        print(f"Aktif Python: {sys.executable}")
        print("Lütfen aşağıdaki komutla bağımlılıkları kur:")
        print("  pip install -r requirements.txt")
        sys.exit(1)

    run_started_at = datetime.now(timezone.utc)
    logger.info("Daily pipeline report path (output-report): %s", args.output_report)

    try:
        import yaml  # type: ignore[import]
        from config.paths import BASELINE_CONFIG

        with open(BASELINE_CONFIG, encoding="utf-8") as _yf:
            baseline_yaml: Dict[str, Any] = yaml.safe_load(_yf) or {}
    except Exception:  # noqa: BLE001
        baseline_yaml = {}

    use_unified = False
    execution_skipped_due_to_unified_decision = False

    # State dizini: --state-dir doğrudan state klasörüdür.
    # (Testler ve CLI beklentisi: üretilen CSV'ler bu dizine yazılır.)
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Daily pipeline state_dir: %s", state_dir)
    failed_report_steps: list[str] = []

    old_argv = sys.argv[:]

    # 0) Trading control state (soft kill switch) — önceki gün verilerine göre
    tc_state = compute_trading_control_state(
        state_dir=state_dir,
        research_results_dir=Path("outputs/research_results"),
    )
    write_trading_control_state(tc_state)

    # 1) Sinyal üretimi: strategies.yaml varsa çoklu strateji; yoksa tek strateji (mevcut davranış)
    strategies_cfg = load_strategies_config()
    strategies = strategies_cfg.get("strategies") if isinstance(strategies_cfg, dict) else None
    if strategies and len(strategies) >= 1:
        run_multi_strategy_signals(
            strategies_path=None,
            as_of_date=args.as_of_date,
            period=args.period,
            output_csv=state_dir / "latest_signals.csv",
            state_dir=state_dir,
            signal_quality_bands_cfg=baseline_yaml.get("signal_quality_bands"),
        )
    else:
        ds_argv = ["daily_signal_generator", "--ticker-file", args.ticker_file, "--period", args.period]
        if args.as_of_date:
            ds_argv += ["--as-of-date", args.as_of_date]
        ds_argv += ["--output-csv", str(state_dir / "latest_signals.csv")]
        sys.argv = ds_argv
        run_daily_signals()

    # 2) Paper trading tracker
    pt_argv = ["paper_trading_tracker"]
    if args.as_of_date:
        pt_argv += ["--as-of-date", args.as_of_date]
    pt_argv += ["--state-dir", str(state_dir)]
    if args.reset_state:
        pt_argv.append("--reset-state")
    sys.argv = pt_argv
    run_paper_trading()

    # 3) Risk engine
    rk_argv = ["risk_engine", "--state-dir", str(state_dir)]
    sys.argv = rk_argv
    run_risk_engine()

    # 3.5) Portfolio construction — risk APPROVE'dan max_positions ve sektör sınırı ile seçim
    run_portfolio_construction_step(state_dir, max_positions=5)

    # 4) Portfolio guardrails (Phase 3.6) — portfolio_candidate_signals veya risk APPROVE adayları
    run_portfolio_guardrails(
        state_dir=state_dir,
        initial_capital=100_000.0,
        max_positions=5,
        sizing_mode="equal_weight",
        fixed_notional=10_000.0,
        max_utilization_ratio=1.0,
        max_single_position_weight=0.25,
        max_gross_exposure_ratio=1.0,
        minimum_cash_ratio=0.0,
    )

    # 5) Execution simulator (risk APPROVE + guardrail ALLOW) — birleşik karar motoru veya trading_control
    from .unified_decision_engine import (
        DEFAULT_UNIFIED_DECISION_PATH,
        DEFAULT_UNIFIED_POSITION_CSV,
        filter_positions_by_unified_decision,
        merge_unified_decision_config,
        make_position_level_decisions,
        make_unified_decision,
        write_edge_policy_diagnostics,
        write_unified_decision_artifact,
        write_unified_position_decisions_csv,
    )
    from .execution_simulator import generate_report, run_execution_simulation, write_outputs

    execution_skipped_due_to_trading_control = False
    execution_skipped_due_to_unified_decision = False
    unified_cfg_merged = merge_unified_decision_config(baseline_yaml.get("unified_decision_engine"))
    use_unified = bool(unified_cfg_merged.get("use_unified_decision_engine", False))
    pos_summary = None

    if use_unified:
        u_result = make_unified_decision(
            state_dir=state_dir,
            baseline_yaml=baseline_yaml,
            unified_cfg=baseline_yaml.get("unified_decision_engine"),
        )
        pos_decisions, pos_summary = make_position_level_decisions(
            u_result,
            state_dir=state_dir,
            baseline_yaml=baseline_yaml,
            unified_cfg=baseline_yaml.get("unified_decision_engine"),
            initial_capital=100_000.0,
            max_positions=5,
            sizing_mode="equal_weight",
            fixed_notional=10_000.0,
        )
        from .execution_simulator import get_approved_signals, load_execution_inputs

        _risk_df, _sig_df, _open_df, _guard_df = load_execution_inputs(state_dir)
        _candidates = get_approved_signals(_risk_df, _open_df, _sig_df, guardrail_df=None)
        filtered_exec = filter_positions_by_unified_decision(pos_decisions, _candidates)
        write_unified_decision_artifact(
            u_result,
            inputs={"state_dir": str(state_dir), "use_unified_decision_engine": True},
            path=DEFAULT_UNIFIED_DECISION_PATH,
            position_decisions=pos_decisions,
            summary=pos_summary,
        )
        write_unified_position_decisions_csv(pos_decisions, path=DEFAULT_UNIFIED_POSITION_CSV)
        try:
            write_edge_policy_diagnostics(reports_dir=Path("reports"), unified_cfg=baseline_yaml.get("unified_decision_engine"))
        except Exception:  # pylint: disable=broad-except
            # Teşhis artefaktı başarısızsa pipeline bozulmamalı.
            logger.debug("edge_policy_diagnostics yazılamadı.", exc_info=True)
        # Global BLOCK olsa bile execution_simulator'dan boş çıktı üretelim.
        # Böylece smoke testleri ve downstream rapor üretimi dosya beklemeye devam eder.
        if u_result.status == "BLOCK":
            execution_skipped_due_to_unified_decision = True
            logger.info("Birleşik karar: BLOCK — execution_simulator boş çıktı üretimi ile devam.")

        report_path_ex = state_dir / "reports" / "execution_simulator_report.md"
        order_log, execution_log, approved_df, metadata = run_execution_simulation(
            state_dir=state_dir,
            ticker_file=Path(args.ticker_file) if args.ticker_file else None,
            period=args.period,
            initial_capital=100_000.0,
            max_positions=5,
            sizing_mode="equal_weight",
            fixed_notional=10_000.0,
            capital_multiplier=1.0,
            approved_override=filtered_exec,
            unified_position_mode=True,
        )
        write_outputs(state_dir, order_log, execution_log)
        generate_report(state_dir, metadata, approved_df, order_log, execution_log, report_path_ex)
    else:
        tc_state = load_trading_control_state()
        if tc_state is not None and tc_state.trading_paused:
            execution_skipped_due_to_trading_control = True
        else:
            report_path_ex = state_dir / "reports" / "execution_simulator_report.md"
            order_log, execution_log, approved_df, metadata = run_execution_simulation(
                state_dir=state_dir,
                ticker_file=Path(args.ticker_file) if args.ticker_file else None,
                period=args.period,
                initial_capital=100_000.0,
                max_positions=5,
                sizing_mode="equal_weight",
                fixed_notional=10_000.0,
                capital_multiplier=1.0,
            )
            write_outputs(state_dir, order_log, execution_log)
            generate_report(state_dir, metadata, approved_df, order_log, execution_log, report_path_ex)

    # 6) Portfolio engine (Phase 3 — sermaye / equity; Phase 3.5 sizing modu)
    inferred_as_of = args.as_of_date or _infer_as_of_date_str(state_dir)
    logger.info("Inferred as_of_date for portfolio_engine: %s", inferred_as_of or "—")
    run_portfolio_engine(
        state_dir=state_dir,
        initial_capital=100_000.0,
        max_positions=5,
        as_of_date=inferred_as_of,
        sizing_mode="equal_weight",
        fixed_notional=10_000.0,
    )

    # 6.1) Outcome engine — execution sonrası standard outcome tablosu (idempotent).
    # Not: Core karar mantığını değiştirmez; yalnızca execution sonrası truth'u normalize eder.
    try:
        from .outcome_engine import (
            build_signal_outcomes,
            write_no_execution_diagnostics,
            summarize_signal_outcomes,
            write_outcome_engine_summary,
            write_signal_outcomes,
        )

        outcomes = build_signal_outcomes(
            state_dir=state_dir,
            reports_dir=Path("reports"),
            unified_position_decisions_path=Path("reports") / "unified_position_decisions.csv",
            source_run_id=run_started_at.isoformat(),
        )
        write_signal_outcomes(state_dir=state_dir, outcomes_df=outcomes)
        out_sum = summarize_signal_outcomes(outcomes)
        write_outcome_engine_summary(summary=out_sum, reports_dir=Path("reports"))
        write_no_execution_diagnostics(outcomes_df=outcomes, reports_dir=Path("reports"))
        logger.info("Outcome engine: signal_outcomes.csv yazıldı (satır=%d).", int(len(outcomes)))
    except Exception:  # pylint: disable=broad-except
        # Outcome katmanı başarısızsa pipeline davranışı bozulmamalı.
        logger.warning(
            "Outcome engine atlandı: %s",
            str(sys.exc_info()[1]),
            exc_info=True,
        )

    # Validation: equity curve kanonik dosya oluşmalı (portfolio_engine bunu yazar)
    equity_path = state_dir / "daily_equity_curve.csv"
    if not equity_path.exists() or equity_path.stat().st_size == 0:
        logger.warning("daily_equity_curve.csv üretilmedi veya boş: %s", equity_path)

    # 6.2) Paper benchmark report — equity curve sonrası (graceful)
    logger.info("Starting step 6.2: paper_benchmark_report")
    try:
        bench = run_paper_benchmark_analysis(paper_equity_path=equity_path)
        write_paper_benchmark_outputs(bench)
        logger.info("Completed step 6.2: paper_benchmark_report (outputs/paper_benchmark_report.json)")
    except Exception:  # pylint: disable=broad-except
        failed_report_steps.append("paper_benchmark_report")
        logger.error(
            "paper_benchmark_report başarısız; outputs/paper_benchmark_report.json stale kalabilir. Hata: %s",
            str(sys.exc_info()[1]),
            exc_info=True,
        )

    # 6.3) Signal quality report — state + benchmark sonrası (graceful)
    logger.info("Starting step 6.3: signal_quality_report")
    try:
        write_signal_quality_report(
            state_dir=state_dir,
            research_results_dir=Path("outputs/research_results"),
        )
        logger.info("Completed step 6.3: signal_quality_report (outputs/signal_quality_report.json)")
    except Exception:  # pylint: disable=broad-except
        failed_report_steps.append("signal_quality_report")
        logger.error(
            "signal_quality_report başarısız; outputs/signal_quality_report.json stale kalabilir. Hata: %s",
            str(sys.exc_info()[1]),
            exc_info=True,
        )

    # 6.4) Phase decision report — research + paper state sonrası (graceful)
    logger.info("Starting step 6.4: phase_decision_report")
    try:
        write_phase_decision_report(
            research_results_dir=Path("outputs/research_results"),
            state_dir=state_dir,
        )
        logger.info("Completed step 6.4: phase_decision_report (outputs/phase_decision_report.json)")
    except Exception:  # pylint: disable=broad-except
        failed_report_steps.append("phase_decision_report")
        logger.error(
            "phase_decision_report başarısız; outputs/phase_decision_report.json stale kalabilir. Hata: %s",
            str(sys.exc_info()[1]),
            exc_info=True,
        )

    # 6.5) Trading control state — yeni raporlar sonrası tazele (graceful)
    logger.info("Starting step 6.5: trading_control_refresh")
    try:
        tc_state_fresh = compute_trading_control_state(
            state_dir=state_dir,
            research_results_dir=Path("outputs/research_results"),
        )
        write_trading_control_state(tc_state_fresh)
        tc_state = tc_state_fresh
        logger.info("Completed step 6.5: trading_control_refresh (outputs/paper_trading/state/trading_control_state.json)")
    except Exception:  # pylint: disable=broad-except
        failed_report_steps.append("trading_control_refresh")
        logger.error(
            "trading_control_refresh başarısız; trading_control_state.json stale kalabilir. Hata: %s",
            str(sys.exc_info()[1]),
            exc_info=True,
        )

    # 6.6) System status — phase + quality + control sonrası (graceful)
    logger.info("Starting step 6.6: system_status")
    try:
        st = compute_system_status()
        write_system_status(st)
        render_system_status_report(st)
        logger.info("Completed step 6.6: system_status (outputs/system_status.json)")
    except Exception:  # pylint: disable=broad-except
        failed_report_steps.append("system_status")
        logger.error(
            "system_status başarısız; outputs/system_status.json stale kalabilir. Hata: %s",
            str(sys.exc_info()[1]),
            exc_info=True,
        )

    # 6.7) Live gate — tüm üst seviye raporlar sonrası (graceful)
    logger.info("Starting step 6.7: live_gate_report")
    try:
        lg_decision = compute_live_gate_decision()
        write_live_gate_report(lg_decision)
        logger.info("Completed step 6.7: live_gate_report (outputs/live_gate_report.json)")
    except Exception:  # pylint: disable=broad-except
        failed_report_steps.append("live_gate_report")
        logger.error(
            "live_gate_report başarısız; outputs/live_gate_report.json stale kalabilir. Hata: %s",
            str(sys.exc_info()[1]),
            exc_info=True,
        )
        lg_decision = None

    # 6.5) Signal feature snapshot (rejim etiketi: market_regime_series.csv varsa eklenir)
    regime_series_path = Path("outputs/research_results/market_regime_series.csv")
    try:
        build_and_write_signal_feature_snapshot(
            state_dir,
            overwrite_latest=True,
            append_history=True,
            write_outcome_links=True,
            regime_series_path=regime_series_path,
        )
    except Exception:  # pylint: disable=broad-except
        pass

    # 7) Daily summary
    summary_row, sig_df, risk_df, order_df, exec_df = build_daily_summary(state_dir)
    summary_row["run_started_at_utc"] = run_started_at.isoformat()
    summary_row["failed_report_steps"] = ",".join(failed_report_steps) if failed_report_steps else ""
    summary_row["evaluation_date"] = args.as_of_date
    summary_row["requested_date"] = args.as_of_date
    summary_row["config_hash"] = generate_config_hash({"state_dir": str(state_dir), "as_of_date": args.as_of_date})
    summary_row["git_commit"] = get_git_commit()
    # Trading control alanları
    tc_state = tc_state or load_trading_control_state()
    summary_row["trading_paused"] = bool(tc_state.trading_paused) if tc_state is not None else False
    summary_row["trading_pause_reason_codes"] = ",".join(tc_state.pause_reason_codes) if tc_state is not None and tc_state.pause_reason_codes else ""
    summary_row["execution_skipped_due_to_trading_control"] = execution_skipped_due_to_trading_control
    summary_row["execution_skipped_due_to_unified_decision"] = execution_skipped_due_to_unified_decision
    summary_row["unified_decision_engine_enabled"] = use_unified
    if use_unified and isinstance(pos_summary, dict):
        summary_row["unified_requested_position_count"] = pos_summary.get("requested_positions")
        summary_row["unified_allowed_position_count"] = pos_summary.get("allowed_positions")
        summary_row["unified_reduced_position_count"] = pos_summary.get("reduced_positions")
        summary_row["unified_rejected_position_count"] = pos_summary.get("rejected_positions")
        summary_row["unified_total_final_capital_after_decision"] = pos_summary.get("total_final_capital")
    # Manual override görünürlüğü
    if tc_state is not None and isinstance(tc_state.manual_override, dict):
        mo = tc_state.manual_override or {}
        summary_row["manual_override_enabled"] = bool(mo.get("enabled", False))
        summary_row["manual_override_forced_trading_paused"] = mo.get("forced_trading_paused", None)
        summary_row["manual_override_effective"] = bool(mo.get("enabled", False))
    else:
        summary_row["manual_override_enabled"] = False
        summary_row["manual_override_forced_trading_paused"] = None
        summary_row["manual_override_effective"] = False
    # System / phase / quality / live gate çıktılarından master alanlar
    def _safe_read_json(path: Path) -> Dict[str, Any]:
        if not path.exists() or path.stat().st_size == 0:
            return {}
        try:
            import json  # local

            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # pragma: no cover
            return {}

    system_status = _safe_read_json(Path("outputs/system_status.json"))
    live_gate = _safe_read_json(Path("outputs/live_gate_report.json"))
    phase_decision = _safe_read_json(Path("outputs/phase_decision_report.json"))
    signal_quality = _safe_read_json(Path("outputs/signal_quality_report.json"))

    if system_status:
        summary_row["operating_mode"] = system_status.get("operating_mode", "NOT_AVAILABLE")
    else:
        summary_row["operating_mode"] = "NOT_AVAILABLE"

    if live_gate:
        summary_row["live_gate_status"] = live_gate.get("live_gate_status", "NOT_AVAILABLE")
        summary_row["eligible_for_small_live"] = bool(live_gate.get("eligible_for_small_live", False))
        summary_row["live_gate_recommended_next_action"] = live_gate.get("recommended_next_action", "NOT_AVAILABLE")
    else:
        summary_row["live_gate_status"] = "NOT_AVAILABLE"
        summary_row["eligible_for_small_live"] = False
        summary_row["live_gate_recommended_next_action"] = "NOT_AVAILABLE"

    if phase_decision:
        phase1 = phase_decision.get("phase1") or {}
        phase3 = phase_decision.get("phase3") or {}
        summary_row["phase1_decision"] = phase1.get("decision", "NOT_AVAILABLE")
        summary_row["phase3_decision"] = phase3.get("decision", "NOT_AVAILABLE")
        summary_row["paper_excess_vs_spy"] = phase3.get("paper_excess_vs_spy", "NOT_AVAILABLE")
    else:
        summary_row["phase1_decision"] = "NOT_AVAILABLE"
        summary_row["phase3_decision"] = "NOT_AVAILABLE"
        summary_row["paper_excess_vs_spy"] = "NOT_AVAILABLE"

    if signal_quality:
        sm = signal_quality.get("metrics") or {}
        summary_row["signal_quality_status"] = sm.get("quality_status", "NOT_AVAILABLE")
    else:
        summary_row["signal_quality_status"] = "NOT_AVAILABLE"

    # Benchmark summary (pipeline sonunda otomatik güncellenir; yoksa NA)
    benchmark = _safe_read_json(Path("outputs/paper_benchmark_report.json"))
    if benchmark:
        summary_row["paper_cumulative_return"] = benchmark.get("paper_cumulative_return", "NOT_AVAILABLE")
        summary_row["paper_excess_vs_spy_benchmark"] = benchmark.get("paper_excess_vs_spy", "NOT_AVAILABLE")
        summary_row["daily_return_correlation"] = benchmark.get("daily_return_correlation", "NOT_AVAILABLE")
    else:
        summary_row["paper_cumulative_return"] = "NOT_AVAILABLE"
        summary_row["paper_excess_vs_spy_benchmark"] = "NOT_AVAILABLE"
        summary_row["daily_return_correlation"] = "NOT_AVAILABLE"

    try:
        from .regime_engine import get_current_regime_from_file
        summary_row["current_market_regime"] = get_current_regime_from_file(regime_series_path, args.as_of_date)
    except Exception:  # pylint: disable=broad-except
        summary_row["current_market_regime"] = None
    write_daily_pipeline_outputs(
        state_dir=state_dir,
        summary_row=summary_row,
        sig_df=sig_df,
        risk_df=risk_df,
        order_df=order_df,
        exec_df=exec_df,
        output_report=Path(args.output_report),
    )

    try:
        from .monitoring_snapshot import try_write_pipeline_monitoring_snapshot

        try_write_pipeline_monitoring_snapshot(state_dir=state_dir, summary_row=summary_row)
    except Exception:  # pylint: disable=broad-except
        logger.warning(
            "Pipeline monitoring snapshot üretilemedi: %s",
            str(sys.exc_info()[1]),
            exc_info=True,
        )

    try:
        register_experiment(
            PIPELINE_MODE_DAILY,
            as_of_date=args.as_of_date,
            state_dir=state_dir,
            ticker_files=[args.ticker_file] if getattr(args, "ticker_file", None) else None,
            config_path=Path("configs/strategies.yaml") if (strategies and len(strategies) >= 1) else None,
            config_paths_to_snapshot=[Path("configs/strategies.yaml")] if (strategies and len(strategies) >= 1) else None,
        )
    except Exception:  # pylint: disable=broad-except
        pass

    # Snapshot (reports/history) - evaluator/analysis raporları varsa sakla
    try:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        snap = _snapshot_reports_artifacts(reports_dir=Path("reports"), timestamp_utc=ts)
        if snap.get("written"):
            logger.info("reports snapshot alindi: %s", snap)
    except Exception:  # pylint: disable=broad-except
        # snapshot üretimi pipeline'ı bozmasın
        pass

    sys.argv = old_argv


if __name__ == "__main__":
    main()

