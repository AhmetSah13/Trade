from __future__ import annotations

"""
Daily Run Orchestrator (v1).

Amaç:
- Projedeki günlük operasyon adımlarını disiplinli bir sırayla çalıştırmak.
- Her adımın başarısını/başarısızlığını saklamadan raporlamak.
- fail_fast=False iken mümkün olduğunca devam edip net bir özet üretmek.

Not:
- Bu modül, mevcut modülleri yeniden implement etmez; mümkün olduğunca `python -m src.<module>`
  şeklinde çağırır. Böylece pandas gibi bağımlılık eksikleri de rapora yansır ve orchestrator çökmez.
"""

import argparse
import csv
import logging
import os
import json
import subprocess
import sys
import time
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .preflight_check_engine import PreflightConfig, run_preflight_checks
from .order_plan_generator import OrderPlanGenerator
from .order_executor import OrderExecutor
from .fundamental_signals import FundamentalSignalScorer
from .vix_filter import VixRegime, get_vix_reading
from .portfolio_value_reader import get_current_portfolio_value
from .signal_synthesizer import SignalSynthesizer
import yaml
from config.paths import (
    BASELINE_CONFIG,
    DAILY_RUN_OUTPUT,
    MARKET_DATA_ROOT,
    OUTPUTS_ROOT,
    PAPER_TRADING_OUTPUT,
    SCENARIO_RUNS_SUMMARY,
    TICKER_FILE,
)

STATUS_SUCCESS = "SUCCESS"
STATUS_FAILED = "FAILED"
STATUS_SKIPPED = "SKIPPED"

# Kill-switch / fail-safe kontrolleri (v1)
KILL_SWITCH_FILE = "KILL_SWITCH"   # Bu dosya varsa pipeline çalışmaz
PREFLIGHT_HARD_FAIL_STATUSES = {"BROKEN", "FAILED"}

logger = logging.getLogger(__name__)


def _snapshot_reports_artifacts(*, repo_root: Path, timestamp_utc: str) -> Dict[str, Any]:
    """
    reports/ altındaki analitik raporları reports/history/ altına timestamp'li kopyalar.

    Kurallar:
    - trading logic'e dokunmaz
    - dosya yoksa sessiz geçer
    - latest dosyaları korur, overwrite etmez
    - timestamp aynı run içinde tutarlı olmalı (caller verir)
    """
    reports_dir = Path(repo_root) / "reports"
    history_dir = reports_dir / "history"
    try:
        history_dir.mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        return {"history_dir": str(history_dir), "written": [], "skipped": ["history_dir_create_failed"]}

    required = [
        ("execution_outcome_evaluation_dataset.csv", f"execution_outcome_evaluation_dataset_{timestamp_utc}.csv"),
        ("execution_outcome_evaluation_summary.json", f"execution_outcome_evaluation_summary_{timestamp_utc}.json"),
    ]
    optional = [
        ("execution_outcome_analysis_report.json", f"execution_outcome_analysis_report_{timestamp_utc}.json"),
        ("risk_reject_audit_summary.json", f"risk_reject_audit_summary_{timestamp_utc}.json"),
        ("capacity_pressure_analysis.json", f"capacity_pressure_analysis_{timestamp_utc}.json"),
        ("daily_decision_report.json", f"daily_decision_report_{timestamp_utc}.json"),
        ("daily_decision_report.md", f"daily_decision_report_{timestamp_utc}.md"),
    ]

    written: List[str] = []
    skipped: List[str] = []

    for src_name, dst_name in required + optional:
        src = reports_dir / src_name
        try:
            if (not src.exists()) or src.stat().st_size == 0:
                skipped.append(src_name)
                continue
        except OSError:
            skipped.append(src_name)
            continue

        dst = history_dir / dst_name
        if dst.exists():
            skipped.append(f"{dst_name}(exists)")
            continue
        try:
            shutil.copy2(src, dst)
            written.append(dst_name)
        except Exception:  # noqa: BLE001
            skipped.append(f"{src_name}(copy_failed)")

    return {"history_dir": str(history_dir), "written": written, "skipped": skipped}


def _load_baseline() -> dict:
    with open(BASELINE_CONFIG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_cfg = _load_baseline()


@dataclass
class DailyRunConfig:
    # Hangi adımlar çalışsın?
    run_data_update: bool = False
    run_signal_generation: bool = True
    run_order_execution: bool = False
    run_paper_trading: bool = True
    run_monitoring: bool = True
    run_strategy_promotion: bool = False
    run_data_integrity_guard: bool = True

    # Davranış
    fail_fast: bool = False

    # Parametreler
    output_dir: str = str(DAILY_RUN_OUTPUT)
    ticker_file: str = str(TICKER_FILE)
    universe: str = "nasdaq100"
    initial_period: str = "2y"
    execution_date: Optional[str] = None
    order_execution_live: bool = False

    # Signal quality
    use_signal_quality_filter: bool = False
    min_quality_score: float = 0.5

    # Portfolio construction
    use_portfolio_construction: bool = False
    portfolio_construction_mode: str = "equal_weight"  # equal_weight | score_weighted

    # Paper trading state
    paper_state_dir: str = str(PAPER_TRADING_OUTPUT)

    # Strategy promotion inputs
    scenario_summary_csv: str = str(SCENARIO_RUNS_SUMMARY)
    edge_ranking_csv: Optional[str] = None


@dataclass
class StepResult:
    step_name: str
    enabled: bool
    status: str
    started_at_utc: str
    finished_at_utc: str
    elapsed_ms: int
    command: Optional[List[str]] = None
    cwd: Optional[str] = None
    exit_code: Optional[int] = None
    stdout_tail: str = ""
    stderr_tail: str = ""
    error: Optional[str] = None
    outputs: Dict[str, Any] = field(default_factory=dict)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tail_text(s: str, max_chars: int = 4000) -> str:
    s = s or ""
    if len(s) <= max_chars:
        return s
    return s[-max_chars:]


def _run_module(
    module: str,
    args: List[str],
    cwd: Path,
    timeout_sec: int = 60 * 30,
) -> subprocess.CompletedProcess[str]:
    """
    `python -m <module> <args...>` çalıştırır ve stdout/stderr yakalar.
    """
    cmd = [sys.executable, "-m", module] + args
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )


def _step(
    step_name: str,
    enabled: bool,
    fn,
    fail_fast: bool,
) -> StepResult:
    start = _now_utc_iso()
    t0 = time.time()
    if not enabled:
        end = _now_utc_iso()
        return StepResult(
            step_name=step_name,
            enabled=False,
            status=STATUS_SKIPPED,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
        )
    try:
        res: StepResult = fn(start, t0)
        if res.status == STATUS_FAILED and fail_fast:
            raise RuntimeError(f"fail_fast: {step_name} adımı başarısız.")
        return res
    except Exception as exc:  # noqa: BLE001
        end = _now_utc_iso()
        step_res = StepResult(
            step_name=step_name,
            enabled=True,
            status=STATUS_FAILED,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
            error=str(exc),
        )
        if fail_fast:
            raise
        return step_res


def build_daily_run_config(args: Optional[List[str]] = None) -> DailyRunConfig:
    parser = argparse.ArgumentParser(description="Günlük operasyon orkestratörü (v1).")
    parser.add_argument("--run-data-update", action="store_true")
    parser.add_argument("--run-signal-generation", action="store_true")
    parser.add_argument("--run-order-execution", action="store_true")
    parser.add_argument("--run-paper-trading", action="store_true")
    parser.add_argument("--run-monitoring", action="store_true")
    parser.add_argument("--run-strategy-promotion", action="store_true")
    parser.add_argument("--run-data-integrity-guard", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Hafif mod: sinyal + plan + execution (paper/monitoring kapalı).")

    parser.add_argument("--output-dir", type=str, default=str(DAILY_RUN_OUTPUT))
    parser.add_argument("--paper-state-dir", type=str, default=str(PAPER_TRADING_OUTPUT))
    parser.add_argument("--ticker-file", type=str, default=str(TICKER_FILE))
    parser.add_argument("--universe", type=str, default="nasdaq100")
    parser.add_argument("--initial-period", type=str, default="2y")
    parser.add_argument(
        "--execution-date",
        type=str,
        default=None,
        help="Order execution için plan tarihi (YYYY-MM-DD). Varsayılan: bugün (UTC).",
    )
    parser.add_argument(
        "--order-execution-live",
        action="store_true",
        help="Verilirse dry-run kapatılır ve broker'a emir gönderilir. Varsayılan: dry-run.",
    )

    parser.add_argument("--use-signal-quality-filter", action="store_true")
    parser.add_argument("--min-quality-score", type=float, default=0.5)

    parser.add_argument("--use-portfolio-construction", action="store_true")
    parser.add_argument("--portfolio-construction-mode", type=str, default="equal_weight")

    parser.add_argument("--scenario-summary-csv", type=str, default=str(SCENARIO_RUNS_SUMMARY))
    parser.add_argument("--edge-ranking-csv", type=str, default=None)

    ns = parser.parse_args(args=args)

    # Varsayılanlar: data update + signal generation + paper trading + monitoring açık olsun.
    # Kullanıcı bir flag verirse ona göre override edebilmek için:
    # - Eğer hiçbir adım flag'i verilmemişse, default akış: signal + paper + monitoring.
    any_step_flag = any(
        [
            ns.run_data_update,
            ns.run_signal_generation,
            ns.run_order_execution,
            ns.run_paper_trading,
            ns.run_monitoring,
            ns.run_strategy_promotion,
            ns.run_data_integrity_guard,
        ]
    )
    if not any_step_flag:
        run_signal = True
        run_paper = True
        run_monitor = True
        run_update = True
        run_exec = False
        run_promo = False
        run_integrity = True
    else:
        run_update = ns.run_data_update
        run_signal = ns.run_signal_generation
        run_exec = ns.run_order_execution
        run_paper = ns.run_paper_trading
        run_monitor = ns.run_monitoring
        run_promo = ns.run_strategy_promotion
        run_integrity = ns.run_data_integrity_guard

    # Kisa devre: --dry-run verilirse varsayilanlari hafif akisa al.
    if ns.dry_run:
        run_update = False
        run_signal = True
        run_exec = True
        run_paper = False
        run_monitor = False
        run_promo = False
        run_integrity = False

    return DailyRunConfig(
        run_data_update=run_update,
        run_signal_generation=run_signal,
        run_order_execution=run_exec,
        run_paper_trading=run_paper,
        run_monitoring=run_monitor,
        run_strategy_promotion=run_promo,
        run_data_integrity_guard=run_integrity,
        fail_fast=ns.fail_fast,
        output_dir=ns.output_dir,
        paper_state_dir=ns.paper_state_dir,
        ticker_file=ns.ticker_file,
        universe=ns.universe,
        initial_period=ns.initial_period,
        execution_date=ns.execution_date,
        order_execution_live=bool(ns.order_execution_live),
        use_signal_quality_filter=ns.use_signal_quality_filter,
        min_quality_score=float(ns.min_quality_score),
        use_portfolio_construction=ns.use_portfolio_construction,
        portfolio_construction_mode=ns.portfolio_construction_mode,
        scenario_summary_csv=ns.scenario_summary_csv,
        edge_ranking_csv=ns.edge_ranking_csv,
    )


def generate_daily_run_summary(
    cfg: DailyRunConfig,
    steps: List[StepResult],
) -> Dict[str, Any]:
    overall_status = STATUS_SUCCESS
    if any(s.status == STATUS_FAILED for s in steps if s.enabled):
        overall_status = STATUS_FAILED

    summary = {
        "run_timestamp_utc": _now_utc_iso(),
        "overall_status": overall_status,
        "config": asdict(cfg),
        "steps": [asdict(s) for s in steps],
    }
    return summary


def _write_outputs(
    out_dir: Path,
    summary: Dict[str, Any],
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "daily_run_summary.md"
    json_path = out_dir / "daily_run_summary.json"
    hist_path = out_dir / "run_history.csv"

    # JSON
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown
    lines: List[str] = []
    lines.append("# Daily Run Summary (v1)")
    lines.append("")
    lines.append(f"- **timestamp_utc:** {summary.get('run_timestamp_utc')}")
    lines.append(f"- **overall_status:** {summary.get('overall_status')}")
    lines.append("")

    lines.append("## 1. Enabled steps")
    lines.append("")
    cfg = summary.get("config", {}) or {}
    enabled = []
    for k in [
        "run_data_update",
        "run_signal_generation",
        "run_paper_trading",
        "run_monitoring",
        "run_strategy_promotion",
    ]:
        if cfg.get(k):
            enabled.append(k)
    lines.append("- " + (", ".join(enabled) if enabled else "—"))
    lines.append("")

    lines.append("## 2. Step results")
    lines.append("")
    lines.append("| step | status | elapsed_ms | exit_code | error |")
    lines.append("|---|---|---:|---:|---|")
    for s in summary.get("steps", []):
        lines.append(
            "| {step} | {status} | {ms} | {code} | {err} |".format(
                step=s.get("step_name"),
                status=s.get("status"),
                ms=int(s.get("elapsed_ms") or 0),
                code=s.get("exit_code") if s.get("exit_code") is not None else "—",
                err=(str(s.get("error"))[:120] if s.get("error") else "—"),
            )
        )
    lines.append("")

    lines.append("## 3. Failures / warnings (tails)")
    lines.append("")
    any_tail = False
    for s in summary.get("steps", []):
        if s.get("status") != STATUS_FAILED:
            continue
        any_tail = True
        lines.append(f"### {s.get('step_name')}")
        if s.get("stderr_tail"):
            lines.append("")
            lines.append("**stderr_tail:**")
            lines.append("")
            lines.append("```")
            lines.append(str(s.get("stderr_tail")))
            lines.append("```")
        if s.get("stdout_tail"):
            lines.append("")
            lines.append("**stdout_tail:**")
            lines.append("")
            lines.append("```")
            lines.append(str(s.get("stdout_tail")))
            lines.append("```")
        if s.get("error"):
            lines.append("")
            lines.append(f"- error: {s.get('error')}")
        lines.append("")
    if not any_tail:
        lines.append("- Hata yok.")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")

    # History CSV (append)
    fieldnames = [
        "timestamp_utc",
        "overall_status",
        "run_data_update",
        "run_signal_generation",
        "run_paper_trading",
        "run_monitoring",
        "run_strategy_promotion",
    ]
    row = {
        "timestamp_utc": summary.get("run_timestamp_utc"),
        "overall_status": summary.get("overall_status"),
        "run_data_update": bool(cfg.get("run_data_update")),
        "run_signal_generation": bool(cfg.get("run_signal_generation")),
        "run_paper_trading": bool(cfg.get("run_paper_trading")),
        "run_monitoring": bool(cfg.get("run_monitoring")),
        "run_strategy_promotion": bool(cfg.get("run_strategy_promotion")),
    }
    write_header = not hist_path.exists() or hist_path.stat().st_size == 0
    with hist_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)

    return {"md": str(md_path), "json": str(json_path), "csv": str(hist_path)}


def _evaluator_bundle_metadata(bundle_health: Dict[str, Any]) -> Dict[str, Any]:
    issues = bundle_health.get("issues") or []
    return {
        "evaluator_bundle_status": bundle_health.get("status", "unknown"),
        "evaluator_bundle_should_skip": bool(bundle_health.get("should_skip_evaluator", False)),
        "evaluator_bundle_issue_count": int(len(issues)) if isinstance(issues, list) else 0,
    }


def _attach_evaluator_bundle_metadata(summary: Dict[str, Any], bundle_health: Dict[str, Any]) -> None:
    summary.update(_evaluator_bundle_metadata(bundle_health))


def _attach_daily_decision_report_metadata(
    summary: Dict[str, Any],
    *,
    status: str,
    path_json: Optional[str] = None,
    path_md: Optional[str] = None,
    trading_readiness: Optional[str] = None,
) -> None:
    summary["daily_decision_report"] = {
        "status": status,
        "path_json": path_json,
        "path_md": path_md,
        "trading_readiness": trading_readiness or "UNKNOWN",
    }


def _persist_daily_run_summary_json(out_dir: Path, summary: Dict[str, Any]) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "daily_run_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(json_path)


def run_daily_orchestration(cfg: DailyRunConfig) -> Dict[str, Any]:
    repo_root = Path.cwd()
    out_dir = repo_root / cfg.output_dir
    run_ts_compact = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # Kill-switch kontrolü
    kill_switch_path = repo_root / KILL_SWITCH_FILE
    if kill_switch_path.exists():
        logger.error(
            "KILL_SWITCH dosyası mevcut: %s — pipeline durduruldu. "
            "Devam etmek için bu dosyayı sil.",
            kill_switch_path,
        )
        return {
            "status": "KILLED",
            "reason": "kill_switch_active",
            "kill_switch_path": str(kill_switch_path),
        }

    steps: List[StepResult] = []

    # 0) Preflight
    preflight_cfg = PreflightConfig(
        ticker_file=cfg.ticker_file,
        universe=cfg.universe,
        paper_state_dir=cfg.paper_state_dir,
        output_dir=cfg.output_dir,
        run_signal_generation=cfg.run_signal_generation,
        run_paper_trading=cfg.run_paper_trading,
        run_monitoring=cfg.run_monitoring,
        run_data_update=cfg.run_data_update,
        run_strategy_promotion=cfg.run_strategy_promotion,
        scenario_summary_csv=cfg.scenario_summary_csv,
        edge_ranking_csv=cfg.edge_ranking_csv,
    )
    preflight = run_preflight_checks(preflight_cfg, repo_root=repo_root)
    # preflight çıktıları daily_run klasörüne yazılacak (orchestrator write_outputs ile değil)
    try:
        from .preflight_check_engine import _write_preflight_outputs  # type: ignore

        preflight_paths = _write_preflight_outputs(preflight, out_dir)
    except Exception:  # noqa: BLE001
        preflight_paths = {}

    # Preflight hard-fail kontrolü
    preflight_overall = preflight.get("overall_status", "")
    if preflight_overall in PREFLIGHT_HARD_FAIL_STATUSES:
        logger.error(
            "Preflight hard-fail: overall_status=%s — pipeline durduruldu. "
            "Veri bütünlüğünü kontrol et.",
            preflight_overall,
        )
        # Kill-switch dosyasını otomatik oluştur — manuel müdahale gerektirir
        kill_switch_path = repo_root / KILL_SWITCH_FILE
        kill_switch_path.write_text(
            f"Otomatik oluşturuldu: preflight_status={preflight_overall}\n"
            f"Sil ve sorunu çözdükten sonra yeniden çalıştır.\n",
            encoding="utf-8",
        )
        logger.error(
            "Kill-switch oluşturuldu: %s — bir sonraki çalışmada "
            "pipeline otomatik durur.",
            kill_switch_path,
        )
        return {
            "status": "HARD_FAIL",
            "reason": "preflight_broken",
            "preflight_status": preflight_overall,
        }

    # VIX filtresi — piyasa kriz koruması (signal generation'dan önce)
    vix_started = _now_utc_iso()
    vix_t0 = time.time()
    vix_reading = get_vix_reading(use_cache=True)
    vix_finished = _now_utc_iso()
    vix_step = StepResult(
        step_name="vix_check",
        enabled=True,
        status=STATUS_SUCCESS,
        started_at_utc=vix_started,
        finished_at_utc=vix_finished,
        elapsed_ms=int((time.time() - vix_t0) * 1000),
        outputs={
            "vix": vix_reading.value,
            "regime": vix_reading.regime.value,
            "allow_new_positions": vix_reading.allow_new_positions,
            "position_scale": vix_reading.position_scale,
            "message": vix_reading.message,
        },
    )
    steps: List[StepResult] = [vix_step]

    # KRİZ VIX: pipeline durdurulmaz; PEAD katmanları tier bazlı VIX ile filtrelenir.
    if vix_reading.regime == VixRegime.CRISIS:
        logger.warning(
            "KRİZ VIX rejimi (%.2f) — günlük akış devam eder; PEAD sinyalleri tier VIX kurallarına göre seçilir.",
            vix_reading.value,
        )

    def do_data_update(start: str, t0: float) -> StepResult:
        # Daily updater: universe/ticker-file + initial-period
        args = [
            "--ticker-file",
            cfg.ticker_file,
            "--universe",
            cfg.universe,
            "--initial-period",
            cfg.initial_period,
        ]
        proc = _run_module("src.data_pipeline.daily_data_updater", args, cwd=repo_root, timeout_sec=60 * 60)
        end = _now_utc_iso()
        return StepResult(
            step_name="data_update",
            enabled=True,
            status=STATUS_SUCCESS if proc.returncode == 0 else STATUS_FAILED,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
            command=[sys.executable, "-m", "src.data_pipeline.daily_data_updater"] + args,
            cwd=str(repo_root),
            exit_code=proc.returncode,
            stdout_tail=_tail_text(proc.stdout),
            stderr_tail=_tail_text(proc.stderr),
        )

    def do_signal_generation(start: str, t0: float) -> StepResult:
        args = [
            "--ticker-file",
            cfg.ticker_file,
        ]
        if cfg.use_signal_quality_filter:
            args += ["--use-signal-quality-filter", "--min-quality-score", str(cfg.min_quality_score)]
        if cfg.use_portfolio_construction:
            args += [
                "--use-portfolio-construction",
                "--portfolio-construction-mode",
                cfg.portfolio_construction_mode,
            ]
        proc = _run_module("src.daily_signal_generator", args, cwd=repo_root, timeout_sec=60 * 30)
        end = _now_utc_iso()
        synced_latest_signals = False
        sync_error = None
        synced_signals_today = False
        signals_today_sync_reason: Optional[str] = None
        signals_today_sync_error: Optional[str] = None
        # Orchestrator akışında evaluator state_dir/latest_signals.csv okuduğu için
        # güncel sinyali bu path'e senkronla (minimum risk, backward-compatible).
        if proc.returncode == 0:
            try:
                src_csv = OUTPUTS_ROOT / "daily_signals.csv"
                dst_csv = Path(cfg.paper_state_dir) / "latest_signals.csv"
                dst_csv.parent.mkdir(parents=True, exist_ok=True)
                if src_csv.exists() and src_csv.stat().st_size > 0:
                    shutil.copy2(src_csv, dst_csv)
                    synced_latest_signals = True
                else:
                    sync_error = f"daily_signals_missing_or_empty:{src_csv}"
            except Exception as exc:  # noqa: BLE001
                sync_error = str(exc)
            # Paper trading monitor, normal akışta signals_today.csv dosyasını okur.
            # Paper pipeline atlanmış olsa bile, sinyal güncelliğini korumak için
            # aynı daily_signals kaynağından signals_today.csv'yi hizalamaya çalış.
            try:
                src_signals = OUTPUTS_ROOT / "daily_signals.csv"
                signals_today_csv = Path(cfg.paper_state_dir) / "signals_today.csv"
                signals_today_csv.parent.mkdir(parents=True, exist_ok=True)
                if src_signals.exists() and src_signals.stat().st_size > 0:
                    import pandas as _pd  # noqa: PLC0415

                    def _infer_signal_date_local(p: Path):
                        if not p.exists() or p.stat().st_size == 0:
                            return None
                        try:
                            _df = _pd.read_csv(p)
                        except Exception:  # noqa: BLE001
                            return None
                        if _df.empty:
                            return None
                        for _col in ("signal_date", "date"):
                            if _col in _df.columns:
                                _non_null = _df[_col].dropna()
                                if _non_null.empty:
                                    continue
                                _parsed = _pd.to_datetime(str(_non_null.iloc[0]), errors="coerce")
                                if _parsed is not _pd.NaT and _parsed is not None:
                                    return _parsed.date()
                        return None

                    src_date = _infer_signal_date_local(src_signals)
                    dst_date = _infer_signal_date_local(signals_today_csv)
                    needs_copy = False
                    if (not signals_today_csv.exists()) or signals_today_csv.stat().st_size == 0:
                        needs_copy = True
                        signals_today_sync_reason = "signals_today_missing_or_empty"
                    elif src_date is None:
                        # Kaynak tarihini okuyamıyorsak ama dosya doluysa,
                        # minimum sürpriz için yine de senkronla.
                        needs_copy = True
                        signals_today_sync_reason = "src_signal_date_unknown_but_non_empty"
                    elif dst_date is None or dst_date != src_date:
                        needs_copy = True
                        signals_today_sync_reason = "signals_today_stale_or_mismatched"
                    if needs_copy:
                        shutil.copy2(src_signals, signals_today_csv)
                        synced_signals_today = True
                else:
                    if signals_today_sync_reason is None:
                        signals_today_sync_reason = "daily_signals_missing_or_empty"
            except Exception as exc:  # noqa: BLE001
                signals_today_sync_error = str(exc)
        outputs = {
            "daily_signals_csv": str(OUTPUTS_ROOT / "daily_signals.csv"),
            "daily_signals_json": str(OUTPUTS_ROOT / "daily_signals.json"),
            "daily_report_md": str(OUTPUTS_ROOT / "reports" / "daily_signal_report.md"),
            "state_latest_signals_csv": str(Path(cfg.paper_state_dir) / "latest_signals.csv"),
            "state_latest_signals_synced": synced_latest_signals,
            "state_latest_signals_sync_error": sync_error,
            "state_signals_today_csv": str(Path(cfg.paper_state_dir) / "signals_today.csv"),
            "state_signals_today_synced": synced_signals_today,
            "state_signals_today_sync_reason": signals_today_sync_reason,
            "state_signals_today_sync_error": signals_today_sync_error,
        }
        return StepResult(
            step_name="signal_generation",
            enabled=True,
            status=STATUS_SUCCESS if proc.returncode == 0 else STATUS_FAILED,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
            command=[sys.executable, "-m", "src.daily_signal_generator"] + args,
            cwd=str(repo_root),
            exit_code=proc.returncode,
            stdout_tail=_tail_text(proc.stdout),
            stderr_tail=_tail_text(proc.stderr),
            outputs=outputs,
        )

    def do_risk_checks(start: str, t0: float) -> StepResult:
        signal_step = next((s for s in reversed(steps) if s.step_name == "signal_generation"), None)
        signal_outputs = signal_step.outputs if signal_step is not None and isinstance(signal_step.outputs, dict) else {}
        if (
            signal_step is None
            or signal_step.status != STATUS_SUCCESS
            or not bool(signal_outputs.get("state_latest_signals_synced"))
        ):
            end = _now_utc_iso()
            return StepResult(
                step_name="risk_checks",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={
                    "reason": "latest_signals_not_synced_in_current_run",
                    "state_latest_signals_csv": str(Path(cfg.paper_state_dir) / "latest_signals.csv"),
                },
            )

        state_dir = Path(cfg.paper_state_dir)
        if not state_dir.is_absolute():
            state_dir = repo_root / state_dir
        args = ["--state-dir", str(state_dir)]
        proc = _run_module("src.risk_engine", args, cwd=repo_root, timeout_sec=60 * 10)
        end = _now_utc_iso()
        outputs = {
            "paper_state_dir": str(state_dir),
            "latest_risk_checks_csv": str(state_dir / "latest_risk_checks.csv"),
            "risk_engine_report_md": str(state_dir / "reports" / "risk_engine_report.md"),
        }
        return StepResult(
            step_name="risk_checks",
            enabled=True,
            status=STATUS_SUCCESS if proc.returncode == 0 else STATUS_FAILED,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
            command=[sys.executable, "-m", "src.risk_engine"] + args,
            cwd=str(repo_root),
            exit_code=proc.returncode,
            stdout_tail=_tail_text(proc.stdout),
            stderr_tail=_tail_text(proc.stderr),
            outputs=outputs,
        )

    def do_unified_decision(start: str, t0: float) -> StepResult:
        risk_step = next((s for s in reversed(steps) if s.step_name == "risk_checks"), None)
        if risk_step is None or risk_step.status != STATUS_SUCCESS:
            end = _now_utc_iso()
            return StepResult(
                step_name="unified_decision",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "risk_checks_not_success"},
            )

        from .unified_decision_engine import (
            make_position_level_decisions,
            make_unified_decision,
            merge_unified_decision_config,
            write_unified_decision_artifact,
            write_unified_position_decisions_csv,
        )

        baseline_yaml = dict(_cfg or {})
        unified_cfg = baseline_yaml.get("unified_decision_engine")
        unified_cfg_merged = merge_unified_decision_config(unified_cfg)
        if not bool(unified_cfg_merged.get("use_unified_decision_engine", False)):
            end = _now_utc_iso()
            return StepResult(
                step_name="unified_decision",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "unified_decision_engine_disabled"},
            )

        state_dir = Path(cfg.paper_state_dir)
        if not state_dir.is_absolute():
            state_dir = repo_root / state_dir
        reports_dir = repo_root / "reports"
        max_positions = int((baseline_yaml.get("position") or {}).get("max_positions", 5))
        fixed_notional = float((baseline_yaml.get("execution") or {}).get("fixed_notional", 10_000.0))

        result = make_unified_decision(
            state_dir=state_dir,
            baseline_yaml=baseline_yaml,
            unified_cfg=unified_cfg,
        )
        position_decisions, pos_summary = make_position_level_decisions(
            result,
            state_dir=state_dir,
            baseline_yaml=baseline_yaml,
            unified_cfg=unified_cfg,
            initial_capital=100_000.0,
            max_positions=max_positions,
            sizing_mode="equal_weight",
            fixed_notional=fixed_notional,
        )
        decision_path = write_unified_decision_artifact(
            result,
            inputs={
                "state_dir": str(state_dir),
                "use_unified_decision_engine": True,
                "producer": "daily_run_orchestrator",
            },
            path=reports_dir / "unified_decision.json",
            position_decisions=position_decisions,
            summary=pos_summary,
        )
        positions_path = write_unified_position_decisions_csv(
            position_decisions,
            path=reports_dir / "unified_position_decisions.csv",
        )
        end = _now_utc_iso()
        return StepResult(
            step_name="unified_decision",
            enabled=True,
            status=STATUS_SUCCESS,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
            outputs={
                "unified_decision_json": str(decision_path),
                "unified_position_decisions_csv": str(positions_path),
                "unified_status": result.status,
                "position_decision_count": len(position_decisions),
            },
        )

    def do_execution_simulation(start: str, t0: float) -> StepResult:
        unified_step = next((s for s in reversed(steps) if s.step_name == "unified_decision"), None)
        if unified_step is None or unified_step.status != STATUS_SUCCESS:
            end = _now_utc_iso()
            return StepResult(
                step_name="execution_simulation",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "unified_decision_not_success"},
            )

        import pandas as pd

        from .execution_simulator import (
            generate_report,
            get_approved_signals,
            load_execution_inputs,
            run_execution_simulation,
            write_outputs,
        )
        from .unified_decision_engine import filter_positions_by_unified_decision

        state_dir = Path(cfg.paper_state_dir)
        if not state_dir.is_absolute():
            state_dir = repo_root / state_dir
        reports_dir = repo_root / "reports"
        positions_path = reports_dir / "unified_position_decisions.csv"
        if not positions_path.exists() or positions_path.stat().st_size == 0:
            end = _now_utc_iso()
            return StepResult(
                step_name="execution_simulation",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "unified_position_decisions_missing", "path": str(positions_path)},
            )

        pos_decisions = pd.read_csv(positions_path).to_dict(orient="records")
        risk_df, sig_df, open_df, _guard_df = load_execution_inputs(state_dir)
        candidates = get_approved_signals(risk_df, open_df, sig_df, guardrail_df=None)
        filtered_exec = filter_positions_by_unified_decision(pos_decisions, candidates)

        baseline_yaml = dict(_cfg or {})
        max_positions = int((baseline_yaml.get("position") or {}).get("max_positions", 5))
        fixed_notional = float((baseline_yaml.get("execution") or {}).get("fixed_notional", 10_000.0))
        report_path = state_dir / "reports" / "execution_simulator_report.md"
        order_log, execution_log, approved_df, metadata = run_execution_simulation(
            state_dir=state_dir,
            ticker_file=Path(cfg.ticker_file) if cfg.ticker_file else None,
            initial_capital=100_000.0,
            max_positions=max_positions,
            sizing_mode="equal_weight",
            fixed_notional=fixed_notional,
            capital_multiplier=1.0,
            approved_override=filtered_exec,
            unified_position_mode=True,
        )
        write_outputs(state_dir, order_log, execution_log)
        generate_report(state_dir, metadata, approved_df, order_log, execution_log, report_path)
        end = _now_utc_iso()
        return StepResult(
            step_name="execution_simulation",
            enabled=True,
            status=STATUS_SUCCESS,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
            outputs={
                "order_log_csv": str(state_dir / "order_log.csv"),
                "execution_log_csv": str(state_dir / "execution_log.csv"),
                "execution_report_md": str(report_path),
                "approved_count": int(len(approved_df)),
                "order_count": int(len(order_log)),
                "execution_count": int(len(execution_log)),
            },
        )

    def _infer_signal_date_from_signals_csv(signals_path: Path) -> Optional[datetime.date]:
        """
        outputs/daily_signals.csv içinden signal_date'i tahmin eder.
        - Öncelik: 'signal_date' column'u
        - fallback: 'date' column'u
        """
        if not signals_path.exists() or signals_path.stat().st_size == 0:
            return None

        try:
            import pandas as pd  # local import: sadece bu step'te lazim
        except Exception:  # noqa: BLE001
            return None

        try:
            df = pd.read_csv(signals_path)
        except Exception:  # noqa: BLE001
            return None

        if df.empty:
            return None

        for date_col in ("signal_date", "date"):
            if date_col in df.columns:
                non_null = df[date_col].dropna()
                if non_null.empty:
                    continue
                parsed = pd.to_datetime(str(non_null.iloc[0]), errors="coerce")
                if parsed is not pd.NaT and parsed is not None:
                    return parsed.date()
        return None

    def do_fundamental_scoring(start: str, t0: float) -> StepResult:
        """
        EDGAR (Form4 + 8-K) → outputs/daily_run/fundamental_scores_YYYYMMDD.json
        üretimi.
        """
        end = _now_utc_iso()
        signals_path = OUTPUTS_ROOT / "daily_signals.csv"

        if not signals_path.exists() or signals_path.stat().st_size == 0:
            return StepResult(
                step_name="fundamental_scoring",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "daily_signals.csv_yok_veya_bos"},
            )

        signal_date = _infer_signal_date_from_signals_csv(signals_path)
        if signal_date is None:
            signal_date = datetime.now(timezone.utc).date()

        out_path = DAILY_RUN_OUTPUT / f"fundamental_scores_{signal_date.strftime('%Y%m%d')}.json"
        if out_path.exists() and out_path.stat().st_size > 0:
            return StepResult(
                step_name="fundamental_scoring",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "fundamental_scores_zaten_var", "out_path": str(out_path)},
            )

        if not os.environ.get("SEC_USER_AGENT"):
            return StepResult(
                step_name="fundamental_scoring",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "SEC_USER_AGENT_yok"},
            )

        try:
            scorer = FundamentalSignalScorer()
            scores = scorer.score_all(as_of_date=signal_date)
            ticker_count = len(scores) if scores else 0
            status = STATUS_SUCCESS if ticker_count > 0 else STATUS_SKIPPED
            msg = "skor_uretilmedi" if ticker_count == 0 else "skor_uretildi"

            return StepResult(
                step_name="fundamental_scoring",
                enabled=True,
                status=status,
                started_at_utc=start,
                finished_at_utc=_now_utc_iso(),
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"out_path": str(out_path), "signal_date": str(signal_date), "tickers": ticker_count, "message": msg},
            )
        except Exception as exc:  # noqa: BLE001
            return StepResult(
                step_name="fundamental_scoring",
                enabled=True,
                status=STATUS_FAILED,
                started_at_utc=start,
                finished_at_utc=_now_utc_iso(),
                elapsed_ms=int((time.time() - t0) * 1000),
                error=f"fundamental_scoring_hatasi: {exc}",
                outputs={"signal_date": str(signal_date), "out_path": str(out_path)},
            )

    def do_signal_synthesis(start: str, t0: float) -> StepResult:
        """
        Teknik skor (daily_signals.csv) + fundamental skor
        → outputs/daily_run/synthesized_scores_YYYYMMDD.json
        """
        signals_path = OUTPUTS_ROOT / "daily_signals.csv"
        end = _now_utc_iso()

        if not signals_path.exists() or signals_path.stat().st_size == 0:
            return StepResult(
                step_name="signal_synthesis",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "daily_signals.csv_yok_veya_bos"},
            )

        signal_date = _infer_signal_date_from_signals_csv(signals_path)
        if signal_date is None:
            signal_date = datetime.now(timezone.utc).date()

        fundamental_path = DAILY_RUN_OUTPUT / f"fundamental_scores_{signal_date.strftime('%Y%m%d')}.json"
        if not fundamental_path.exists() or fundamental_path.stat().st_size == 0:
            return StepResult(
                step_name="signal_synthesis",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "fundamental_scores_yok", "fundamental_path": str(fundamental_path)},
            )

        out_path = DAILY_RUN_OUTPUT / f"synthesized_scores_{signal_date.strftime('%Y%m%d')}.json"
        if out_path.exists() and out_path.stat().st_size > 0:
            return StepResult(
                step_name="signal_synthesis",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "synthesized_scores_zaten_var", "out_path": str(out_path)},
            )

        try:
            synthesizer = SignalSynthesizer()
            result = synthesizer.synthesize(date=signal_date)
            ticker_count = len(result) if result else 0
            status = STATUS_SUCCESS if ticker_count > 0 else STATUS_SKIPPED
            msg = "sentez_uretildi" if ticker_count > 0 else "sonuc_uretilemedi"

            return StepResult(
                step_name="signal_synthesis",
                enabled=True,
                status=status,
                started_at_utc=start,
                finished_at_utc=_now_utc_iso(),
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"out_path": str(out_path), "signal_date": str(signal_date), "tickers": ticker_count, "message": msg},
            )
        except Exception as exc:  # noqa: BLE001
            return StepResult(
                step_name="signal_synthesis",
                enabled=True,
                status=STATUS_FAILED,
                started_at_utc=start,
                finished_at_utc=_now_utc_iso(),
                elapsed_ms=int((time.time() - t0) * 1000),
                error=f"signal_synthesis_hatasi: {exc}",
                outputs={"signal_date": str(signal_date), "out_path": str(out_path)},
            )

    def do_order_plan_generation(start: str, t0: float) -> StepResult:
        """
        EOD adımı (T kapanış): `outputs/daily_signals.csv` içinden T+1 emir niyetlerini üretir.

        Not:
        - Bu step, orchestrator içinde `paper_trading` adımından ÖNCE çalıştığı için
          `signals_today.csv` yerine `outputs/daily_signals.csv` kullanılır.
        """
        end = _now_utc_iso()
        signals_path = OUTPUTS_ROOT / "daily_signals.csv"

        if not signals_path.exists() or signals_path.stat().st_size == 0:
            return StepResult(
                step_name="order_plan_generation",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "daily_signals.csv_yok_veya_bos"},
            )

        try:
            import pandas as pd
        except Exception as exc:  # noqa: BLE001
            return StepResult(
                step_name="order_plan_generation",
                enabled=True,
                status=STATUS_FAILED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                error=f"pandas_import_edilemedi: {exc}",
            )

        try:
            signals_df = pd.read_csv(signals_path)
        except Exception as exc:  # noqa: BLE001
            return StepResult(
                step_name="order_plan_generation",
                enabled=True,
                status=STATUS_FAILED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                error=f"daily_signals.csv_okunamadi: {exc}",
            )

        if signals_df.empty:
            return StepResult(
                step_name="order_plan_generation",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "daily_signals.csv_bos"},
            )

        # Gerekli kolonları normalize et
        if "ticker" not in signals_df.columns:
            ticker_col = next(
                (c for c in signals_df.columns if c.lower() in ("ticker", "symbol", "stock")),
                None,
            )
            if ticker_col:
                signals_df = signals_df.rename(columns={ticker_col: "ticker"})
            else:
                return StepResult(
                    step_name="order_plan_generation",
                    enabled=True,
                    status=STATUS_FAILED,
                    started_at_utc=start,
                    finished_at_utc=_now_utc_iso(),
                    elapsed_ms=int((time.time() - t0) * 1000),
                    error="daily_signals.csv içinde ticker kolonu bulunamadı",
                )

        if "side" not in signals_df.columns:
            signals_df["side"] = "buy"

        if "score" not in signals_df.columns:
            score_col = next(
                (c for c in signals_df.columns if "score" in c.lower()),
                None,
            )
            if score_col:
                signals_df = signals_df.rename(columns={score_col: "score"})
            else:
                signals_df["score"] = 0.0

        if "risk_tags" not in signals_df.columns:
            signals_df["risk_tags"] = ""

        # signal_date T tarihi (T+1 valid_for tarihi için)
        signal_date = None
        for date_col in ("date", "signal_date"):
            if date_col in signals_df.columns:
                non_null = signals_df[date_col].dropna()
                if not non_null.empty:
                    parsed = pd.to_datetime(str(non_null.iloc[0]), errors="coerce")
                    if parsed is not pd.NaT and parsed is not None:
                        signal_date = parsed.date()
                        break

        if signal_date is None:
            signal_date = datetime.now(timezone.utc).date()

        max_positions = int((_cfg.get("position") or {}).get("max_positions", 5))

        portfolio_value = get_current_portfolio_value(
            tracker_path=Path(cfg.paper_state_dir) / "paper_equity_tracker.csv",
            fallback=100_000.0,
        )

        generator = OrderPlanGenerator()
        intents = generator.generate(
            signals_df=signals_df,
            signal_date=signal_date,
            portfolio_value=portfolio_value,
            max_positions=max_positions,
        )

        # Plan dosyası isim standardı: T+1 (valid_for_date)
        plan_date = (pd.Timestamp(signal_date) + pd.Timedelta(days=1)).date()
        date_str = plan_date.strftime("%Y%m%d")
        json_path = generator.output_dir / f"order_plan_{date_str}.json"
        csv_path = generator.output_dir / f"order_plan_{date_str}.csv"

        status = STATUS_SUCCESS
        error = None
        if not json_path.exists() or not csv_path.exists():
            status = STATUS_FAILED
            error = "order_plan dosyaları kaydedilemedi"

        return StepResult(
            step_name="order_plan_generation",
            enabled=True,
            status=status,
            started_at_utc=start,
            finished_at_utc=_now_utc_iso(),
            elapsed_ms=int((time.time() - t0) * 1000),
            error=error,
            outputs={
                "signals_csv": str(signals_path),
                "signal_date": str(signal_date),
                "plan_date": str(plan_date),
                "order_plan_json": str(json_path),
                "order_plan_csv": str(csv_path),
                "intent_count": len(intents),
                "portfolio_value_used": portfolio_value,
                "max_positions": max_positions,
            },
        )

    def _load_price_map_for_plan(plan_date: datetime.date, tickers: List[str], universe: str) -> Dict[str, float]:
        """
        Store'dan (data/market_data/<universe>/<TICKER>.csv) basit fiyat haritası üretir.
        Öncelik: Open, yoksa Close. Plan tarihine eşit veya en yakın önceki günü kullanır.
        """
        try:
            import pandas as pd
        except Exception:
            return {}

        price_map: Dict[str, float] = {}
        day = pd.Timestamp(plan_date)
        base_dir = MARKET_DATA_ROOT / universe
        for t in tickers:
            try:
                p = base_dir / f"{t}.csv"
                if not p.exists() or p.stat().st_size == 0:
                    continue
                df = pd.read_csv(p)
                if df.empty:
                    continue
                if "Date" in df.columns:
                    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                    df = df.dropna(subset=["Date"]).sort_values("Date")
                    df = df.set_index("Date")
                else:
                    continue
                idx = df.index
                if len(idx) == 0:
                    continue
                if day in idx:
                    row = df.loc[day]
                else:
                    before = idx[idx <= day]
                    if len(before) == 0:
                        continue
                    row = df.loc[before[-1]]
                price = None
                if "Open" in row and row["Open"] == row["Open"]:
                    price = float(row["Open"])
                elif "Close" in row and row["Close"] == row["Close"]:
                    price = float(row["Close"])
                if price and price > 0:
                    price_map[t] = price
            except Exception:
                continue
        return price_map

    def do_order_execution(start: str, t0: float) -> StepResult:
        """
        T+1 açılışında planı okur ve (varsayılan dry-run) yürütür.
        Güvenlik için default: dry-run; live için `--order-execution-live` gerekir.
        """
        try:
            import pandas as pd
        except Exception as exc:  # noqa: BLE001
            end = _now_utc_iso()
            return StepResult(
                step_name="order_execution",
                enabled=True,
                status=STATUS_FAILED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                error=f"pandas_import_edilemedi: {exc}",
            )

        # Plan tarihi (varsayılan: bugün UTC)
        plan_date = None
        if cfg.execution_date:
            parsed = pd.to_datetime(cfg.execution_date, errors="coerce")
            if parsed is not pd.NaT and parsed is not None:
                plan_date = parsed.date()
        if plan_date is None:
            plan_date = datetime.now(timezone.utc).date()

        # Plan dosyasından ticker'ları çek (yoksa step'i skip)
        plan_path = OrderPlanGenerator(output_dir=OUTPUTS_ROOT / "daily_run" / "order_plans").output_dir / (
            f"order_plan_{plan_date.strftime('%Y%m%d')}.json"
        )
        if not plan_path.exists() or plan_path.stat().st_size == 0:
            end = _now_utc_iso()
            return StepResult(
                step_name="order_execution",
                enabled=True,
                status=STATUS_SKIPPED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                outputs={"reason": "order_plan_yok", "plan_path": str(plan_path)},
            )

        try:
            orders = OrderPlanGenerator.load_plan(plan_path)
        except Exception as exc:  # noqa: BLE001
            end = _now_utc_iso()
            return StepResult(
                step_name="order_execution",
                enabled=True,
                status=STATUS_FAILED,
                started_at_utc=start,
                finished_at_utc=end,
                elapsed_ms=int((time.time() - t0) * 1000),
                error=f"order_plan_okunamadi: {exc}",
                outputs={"plan_path": str(plan_path)},
            )

        tickers = [str(o.get("ticker")) for o in orders if o.get("ticker")]
        tickers = sorted({t for t in tickers if t and t.lower() != "no_signal"})
        price_map = _load_price_map_for_plan(plan_date, tickers, cfg.universe)

        portfolio_value = get_current_portfolio_value(
            tracker_path=Path(cfg.paper_state_dir) / "paper_equity_tracker.csv",
            fallback=100_000.0,
        )

        executor = OrderExecutor(dry_run=(not cfg.order_execution_live))
        records = executor.execute_plan(
            plan_date=plan_date,
            portfolio_value=portfolio_value,
            price_map=price_map,
        )
        end = _now_utc_iso()
        filled = sum(1 for r in records if r.status == "filled")
        blocked = sum(1 for r in records if r.status == "blocked")
        dry = sum(1 for r in records if r.status == "dry_run")

        return StepResult(
            step_name="order_execution",
            enabled=True,
            status=STATUS_SUCCESS,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
            outputs={
                "plan_path": str(plan_path),
                "plan_date": str(plan_date),
                "dry_run": (not cfg.order_execution_live),
                "portfolio_value_used": portfolio_value,
                "tickers_in_plan": len(tickers),
                "prices_found": len(price_map),
                "filled": filled,
                "blocked": blocked,
                "dry_run_count": dry,
            },
        )

    def do_data_integrity_guard(start: str, t0: float) -> StepResult:
        # Guard: stdlib, preflight dışında ayrıca rapor üretmek için opsiyonel adım
        args = [
            "--universe",
            cfg.universe,
            "--ticker-file",
            cfg.ticker_file,
            "--output-dir",
            cfg.output_dir,
        ]
        proc = _run_module("src.data_pipeline.data_integrity_guard", args, cwd=repo_root, timeout_sec=60 * 10)
        end = _now_utc_iso()
        outputs = {
            "data_integrity_report_md": str(repo_root / cfg.output_dir / "data_integrity_report.md"),
            "data_integrity_report_json": str(repo_root / cfg.output_dir / "data_integrity_report.json"),
            "data_integrity_summary_csv": str(repo_root / cfg.output_dir / "data_integrity_summary.csv"),
        }
        return StepResult(
            step_name="data_integrity_guard",
            enabled=True,
            status=STATUS_SUCCESS if proc.returncode == 0 else STATUS_FAILED,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
            command=[sys.executable, "-m", "src.data_pipeline.data_integrity_guard"] + args,
            cwd=str(repo_root),
            exit_code=proc.returncode,
            stdout_tail=_tail_text(proc.stdout),
            stderr_tail=_tail_text(proc.stderr),
            outputs=outputs,
        )

    def do_paper_trading(start: str, t0: float) -> StepResult:
        args = ["--ticker-file", cfg.ticker_file]
        proc = _run_module("src.paper_trading_pipeline", args, cwd=repo_root, timeout_sec=60 * 30)
        end = _now_utc_iso()
        outputs = {
            "paper_state_dir": str(repo_root / cfg.paper_state_dir),
            "signals_today_csv": str(repo_root / cfg.paper_state_dir / "signals_today.csv"),
            "portfolio_state_csv": str(repo_root / cfg.paper_state_dir / "portfolio_state.csv"),
            "monitor_report_md": str(repo_root / cfg.paper_state_dir / "daily_monitor_report.md"),
            "monitor_report_json": str(repo_root / cfg.paper_state_dir / "daily_monitor_report.json"),
        }
        return StepResult(
            step_name="paper_trading",
            enabled=True,
            status=STATUS_SUCCESS if proc.returncode == 0 else STATUS_FAILED,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
            command=[sys.executable, "-m", "src.paper_trading_pipeline"] + args,
            cwd=str(repo_root),
            exit_code=proc.returncode,
            stdout_tail=_tail_text(proc.stdout),
            stderr_tail=_tail_text(proc.stderr),
            outputs=outputs,
        )

    def do_monitoring(start: str, t0: float) -> StepResult:
        # Monitoring zaten paper_trading_pipeline içinde otomatik üretiliyor.
        # V1: burada sadece varlığını doğrula ve path'i raporla.
        state_dir = repo_root / cfg.paper_state_dir
        md = state_dir / "daily_monitor_report.md"
        js = state_dir / "daily_monitor_report.json"
        ok = md.exists() and md.stat().st_size > 0 and js.exists() and js.stat().st_size > 0
        end = _now_utc_iso()
        return StepResult(
            step_name="monitoring",
            enabled=True,
            status=STATUS_SUCCESS if ok else STATUS_FAILED,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
            outputs={"monitor_md": str(md), "monitor_json": str(js)},
            error=None if ok else "monitoring_ciktilari_yok_veya_bos",
        )

    def do_strategy_promotion(start: str, t0: float) -> StepResult:
        args = ["--scenario-summary-csv", cfg.scenario_summary_csv, "--top-n", "30"]
        if cfg.edge_ranking_csv:
            args += ["--edge-ranking-csv", cfg.edge_ranking_csv]
        # Paper evidence opsiyonel
        if cfg.paper_state_dir:
            args += ["--paper-state-dir", cfg.paper_state_dir, "--paper-strategy-name", "paper_default"]
        proc = _run_module("src.strategy_promotion_engine", args, cwd=repo_root, timeout_sec=60 * 10)
        end = _now_utc_iso()
        outputs = {
            "promotion_summary_csv": str(OUTPUTS_ROOT / "experiments" / "strategy_promotion_summary.csv"),
            "promotion_report_md": str(OUTPUTS_ROOT / "experiments" / "strategy_promotion_report.md"),
            "promotion_report_json": str(OUTPUTS_ROOT / "experiments" / "strategy_promotion_report.json"),
        }
        return StepResult(
            step_name="strategy_promotion",
            enabled=True,
            status=STATUS_SUCCESS if proc.returncode == 0 else STATUS_FAILED,
            started_at_utc=start,
            finished_at_utc=end,
            elapsed_ms=int((time.time() - t0) * 1000),
            command=[sys.executable, "-m", "src.strategy_promotion_engine"] + args,
            cwd=str(repo_root),
            exit_code=proc.returncode,
            stdout_tail=_tail_text(proc.stdout),
            stderr_tail=_tail_text(proc.stderr),
            outputs=outputs,
        )

    # Sıra: data_update → data_integrity_guard → signal_generation → order_plan_generation → order_execution → paper_trading → monitoring → strategy_promotion
    # Preflight NOT_READY ise:
    # - fail_fast=True → adımları SKIPPED yapıp temizce bitir.
    # - fail_fast=False → devam et ama özet içinde preflight görünür olacak.
    if preflight.get("overall_status") == "NOT_READY" and cfg.fail_fast:
        # Özel durum (minimum risk):
        # Stale data / preflight NOT_READY iken updater'ı çalıştırabilmek gerekir.
        # Bu nedenle data_update adımı, fail_fast olsa bile kullanıcı açtıysa koşar.
        # Diğer trading adımları NOT_READY durumunda skip kalsın.
        steps.append(_step("data_update", cfg.run_data_update, do_data_update, cfg.fail_fast))
        # Updater sonrası hızlı yeniden kontrol için data_integrity_guard kullanıcı açtıysa koşsun.
        steps.append(_step("data_integrity_guard", cfg.run_data_integrity_guard, do_data_integrity_guard, cfg.fail_fast))
        steps.append(_step("signal_generation", False, do_signal_generation, cfg.fail_fast))
        steps.append(_step("risk_checks", False, do_risk_checks, cfg.fail_fast))
        steps.append(_step("unified_decision", False, do_unified_decision, cfg.fail_fast))
        steps.append(_step("execution_simulation", False, do_execution_simulation, cfg.fail_fast))
        steps.append(_step("fundamental_scoring", False, do_fundamental_scoring, cfg.fail_fast))
        steps.append(_step("signal_synthesis", False, do_signal_synthesis, cfg.fail_fast))
        steps.append(_step("order_plan_generation", False, do_order_plan_generation, cfg.fail_fast))
        steps.append(_step("order_execution", False, do_order_execution, cfg.fail_fast))
        steps.append(_step("paper_trading", False, do_paper_trading, cfg.fail_fast))
        steps.append(_step("monitoring", False, do_monitoring, cfg.fail_fast))
        steps.append(_step("strategy_promotion", False, do_strategy_promotion, cfg.fail_fast))
    else:
        steps.append(_step("data_update", cfg.run_data_update, do_data_update, cfg.fail_fast))
        steps.append(_step("data_integrity_guard", cfg.run_data_integrity_guard, do_data_integrity_guard, cfg.fail_fast))
        steps.append(_step("signal_generation", cfg.run_signal_generation, do_signal_generation, cfg.fail_fast))
        steps.append(_step("risk_checks", cfg.run_signal_generation, do_risk_checks, cfg.fail_fast))
        steps.append(_step("unified_decision", cfg.run_signal_generation, do_unified_decision, cfg.fail_fast))
        steps.append(_step("execution_simulation", cfg.run_signal_generation, do_execution_simulation, cfg.fail_fast))
        steps.append(_step("fundamental_scoring", cfg.run_signal_generation, do_fundamental_scoring, cfg.fail_fast))
        steps.append(_step("signal_synthesis", cfg.run_signal_generation, do_signal_synthesis, cfg.fail_fast))
        steps.append(_step("order_plan_generation", cfg.run_signal_generation, do_order_plan_generation, cfg.fail_fast))
        steps.append(_step("order_execution", cfg.run_order_execution, do_order_execution, cfg.fail_fast))
        steps.append(_step("paper_trading", cfg.run_paper_trading, do_paper_trading, cfg.fail_fast))
        steps.append(_step("monitoring", cfg.run_monitoring, do_monitoring, cfg.fail_fast))
        steps.append(_step("strategy_promotion", cfg.run_strategy_promotion, do_strategy_promotion, cfg.fail_fast))

    summary = generate_daily_run_summary(cfg, steps)
    summary["preflight"] = preflight
    summary["preflight_output_paths"] = preflight_paths
    paths = _write_outputs(out_dir, summary)
    summary["output_paths"] = paths

    # Outcome refresh alignment:
    # daily_pipeline_runner akışındaki gibi signal_outcome_links + signal_outcomes
    # artefaktlarını evaluator ve decision_report öncesi tazele.
    try:
        from .signal_feature_store import build_and_write_signal_feature_snapshot
        from .outcome_engine import (
            build_signal_outcomes,
            summarize_signal_outcomes,
            write_no_execution_diagnostics,
            write_outcome_engine_summary,
            write_signal_outcomes,
        )

        build_and_write_signal_feature_snapshot(
            repo_root / cfg.paper_state_dir,
            overwrite_latest=True,
            append_history=True,
            write_outcome_links=True,
            regime_series_path=repo_root / "outputs" / "research_results" / "market_regime_series.csv",
        )
        outcomes = build_signal_outcomes(
            state_dir=repo_root / cfg.paper_state_dir,
            reports_dir=repo_root / "reports",
            unified_position_decisions_path=repo_root / "reports" / "unified_position_decisions.csv",
            source_run_id=run_ts_compact,
        )
        outcome_csv = write_signal_outcomes(
            state_dir=repo_root / cfg.paper_state_dir,
            outcomes_df=outcomes,
        )
        outcome_summary = summarize_signal_outcomes(outcomes)
        outcome_summary_path = write_outcome_engine_summary(
            summary=outcome_summary,
            reports_dir=repo_root / "reports",
        )
        no_execution_diag = write_no_execution_diagnostics(
            outcomes_df=outcomes,
            reports_dir=repo_root / "reports",
        )
        summary["outcome_refresh"] = {
            "status": "SUCCESS",
            "signal_outcomes_csv": str(outcome_csv),
            "outcome_engine_summary_json": str(outcome_summary_path),
            "rows": int(len(outcomes)),
            "realized_count": int(outcome_summary.get("realized_count") or 0),
            "pending_count": int(outcome_summary.get("pending_count") or 0),
            "failed_count": int(outcome_summary.get("failed_count") or 0),
            "no_execution_count": int(outcome_summary.get("no_execution_count") or 0),
            "no_execution_rows": int(no_execution_diag.get("no_execution_rows") or 0),
        }
    except Exception as exc:  # noqa: BLE001
        summary["outcome_refresh"] = {
            "status": "FAILED",
            "signal_outcomes_csv": str(repo_root / cfg.paper_state_dir / "signal_outcomes.csv"),
            "outcome_engine_summary_json": str(repo_root / "reports" / "outcome_engine_summary.json"),
            "error": str(exc),
        }

    # Analitik artefaktları mevcut state'ten tazele (trading logic'e dokunmaz).
    # Böylece reports/history snapshot'ları stale tek dosyayı tekrar tekrar kopyalamaz.
    try:
        from .execution_outcome_evaluator import write_execution_outcome_evaluation_artifacts

        eval_csv, eval_json = write_execution_outcome_evaluation_artifacts(
            state_dir=repo_root / cfg.paper_state_dir,
            reports_dir=repo_root / "reports",
        )
        bundle_health_path = repo_root / "reports" / "evaluator_bundle_health.json"
        bundle_health: Dict[str, Any] = {}
        if bundle_health_path.exists() and bundle_health_path.stat().st_size > 0:
            bundle_health = json.loads(bundle_health_path.read_text(encoding="utf-8"))
            _attach_evaluator_bundle_metadata(summary, bundle_health)
        summary["evaluation_artifacts_refreshed"] = {
            "dataset_csv": str(eval_csv),
            "summary_json": str(eval_json),
            "bundle_health_json": str(bundle_health_path),
            "bundle_health_status": bundle_health.get("status", "unknown"),
        }
    except Exception as exc:  # noqa: BLE001
        summary.update(
            {
                "evaluator_bundle_status": "unknown",
                "evaluator_bundle_should_skip": False,
                "evaluator_bundle_issue_count": 0,
            }
        )
        summary["evaluation_artifacts_refreshed"] = {
            "status": "failed",
            "error": str(exc),
        }

    # Daily decision report (audit/decision-support only)
    try:
        from .daily_decision_report import write_daily_decision_report

        rep_json, rep_md, rep_payload = write_daily_decision_report(
            state_dir=repo_root / cfg.paper_state_dir,
            reports_dir=repo_root / "reports",
            daily_run_dir=out_dir,
        )
        tr_status = str((rep_payload.get("trading_readiness") or {}).get("status") or "UNKNOWN")
        _attach_daily_decision_report_metadata(
            summary,
            status="SUCCESS",
            path_json=str(rep_json),
            path_md=str(rep_md),
            trading_readiness=tr_status,
        )
    except Exception as exc:  # noqa: BLE001
        _attach_daily_decision_report_metadata(
            summary,
            status="FAILED",
            path_json=str(repo_root / "reports" / "daily_decision_report.json"),
            path_md=str(repo_root / "reports" / "daily_decision_report.md"),
            trading_readiness="UNKNOWN",
        )
        summary["daily_decision_report_error"] = str(exc)

    # Signal quality report (paper state zinciri için güncel state_dir ile tazele)
    try:
        from .signal_quality_monitor import write_signal_quality_report

        runtime_state_dir = repo_root / cfg.paper_state_dir
        sq_md = repo_root / "outputs" / "signal_quality_report.md"
        sq_json = repo_root / "outputs" / "signal_quality_report.json"
        write_signal_quality_report(
            state_dir=runtime_state_dir,
            research_results_dir=repo_root / "outputs" / "research_results",
            md_path=sq_md,
            json_path=sq_json,
        )
        summary["signal_quality_report"] = {
            "status": "SUCCESS",
            "state_dir": str(runtime_state_dir),
            "output_md": str(sq_md),
            "output_json": str(sq_json),
        }
    except Exception as exc:  # noqa: BLE001
        summary["signal_quality_report"] = {
            "status": "FAILED",
            "state_dir": str(repo_root / cfg.paper_state_dir),
            "output_md": str(repo_root / "outputs" / "signal_quality_report.md"),
            "output_json": str(repo_root / "outputs" / "signal_quality_report.json"),
            "error": str(exc),
        }

    # Analitik rapor snapshot'ları (reports/history) - dosya yoksa sessiz geç
    try:
        snap = _snapshot_reports_artifacts(repo_root=repo_root, timestamp_utc=run_ts_compact)
        summary["reports_snapshot"] = snap
        if snap.get("written"):
            logger.info("reports snapshot alindi: %s", snap)
    except Exception:  # noqa: BLE001
        pass
    try:
        json_path = _persist_daily_run_summary_json(out_dir, summary)
        output_paths = summary.get("output_paths")
        if isinstance(output_paths, dict):
            output_paths["json"] = json_path
    except Exception:  # noqa: BLE001
        pass
    return summary


def main() -> None:
    cfg = build_daily_run_config()
    summary = run_daily_orchestration(cfg)
    # Konsol çıktısı: kısa özet
    print(f"Daily run overall_status: {summary.get('overall_status')}")
    out = summary.get("output_paths", {}) or {}
    if out.get("md"):
        print(f"Run summary (md): {out.get('md')}")
    if out.get("json"):
        print(f"Run summary (json): {out.get('json')}")


if __name__ == "__main__":
    main()

