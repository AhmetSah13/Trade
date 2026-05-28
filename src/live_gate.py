from __future__ import annotations

"""
Live Gate / Small-Live Geçiş Karar Katmanı.

Amaç:
- Phase decision, signal quality, paper trading metrikleri ve system_status çıktısını okuyup
  small live için ELIGIBLE / WATCHLIST_CONTINUE_PAPER / NOT_ELIGIBLE / BLOCKED kararını üretmek.
- Eşik değerleri configs/live_gate_rules.yaml içinden almak; yoksa makul defaultlarla çalışmak.
- Eksik veri durumunda crash etmeden temkinli (conservative) karar vermek.
"""

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


NA = "NOT_AVAILABLE"

DEFAULT_RULES_PATH = Path("configs/live_gate_rules.yaml")
DEFAULT_PHASE_DECISION_PATH = Path("outputs/phase_decision_report.json")
DEFAULT_SIGNAL_QUALITY_PATH = Path("outputs/signal_quality_report.json")
DEFAULT_SYSTEM_STATUS_PATH = Path("outputs/system_status.json")
DEFAULT_DAILY_EQUITY_PATH = Path("outputs/paper_trading/state/daily_equity_curve.csv")
DEFAULT_TRADE_HISTORY_PATH = Path("outputs/paper_trading/state/trade_history.csv")

DEFAULT_REPORT_JSON = Path("outputs/live_gate_report.json")
DEFAULT_REPORT_MD = Path("outputs/live_gate_report.md")


@dataclass
class LiveGateConfig:
    min_paper_days: int = 30
    min_paper_trades: int = 50
    min_paper_excess_vs_spy: float = 0.0
    max_paper_drawdown: float = 0.30
    min_paper_win_rate: float = 0.50
    max_backtest_paper_excess_gap: float = 0.10
    min_signal_quality_status: str = "WATCH"
    block_if_signal_quality_suspend: bool = True
    block_if_trading_paused: bool = True
    block_if_manual_override_active: bool = True
    require_phase1_pass: bool = True
    allow_phase1_watch: bool = False
    block_if_insufficient_paper_sample: bool = False


@dataclass
class LiveGateMetrics:
    # Paper süre / örneklem
    paper_duration_days: Any = NA
    paper_trade_count: Any = NA

    # Paper performans kalitesi
    paper_cumulative_return: Any = NA
    paper_max_drawdown: Any = NA
    paper_win_rate: Any = NA
    paper_excess_vs_spy: Any = NA
    backtest_excess_vs_spy: Any = NA
    backtest_paper_excess_gap: Any = NA

    # Signal quality / sistem durumu
    signal_quality_status: Any = NA
    trading_paused: Any = NA
    manual_override_active: Any = NA
    system_operating_mode: Any = NA

    # Faz / edge doğrulama
    phase1_decision: Any = NA
    loto_risk_flag: Any = NA
    insufficient_sample_detected: Any = NA


@dataclass
class LiveGateDecision:
    live_gate_status: str
    eligible_for_small_live: bool
    blocking_reasons: List[str]
    warning_reasons: List[str]
    key_metrics: LiveGateMetrics
    threshold_summary: Dict[str, Any]
    recommended_next_action: str
    generated_at: str
    missing_inputs: List[str]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore[import]
    except Exception:
        return {}
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_live_gate_config(rules_path: Path = DEFAULT_RULES_PATH) -> LiveGateConfig:
    data = _safe_load_yaml(rules_path)
    cfg = (data or {}).get("live_gate") or {}
    return LiveGateConfig(
        min_paper_days=int(cfg.get("min_paper_days", 30)),
        min_paper_trades=int(cfg.get("min_paper_trades", 50)),
        min_paper_excess_vs_spy=float(cfg.get("min_paper_excess_vs_spy", 0.0)),
        max_paper_drawdown=float(cfg.get("max_paper_drawdown", 0.30)),
        min_paper_win_rate=float(cfg.get("min_paper_win_rate", 0.50)),
        max_backtest_paper_excess_gap=float(cfg.get("max_backtest_paper_excess_gap", 0.10)),
        min_signal_quality_status=str(cfg.get("min_signal_quality_status", "WATCH")),
        block_if_signal_quality_suspend=bool(cfg.get("block_if_signal_quality_suspend", True)),
        block_if_trading_paused=bool(cfg.get("block_if_trading_paused", True)),
        block_if_manual_override_active=bool(cfg.get("block_if_manual_override_active", True)),
        require_phase1_pass=bool(cfg.get("require_phase1_pass", True)),
        allow_phase1_watch=bool(cfg.get("allow_phase1_watch", False)),
        block_if_insufficient_paper_sample=bool(cfg.get("block_if_insufficient_paper_sample", False)),
    )


def _read_json(path: Path) -> Tuple[Dict[str, Any], Optional[str]]:
    if not path.exists() or path.stat().st_size == 0:
        return {}, f"{path.as_posix()} yok veya boş."
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception:
        return {}, f"{path.as_posix()} okunamadı (geçersiz JSON)."


def _read_csv_rows(path: Path) -> Tuple[List[Dict[str, str]], Optional[str]]:
    import csv

    if not path.exists() or path.stat().st_size == 0:
        return [], f"{path.as_posix()} yok veya boş."
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return [dict(r) for r in reader], None
    except Exception:
        return [], f"{path.as_posix()} okunamadı."


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        s = str(x).strip()
        if s == "" or s.upper() == "NAN":
            return None
        return float(s)
    except Exception:
        return None


def _compute_paper_basic_metrics(
    equity_rows: List[Dict[str, str]],
    trade_rows: List[Dict[str, str]],
) -> Tuple[Dict[str, Any], List[str]]:
    metrics: Dict[str, Any] = {}
    missing: List[str] = []

    # Süre (gün sayısı)
    if equity_rows:
        metrics["paper_duration_days"] = len(equity_rows)
    else:
        metrics["paper_duration_days"] = NA
        missing.append("daily_equity_curve.csv yok veya boş (paper_duration_days).")

    # Trade sayısı, win rate
    if trade_rows:
        metrics["paper_trade_count"] = len(trade_rows)
        wins = 0
        total = 0
        for r in trade_rows:
            ret = _safe_float(r.get("realized_return") or r.get("return_pct"))
            if ret is None:
                continue
            total += 1
            if ret > 0:
                wins += 1
        if total > 0:
            metrics["paper_win_rate"] = wins / total
        else:
            metrics["paper_win_rate"] = NA
            missing.append("trade_history.csv içinde geçerli getiri yok (win_rate hesaplanamadı).")
    else:
        metrics["paper_trade_count"] = NA
        metrics["paper_win_rate"] = NA
        missing.append("trade_history.csv yok veya boş (trade_count / win_rate).")

    # Cumulative return + max drawdown equity üzerinden
    if equity_rows and "equity" in equity_rows[0]:
        eq: List[float] = []
        for r in equity_rows:
            v = _safe_float(r.get("equity"))
            if v is None:
                continue
            eq.append(v)
        if len(eq) >= 2:
            start = eq[0]
            end = eq[-1]
            if start and start != 0:
                metrics["paper_cumulative_return"] = end / start - 1.0
            else:
                metrics["paper_cumulative_return"] = NA
            # max drawdown
            run_max = -float("inf")
            dd_min = 0.0
            for v in eq:
                run_max = max(run_max, v)
                if run_max > 0:
                    dd = (v - run_max) / run_max
                    dd_min = min(dd_min, dd)
            metrics["paper_max_drawdown"] = dd_min
        else:
            metrics["paper_cumulative_return"] = NA
            metrics["paper_max_drawdown"] = NA
            missing.append("daily_equity_curve.csv equity serisi metrik için yetersiz.")
    else:
        if not equity_rows:
            missing.append("daily_equity_curve.csv yok veya boş (cumulative_return / drawdown).")
        else:
            missing.append("daily_equity_curve.csv içinde equity kolonu yok.")
        metrics["paper_cumulative_return"] = NA
        metrics["paper_max_drawdown"] = NA

    return metrics, missing


def _extract_phase_and_loto(phase_json: Dict[str, Any]) -> Tuple[Any, Any]:
    if not phase_json:
        return NA, NA
    phase1 = phase_json.get("phase1") or {}
    decision = phase1.get("decision", NA)
    # Basit LOTO risk flag: failure rate yüksek veya worst_excess negatif ise
    loto_fail = phase1.get("loto_failure_rate", NA)
    loto_worst = phase1.get("loto_worst_excess_vs_spy", NA)
    try:
        lf = None if loto_fail == NA else float(loto_fail)
        lw = None if loto_worst == NA else float(loto_worst)
    except Exception:
        lf = lw = None
    loto_flag = False
    if lf is not None and lf > 0.3:
        loto_flag = True
    if lw is not None and lw < -0.05:
        loto_flag = True
    return decision, loto_flag


def _extract_paper_excess_from_phase(phase_json: Dict[str, Any]) -> Tuple[Any, Any, Any]:
    if not phase_json:
        return NA, NA, NA
    phase3 = phase_json.get("phase3") or {}
    paper_excess = phase3.get("paper_excess_vs_spy", NA)
    backtest_excess = phase3.get("backtest_excess_vs_spy", NA)
    gap = phase3.get("excess_diff", NA)
    return paper_excess, backtest_excess, gap


def _extract_signal_quality(quality_json: Dict[str, Any]) -> Tuple[Any, List[str]]:
    if not quality_json:
        return NA, []
    metrics = quality_json.get("metrics") or {}
    status = metrics.get("quality_status", NA)
    reasons = metrics.get("warning_reasons") or []
    if isinstance(reasons, list):
        return status, [str(x) for x in reasons]
    return status, [str(reasons)]


def _extract_system_and_control(system_json: Dict[str, Any]) -> Tuple[Any, Any, Any, Any, List[str]]:
    if not system_json:
        return NA, NA, NA, NA, []
    mode = system_json.get("operating_mode", NA)
    src = system_json.get("source_states") or {}
    control = src.get("trading_control") or {}
    trading_paused = bool(control.get("trading_paused", False))
    mo = control.get("manual_override") or {}
    manual_active = bool(mo.get("enabled", False))
    missing_inputs = system_json.get("missing_inputs") or []
    if isinstance(missing_inputs, list):
        missing = [str(x) for x in missing_inputs]
    else:
        missing = [str(missing_inputs)]
    return mode, trading_paused, manual_active, control, missing


def _quality_status_rank(status: Any) -> int:
    order = ["SUSPEND_REVIEW", "DEGRADED", "WATCH", "OK", "NOT_AVAILABLE"]
    s = str(status)
    if s not in order:
        return len(order)
    return order.index(s)


def decide_live_gate(
    metrics: LiveGateMetrics,
    cfg: LiveGateConfig,
    missing_inputs: List[str],
) -> Tuple[str, bool, List[str], List[str], str]:
    blocking: List[str] = []
    warnings: List[str] = []

    # Eksik kritik inputlar temkinli yorumlanır
    if missing_inputs:
        warnings.append("missing_inputs_var: " + "; ".join(missing_inputs))

    # Faz / edge doğrulama (Phase 1)
    phase1 = metrics.phase1_decision
    if phase1 is NA:
        warnings.append("phase1_decision_not_available")
    else:
        if cfg.require_phase1_pass:
            if str(phase1) != "PASS":
                blocking.append(f"phase1_decision={phase1}, require_phase1_pass=True")
        else:
            if not cfg.allow_phase1_watch and str(phase1) == "WATCH":
                blocking.append("phase1_decision=WATCH ve allow_phase1_watch=False")
    if metrics.loto_risk_flag is True:
        warnings.append("loto_risk_flag_true: edge birkaç ticker'a aşırı bağımlı görünüyor.")

    # Sistem durumu / güvenlik
    if metrics.trading_paused not in (NA, None) and bool(metrics.trading_paused):
        if cfg.block_if_trading_paused:
            blocking.append("trading_paused=True ve block_if_trading_paused=True")
        else:
            warnings.append("trading_paused=True fakat block_if_trading_paused=False (dikkat).")

    if metrics.manual_override_active not in (NA, None) and bool(metrics.manual_override_active):
        if cfg.block_if_manual_override_active:
            blocking.append("manual_override_active=True ve block_if_manual_override_active=True")
        else:
            warnings.append("manual_override_active=True fakat block_if_manual_override_active=False (dikkat).")

    if metrics.system_operating_mode not in (NA, None):
        if str(metrics.system_operating_mode) in ("LIVE_BLOCKED",):
            blocking.append(f"system_operating_mode={metrics.system_operating_mode}")

    # Signal quality
    if metrics.signal_quality_status not in (NA, None):
        s = str(metrics.signal_quality_status)
        if s == "SUSPEND_REVIEW" and cfg.block_if_signal_quality_suspend:
            blocking.append("signal_quality_status=SUSPEND_REVIEW ve block_if_signal_quality_suspend=True")
        # Kalite eşiği: min_signal_quality_status (sıralı karşılaştırma)
        rank_actual = _quality_status_rank(s)
        rank_min = _quality_status_rank(cfg.min_signal_quality_status)
        if rank_actual < rank_min:
            blocking.append(f"signal_quality_status={s} < min_signal_quality_status={cfg.min_signal_quality_status}")

    # Paper süre / örneklem
    try:
        days = None if metrics.paper_duration_days is NA else int(metrics.paper_duration_days)
        trades = None if metrics.paper_trade_count is NA else int(metrics.paper_trade_count)
    except Exception:
        days = trades = None

    insufficient_sample = False
    if days is None or trades is None:
        warnings.append("paper_duration_or_trade_count_not_available")
        insufficient_sample = True
    else:
        if days < cfg.min_paper_days or trades < cfg.min_paper_trades:
            insufficient_sample = True
            if cfg.block_if_insufficient_paper_sample:
                if days < cfg.min_paper_days:
                    blocking.append(f"paper_duration_days={days} < min_paper_days={cfg.min_paper_days}")
                if trades < cfg.min_paper_trades:
                    blocking.append(f"paper_trade_count={trades} < min_paper_trades={cfg.min_paper_trades}")
            else:
                warnings.append(
                    "insufficient_paper_sample: "
                    f"paper_duration_days={days}, paper_trade_count={trades}, "
                    f"min_paper_days={cfg.min_paper_days}, min_paper_trades={cfg.min_paper_trades}"
                )

    metrics.insufficient_sample_detected = insufficient_sample

    # Paper performans kalitesi
    try:
        dd = None if metrics.paper_max_drawdown is NA else float(metrics.paper_max_drawdown)
        ret = None if metrics.paper_cumulative_return is NA else float(metrics.paper_cumulative_return)
        excess = None if metrics.paper_excess_vs_spy is NA else float(metrics.paper_excess_vs_spy)
        wr = None if metrics.paper_win_rate is NA else float(metrics.paper_win_rate)
        gap = None if metrics.backtest_paper_excess_gap is NA else float(metrics.backtest_paper_excess_gap)
    except Exception:
        dd = ret = excess = wr = gap = None

    if dd is not None and dd < -abs(cfg.max_paper_drawdown):
        blocking.append(f"paper_max_drawdown={dd:.4f} < -max_paper_drawdown={cfg.max_paper_drawdown:.4f}")

    if wr is not None and wr < cfg.min_paper_win_rate:
        warnings.append(f"paper_win_rate={wr:.3f} < min_paper_win_rate={cfg.min_paper_win_rate:.3f}")

    if gap is not None and abs(gap) > cfg.max_backtest_paper_excess_gap:
        warnings.append(
            f"backtest_paper_excess_gap={gap:.4f} mutlak değeri "
            f"max_backtest_paper_excess_gap={cfg.max_backtest_paper_excess_gap:.4f} eşiğini aşıyor."
        )

    # Karar sınıfları:
    # - BLOCKED: sert bloklayıcı sebepler (phase1 STOP/FAIL, trading_paused, SUSPEND_REVIEW, süre/örneklem yetersizliği vb.)
    # - NOT_ELIGIBLE: bloklayıcı yok ama çekirdek performans koşulları sağlanmıyor
    # - WATCHLIST_CONTINUE_PAPER: karışık/erken tablo; daha fazla paper öner
    # - ELIGIBLE_FOR_SMALL_LIVE: tüm çekirdek koşullar sağlanıyor, sadece uyarılar olabilir

    status: str
    eligible = False
    recommended: str

    if blocking:
        status = "BLOCKED"
        eligible = False
        recommended = "Small live geçişi BLOKLANDI; blocking_reasons listesini incele ve önce bunları çöz."
    else:
        # Bloklayıcı yoksa, temel nüve: excess, drawdown, süre, trade sayısı, kalite
        core_ok = True
        if days is None or trades is None:
            core_ok = False
        else:
            if days < cfg.min_paper_days or trades < cfg.min_paper_trades:
                core_ok = False
        if excess is None or dd is None:
            core_ok = False
        else:
            if excess < cfg.min_paper_excess_vs_spy or dd < -abs(cfg.max_paper_drawdown):
                core_ok = False

        if core_ok:
            status = "ELIGIBLE_FOR_SMALL_LIVE"
            eligible = True
            recommended = (
                "Small live için metrikler asgari koşulları sağlıyor; yine de signal_quality ve LOTO uyarılarını "
                "yakından izle, pozisyon boyutunu kademeli artır."
            )
        else:
            # Bloklayıcı yok ama nüve yeterli değil
            if excess is not None and excess < 0:
                status = "NOT_ELIGIBLE"
                eligible = False
                recommended = (
                    "Paper excess_vs_spy negatif veya hedef eşikten düşük; stratejiyi kağıt üzerinde iyileştir "
                    "ve yeniden paper dönem çalıştır."
                )
            else:
                status = "WATCHLIST_CONTINUE_PAPER"
                eligible = False
                recommended = (
                    "Bazı temel koşullar henüz tam sağlanmıyor; paper trading'e devam et, metrikleri izle ve "
                    "paper süresi/örneklem büyüdüğünde live gate'i yeniden değerlendir."
                )
    # Basit tutarlılık kontrolü (invariantler)
    if blocking and status != "BLOCKED":
        raise RuntimeError("Live gate status inconsistency: blocking_reasons var ama status != BLOCKED")
    if status == "ELIGIBLE_FOR_SMALL_LIVE" and blocking:
        raise RuntimeError("Live gate status inconsistency: ELIGIBLE_FOR_SMALL_LIVE fakat blocking_reasons dolu")

    return status, eligible, blocking, warnings, recommended


def compute_live_gate_decision(
    rules_path: Path = DEFAULT_RULES_PATH,
    phase_decision_path: Path = DEFAULT_PHASE_DECISION_PATH,
    signal_quality_path: Path = DEFAULT_SIGNAL_QUALITY_PATH,
    system_status_path: Path = DEFAULT_SYSTEM_STATUS_PATH,
    daily_equity_path: Path = DEFAULT_DAILY_EQUITY_PATH,
    trade_history_path: Path = DEFAULT_TRADE_HISTORY_PATH,
) -> LiveGateDecision:
    cfg = load_live_gate_config(rules_path)

    phase_json, err_phase = _read_json(phase_decision_path)
    quality_json, err_qual = _read_json(signal_quality_path)
    system_json, err_sys = _read_json(system_status_path)
    equity_rows, err_eq = _read_csv_rows(daily_equity_path)
    trade_rows, err_tr = _read_csv_rows(trade_history_path)

    missing_inputs: List[str] = []
    for e in (err_phase, err_qual, err_sys, err_eq, err_tr):
        if e:
            missing_inputs.append(e)

    # Paper metrikleri
    basic_metrics, missing_basic = _compute_paper_basic_metrics(equity_rows, trade_rows)
    missing_inputs.extend(missing_basic)

    # Faz / LOTO
    phase1_decision, loto_flag = _extract_phase_and_loto(phase_json)
    paper_excess, backtest_excess, gap = _extract_paper_excess_from_phase(phase_json)

    # Signal quality
    sig_status, sig_reasons = _extract_signal_quality(quality_json)

    # System / trading control
    mode, trading_paused, manual_active, _control, missing_sys = _extract_system_and_control(system_json)
    missing_inputs.extend(missing_sys)

    m = LiveGateMetrics()
    m.paper_duration_days = basic_metrics.get("paper_duration_days", NA)
    m.paper_trade_count = basic_metrics.get("paper_trade_count", NA)
    m.paper_cumulative_return = basic_metrics.get("paper_cumulative_return", NA)
    m.paper_max_drawdown = basic_metrics.get("paper_max_drawdown", NA)
    m.paper_win_rate = basic_metrics.get("paper_win_rate", NA)
    m.paper_excess_vs_spy = paper_excess
    m.backtest_excess_vs_spy = backtest_excess
    m.backtest_paper_excess_gap = gap
    m.signal_quality_status = sig_status
    m.trading_paused = trading_paused
    m.manual_override_active = manual_active
    m.system_operating_mode = mode
    m.phase1_decision = phase1_decision
    m.loto_risk_flag = loto_flag
    m.insufficient_sample_detected = NA

    status, eligible, blocking, warnings, recommended = decide_live_gate(m, cfg, missing_inputs)

    # Signal quality warning reasons da warning listesine ilk 3 madde olarak eklenebilir
    for r in sig_reasons[:3]:
        warnings.append("signal_quality_warning=" + r)

    decision = LiveGateDecision(
        live_gate_status=status,
        eligible_for_small_live=eligible,
        blocking_reasons=blocking,
        warning_reasons=warnings,
        key_metrics=m,
        threshold_summary=asdict(cfg),
        recommended_next_action=recommended,
        generated_at=_now_iso(),
        missing_inputs=missing_inputs,
    )
    return decision


def write_live_gate_report(
    decision: LiveGateDecision,
    out_json: Path = DEFAULT_REPORT_JSON,
    out_md: Path = DEFAULT_REPORT_MD,
) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(asdict(decision), ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_live_gate_report(decision), encoding="utf-8")


def render_live_gate_report(decision: LiveGateDecision) -> str:
    m = decision.key_metrics
    lines: List[str] = []
    lines.append("# Live Gate Report (Small-Live Geçişi)")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append(f"- Live gate status: **{decision.live_gate_status}**")
    lines.append(f"- eligible_for_small_live: **{decision.eligible_for_small_live}**")
    lines.append(f"- generated_at: {decision.generated_at}")
    if decision.missing_inputs:
        lines.append("")
        lines.append("Eksik/veri sorunları:")
        for e in decision.missing_inputs:
            lines.append(f"- {e}")
    lines.append("")

    lines.append("## Key Metrics")
    lines.append(f"- paper_duration_days: {m.paper_duration_days}")
    lines.append(f"- paper_trade_count: {m.paper_trade_count}")
    lines.append(f"- paper_cumulative_return: {m.paper_cumulative_return}")
    lines.append(f"- paper_max_drawdown: {m.paper_max_drawdown}")
    lines.append(f"- paper_win_rate: {m.paper_win_rate}")
    lines.append(f"- paper_excess_vs_spy: {m.paper_excess_vs_spy}")
    lines.append(f"- backtest_excess_vs_spy: {m.backtest_excess_vs_spy}")
    lines.append(f"- backtest_paper_excess_gap: {m.backtest_paper_excess_gap}")
    lines.append(f"- signal_quality_status: {m.signal_quality_status}")
    lines.append(f"- system_operating_mode: {m.system_operating_mode}")
    lines.append(f"- trading_paused: {m.trading_paused}")
    lines.append(f"- manual_override_active: {m.manual_override_active}")
    lines.append(f"- phase1_decision: {m.phase1_decision}")
    lines.append(f"- loto_risk_flag: {m.loto_risk_flag}")
    lines.append(f"- insufficient_sample_detected: {m.insufficient_sample_detected}")
    lines.append("")

    lines.append("## Blocking Reasons")
    if decision.blocking_reasons:
        for r in decision.blocking_reasons:
            lines.append(f"- {r}")
    else:
        lines.append("- (yok)")
    lines.append("")

    lines.append("## Warning Reasons")
    if decision.warning_reasons:
        for r in decision.warning_reasons:
            lines.append(f"- {r}")
    else:
        lines.append("- (yok)")
    lines.append("")

    lines.append("## Thresholds")
    for k, v in decision.threshold_summary.items():
        lines.append(f"- {k}: {v}")
    lines.append("")

    lines.append("## Recommended Next Action")
    lines.append(decision.recommended_next_action)
    lines.append("")

    return "\n".join(lines)


def main() -> int:
    decision = compute_live_gate_decision()
    write_live_gate_report(decision)
    print(f"Live gate status: {decision.live_gate_status}, eligible_for_small_live={decision.eligible_for_small_live}")
    print(f"JSON: {DEFAULT_REPORT_JSON.as_posix()}")
    print(f"Markdown: {DEFAULT_REPORT_MD.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

