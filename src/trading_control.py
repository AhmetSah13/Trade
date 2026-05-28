from __future__ import annotations

"""
Trading Control / Soft Kill Switch (ilk versiyon).

Amaç:
- Daily equity, signal quality ve phase decision raporlarına bakarak
  trading_paused durumunu ve nedenlerini belirlemek.
- outputs/paper_trading/state/trading_control_state.json dosyasına kayıt yapmak.

Not:
- Sadece stdlib (json/csv) kullanır; pandas gerektirmez.
"""

import csv
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


NA = "NOT_AVAILABLE"

DEFAULT_STATE_DIR = Path("outputs/paper_trading/state")
DEFAULT_RESEARCH_RESULTS_DIR = Path("outputs/research_results")
DEFAULT_RULES_PATH = Path("configs/trading_control_rules.yaml")
DEFAULT_CONTROL_STATE_PATH = DEFAULT_STATE_DIR / "trading_control_state.json"
DEFAULT_CONTROL_REPORT_MD = Path("outputs/trading_control_report.md")


@dataclass
class TradingControlConfig:
    enable_soft_kill_switch: bool = True
    daily_loss_limit_pct: float = 0.02
    max_recent_drawdown_pct: float = 0.10
    pause_on_signal_quality_suspend: bool = True
    pause_on_signal_quality_degraded: bool = False
    pause_on_phase_stop: bool = True
    pause_on_phase_needs_more_validation: bool = False


@dataclass
class TradingControlState:
    trading_paused: bool
    pause_reason_codes: List[str]
    pause_reason_details: List[str]
    triggered_at: str
    source_signals: Dict[str, Any]
    manual_override: Dict[str, Any]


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


def load_trading_control_config(rules_path: Path = DEFAULT_RULES_PATH) -> TradingControlConfig:
    data = _safe_load_yaml(rules_path)
    cfg = (data or {}).get("trading_control") or {}
    return TradingControlConfig(
        enable_soft_kill_switch=bool(cfg.get("enable_soft_kill_switch", True)),
        daily_loss_limit_pct=float(cfg.get("daily_loss_limit_pct", 0.02)),
        max_recent_drawdown_pct=float(cfg.get("max_recent_drawdown_pct", 0.10)),
        pause_on_signal_quality_suspend=bool(cfg.get("pause_on_signal_quality_suspend", True)),
        pause_on_signal_quality_degraded=bool(cfg.get("pause_on_signal_quality_degraded", False)),
        pause_on_phase_stop=bool(cfg.get("pause_on_phase_stop", True)),
        pause_on_phase_needs_more_validation=bool(cfg.get("pause_on_phase_needs_more_validation", False)),
    )


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return [dict(r) for r in reader]
    except Exception:
        return []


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


def _compute_daily_loss_limit_signal(
    state_dir: Path,
    daily_loss_limit_pct: float,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    """
    daily_equity_curve.csv'den son iki equity değeri ile günlük getiri hesaplar.
    daily_return < -daily_loss_limit_pct ise hard pause sinyali üretir.
    """
    rows = _read_csv_rows(state_dir / "daily_equity_curve.csv")
    info: Dict[str, Any] = {
        "enabled": True,
        "status": NA,
        "daily_return": NA,
        "daily_loss_limit_pct": daily_loss_limit_pct,
    }
    notes: List[str] = []
    if len(rows) < 2:
        info["status"] = NA
        notes.append("daily_equity_curve.csv son 2 satır için yetersiz; daily loss check atlandı.")
        return False, info, notes
    try:
        eq1 = _safe_float(rows[-2].get("equity"))
        eq2 = _safe_float(rows[-1].get("equity"))
        if eq1 is None or eq2 is None or eq1 == 0:
            info["status"] = NA
            notes.append("daily_equity_curve.csv içinde geçerli equity değerleri yok; daily loss check atlandı.")
            return False, info, notes
        daily_ret = eq2 / eq1 - 1.0
        info["daily_return"] = daily_ret
        info["status"] = "OK"
        if daily_ret < -abs(daily_loss_limit_pct):
            notes.append(f"daily_return={daily_ret:.4f} < -daily_loss_limit_pct={daily_loss_limit_pct:.4f}")
            return True, info, notes
        return False, info, notes
    except Exception:
        info["status"] = NA
        notes.append("daily loss limit hesaplanırken hata; check atlandı.")
        return False, info, notes


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _compute_signal_quality_signal(
    state_dir: Path,
    cfg: TradingControlConfig,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    """
    outputs/signal_quality_report.json okur; quality_status'a göre sinyal üretir.
    """
    path = Path("outputs/signal_quality_report.json")
    data = _read_json(path)
    info: Dict[str, Any] = {"enabled": True, "status": NA}
    notes: List[str] = []
    if not data:
        info["status"] = NA
        notes.append("signal_quality_report.json yok veya okunamadı; quality check atlandı.")
        return False, info, notes
    metrics = data.get("metrics") or {}
    status = str(metrics.get("quality_status", NA))
    info["status"] = status
    hard = False
    if status == "SUSPEND_REVIEW" and cfg.pause_on_signal_quality_suspend:
        hard = True
        notes.append("signal_quality_status=SUSPEND_REVIEW ve pause_on_signal_quality_suspend=true")
    elif status == "DEGRADED" and cfg.pause_on_signal_quality_degraded:
        hard = True
        notes.append("signal_quality_status=DEGRADED ve pause_on_signal_quality_degraded=true")
    return hard, info, notes


def _compute_phase_decision_signal(
    research_results_dir: Path,
    cfg: TradingControlConfig,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    """
    outputs/phase_decision_report.json okur; overall_recommendation'a göre sinyal üretir.
    """
    path = Path("outputs/phase_decision_report.json")
    data = _read_json(path)
    info: Dict[str, Any] = {"enabled": True, "overall_recommendation": NA}
    notes: List[str] = []
    if not data:
        notes.append("phase_decision_report.json yok veya okunamadı; phase decision check atlandı.")
        return False, info, notes
    overall = str(data.get("overall_recommendation", NA))
    info["overall_recommendation"] = overall
    hard = False
    if overall == "STOP" and cfg.pause_on_phase_stop:
        hard = True
        notes.append("overall_recommendation=STOP ve pause_on_phase_stop=true")
    elif overall == "NEEDS_MORE_VALIDATION" and cfg.pause_on_phase_needs_more_validation:
        hard = True
        notes.append("overall_recommendation=NEEDS_MORE_VALIDATION ve pause_on_phase_needs_more_validation=true")
    return hard, info, notes


def compute_trading_control_state(
    state_dir: Path = DEFAULT_STATE_DIR,
    research_results_dir: Path = DEFAULT_RESEARCH_RESULTS_DIR,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> TradingControlState:
    """
    Tüm kaynakları okuyup trading_paused ve reason listelerini hesaplar.
    """
    cfg = load_trading_control_config(rules_path)
    pause_codes: List[str] = []
    pause_details: List[str] = []

    # Kaynak 1: daily loss limit
    loss_hard, loss_info, loss_notes = _compute_daily_loss_limit_signal(state_dir, cfg.daily_loss_limit_pct)
    if loss_hard:
        pause_codes.append("daily_loss_limit_breached")
        pause_details.extend(loss_notes)

    # Kaynak 2: signal quality
    qual_hard, qual_info, qual_notes = _compute_signal_quality_signal(state_dir, cfg)
    if qual_hard:
        pause_codes.append("quality_status_triggered")
        pause_details.extend(qual_notes)

    # Kaynak 3: phase decision
    phase_hard, phase_info, phase_notes = _compute_phase_decision_signal(research_results_dir, cfg)
    if phase_hard:
        pause_codes.append("phase_decision_triggered")
        pause_details.extend(phase_notes)

    trading_paused_auto = cfg.enable_soft_kill_switch and bool(pause_codes)

    source_signals: Dict[str, Any] = {
        "daily_loss_limit": loss_info,
        "signal_quality_status": qual_info,
        "phase_decision_status": phase_info,
    }

    # Mevcut state okunup manual_override alınır (override uygulanırsa otomatik sinyallerin önüne geçer)
    existing = load_trading_control_state()
    manual_override = (existing.manual_override if existing is not None and isinstance(existing.manual_override, dict) else {}) or {}
    override_enabled = bool(manual_override.get("enabled", False))
    override_forced = manual_override.get("forced_trading_paused", None)
    if not override_enabled:
        trading_paused = trading_paused_auto
    else:
        if override_forced is True:
            trading_paused = True
            pause_codes.append("manual_override_forced_pause")
            pause_details.append("manual_override: forced_trading_paused=True")
        elif override_forced is False:
            trading_paused = False
            pause_codes.append("manual_override_forced_resume")
            pause_details.append("manual_override: forced_trading_paused=False (otomatik sinyaller göz ardı edildi)")
        else:
            trading_paused = trading_paused_auto

    manual_override = {
        "enabled": override_enabled,
        "forced_trading_paused": override_forced,
        "notes": str(manual_override.get("notes", "")),
    }

    return TradingControlState(
        trading_paused=trading_paused,
        pause_reason_codes=pause_codes,
        pause_reason_details=pause_details,
        triggered_at=_now_iso(),
        source_signals=source_signals,
        manual_override=manual_override,
    )


def write_trading_control_state(
    state: TradingControlState,
    path: Path = DEFAULT_CONTROL_STATE_PATH,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(state)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def render_trading_control_report(
    state: TradingControlState,
    report_path: Path = DEFAULT_CONTROL_REPORT_MD,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("# Trading Control Report")
    lines.append("")
    lines.append(f"- trading_paused: {state.trading_paused}")
    lines.append(f"- pause_reason_codes: {', '.join(state.pause_reason_codes) if state.pause_reason_codes else '—'}")
    lines.append(f"- triggered_at: {state.triggered_at}")
    lines.append("")
    lines.append("## Source Signals")
    lines.append("")
    for key, info in state.source_signals.items():
        lines.append(f"### {key}")
        for k, v in (info or {}).items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    lines.append("## Manual Override")
    lines.append("")
    for k, v in state.manual_override.items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def load_trading_control_state(path: Path = DEFAULT_CONTROL_STATE_PATH) -> Optional[TradingControlState]:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return TradingControlState(
            trading_paused=bool(data.get("trading_paused", False)),
            pause_reason_codes=list(data.get("pause_reason_codes") or []),
            pause_reason_details=list(data.get("pause_reason_details") or []),
            triggered_at=str(data.get("triggered_at", "")),
            source_signals=data.get("source_signals") or {},
            manual_override=data.get("manual_override") or {},
        )
    except Exception:
        return None


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Trading Control / Soft Kill Switch")
    parser.add_argument(
        "--set-manual-override",
        choices=["pause", "resume", "clear"],
        help="manual_override durumunu ayarla: pause (zorla durdur), resume (zorla aç), clear (override kapalı).",
    )
    args = parser.parse_args()

    # Mevcut state'i yükle (override için)
    existing = load_trading_control_state() or TradingControlState(
        trading_paused=False,
        pause_reason_codes=[],
        pause_reason_details=[],
        triggered_at=_now_iso(),
        source_signals={},
        manual_override={"enabled": False, "forced_trading_paused": None, "notes": ""},
    )
    mo = existing.manual_override or {}

    if args.set_manual_override:
        if args.set_manual_override == "pause":
            mo["enabled"] = True
            mo["forced_trading_paused"] = True
            mo.setdefault("notes", "")
        elif args.set_manual_override == "resume":
            mo["enabled"] = True
            mo["forced_trading_paused"] = False
            mo.setdefault("notes", "")
        elif args.set_manual_override == "clear":
            mo["enabled"] = False
            mo["forced_trading_paused"] = None
            mo.setdefault("notes", "")
        existing.manual_override = mo
        # Override güncellendikten sonra otomatik state'i yeniden hesapla
        write_trading_control_state(existing)
        state = compute_trading_control_state()
    else:
        state = compute_trading_control_state()

    write_trading_control_state(state)
    render_trading_control_report(state)
    print(f"Trading control state yazıldı: {DEFAULT_CONTROL_STATE_PATH}")
    print(f"Trading control report: {DEFAULT_CONTROL_REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

