from __future__ import annotations

"""
Master Operating Mode / System Status katmanı.

Bu modül, aşağıdaki karar kaynaklarını okuyup tek bir üst seviye operating_mode üretir:
- outputs/phase_decision_report.json
- outputs/signal_quality_report.json
- outputs/paper_trading/state/trading_control_state.json

Eksik dosyalarda crash etmez; temkinli (conservative) moda düşer ve raporda eksikleri listeler.
"""

import argparse
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


NA = "NOT_AVAILABLE"

DEFAULT_PHASE_DECISION_PATH = Path("outputs/phase_decision_report.json")
DEFAULT_SIGNAL_QUALITY_PATH = Path("outputs/signal_quality_report.json")
DEFAULT_TRADING_CONTROL_PATH = Path("outputs/paper_trading/state/trading_control_state.json")

DEFAULT_OUT_JSON = Path("outputs/system_status.json")
DEFAULT_OUT_MD = Path("outputs/system_status_report.md")


OPERATING_MODES = (
    "RESEARCH_ONLY",
    "PAPER_ACTIVE",
    "PAPER_PAUSED",
    "PAPER_DEGRADED",
    "READY_FOR_SMALL_LIVE",
    "LIVE_BLOCKED",
)


@dataclass
class SystemStatus:
    operating_mode: str
    status_reasons: List[str]
    recommended_action: str
    generated_at_utc: str
    missing_inputs: List[str]
    source_states: Dict[str, Any]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> Tuple[Dict[str, Any], Optional[str]]:
    if not path.exists() or path.stat().st_size == 0:
        return {}, f"{path.as_posix()} yok veya boş."
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception:
        return {}, f"{path.as_posix()} okunamadı (geçersiz JSON)."


def _extract_phase_overall(d: Dict[str, Any]) -> str:
    if not d:
        return NA
    v = d.get("overall_recommendation")
    return str(v) if v is not None else NA


def _extract_quality_status(d: Dict[str, Any]) -> str:
    if not d:
        return NA
    metrics = d.get("metrics") or {}
    v = metrics.get("quality_status")
    return str(v) if v is not None else NA


def _extract_quality_reasons(d: Dict[str, Any]) -> List[str]:
    if not d:
        return []
    metrics = d.get("metrics") or {}
    wr = metrics.get("warning_reasons") or []
    if isinstance(wr, list):
        return [str(x) for x in wr]
    return [str(wr)]


def _extract_quality_missing(d: Dict[str, Any]) -> List[str]:
    if not d:
        return []
    metrics = d.get("metrics") or {}
    mi = metrics.get("missing_inputs") or []
    if isinstance(mi, list):
        return [str(x) for x in mi]
    return [str(mi)]


def _extract_trading_paused(d: Dict[str, Any]) -> bool:
    if not d:
        return False
    return bool(d.get("trading_paused", False))


def _extract_trading_pause_codes(d: Dict[str, Any]) -> List[str]:
    if not d:
        return []
    codes = d.get("pause_reason_codes") or []
    if isinstance(codes, list):
        return [str(x) for x in codes]
    return [str(codes)]


def _extract_manual_override(d: Dict[str, Any]) -> Dict[str, Any]:
    if not d:
        return {"enabled": False, "forced_trading_paused": None, "notes": ""}
    mo = d.get("manual_override") or {}
    return {
        "enabled": bool(mo.get("enabled", False)),
        "forced_trading_paused": mo.get("forced_trading_paused", None),
        "notes": str(mo.get("notes", "")),
    }


def compute_system_status(
    phase_decision_path: Path = DEFAULT_PHASE_DECISION_PATH,
    signal_quality_path: Path = DEFAULT_SIGNAL_QUALITY_PATH,
    trading_control_path: Path = DEFAULT_TRADING_CONTROL_PATH,
) -> SystemStatus:
    missing: List[str] = []

    phase_json, err = _read_json(phase_decision_path)
    if err:
        missing.append(err)
    quality_json, err = _read_json(signal_quality_path)
    if err:
        missing.append(err)
    control_json, err = _read_json(trading_control_path)
    if err:
        missing.append(err)

    phase_overall = _extract_phase_overall(phase_json)
    quality_status = _extract_quality_status(quality_json)
    quality_reasons = _extract_quality_reasons(quality_json)
    quality_missing = _extract_quality_missing(quality_json)
    paused = _extract_trading_paused(control_json)
    pause_codes = _extract_trading_pause_codes(control_json)
    manual_override = _extract_manual_override(control_json)

    reasons: List[str] = []

    # Temkinli başlangıç: paper verisi yoksa RESEARCH_ONLY
    has_paper_data = True
    if any("trade_history.csv" in s for s in quality_missing) and any("daily_equity_curve.csv" in s for s in quality_missing):
        has_paper_data = False
        reasons.append("paper_data_missing: trade_history + daily_equity_curve yok")

    # Öncelik sırası: STOP > paused > quality_suspend > quality_degraded > ready_for_small_live > paper_active/research_only
    if phase_overall == "STOP":
        operating_mode = "LIVE_BLOCKED"
        reasons.append("phase_decision_stop")
        recommended_action = "İşlem açmayı durdur; edge ve varsayımları yeniden doğrula (RESEARCH ONLY)."
    elif paused:
        operating_mode = "PAPER_PAUSED"
        reasons.append("trading_control_paused")
        if pause_codes:
            reasons.append("pause_codes=" + ",".join(pause_codes))
        if manual_override.get("enabled") and manual_override.get("forced_trading_paused") is True:
            reasons.append("manual_override_forced_pause")
            recommended_action = "Manual override ile trading PAUSED; override gerekçesini ve risk sinyallerini incele."
        elif manual_override.get("enabled") and manual_override.get("forced_trading_paused") is False:
            reasons.append("manual_override_forced_resume_ama_paused")  # tutarsızlık durumu
            recommended_action = "Manual override FORCED_RESUME ayarlı fakat trading_paused=true; trading_control_state tutarlılığını kontrol et."
        else:
            recommended_action = "Execution soft pause aktif; yeni emir üretme. Nedenleri incele ve düzelt."
    elif quality_status == "SUSPEND_REVIEW":
        operating_mode = "PAPER_PAUSED"
        reasons.append("signal_quality_suspend_review")
        recommended_action = "Sinyal kalitesi SUSPEND_REVIEW; yeni pozisyon açmayı durdur ve inceleme yap."
    elif quality_status == "DEGRADED":
        operating_mode = "PAPER_DEGRADED"
        reasons.append("signal_quality_degraded")
        recommended_action = "Sinyal kalitesi DEGRADED; güveni düşür, risk azalt, metrikleri sık izle."
    elif phase_overall == "READY_FOR_SMALL_LIVE" and has_paper_data:
        operating_mode = "READY_FOR_SMALL_LIVE"
        reasons.append("phase_decision_ready_for_small_live")
        recommended_action = "Küçük sermayeyle sınırlı canlı deneme düşünülebilir; soft kill switch açık kalmalı."
    else:
        if has_paper_data:
            operating_mode = "PAPER_ACTIVE"
            reasons.append("paper_active_default")
            if quality_status != NA:
                reasons.append(f"signal_quality_status={quality_status}")
            if phase_overall != NA:
                reasons.append(f"phase_overall={phase_overall}")
            if manual_override.get("enabled") and manual_override.get("forced_trading_paused") is False:
                reasons.append("manual_override_forced_resume")
                recommended_action = "Manual override ile trading AÇIK (FORCED_RESUME); otomatik risk sinyallerini yakından izle."
            elif manual_override.get("enabled") and manual_override.get("forced_trading_paused") is True:
                reasons.append("manual_override_inconsistent_forced_pause_but_not_paused")
                recommended_action = "Manual override FORCED_PAUSE ayarlı fakat trading_paused=false; trading_control_state’i kontrol et."
            else:
                recommended_action = "Paper trading’e devam et; kalite/phase/trading control raporlarını düzenli izle."
        else:
            operating_mode = "RESEARCH_ONLY"
            reasons.append("research_only_default")
            if quality_status != NA:
                reasons.append(f"signal_quality_status={quality_status}")
            if phase_overall != NA:
                reasons.append(f"phase_overall={phase_overall}")
            if manual_override.get("enabled"):
                reasons.append("manual_override_active_research_only")
                recommended_action = "Manual override aktif ancak paper verisi yetersiz; önce paper state ve risk metriklerini üret."
            else:
                recommended_action = "Paper verisi yetersiz; araştırma çıktıları üret ve paper state’i oluştur."

    # Ek nedenler: kalite uyarıları (ilk 3)
    for r in quality_reasons[:3]:
        reasons.append("quality_reason=" + r)

    # Mode doğrulaması
    if operating_mode not in OPERATING_MODES:
        operating_mode = "RESEARCH_ONLY"
        reasons.append("fallback_invalid_mode")

    return SystemStatus(
        operating_mode=operating_mode,
        status_reasons=reasons,
        recommended_action=recommended_action,
        generated_at_utc=_now_iso(),
        missing_inputs=missing,
        source_states={
            "phase_decision": phase_json or {},
            "signal_quality": quality_json or {},
            "trading_control": control_json or {},
        },
    )


def write_system_status(
    status: SystemStatus,
    out_json: Path = DEFAULT_OUT_JSON,
) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(asdict(status), ensure_ascii=False, indent=2), encoding="utf-8")


def render_system_status_report(
    status: SystemStatus,
    out_md: Path = DEFAULT_OUT_MD,
) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("# System Status Report")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"- **operating_mode:** {status.operating_mode}")
    lines.append(f"- **recommended_action:** {status.recommended_action}")
    lines.append(f"- **generated_at_utc:** {status.generated_at_utc}")
    lines.append("")
    lines.append("## Status Reasons")
    lines.append("")
    if status.status_reasons:
        for r in status.status_reasons:
            lines.append(f"- {r}")
    else:
        lines.append("- —")
    lines.append("")
    lines.append("## Missing Inputs")
    lines.append("")
    if status.missing_inputs:
        for m in status.missing_inputs:
            lines.append(f"- {m}")
    else:
        lines.append("- —")
    lines.append("")
    lines.append("## Source State Summary")
    lines.append("")
    # Min özet alanları
    phase_overall = _extract_phase_overall(status.source_states.get("phase_decision") or {})
    quality_status = _extract_quality_status(status.source_states.get("signal_quality") or {})
    paused = _extract_trading_paused(status.source_states.get("trading_control") or {})
    pause_codes = _extract_trading_pause_codes(status.source_states.get("trading_control") or {})
    lines.append(f"- phase_overall_recommendation: {phase_overall}")
    lines.append(f"- signal_quality_status: {quality_status}")
    lines.append(f"- trading_paused: {paused}")
    lines.append(f"- trading_pause_reason_codes: {', '.join(pause_codes) if pause_codes else '—'}")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="System Status / Master Operating Mode")
    p.add_argument("--phase", type=str, default=str(DEFAULT_PHASE_DECISION_PATH))
    p.add_argument("--quality", type=str, default=str(DEFAULT_SIGNAL_QUALITY_PATH))
    p.add_argument("--control", type=str, default=str(DEFAULT_TRADING_CONTROL_PATH))
    p.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    p.add_argument("--out-md", type=str, default=str(DEFAULT_OUT_MD))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    status = compute_system_status(
        phase_decision_path=Path(args.phase),
        signal_quality_path=Path(args.quality),
        trading_control_path=Path(args.control),
    )
    write_system_status(status, out_json=Path(args.out_json))
    render_system_status_report(status, out_md=Path(args.out_md))
    print(f"system_status.json yazıldı: {args.out_json}")
    print(f"system_status_report.md yazıldı: {args.out_md}")
    print(f"operating_mode={status.operating_mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

