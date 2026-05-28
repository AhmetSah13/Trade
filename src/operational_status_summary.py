from __future__ import annotations

"""
Operational Status Summary (v1).

Amaç:
- Operatörün tek komutta "bugün sistem ne diyor?" sorusuna hızlı yanıt alması.
- Sadece mevcut çıktı dosyalarını okur (JSON/CSV); dış API yok.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class OperationalStatusConfig:
    daily_run_dir: str = "outputs/daily_run"
    paper_state_dir: str = "outputs/paper_trading_pipeline"


def _safe_read_json(path: Path) -> Dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def summarize_operational_status(cfg: OperationalStatusConfig) -> Dict[str, Any]:
    daily_run_dir = Path(cfg.daily_run_dir)
    paper_dir = Path(cfg.paper_state_dir)

    preflight = _safe_read_json(daily_run_dir / "preflight_report.json")
    integrity = _safe_read_json(daily_run_dir / "data_integrity_report.json")
    run_summary = _safe_read_json(daily_run_dir / "daily_run_summary.json")
    paper_monitor = _safe_read_json(paper_dir / "daily_monitor_report.json")

    return {
        "preflight_overall": preflight.get("overall_status"),
        "data_integrity_overall": (integrity.get("summary") or {}).get("overall_status"),
        "daily_run_overall": run_summary.get("overall_status"),
        "paper_risk_decision": paper_monitor.get("risk_decision"),
        "paper_open_positions": ((paper_monitor.get("portfolio_state") or {}).get("open_positions")),
        "paper_current_drawdown": ((paper_monitor.get("portfolio_state") or {}).get("current_drawdown")),
        "paper_signal_funnel": (paper_monitor.get("signal_funnel") or {}),
        "paper_warnings_count": len(paper_monitor.get("operational_warnings") or []),
        "paths": {
            "preflight_report_md": str(daily_run_dir / "preflight_report.md"),
            "data_integrity_report_md": str(daily_run_dir / "data_integrity_report.md"),
            "daily_run_summary_md": str(daily_run_dir / "daily_run_summary.md"),
            "paper_monitor_md": str(paper_dir / "daily_monitor_report.md"),
        },
    }


def main() -> None:
    cfg = OperationalStatusConfig()
    s = summarize_operational_status(cfg)
    print("Operational Status Summary")
    print(f"- preflight_overall: {s.get('preflight_overall')}")
    print(f"- data_integrity_overall: {s.get('data_integrity_overall')}")
    print(f"- daily_run_overall: {s.get('daily_run_overall')}")
    print(f"- paper_risk_decision: {s.get('paper_risk_decision')}")
    print(f"- paper_open_positions: {s.get('paper_open_positions')}")
    print(f"- paper_current_drawdown: {s.get('paper_current_drawdown')}")
    print(f"- paper_warnings_count: {s.get('paper_warnings_count')}")
    print("")
    print("Paths")
    for k, v in (s.get("paths") or {}).items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()

