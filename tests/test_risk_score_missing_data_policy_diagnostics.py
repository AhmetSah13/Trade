# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path

from src.risk_score_missing_data_policy_diagnostics import build_risk_score_missing_data_policy_diagnostics


def test_policy_diagnostics_empty_ok(tmp_path: Path) -> None:
    rp = tmp_path / "reports"
    rp.mkdir(parents=True, exist_ok=True)
    out = build_risk_score_missing_data_policy_diagnostics(reports_dir=rp, unified_cfg={"risk_score_missing_data_policy": {"enabled": True}})
    assert "generated_at_utc" in out
    assert out["summary"]["records_examined"] == 0


def test_policy_diagnostics_counts(tmp_path: Path) -> None:
    rp = tmp_path / "reports"
    (rp / "edge_policy_eval" / "baseline").mkdir(parents=True, exist_ok=True)
    ud = {
        "final": {
            "layers": {
                "edge": {
                    "decision_details": {
                        "risk_score_details": {
                            "missing_inputs": ["avg_drawdown_5d"],
                            "missing_data_fallback_applied": True,
                            "fallback_score_used": 0.5,
                            "hard_veto_preserved": False,
                        }
                    },
                    "risk_score": 0.5,
                }
            }
        }
    }
    (rp / "edge_policy_eval" / "baseline" / "unified_decision.json").write_text(json.dumps(ud, ensure_ascii=False), encoding="utf-8")
    out = build_risk_score_missing_data_policy_diagnostics(reports_dir=rp, unified_cfg={"risk_score_missing_data_policy": {"enabled": True}})
    assert out["summary"]["records_examined"] == 1
    assert out["summary"]["missing_data_cases"] == 1
    assert out["summary"]["fallback_applied_count"] == 1
    assert out["fallback_score_distribution"].get("0.5") == 1

