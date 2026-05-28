# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.edge_threshold_debug import build_edge_threshold_debug


def test_edge_threshold_debug_borderline_detects_not_applied(tmp_path: Path) -> None:
    st = tmp_path / "state"
    rp = tmp_path / "reports"
    st.mkdir(parents=True, exist_ok=True)
    rp.mkdir(parents=True, exist_ok=True)

    # evaluator-like structure
    (rp / "edge_policy_eval" / "conservative").mkdir(parents=True, exist_ok=True)
    ud = {
        "final": {
            "layers": {
                "edge": {
                    "overall_status": "do_not_trade",
                    "reason": "edge_do_not_trade",
                    "edge_details_inferred": {
                        "overall_status": "do_not_trade",
                        "rule_fired": "edge_score_below_do_not_trade_threshold",
                        "thresholds_used": {"do_not_trade_edge_score_min": 0.12},
                        "tuning": {"enabled": True, "mode": "conservative", "applied": {}},
                    },
                    "edge_tuning": {"enabled": True, "mode": "conservative"},
                }
            }
        },
        "intermediate": {"edge": {"edge_score": 0.115}},
    }
    (rp / "edge_policy_eval" / "conservative" / "unified_decision.json").write_text(
        json.dumps(ud, ensure_ascii=False),
        encoding="utf-8",
    )

    pd.DataFrame([{"ticker": "AAPL", "signal_date": "2026-03-09"}]).to_csv(st / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "decision": "APPROVE"}]).to_csv(st / "latest_risk_checks.csv", index=False)

    out = build_edge_threshold_debug(state_dir=st, reports_dir=rp)
    assert out["total_records"] == 1
    assert out["records"][0]["should_have_softened"] is True
    assert out["records"][0]["tuning_applied"] is False
    assert out["records"][0]["diagnosis"] == "tuning_not_applied_bug"


def test_edge_threshold_debug_far_below(tmp_path: Path) -> None:
    st = tmp_path / "state"
    rp = tmp_path / "reports"
    st.mkdir(parents=True, exist_ok=True)
    rp.mkdir(parents=True, exist_ok=True)

    (rp / "edge_policy_eval" / "moderate").mkdir(parents=True, exist_ok=True)
    ud = {
        "final": {"layers": {"edge": {"overall_status": "do_not_trade", "reason": "edge_do_not_trade"}}},
        "intermediate": {"edge": {"edge_score": 0.01}},
    }
    (rp / "edge_policy_eval" / "moderate" / "unified_decision.json").write_text(json.dumps(ud, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame([{"ticker": "AAPL", "signal_date": "2026-03-09"}]).to_csv(st / "latest_signals.csv", index=False)

    out = build_edge_threshold_debug(state_dir=st, reports_dir=rp)
    assert out["diagnosis_counts"].get("far_below_threshold", 0) == 1

