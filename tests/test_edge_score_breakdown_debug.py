# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.edge_score_breakdown_debug import build_edge_score_breakdown_debug


def test_edge_score_breakdown_component_drag(tmp_path: Path) -> None:
    st = tmp_path / "state"
    rp = tmp_path / "reports"
    st.mkdir(parents=True, exist_ok=True)
    rp.mkdir(parents=True, exist_ok=True)

    (rp / "edge_policy_eval" / "baseline").mkdir(parents=True, exist_ok=True)
    ud = {
        "final": {
            "layers": {
                "edge": {
                    "overall_status": "do_not_trade",
                    "reason": "edge_do_not_trade",
                    "edge_score": 0.0,
                    "consistency_score": 0.1,
                    "risk_score": 0.7,
                    "decision_details": {"thresholds_used": {"do_not_trade_edge_score_min": 0.12}, "rule_fired": "edge_score_below_do_not_trade_threshold"},
                }
            }
        }
    }
    (rp / "edge_policy_eval" / "baseline" / "unified_decision.json").write_text(json.dumps(ud, ensure_ascii=False), encoding="utf-8")

    pd.DataFrame([{"ticker": "AAPL", "signal_date": "2026-03-09"}]).to_csv(st / "latest_signals.csv", index=False)

    out = build_edge_score_breakdown_debug(state_dir=st, reports_dir=rp)
    assert out["total_records"] == 1
    rec = out["records"][0]
    assert rec["dominant_drag_component"] == "consistency_score"
    assert rec["diagnosis"].startswith("component_drag:") or rec["diagnosis"] in ("score_collapse_to_zero", "broadly_weak_scores")


def test_edge_score_breakdown_empty_ok(tmp_path: Path) -> None:
    st = tmp_path / "state"
    rp = tmp_path / "reports"
    st.mkdir(parents=True, exist_ok=True)
    rp.mkdir(parents=True, exist_ok=True)
    out = build_edge_score_breakdown_debug(state_dir=st, reports_dir=rp)
    assert "generated_at_utc" in out
    assert out["total_records"] == 0

