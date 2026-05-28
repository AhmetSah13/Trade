# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.risk_score_debug import build_risk_score_debug


def test_risk_score_debug_missing_inputs_default_zero(tmp_path: Path) -> None:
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
                    "risk_score": 0.0,
                    "consistency_score": 0.7,
                    "decision_details": {"rule_fired": "edge_score_below_do_not_trade_threshold"},
                },
                "risk_engine_halt": {"halt": False},
                "trading_control": {"trading_paused": False},
                "risk_drawdown": {"risk_decision": "ALLOW", "risk_scale_factor": 1.0, "reasons": ["normal_durum"]},
            }
        }
    }
    (rp / "edge_policy_eval" / "baseline" / "unified_decision.json").write_text(json.dumps(ud, ensure_ascii=False), encoding="utf-8")

    # edge_decision.json yok => avg_throttle/conc/dd yok => missing_data_default_zero
    pd.DataFrame([{"ticker": "AAPL", "signal_date": "2026-03-09"}]).to_csv(st / "latest_signals.csv", index=False)

    out = build_risk_score_debug(state_dir=st, reports_dir=rp)
    assert out["total_records"] == 1
    rec = out["records"][0]
    assert rec["risk_score"] == 0.0
    assert rec["zero_cause"] == "missing_data_default_zero"
    assert rec["diagnosis"] == "missing_data_zeroing"


def test_risk_score_debug_hard_veto(tmp_path: Path) -> None:
    st = tmp_path / "state"
    rp = tmp_path / "reports"
    st.mkdir(parents=True, exist_ok=True)
    rp.mkdir(parents=True, exist_ok=True)

    (rp / "edge_policy_eval" / "baseline").mkdir(parents=True, exist_ok=True)
    ud = {
        "final": {
            "layers": {
                "edge": {"overall_status": "do_not_trade", "reason": "edge_do_not_trade", "edge_score": 0.0, "risk_score": 0.0},
                "risk_engine_halt": {"halt": True},
                "trading_control": {"trading_paused": False},
            }
        }
    }
    (rp / "edge_policy_eval" / "baseline" / "unified_decision.json").write_text(json.dumps(ud, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame([{"ticker": "AAPL", "signal_date": "2026-03-09"}]).to_csv(st / "latest_signals.csv", index=False)

    out = build_risk_score_debug(state_dir=st, reports_dir=rp)
    rec = out["records"][0]
    assert rec["zero_cause"] == "hard_risk_veto"
    assert rec["diagnosis"] == "hard_veto_zeroing"

