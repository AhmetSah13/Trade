# -*- coding: utf-8 -*-
"""Birleşik karar motoru birim testleri."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.unified_decision_engine import (
    make_unified_decision,
    merge_unified_decision_config,
    write_unified_decision_artifact,
)


def _write_min_state(state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["ticker", "return_pct"]).to_csv(state_dir / "trade_history.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(state_dir / "open_positions.csv", index=False)


@pytest.fixture
def reports_dir(tmp_path: Path) -> Path:
    p = tmp_path / "reports"
    p.mkdir(parents=True, exist_ok=True)
    return p


def test_merge_config_defaults() -> None:
    m = merge_unified_decision_config(None)
    assert m.get("use_unified_decision_engine") is False


def test_edge_do_not_trade_blocks(tmp_path: Path, reports_dir: Path) -> None:
    state_dir = tmp_path / "st"
    _write_min_state(state_dir)
    (reports_dir / "edge_decision.json").write_text(
        json.dumps({"overall_status": "do_not_trade", "edge_score": 0.01}, ensure_ascii=False),
        encoding="utf-8",
    )
    r = make_unified_decision(
        state_dir=state_dir,
        baseline_yaml={"risk_engine": {"enabled": False}, "risk_throttle": {"enabled": False}},
        unified_cfg={
            "use_unified_decision_engine": True,
            "reports_dir": str(reports_dir),
            "block_when_edge_missing": False,
            "include_risk_drawdown_layer": True,
        },
    )
    assert r.status == "BLOCK"
    assert r.capital_multiplier == 0.0
    assert not r.allow_new_trades


def test_edge_json_skipped_when_policy_enabled_but_missing_details(tmp_path: Path, reports_dir: Path) -> None:
    state_dir = tmp_path / "st"
    _write_min_state(state_dir)
    # edge_decision.json var ama decision_details yok -> policy enabled iken derived yol kullanılmalı
    (reports_dir / "edge_decision.json").write_text(
        json.dumps({"overall_status": "do_not_trade", "edge_score": 0.0}, ensure_ascii=False),
        encoding="utf-8",
    )
    (reports_dir / "monitoring_key_metrics.csv").write_text(
        "run_id,signal_date,tier1_count,tier2_count,tier3_count,selected_position_count,total_allocated_capital,throttle_multiplier,recommended_min_breakout_strength,online_global_threshold,top_strategy_by_weight,probation_selected_count,shadow_selected_count\n"
        + "\n".join([f"r{i},2026-03-{i:02d},2,0,0,0,0.0,1.0,0.5,0.5,S{i},0,0" for i in range(1, 12)])
        + "\n",
        encoding="utf-8",
    )
    r = make_unified_decision(
        state_dir=state_dir,
        baseline_yaml={"risk_engine": {"enabled": False}, "risk_throttle": {"enabled": False}},
        unified_cfg={
            "use_unified_decision_engine": True,
            "reports_dir": str(reports_dir),
            "block_when_edge_missing": False,
            "include_risk_drawdown_layer": False,
            "risk_score_missing_data_policy": {"enabled": True, "mode": "partial_penalty", "require_minimum_present_inputs": 3},
        },
    )
    edge_layer = (r.layers or {}).get("edge") or {}
    assert edge_layer.get("source") != "edge_json"


def test_edge_json_skipped_when_policy_enabled_but_policy_markers_missing(tmp_path: Path, reports_dir: Path) -> None:
    state_dir = tmp_path / "st"
    _write_min_state(state_dir)
    # decision_details var ama policy marker'ları yok/kapalı -> policy enabled iken derived yol kullanılmalı
    (reports_dir / "edge_decision.json").write_text(
        json.dumps(
            {
                "overall_status": "do_not_trade",
                "edge_score": 0.0,
                "decision_details": {
                    "rule_fired": "edge_score_below_do_not_trade_threshold",
                    "risk_score_details": {"missing_data_policy_enabled": False},
                    "edge_score_details": {"missing_data_policy_enabled": False},
                    "edge_score_missing_data_policy": None,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (reports_dir / "monitoring_key_metrics.csv").write_text(
        "run_id,signal_date,tier1_count,tier2_count,tier3_count,selected_position_count,total_allocated_capital,throttle_multiplier,recommended_min_breakout_strength,online_global_threshold,top_strategy_by_weight,probation_selected_count,shadow_selected_count\n"
        + "\n".join([f"r{i},2026-03-{i:02d},2,0,0,0,0.0,1.0,0.5,0.5,S{i},0,0" for i in range(1, 12)])
        + "\n",
        encoding="utf-8",
    )
    r = make_unified_decision(
        state_dir=state_dir,
        baseline_yaml={"risk_engine": {"enabled": False}, "risk_throttle": {"enabled": False}},
        unified_cfg={
            "use_unified_decision_engine": True,
            "reports_dir": str(reports_dir),
            "block_when_edge_missing": False,
            "include_risk_drawdown_layer": False,
            "risk_score_missing_data_policy": {"enabled": True, "mode": "partial_penalty", "require_minimum_present_inputs": 3},
            "edge_score_missing_data_policy": {"enabled": True, "cap_usage_missing_mode": "neutral", "selected_positions_missing_mode": "neutral"},
        },
    )
    edge_layer = (r.layers or {}).get("edge") or {}
    assert edge_layer.get("source") != "edge_json"


def test_edge_tuning_disabled_keeps_block(tmp_path: Path, reports_dir: Path) -> None:
    state_dir = tmp_path / "st"
    _write_min_state(state_dir)
    (reports_dir / "edge_decision.json").write_text(
        json.dumps({"overall_status": "do_not_trade", "edge_score": 0.115}, ensure_ascii=False),
        encoding="utf-8",
    )
    r = make_unified_decision(
        state_dir=state_dir,
        baseline_yaml={"risk_engine": {"enabled": False}, "risk_throttle": {"enabled": False}},
        unified_cfg={
            "use_unified_decision_engine": True,
            "reports_dir": str(reports_dir),
            "block_when_edge_missing": False,
            "include_risk_drawdown_layer": False,
            "edge_policy_tuning": {"enabled": False, "allow_softening_of_do_not_trade": True, "mode": "conservative"},
        },
    )
    assert r.status == "BLOCK"


def test_edge_tuning_conservative_softens_borderline(tmp_path: Path, reports_dir: Path) -> None:
    state_dir = tmp_path / "st"
    _write_min_state(state_dir)
    (reports_dir / "edge_decision.json").write_text(
        json.dumps({"overall_status": "do_not_trade", "edge_score": 0.115}, ensure_ascii=False),
        encoding="utf-8",
    )
    r = make_unified_decision(
        state_dir=state_dir,
        baseline_yaml={"risk_engine": {"enabled": False}, "risk_throttle": {"enabled": False}},
        unified_cfg={
            "use_unified_decision_engine": True,
            "reports_dir": str(reports_dir),
            "block_when_edge_missing": False,
            "include_risk_drawdown_layer": False,
            "edge_policy_tuning": {
                "enabled": True,
                "mode": "conservative",
                "allow_softening_of_do_not_trade": True,
                "score_threshold_delta": -0.01,
            },
        },
    )
    assert r.status in ("REDUCE", "ALLOW")
    assert r.status != "BLOCK"


def test_edge_tuning_does_not_unblock_clearly_bad(tmp_path: Path, reports_dir: Path) -> None:
    state_dir = tmp_path / "st"
    _write_min_state(state_dir)
    (reports_dir / "edge_decision.json").write_text(
        json.dumps(
            {
                "overall_status": "do_not_trade",
                "edge_score": 0.01,
                # Policy'ler aktifken edge_json ancak explainability taşıyorsa kullanılabilir.
                "decision_details": {
                    "rule_fired": "edge_score_below_do_not_trade_threshold",
                    "risk_score_details": {},
                    "tuning": {"enabled": True},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    r = make_unified_decision(
        state_dir=state_dir,
        baseline_yaml={"risk_engine": {"enabled": False}, "risk_throttle": {"enabled": False}},
        unified_cfg={
            "use_unified_decision_engine": True,
            "reports_dir": str(reports_dir),
            "block_when_edge_missing": False,
            "include_risk_drawdown_layer": False,
            "edge_policy_tuning": {"enabled": True, "mode": "moderate", "allow_softening_of_do_not_trade": True},
        },
    )
    assert r.status == "BLOCK"


def test_startup_limited_mode_reduces_max_positions_when_edge_fallback_applied(tmp_path: Path, reports_dir: Path) -> None:
    # Minimal: global_result.layers.edge.decision_details.edge_score_details.missing_data_fallback_applied=True
    # Bu durumda make_position_level_decisions max_positions'i config cap ile düşürmeli.
    from src.unified_decision_engine import UnifiedDecisionResult, make_position_level_decisions

    state_dir = tmp_path / "st"
    _write_min_state(state_dir)
    # risk/signal inputs: 3 aday üret
    import pandas as pd

    pd.DataFrame(
        [
            {"ticker": "A", "decision": "APPROVE"},
            {"ticker": "B", "decision": "APPROVE"},
            {"ticker": "C", "decision": "APPROVE"},
        ]
    ).to_csv(state_dir / "latest_risk_checks.csv", index=False)
    pd.DataFrame([{"ticker": "A"}, {"ticker": "B"}, {"ticker": "C"}]).to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(state_dir / "open_positions.csv", index=False)
    pd.DataFrame(columns=["ticker", "guardrail_decision"]).to_csv(state_dir / "portfolio_guardrail_checks.csv", index=False)

    gr = UnifiedDecisionResult(
        status="ALLOW",
        reason="x",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={
            "edge": {
                "decision_details": {"edge_score_details": {"missing_data_fallback_applied": True}},
            }
        },
    )
    pos, summ = make_position_level_decisions(
        gr,
        state_dir=state_dir,
        baseline_yaml={"unified_decision_engine": {}},
        unified_cfg={"startup_limited_mode": {"enabled": True, "max_positions": 2, "capital_multiplier_cap": 0.3}},
        max_positions=5,
    )
    assert summ["requested_positions"] <= 2


def test_edge_scale_allow(tmp_path: Path, reports_dir: Path) -> None:
    state_dir = tmp_path / "st"
    _write_min_state(state_dir)
    (reports_dir / "edge_decision.json").write_text(
        json.dumps({"overall_status": "scale", "edge_score": 0.6}, ensure_ascii=False),
        encoding="utf-8",
    )
    r = make_unified_decision(
        state_dir=state_dir,
        baseline_yaml={"risk_engine": {"enabled": False}, "risk_throttle": {"enabled": False}},
        unified_cfg={
            "reports_dir": str(reports_dir),
            "block_when_edge_missing": False,
            "include_risk_drawdown_layer": False,
        },
    )
    assert r.status == "ALLOW"
    assert r.capital_multiplier == 1.0


def test_guardrail_all_blocked(tmp_path: Path, reports_dir: Path) -> None:
    state_dir = tmp_path / "st"
    _write_min_state(state_dir)
    (reports_dir / "edge_decision.json").write_text(
        json.dumps({"overall_status": "scale"}, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame(
        [{"ticker": "X", "guardrail_decision": "BLOCK", "guardrail_reason": "MAX_UTILIZATION_EXCEEDED"}]
    ).to_csv(state_dir / "portfolio_guardrail_checks.csv", index=False)
    r = make_unified_decision(
        state_dir=state_dir,
        baseline_yaml={"risk_engine": {"enabled": False}, "risk_throttle": {"enabled": False}},
        unified_cfg={
            "reports_dir": str(reports_dir),
            "block_when_edge_missing": False,
            "include_risk_drawdown_layer": False,
        },
    )
    assert r.status == "BLOCK"
    assert "tum_guardrail" in " ".join(r.notes).lower() or "guardrail" in " ".join(r.notes).lower()


def test_throttle_reduces_multiplier(tmp_path: Path, reports_dir: Path) -> None:
    state_dir = tmp_path / "st"
    _write_min_state(state_dir)
    (reports_dir / "edge_decision.json").write_text(
        json.dumps({"overall_status": "scale"}, ensure_ascii=False),
        encoding="utf-8",
    )
    pd.DataFrame([{"date": "2026-01-01", "equity": 100000.0}, {"date": "2026-01-02", "equity": 92000.0}]).to_csv(
        state_dir / "daily_equity_curve.csv", index=False
    )
    pd.DataFrame([{"return_pct": -0.01}] * 25).to_csv(state_dir / "trade_history.csv", index=False)
    r = make_unified_decision(
        state_dir=state_dir,
        baseline_yaml={
            "risk_engine": {"enabled": False},
            "risk_throttle": {
                "enabled": True,
                "mode": "drawdown_and_returns",
                "max_drawdown_limit": 0.08,
                "drawdown_reduction_floor": 0.35,
                "lookback_trades": 20,
                "min_recent_avg_return": -0.002,
                "recovery_avg_return": 0.003,
            },
        },
        unified_cfg={
            "reports_dir": str(reports_dir),
            "block_when_edge_missing": False,
            "include_risk_drawdown_layer": False,
        },
    )
    assert r.capital_multiplier < 1.0
    assert r.status in ("REDUCE", "BLOCK", "ALLOW")


def test_write_artifact(tmp_path: Path, reports_dir: Path) -> None:
    state_dir = tmp_path / "st"
    _write_min_state(state_dir)
    (reports_dir / "edge_decision.json").write_text(
        json.dumps({"overall_status": "scale"}, ensure_ascii=False),
        encoding="utf-8",
    )
    r = make_unified_decision(
        state_dir=state_dir,
        baseline_yaml={"risk_engine": {"enabled": False}, "risk_throttle": {"enabled": False}},
        unified_cfg={"reports_dir": str(reports_dir), "block_when_edge_missing": False, "include_risk_drawdown_layer": False},
    )
    out = write_unified_decision_artifact(r, inputs={"test": True}, path=reports_dir / "unified_decision.json")
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert "final" in data
    assert data["final"]["status"] == r.status
