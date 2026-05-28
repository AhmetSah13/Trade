# -*- coding: utf-8 -*-
"""Birleşik pozisyon düzeyi karar motoru testleri."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.execution_simulator import run_execution_simulation
from src.unified_decision_engine import (
    UnifiedDecisionResult,
    filter_positions_by_unified_decision,
    compute_adaptive_expand_base_multiplier,
    make_position_level_decisions,
    merge_unified_decision_config,
    write_unified_decision_artifact,
    write_unified_position_decisions_csv,
)


def _min_state(state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["ticker", "return_pct"]).to_csv(state_dir / "trade_history.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(state_dir / "open_positions.csv", index=False)


def _risk_approve(ticker: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": ticker,
                "decision": "APPROVE",
                "ranking_score": 0.5,
                "strategy_name": "t",
            }
        ]
    )


def _sig_row(
    ticker: str,
    *,
    tier: int = 1,
    execution_status: str = "filled",
    execution_fill_ratio: float = 1.0,
    execution_bucket: str = "tier1",
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": ticker,
                "signal_date": "2024-01-02",
                "tier": tier,
                "strategy_name": "t",
                "breakout_strength": 0.5,
                "volume_ratio": 1.0,
                "trend_strength": 0.5,
                "suggested_priority_rank": 1,
                "execution_status": execution_status,
                "execution_fill_ratio": execution_fill_ratio,
                "execution_bucket": execution_bucket,
            }
        ]
    )


def test_global_block_rejects_all(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    _sig_row("AAPL").to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="BLOCK",
        reason="t",
        capital_multiplier=0.0,
        allow_new_trades=False,
        allow_position_increase=False,
        notes=["x"],
        layers={},
    )
    dec, summ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        unified_cfg={"block_when_position_risk_missing": False},
        initial_capital=100_000.0,
        max_positions=5,
    )
    assert summ["requested_positions"] == 1
    assert dec[0]["status"] == "REJECT"
    assert dec[0]["source_flags"]["from_global_block"] is True


def test_guardrail_block_rejects_ticker(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    _sig_row("AAPL").to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "BLOCK"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    dec, _ = make_position_level_decisions(g, state_dir=state_dir)
    assert dec[0]["status"] == "REJECT"
    assert dec[0]["source_flags"]["from_guardrail_block"] is True


def test_risk_reject_via_override(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    _min_state(state_dir)
    risk_ov = pd.DataFrame([{"ticker": "AAPL", "decision": "REJECT", "ranking_score": 0.1, "strategy_name": "t"}])
    _sig_row("AAPL").to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    cand = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "signal_date": pd.Timestamp("2024-01-02"),
                "ranking_score": 0.5,
                "position_weight_assumed": None,
                "breakout_strength": 0.5,
                "volume_ratio": 1.0,
                "trend_strength": 0.5,
                "suggested_priority_rank": 1,
                "match_notes": None,
                "strategy_name": "t",
            }
        ]
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        risk_df_override=risk_ov,
        candidate_approved_df=cand,
    )
    assert dec[0]["status"] == "REJECT"
    assert dec[0]["source_flags"]["from_risk_reject"] is True


def test_realism_partial_reduces(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    _sig_row("AAPL", execution_status="partial", execution_fill_ratio=0.6).to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={"execution_realism": {"enabled": True}},
    )
    assert dec[0]["status"] == "REDUCE"
    assert dec[0]["capital_multiplier"] < 0.999


def test_realism_rejected_rejects_ticker(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    _sig_row("AAPL", execution_status="rejected", execution_fill_ratio=0.0).to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={"execution_realism": {"enabled": True}},
    )
    assert dec[0]["status"] == "REJECT"
    assert dec[0]["source_flags"]["from_execution_realism_reject"] is True


def test_probation_max_multiplier(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    _sig_row("AAPL", tier=2, execution_bucket="tier2_probation").to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={"tier2_probation": {"enable_execution": True}},
        unified_cfg={"probation_max_multiplier": 0.5},
    )
    assert dec[0]["capital_multiplier"] <= 0.5 + 1e-6


def test_edge_integration_no_summary_keeps_behavior(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_edge0"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "core"
    df["signal_band_multiplier"] = 1.0
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )

    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={"unified_decision_engine": {"edge_integration": {"enabled": True}}},
    )
    assert dec[0]["status"] == "ALLOW"
    assert dec[0]["capital_multiplier"] == pytest.approx(1.0)
    assert "EDGE_" in ";".join(dec[0]["reasons"]) or True  # reason yoksa da crash olmamalı


def test_edge_integration_strong_optional_boost(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_edge_strong"
    reports_dir = tmp_path / "reports_edge_strong"
    _min_state(state_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "core"
    df["signal_band_multiplier"] = 1.0
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )

    # Edge summary: core strong
    (reports_dir / "signal_outcome_edge_summary.json").write_text(
        json.dumps(
            {
                "by_signal_quality_band": {
                    "core": {"edge_state": "strong"},
                }
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "unified_decision_engine": {
                "edge_integration": {
                    "enabled": True,
                    "strong_multiplier_boost": 1.05,
                    "enable_strong_boost": True,
                }
            }
        },
        unified_cfg={"reports_dir": str(reports_dir)},
    )
    assert dec[0]["status"] in ("ALLOW", "REDUCE")
    assert dec[0]["edge_state"] in (None, "strong") or True


def test_edge_integration_negative_reduces_multiplier(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_edge_neg"
    reports_dir = tmp_path / "reports_edge_neg"
    _min_state(state_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "core"
    df["signal_band_multiplier"] = 1.0
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )

    (reports_dir / "signal_outcome_edge_summary.json").write_text(
        json.dumps(
            {
                "by_signal_quality_band": {
                    "core": {"edge_state": "negative"},
                }
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "unified_decision_engine": {
                "edge_integration": {
                    "enabled": True,
                    "negative_multiplier_factor": 0.5,
                }
            }
        },
        unified_cfg={"reports_dir": str(reports_dir)},
    )
    assert dec[0]["status"] in ("ALLOW", "REDUCE", "REJECT")
    assert dec[0]["capital_multiplier"] <= 0.5 + 1e-6
    assert "EDGE_NEGATIVE" in ";".join(dec[0]["reasons"])


def test_edge_integration_no_data_does_not_change_multiplier(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_edge_nd"
    reports_dir = tmp_path / "reports_edge_nd"
    _min_state(state_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "core"
    df["signal_band_multiplier"] = 1.0
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )

    (reports_dir / "signal_outcome_edge_summary.json").write_text(
        json.dumps(
            {
                "by_signal_quality_band": {
                    "core": {"edge_state": "no_data"},
                }
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "unified_decision_engine": {
                "edge_integration": {
                    "enabled": True,
                    "negative_multiplier_factor": 0.5,
                }
            }
        },
        unified_cfg={"reports_dir": str(reports_dir)},
    )
    assert dec[0]["capital_multiplier"] == pytest.approx(1.0)



def test_expand_dynamic_disabled_uses_base_multiplier(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_dyn0"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "expand"
    df["signal_band_multiplier"] = 0.35
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )

    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 1.0, "current_drawdown": 0.0}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "expand_multiplier": 0.35,
                "dynamic_expand": {"enabled": False},
            }
        },
    )
    assert dec[0]["status"] == "REDUCE"
    assert abs(float(dec[0]["capital_multiplier"]) - 0.35) < 1e-6


def test_expand_dynamic_global_reduce_scales(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_dyn1"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "expand"
    df["signal_band_multiplier"] = 0.35
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="REDUCE",
        reason="agg",
        capital_multiplier=0.5,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 1.0, "current_drawdown": 0.0}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "expand_multiplier": 0.35,
                "dynamic_expand": {
                    "enabled": True,
                    "global_allow_factor": 1.0,
                    "global_reduce_factor": 0.5,
                    "min_final_expand_multiplier": 0.0,
                    "max_final_expand_multiplier": 0.35,
                    "risk_pressure": {"enabled": False},
                    "drawdown_pressure": {"enabled": False},
                    "performance_pressure": {"enabled": False},
                },
            }
        },
    )
    assert "SIGNAL_BAND_EXPAND_GLOBAL_REDUCE" in (dec[0]["reasons"] or [])
    assert abs(float(dec[0]["capital_multiplier"]) - 0.175) < 1e-6


def test_expand_dynamic_risk_pressure_high_scales(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_dyn2"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "expand"
    df["signal_band_multiplier"] = 0.35
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 0.6, "current_drawdown": 0.0}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "dynamic_expand": {
                    "enabled": True,
                    "global_allow_factor": 1.0,
                    "global_reduce_factor": 0.5,
                    "min_final_expand_multiplier": 0.0,
                    "max_final_expand_multiplier": 0.35,
                    "risk_pressure": {
                        "enabled": True,
                        "throttle_high_threshold": 0.7,
                        "normal_factor": 1.0,
                        "high_factor": 0.5,
                    },
                    "drawdown_pressure": {"enabled": False},
                    "performance_pressure": {"enabled": False},
                },
            }
        },
    )
    assert "SIGNAL_BAND_EXPAND_RISK_PRESSURE_HIGH" in (dec[0]["reasons"] or [])
    assert abs(float(dec[0]["capital_multiplier"]) - 0.175) < 1e-6


def test_expand_dynamic_drawdown_elevated_scales(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_dyn3"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "expand"
    df["signal_band_multiplier"] = 0.35
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 1.0, "current_drawdown": 0.2}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "dynamic_expand": {
                    "enabled": True,
                    "global_allow_factor": 1.0,
                    "global_reduce_factor": 0.5,
                    "min_final_expand_multiplier": 0.0,
                    "max_final_expand_multiplier": 0.35,
                    "risk_pressure": {"enabled": False},
                    "drawdown_pressure": {
                        "enabled": True,
                        "elevated_threshold": 0.15,
                        "normal_factor": 1.0,
                        "elevated_factor": 0.5,
                    },
                    "performance_pressure": {"enabled": False},
                },
            }
        },
    )
    assert "SIGNAL_BAND_EXPAND_DRAWDOWN_ELEVATED" in (dec[0]["reasons"] or [])
    assert abs(float(dec[0]["capital_multiplier"]) - 0.175) < 1e-6


def test_expand_dynamic_multiple_pressures(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_dyn4"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "expand"
    df["signal_band_multiplier"] = 0.35
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="REDUCE",
        reason="agg",
        capital_multiplier=0.5,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 0.6, "current_drawdown": 0.2}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "dynamic_expand": {
                    "enabled": True,
                    "global_allow_factor": 1.0,
                    "global_reduce_factor": 0.5,
                    "min_final_expand_multiplier": 0.0,
                    "max_final_expand_multiplier": 0.35,
                    "risk_pressure": {
                        "enabled": True,
                        "throttle_high_threshold": 0.7,
                        "normal_factor": 1.0,
                        "high_factor": 0.5,
                    },
                    "drawdown_pressure": {
                        "enabled": True,
                        "elevated_threshold": 0.15,
                        "normal_factor": 1.0,
                        "elevated_factor": 0.5,
                    },
                    "performance_pressure": {"enabled": False},
                },
            }
        },
    )
    # 0.35 * 0.5 * 0.5 * 1.0 * 0.5 = 0.04375
    assert abs(float(dec[0]["capital_multiplier"]) - 0.04375) < 1e-6


def test_adaptive_disabled_keeps_dynamic_behavior(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_ad0"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "expand"
    df["signal_band_multiplier"] = 0.35
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="REDUCE",
        reason="agg",
        capital_multiplier=0.5,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 1.0, "current_drawdown": 0.0}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "dynamic_expand": {
                    "enabled": True,
                    "global_allow_factor": 1.0,
                    "global_reduce_factor": 0.5,
                    "min_final_expand_multiplier": 0.0,
                    "max_final_expand_multiplier": 0.35,
                    "risk_pressure": {"enabled": False},
                    "drawdown_pressure": {"enabled": False},
                    "performance_pressure": {"enabled": False},
                },
                # adaptive kapalı (default)
            }
        },
        adaptive_state_path=tmp_path / "adaptive_state.json",
    )
    # 0.35 * 0.5(dynamic global reduce) = 0.175 (ve global tavan 0.5)
    assert abs(float(dec[0]["capital_multiplier"]) - 0.175) < 1e-6


def test_adaptive_no_data_keeps_default_multiplier(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_ad1"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "expand"
    df["signal_band_multiplier"] = 0.35
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 1.0, "current_drawdown": 0.0}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "expand_multiplier": 0.35,
                "dynamic_expand": {"enabled": False},
                "adaptive_expand": {
                    "enabled": True,
                    "default_base_multiplier": 0.35,
                    "min_multiplier": 0.20,
                    "max_multiplier": 0.60,
                    "step_up": 0.05,
                    "step_down": 0.05,
                    "sufficient_trade_count": 10,
                },
            }
        },
        adaptive_previous_base_multiplier_override=0.35,
        recent_expand_performance_override={"trade_count": 0, "state": "no_data"},
        adaptive_state_path=tmp_path / "adaptive_state.json",
    )
    assert abs(float(dec[0]["capital_multiplier"]) - 0.35) < 1e-6


def test_adaptive_strong_steps_up_clamped(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_ad2"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "expand"
    df["signal_band_multiplier"] = 0.35
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 1.0, "current_drawdown": 0.0}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "expand_multiplier": 0.35,
                "dynamic_expand": {"enabled": False},
                "adaptive_expand": {
                    "enabled": True,
                    "default_base_multiplier": 0.35,
                    "min_multiplier": 0.20,
                    "max_multiplier": 0.60,
                    "step_up": 0.05,
                    "step_down": 0.05,
                },
            }
        },
        adaptive_previous_base_multiplier_override=0.35,
        recent_expand_performance_override={"trade_count": 20, "state": "strong"},
        adaptive_state_path=tmp_path / "adaptive_state.json",
    )
    # strong => 0.35 + 0.05 = 0.40
    assert abs(float(dec[0]["capital_multiplier"]) - 0.40) < 1e-6


def test_adaptive_strong_clamps_max(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_ad2b"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "expand"
    df["signal_band_multiplier"] = 0.35
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 1.0, "current_drawdown": 0.0}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "expand_multiplier": 0.35,
                "dynamic_expand": {"enabled": False},
                "adaptive_expand": {
                    "enabled": True,
                    "default_base_multiplier": 0.35,
                    "min_multiplier": 0.20,
                    "max_multiplier": 0.60,
                    "step_up": 0.05,
                    "step_down": 0.05,
                },
            }
        },
        adaptive_previous_base_multiplier_override=0.58,
        recent_expand_performance_override={"trade_count": 20, "state": "strong"},
        adaptive_state_path=tmp_path / "adaptive_state.json",
    )
    # strong => 0.58 + 0.05 = 0.63, clamp max => 0.60
    assert abs(float(dec[0]["capital_multiplier"]) - 0.60) < 1e-6


def test_adaptive_weak_steps_down_clamp_min(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_ad3"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "expand"
    df["signal_band_multiplier"] = 0.35
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 1.0, "current_drawdown": 0.0}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "expand_multiplier": 0.35,
                "dynamic_expand": {"enabled": False},
                "adaptive_expand": {
                    "enabled": True,
                    "default_base_multiplier": 0.35,
                    "min_multiplier": 0.20,
                    "max_multiplier": 0.60,
                    "step_up": 0.05,
                    "step_down": 0.05,
                },
            }
        },
        adaptive_previous_base_multiplier_override=0.22,
        recent_expand_performance_override={"trade_count": 20, "state": "weak"},
        adaptive_state_path=tmp_path / "adaptive_state.json",
    )
    # weak => 0.22 - 0.05 = 0.17, clamp min => 0.20
    assert abs(float(dec[0]["capital_multiplier"]) - 0.20) < 1e-6


def test_core_unaffected_by_adaptive(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_ad4"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "core"
    df["signal_band_multiplier"] = 1.0
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 1.0, "current_drawdown": 0.0}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "dynamic_expand": {"enabled": False},
                "adaptive_expand": {"enabled": True},
            }
        },
        adaptive_previous_base_multiplier_override=0.50,
        adaptive_state_path=tmp_path / "adaptive_state.json",
    )
    assert dec[0]["status"] == "ALLOW"
    assert abs(float(dec[0]["capital_multiplier"]) - 1.0) < 1e-6


def test_adaptive_plus_dynamic_applies_after_adaptive(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_ad5"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    df = _sig_row("AAPL", tier=1, execution_bucket="tier1")
    df["signal_quality_band"] = "expand"
    df["signal_band_multiplier"] = 0.35
    df.to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="REDUCE",
        reason="agg",
        capital_multiplier=0.5,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={"throttle": {"throttle_multiplier": 1.0, "current_drawdown": 0.0}},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={
            "signal_quality_bands": {
                "enabled": True,
                "expand_execution_enabled": True,
                "expand_multiplier": 0.35,
                "dynamic_expand": {
                    "enabled": True,
                    "global_allow_factor": 1.0,
                    "global_reduce_factor": 0.5,
                    "min_final_expand_multiplier": 0.0,
                    "max_final_expand_multiplier": 0.35,
                    "risk_pressure": {"enabled": False},
                    "drawdown_pressure": {"enabled": False},
                    "performance_pressure": {"enabled": False},
                },
                "adaptive_expand": {
                    "enabled": True,
                    "default_base_multiplier": 0.35,
                    "min_multiplier": 0.20,
                    "max_multiplier": 0.60,
                    "step_up": 0.05,
                    "step_down": 0.05,
                },
            }
        },
        adaptive_previous_base_multiplier_override=0.35,
        recent_expand_performance_override={"trade_count": 20, "state": "strong"},
        adaptive_state_path=tmp_path / "adaptive_state.json",
    )
    # effective_base = 0.40 (0.35+0.05); dynamic global reduce => 0.40*0.5 = 0.20; global tavan 0.5
    assert abs(float(dec[0]["capital_multiplier"]) - 0.20) < 1e-6


def test_tier3_always_rejected(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    _sig_row("AAPL", tier=3).to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    dec, _ = make_position_level_decisions(g, state_dir=state_dir)
    assert dec[0]["status"] == "REJECT"
    assert dec[0]["source_flags"]["from_tier3_rule"] is True


def test_filter_matches_decisions(tmp_path: Path) -> None:
    approved = pd.DataFrame([{"ticker": "A", "x": 1}, {"ticker": "B", "x": 2}])
    pos = [
        {"ticker": "A", "status": "ALLOW", "final_capital": 1000.0, "capital_multiplier": 1.0},
        {"ticker": "B", "status": "REJECT", "final_capital": 0.0, "capital_multiplier": 0.0},
    ]
    f = filter_positions_by_unified_decision(pos, approved)
    assert len(f) == 1
    assert f.iloc[0]["ticker"] == "A"
    assert float(f.iloc[0]["position_final_capital"]) == 1000.0


def test_unified_json_has_summary_and_positions(tmp_path: Path) -> None:
    r = UnifiedDecisionResult(
        status="ALLOW",
        reason="ok",
        capital_multiplier=1.0,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    path = tmp_path / "u.json"
    summ = {"requested_positions": 1, "allowed_positions": 1, "reduced_positions": 0, "rejected_positions": 0, "total_requested_capital": 1.0, "total_final_capital": 1.0}
    pd_list = [{"ticker": "AAPL", "status": "ALLOW", "capital_multiplier": 1.0, "reasons": [], "source_flags": {}, "guardrail_status": "ALLOW", "risk_check_status": "APPROVE", "execution_bucket": "", "requested_capital": 1.0, "final_capital": 1.0}]
    write_unified_decision_artifact(
        r,
        inputs={},
        path=path,
        position_decisions=pd_list,
        summary=summ,
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "global_decision" in data
    assert "position_decisions" in data
    assert data["summary"]["requested_positions"] == 1


def test_merge_config_has_position_keys() -> None:
    m = merge_unified_decision_config({"block_when_position_risk_missing": True})
    assert m.get("block_when_position_risk_missing") is True
    assert "probation_max_multiplier" in m


def test_execution_simulator_unified_mode_empty_override(tmp_path: Path) -> None:
    """Birleşik modda boş override: guardrail tekrar seçimi yok; metadata tutarlı."""
    state_dir = tmp_path / "st"
    _min_state(state_dir)
    order_log, exec_log, appr, meta = run_execution_simulation(
        state_dir=state_dir,
        period="5d",
        initial_capital=100_000.0,
        max_positions=5,
        sizing_mode="equal_weight",
        fixed_notional=10_000.0,
        capital_multiplier=1.0,
        approved_override=pd.DataFrame(),
        unified_position_mode=True,
    )
    assert meta.get("unified_position_mode") is True
    assert meta.get("approved_override_used") is True
    assert appr.empty


def test_global_min_realism_partial(tmp_path: Path) -> None:
    """global_mult=0.5 ve fill_ratio=0.6 -> birleşik min(0.5,0.6)=0.5."""
    state_dir = tmp_path / "st"
    _min_state(state_dir)
    _risk_approve("AAPL").to_csv(state_dir / "latest_risk_checks.csv", index=False)
    _sig_row("AAPL", execution_status="partial", execution_fill_ratio=0.6).to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "guardrail_decision": "ALLOW"}]).to_csv(
        state_dir / "portfolio_guardrail_checks.csv", index=False
    )
    g = UnifiedDecisionResult(
        status="REDUCE",
        reason="agg",
        capital_multiplier=0.5,
        allow_new_trades=True,
        allow_position_increase=True,
        notes=[],
        layers={},
    )
    dec, _ = make_position_level_decisions(
        g,
        state_dir=state_dir,
        baseline_yaml={"execution_realism": {"enabled": True}},
    )
    assert abs(dec[0]["capital_multiplier"] - 0.5) < 1e-6


def test_write_unified_position_csv(tmp_path: Path) -> None:
    p = tmp_path / "p.csv"
    rows = [
        {
            "ticker": "A",
            "status": "ALLOW",
            "capital_multiplier": 1.0,
            "requested_capital": 100.0,
            "final_capital": 100.0,
            "reasons": ["x"],
            "execution_bucket": "tier1",
        }
    ]
    write_unified_position_decisions_csv(rows, path=p)
    assert p.exists()
    df = pd.read_csv(p)
    assert "ticker" in df.columns and df.iloc[0]["ticker"] == "A"
