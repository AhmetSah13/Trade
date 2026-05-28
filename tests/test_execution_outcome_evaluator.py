# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from src.execution_outcome_evaluator import (
    BUNDLE_STATUS_HEALTHY,
    BUNDLE_STATUS_MIXED,
    BUNDLE_STATUS_WARNING,
    build_execution_outcome_evaluation_dataset,
    build_execution_outcome_evaluation_summary,
    build_evaluator_bundle_health,
    bucket_capital_multiplier,
    bucket_ranking_score,
    normalize_text_value,
    write_execution_outcome_evaluation_artifacts,
)
from src.daily_run_orchestrator import _attach_evaluator_bundle_metadata


def _w(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _touch(path: Path, ts: float) -> None:
    os.utime(path, (ts, ts))


def _write_consistent_bundle(state_dir: Path, reports_dir: Path, signal_date: str = "2026-03-23") -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"signal_id": "s1", "ticker": "MSFT", "signal_date": signal_date, "strategy_name": "breakout"}]).to_csv(
        state_dir / "latest_signals.csv", index=False
    )
    pd.DataFrame([{"ticker": "MSFT", "signal_date": signal_date, "decision": "APPROVE", "reason": "NONE", "strategy_name": "breakout"}]).to_csv(
        state_dir / "latest_risk_checks.csv", index=False
    )
    pd.DataFrame([{"ticker": "MSFT", "signal_date": signal_date, "strategy_name": "breakout", "order_status": "FILLED"}]).to_csv(
        state_dir / "order_log.csv", index=False
    )
    pd.DataFrame([{"ticker": "MSFT", "signal_date": signal_date, "strategy_name": "breakout", "execution_status": "FILLED"}]).to_csv(
        state_dir / "execution_log.csv", index=False
    )
    pd.DataFrame([{"signal_id": "s1", "ticker": "MSFT", "signal_date": signal_date, "outcome_status": "pending"}]).to_csv(
        state_dir / "signal_outcomes.csv", index=False
    )
    _w(reports_dir / "unified_decision.json", json.dumps({"final": {"status": "ALLOW"}}, ensure_ascii=False))
    pd.DataFrame([{"ticker": "MSFT", "signal_date": signal_date, "status": "ALLOW"}]).to_csv(
        reports_dir / "unified_position_decisions.csv", index=False
    )


def test_writes_dataset_and_summary_with_partial_inputs(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # latest_signals (base)
    pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "ticker": "MSFT",
                "signal_date": "2026-03-23",
                "strategy_name": "breakout_volume",
                "ranking_score": 0.5,
                "breakout_strength": 0.01,
                "volume_ratio": 1.2,
                "trend_strength": 0.3,
                "signal_quality_band": "expand",
            }
        ]
    ).to_csv(state_dir / "latest_signals.csv", index=False)

    # risk checks
    pd.DataFrame(
        [
            {
                "ticker": "MSFT",
                "decision": "APPROVE",
                "reason": "NONE",
                "position_weight_assumed": 0.2,
                "strategy_name": "breakout_volume",
            }
        ]
    ).to_csv(state_dir / "latest_risk_checks.csv", index=False)

    # unified position decisions
    pd.DataFrame(
        [
            {
                "ticker": "MSFT",
                "status": "REDUCE",
                "capital_multiplier": 0.1,
                "final_capital": 1000.0,
                "reasons": "X",
                "signal_date": "2026-03-23",
                "signal_quality_band": "expand",
            }
        ]
    ).to_csv(reports_dir / "unified_position_decisions.csv", index=False)

    # unified decision json (globals)
    _w(
        reports_dir / "unified_decision.json",
        json.dumps(
            {"final": {"status": "REDUCE", "allow_new_trades": True, "allow_position_increase": True, "capital_multiplier": 0.25, "notes": ["n1"]}},
            ensure_ascii=False,
        ),
    )

    # order / execution minimal
    pd.DataFrame(
        [
            {
                "ticker": "MSFT",
                "signal_date": "2026-03-23",
                "strategy_name": "breakout_volume",
                "order_status": "FILLED",
            }
        ]
    ).to_csv(state_dir / "order_log.csv", index=False)
    pd.DataFrame(
        [
            {
                "ticker": "MSFT",
                "signal_date": "2026-03-23",
                "strategy_name": "breakout_volume",
                "execution_status": "FILLED",
                "fill_price": 100.0,
                "filled_shares": 10,
                "execution_fill_ratio": 1.0,
            }
        ]
    ).to_csv(state_dir / "execution_log.csv", index=False)

    # outcomes
    pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "ticker": "MSFT",
                "signal_date": "2026-03-23",
                "outcome_status": "pending",
                "forward_return_5d": 0.01,
                "no_execution_reason": None,
            }
        ]
    ).to_csv(state_dir / "signal_outcomes.csv", index=False)

    out_csv, out_json = write_execution_outcome_evaluation_artifacts(state_dir=state_dir, reports_dir=reports_dir)
    assert out_csv.exists()
    assert out_json.exists()

    df = pd.read_csv(out_csv)
    assert len(df) == 1
    assert df.loc[0, "ticker"] == "MSFT"
    assert df.loc[0, "unified_status"] == "REDUCE"
    assert bool(df.loc[0, "order_created"]) is True
    assert bool(df.loc[0, "execution_created"]) is True
    # v2 derived columns
    for c in (
        "has_execution",
        "has_outcome",
        "ranking_score_bucket",
        "is_rejected_by_risk",
        "is_blocked_unified",
        "is_reduced_by_position",
        "primary_blocker",
        "risk_reject_class",
        "is_portfolio_capacity_reject",
        "is_true_risk_reject",
        "primary_blocker_detail",
    ):
        assert c in df.columns

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["total_rows"] == 1
    assert payload["rows_with_execution"] == 1
    # v2 summary structure
    assert "coverage" in payload
    assert "blocker_counts" in payload
    assert "risk_reject_class_counts" in payload
    assert "primary_blocker_detail_counts" in payload
    assert "risk_vs_unified_counts" in payload
    assert "realized_return_by_risk_decision" in payload
    assert "execution_rate_by_position_status" in payload
    assert "feature_coverage" in payload
    assert payload["bundle_health_status"] in {BUNDLE_STATUS_HEALTHY, BUNDLE_STATUS_WARNING, BUNDLE_STATUS_MIXED}
    assert "bundle_health_issue_count" in payload
    assert "bundle_health_should_skip" in payload
    assert "bundle_health_report_path" in payload
    assert (reports_dir / "evaluator_bundle_health.json").exists()


def test_evaluator_bundle_health_is_healthy_for_consistent_bundle(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    _write_consistent_bundle(state_dir, reports_dir)

    ts = 1_800_000_000.0
    for p in list(state_dir.glob("*.csv")) + list(reports_dir.glob("*")):
        _touch(p, ts)

    health = build_evaluator_bundle_health(state_dir=state_dir, reports_dir=reports_dir)
    assert health["status"] == BUNDLE_STATUS_HEALTHY
    assert health["should_skip_evaluator"] is False
    assert health["issues"] == []


def test_evaluator_bundle_health_detects_stale_state_files(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    _write_consistent_bundle(state_dir, reports_dir)

    latest_ts = 1_800_000_000.0
    old_ts = latest_ts - 120.0
    _touch(state_dir / "latest_signals.csv", latest_ts)
    for p in [
        state_dir / "latest_risk_checks.csv",
        state_dir / "order_log.csv",
        state_dir / "execution_log.csv",
        state_dir / "signal_outcomes.csv",
        reports_dir / "unified_decision.json",
        reports_dir / "unified_position_decisions.csv",
    ]:
        _touch(p, old_ts)

    health = build_evaluator_bundle_health(state_dir=state_dir, reports_dir=reports_dir)
    assert health["status"] == BUNDLE_STATUS_MIXED
    assert any(i["code"] == "stale_mtime_vs_latest_signals" for i in health["issues"])
    assert not any(
        i["code"] == "stale_mtime_vs_latest_signals" and str(i["path"]).endswith("signal_outcomes.csv")
        for i in health["issues"]
    )
    assert any(i["code"] == "historical_store_not_recent" for i in health["issues"])
    assert health["should_skip_evaluator"] is False


def test_signal_outcomes_historical_dates_do_not_force_mixed_state(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    _write_consistent_bundle(state_dir, reports_dir, signal_date="2026-04-22")
    pd.DataFrame(
        [
            {"signal_id": "old1", "ticker": "AAPL", "signal_date": "2026-03-09", "outcome_status": "failed"},
            {"signal_id": "s1", "ticker": "MSFT", "signal_date": "2026-04-22", "outcome_status": "pending"},
        ]
    ).to_csv(state_dir / "signal_outcomes.csv", index=False)

    health = build_evaluator_bundle_health(state_dir=state_dir, reports_dir=reports_dir)
    assert health["status"] == BUNDLE_STATUS_WARNING
    assert any(i["code"] == "historical_signal_dates_present" for i in health["issues"])
    assert not any(i["severity"] == "mixed" for i in health["issues"])


def test_signal_outcomes_low_current_coverage_warns(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    _write_consistent_bundle(state_dir, reports_dir, signal_date="2026-04-22")
    pd.DataFrame(
        [
            {"signal_id": f"old{i}", "ticker": "AAPL", "signal_date": "2026-03-09", "outcome_status": "failed"}
            for i in range(5)
        ]
        + [{"signal_id": "s1", "ticker": "MSFT", "signal_date": "2026-04-22", "outcome_status": "pending"}]
    ).to_csv(state_dir / "signal_outcomes.csv", index=False)

    health = build_evaluator_bundle_health(state_dir=state_dir, reports_dir=reports_dir)
    assert health["status"] == BUNDLE_STATUS_WARNING
    assert any(i["code"] == "current_signal_outcome_coverage_low" for i in health["issues"])


def test_signal_outcomes_only_stale_store_warns_without_mixed_state(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    _write_consistent_bundle(state_dir, reports_dir, signal_date="2026-04-22")
    latest_ts = 1_800_000_000.0
    old_ts = latest_ts - 120.0
    for p in [
        state_dir / "latest_signals.csv",
        state_dir / "latest_risk_checks.csv",
        state_dir / "order_log.csv",
        state_dir / "execution_log.csv",
        reports_dir / "unified_decision.json",
        reports_dir / "unified_position_decisions.csv",
    ]:
        _touch(p, latest_ts)
    _touch(state_dir / "signal_outcomes.csv", old_ts)

    health = build_evaluator_bundle_health(state_dir=state_dir, reports_dir=reports_dir)
    assert health["status"] == BUNDLE_STATUS_WARNING
    assert any(i["code"] == "historical_store_not_recent" for i in health["issues"])
    assert not any(i["severity"] == "mixed" and str(i["path"]).endswith("signal_outcomes.csv") for i in health["issues"])


def test_real_stale_artifact_still_forces_mixed_state(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    _write_consistent_bundle(state_dir, reports_dir)
    latest_ts = 1_800_000_000.0
    old_ts = latest_ts - 120.0
    _touch(state_dir / "latest_signals.csv", latest_ts)
    _touch(state_dir / "order_log.csv", old_ts)

    health = build_evaluator_bundle_health(state_dir=state_dir, reports_dir=reports_dir)
    assert health["status"] == BUNDLE_STATUS_MIXED
    assert any(
        i["code"] == "stale_mtime_vs_latest_signals" and str(i["path"]).endswith("order_log.csv")
        for i in health["issues"]
    )


def test_evaluator_bundle_health_missing_optional_files_warns(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"ticker": "MSFT", "signal_date": "2026-03-23"}]).to_csv(state_dir / "latest_signals.csv", index=False)

    health = build_evaluator_bundle_health(state_dir=state_dir, reports_dir=reports_dir)
    assert health["status"] == BUNDLE_STATUS_WARNING
    assert any(i["code"] == "missing_file" for i in health["issues"])


def test_evaluator_bundle_health_detects_signal_date_mismatch(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    _write_consistent_bundle(state_dir, reports_dir)
    pd.DataFrame([{"ticker": "MSFT", "signal_date": "2026-03-24", "strategy_name": "breakout", "order_status": "FILLED"}]).to_csv(
        state_dir / "order_log.csv", index=False
    )

    health = build_evaluator_bundle_health(state_dir=state_dir, reports_dir=reports_dir)
    assert health["status"] == BUNDLE_STATUS_MIXED
    assert any(i["code"] == "signal_date_mismatch" for i in health["issues"])


def test_evaluator_bundle_health_no_lineage_warning_when_risk_signal_date_matches(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    _write_consistent_bundle(state_dir, reports_dir, signal_date="2026-04-24")
    health = build_evaluator_bundle_health(state_dir=state_dir, reports_dir=reports_dir)
    assert not any(i["code"] == "lineage_weak_no_signal_date" for i in health["issues"])
    assert not any(i["code"] == "latest_risk_checks_signal_date_mismatch" for i in health["issues"])


def test_evaluator_bundle_health_warns_when_risk_signal_date_mismatch(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    _write_consistent_bundle(state_dir, reports_dir, signal_date="2026-04-24")
    pd.DataFrame(
        [{"ticker": "MSFT", "signal_date": "2026-04-23", "decision": "APPROVE", "reason": "NONE", "strategy_name": "breakout"}]
    ).to_csv(state_dir / "latest_risk_checks.csv", index=False)
    health = build_evaluator_bundle_health(state_dir=state_dir, reports_dir=reports_dir)
    assert health["status"] in {BUNDLE_STATUS_WARNING, BUNDLE_STATUS_MIXED}
    assert any(i["code"] == "latest_risk_checks_signal_date_mismatch" for i in health["issues"])


def test_evaluator_summary_contains_bundle_health_metadata(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    _write_consistent_bundle(state_dir, reports_dir)

    _, out_json = write_execution_outcome_evaluation_artifacts(state_dir=state_dir, reports_dir=reports_dir)
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["bundle_health_status"] == BUNDLE_STATUS_HEALTHY
    assert payload["bundle_health_issue_count"] == 0
    assert payload["bundle_health_should_skip"] is False
    assert payload["bundle_health_report_path"].endswith("evaluator_bundle_health.json")


def test_daily_run_summary_accepts_evaluator_bundle_metadata() -> None:
    summary = {"overall_status": "SUCCESS"}
    _attach_evaluator_bundle_metadata(
        summary,
        {
            "status": BUNDLE_STATUS_MIXED,
            "should_skip_evaluator": False,
            "issues": [{"code": "stale_mtime_vs_latest_signals"}],
        },
    )
    assert summary["evaluator_bundle_status"] == BUNDLE_STATUS_MIXED
    assert summary["evaluator_bundle_should_skip"] is False
    assert summary["evaluator_bundle_issue_count"] == 1


def test_summary_empty_df_is_valid() -> None:
    payload = build_execution_outcome_evaluation_summary(pd.DataFrame())
    assert payload["total_rows"] == 0
    assert isinstance(payload["signal_quality_band_counts"], dict)
    assert "coverage" in payload
    assert "blocker_counts" in payload


def test_dataset_builder_handles_missing_files(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    df = build_execution_outcome_evaluation_dataset(state_dir=state_dir, reports_dir=reports_dir)
    assert isinstance(df, pd.DataFrame)


def test_missing_columns_robustness(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    # latest_signals var ama ranking_score yok
    pd.DataFrame([{"ticker": "MSFT", "signal_date": "2026-03-23", "strategy_name": "s1"}]).to_csv(
        state_dir / "latest_signals.csv", index=False
    )
    # risk/unified/outcome yok
    out_csv, out_json = write_execution_outcome_evaluation_artifacts(state_dir=state_dir, reports_dir=reports_dir)
    assert out_csv.exists()
    assert out_json.exists()
    df = pd.read_csv(out_csv)
    assert "ranking_score_bucket" in df.columns
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)


def test_reason_normalization() -> None:
    assert normalize_text_value("  ABC  ") == "abc"
    assert normalize_text_value("   ") is None
    long = "X" * 500
    out = normalize_text_value(long, max_len=160)
    assert out is not None
    assert len(out) <= 160


def test_bucket_boundaries() -> None:
    assert bucket_ranking_score(None) == "missing"
    assert bucket_ranking_score(20) == "<=20"
    assert bucket_ranking_score(21) == "21-40"
    assert bucket_ranking_score(40) == "21-40"
    assert bucket_ranking_score(41) == "41-60"
    assert bucket_ranking_score(60) == "41-60"
    assert bucket_ranking_score(61) == "61-80"
    assert bucket_ranking_score(80) == "61-80"
    assert bucket_ranking_score(81) == "81+"

    assert bucket_capital_multiplier(None) == "missing"
    assert bucket_capital_multiplier(0) == "0"
    assert bucket_capital_multiplier(0.249) == "0-0.25"
    assert bucket_capital_multiplier(0.25) == "0.25-0.5"
    assert bucket_capital_multiplier(0.5) == "0.5-1.0"
    assert bucket_capital_multiplier(1.0) == "1.0+"


def test_risk_reject_semantic_mapping() -> None:
    # max_positions_reached -> portfolio_capacity_reject
    df = pd.DataFrame(
        [
            {"risk_decision": "REJECT", "risk_reason": "MAX_POSITIONS_REACHED", "unified_notes": "", "position_decision_reason": "", "ranking_score": 1},
            {"risk_decision": "REJECT", "risk_reason": "SOME_OTHER", "unified_notes": "", "position_decision_reason": "", "ranking_score": 1},
            {"risk_decision": "APPROVE", "risk_reason": "NONE", "unified_notes": "", "position_decision_reason": "", "ranking_score": 1},
        ]
    )
    # compute_blocker_columns normalize_text_value üzerinden normalized_risk_reason üretiyor
    from src.execution_outcome_evaluator import compute_blocker_columns

    out = compute_blocker_columns(df)
    assert out.loc[0, "risk_reject_class"] == "portfolio_capacity_reject"
    assert bool(out.loc[0, "is_portfolio_capacity_reject"]) is True
    assert bool(out.loc[0, "is_true_risk_reject"]) is False

    assert out.loc[1, "risk_reject_class"] == "true_risk_reject"
    assert bool(out.loc[1, "is_true_risk_reject"]) is True

    assert out.loc[2, "risk_reject_class"] == "not_reject"

