from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import DataExpansionReviewConfig, ManualDryRunDesignConfig, ScoringConfig
from src.stock_scoring.data_expansion_review import contains_forbidden_action_language
from src.stock_scoring.manual_dry_run_design import (
    GATE_COLUMNS,
    OBSERVATION_COLUMNS,
    SNAPSHOT_COLUMNS,
    build_candidate_snapshot,
    check_forbidden_language,
    update_manual_dry_run_design,
)

GENERATED_AT = "2026-01-01T00:00:00+00:00"


def _scoring_config(tmp_path: Path) -> ScoringConfig:
    return ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=tmp_path / "universe.txt",
        data_dir=tmp_path / "market",
        benchmark_dir=tmp_path / "market",
        output_dir=tmp_path,
        ticker_categories_file=tmp_path / "ticker_categories.csv",
        manual_dry_run_design=ManualDryRunDesignConfig(enabled=True, top_n=5),
        data_expansion_review=DataExpansionReviewConfig(enabled=True),
    )


def _scores_frame() -> pd.DataFrame:
    tickers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    return pd.DataFrame(
        {
            "run_date": ["2026-05-28"] * len(tickers),
            "ticker": tickers,
            "label": ["Candidate"] * len(tickers),
            "final_score": [90, 80, 70, 60, 50, 40],
            "relative_momentum_score": [95, 85, 75, 65, 55, 45],
            "trend_quality_score": [90, 80, 70, 60, 50, 40],
            "risk_volatility_score": [80, 70, 60, 50, 40, 30],
            "liquidity_score": [85, 75, 65, 55, 45, 35],
            "pullback_extension_score": [70, 60, 50, 40, 30, 20],
            "data_quality_status": ["OK"] * len(tickers),
            "warning_count": [0] * len(tickers),
        }
    )


def _write_fixture_inputs(tmp_path: Path) -> None:
    (tmp_path / "universe.txt").write_text("AAA\nBBB\nCCC\n", encoding="utf-8")
    (tmp_path / "ticker_categories.csv").write_text(
        "ticker,category\nAAA,tech\nBBB,tech\nCCC,healthcare\n",
        encoding="utf-8",
    )
    _scores_frame().to_csv(tmp_path / "stock_scores_latest.csv", index=False)
    pd.DataFrame(
        [
            {
                "generated_at": GENERATED_AT,
                "gate_name": "paper_trading_gate",
                "gate_status": "WATCH",
                "required_condition": "OOS",
                "current_evidence": "watchlist",
                "blocking_reason": "not paper-ready",
                "next_action": "observe",
            },
            {
                "generated_at": GENERATED_AT,
                "gate_name": "oos_sufficiency_gate",
                "gate_status": "BLOCKED",
                "required_condition": "24 baskets",
                "current_evidence": "13",
                "blocking_reason": "too small",
                "next_action": "extend",
            },
            {
                "generated_at": GENERATED_AT,
                "gate_name": "risk_governance_gate",
                "gate_status": "WATCH",
                "required_condition": "drawdown",
                "current_evidence": "partial",
                "blocking_reason": "governance",
                "next_action": "define",
            },
            {
                "generated_at": GENERATED_AT,
                "gate_name": "data_quality_gate",
                "gate_status": "WATCH",
                "required_condition": "mapping",
                "current_evidence": "partial",
                "blocking_reason": "unknown sectors",
                "next_action": "expand",
            },
        ]
    ).to_csv(tmp_path / "paper_readiness_gate.csv", index=False)
    pd.DataFrame(
        [
            {
                "candidate_name": "liquidity_heavy_keep_existing_if_still_top_20_60d_top5_50bps",
                "readiness_status": "BLOCKED_BY_RISK",
            }
        ]
    ).to_csv(tmp_path / "paper_readiness_summary.csv", index=False)
    (tmp_path / "extended_oos_readiness_report.json").write_text(
        json.dumps({"overall_verdict": "EVIDENCE_IMPROVED_NOT_PAPER_READY"}),
        encoding="utf-8",
    )
    (tmp_path / "point_in_time_report.json").write_text(
        json.dumps({"historical_membership_available": False, "point_in_time_mode": "local_snapshot"}),
        encoding="utf-8",
    )


def test_candidate_snapshot_required_columns_and_top_n_selection(tmp_path: Path) -> None:
    _write_fixture_inputs(tmp_path)
    config = _scoring_config(tmp_path)
    sector_map = {"AAA": "tech", "BBB": "tech", "CCC": "healthcare", "DDD": "unknown", "EEE": "unknown", "FFF": "unknown"}
    snapshot, _ = build_candidate_snapshot(
        config=config,
        design=config.manual_dry_run_design,
        inputs={
            "stock_scores_latest": _scores_frame(),
            "paper_readiness_summary": pd.read_csv(tmp_path / "paper_readiness_summary.csv"),
        },
        sector_map=sector_map,
        generated_at=GENERATED_AT,
    )
    assert list(snapshot.columns) == SNAPSHOT_COLUMNS
    primary = config.manual_dry_run_design.primary_candidate_configuration
    selected = snapshot[
        (snapshot["candidate_name"] == primary) & (snapshot["selected_for_observation"] == True)  # noqa: E712
    ]
    assert len(selected) == 5
    assert set(selected["rank_by_candidate_model"]) == {1, 2, 3, 4, 5}


def test_observation_template_empty_followup_columns(tmp_path: Path) -> None:
    _write_fixture_inputs(tmp_path)
    config = _scoring_config(tmp_path)
    paths = update_manual_dry_run_design(config, GENERATED_AT)
    template = pd.read_csv(paths["manual_dry_run_observation_template"])
    assert list(template.columns) == OBSERVATION_COLUMNS
    assert template["followup_close"].isna().all()
    assert template["forward_return"].isna().all()


def test_gate_status_paper_and_live_blocked(tmp_path: Path) -> None:
    _write_fixture_inputs(tmp_path)
    config = _scoring_config(tmp_path)
    paths = update_manual_dry_run_design(config, GENERATED_AT)
    gates = pd.read_csv(paths["manual_dry_run_gate_status"])
    assert list(gates.columns) == GATE_COLUMNS
    gate_map = dict(zip(gates["gate_name"], gates["gate_status"]))
    assert gate_map["manual_dry_run_design_gate"] in {"PASS", "WATCH"}
    assert gate_map["paper_trading_gate"] in {"BLOCKED", "WATCH"}
    assert gate_map["paper_trading_gate"] != "PASS"
    assert gate_map["live_trading_gate"] == "BLOCKED"


def test_readiness_not_paper_ready_when_design_ready(tmp_path: Path) -> None:
    _write_fixture_inputs(tmp_path)
    config = _scoring_config(tmp_path)
    paths = update_manual_dry_run_design(config, GENERATED_AT)
    readiness = json.loads(paths["manual_dry_run_readiness_report"].read_text(encoding="utf-8"))
    assert readiness["overall_verdict"] == "MANUAL_DRY_RUN_DESIGN_READY_NOT_PAPER_READY"
    assert readiness["paper_readiness_status"] == "NOT_PAPER_READY"


def test_forbidden_action_language_absent(tmp_path: Path) -> None:
    _write_fixture_inputs(tmp_path)
    config = _scoring_config(tmp_path)
    paths = update_manual_dry_run_design(config, GENERATED_AT)
    for path in paths.values():
        text = path.read_text(encoding="utf-8")
        assert not check_forbidden_language(text)
        assert not contains_forbidden_action_language(text)


def test_missing_input_valid_empty_report(tmp_path: Path) -> None:
    config = _scoring_config(tmp_path)
    paths = update_manual_dry_run_design(config, GENERATED_AT)
    snapshot = pd.read_csv(paths["manual_dry_run_candidate_snapshot"])
    assert list(snapshot.columns) == SNAPSHOT_COLUMNS
    assert snapshot.empty
    readiness = json.loads(paths["manual_dry_run_readiness_report"].read_text(encoding="utf-8"))
    assert readiness["overall_verdict"] in {
        "CANDIDATE_REVIEW_ONLY_NOT_READY",
        "NEEDS_DATA_EXPANSION_BEFORE_DRY_RUN",
    }
