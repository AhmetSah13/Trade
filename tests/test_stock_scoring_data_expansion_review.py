from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import DataExpansionReviewConfig, ManualDryRunDesignConfig, ScoringConfig
from src.stock_scoring.data_expansion_review import (
    PIT_REQUIRED_FIELDS,
    build_pit_data_requirements_report,
    build_sector_mapping_report,
    contains_forbidden_action_language,
    run_data_expansion_review,
    update_data_expansion_review,
)
from src.stock_scoring.manual_dry_run_design import update_manual_dry_run_design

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


def _write_fixture_inputs(tmp_path: Path) -> None:
    (tmp_path / "universe.txt").write_text(
        "AAA\nBBB\nCCC\nDDD\nEEE\nFFF\nUNK\n",
        encoding="utf-8",
    )
    (tmp_path / "ticker_categories.csv").write_text(
        "ticker,category\nAAA,tech\nBBB,tech\nCCC,healthcare\nUNK,unknown\n",
        encoding="utf-8",
    )
    tickers = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    pd.DataFrame(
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
    ).to_csv(tmp_path / "stock_scores_latest.csv", index=False)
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
            }
        ]
    ).to_csv(tmp_path / "paper_readiness_gate.csv", index=False)
    (tmp_path / "extended_oos_readiness_report.json").write_text("{}", encoding="utf-8")
    (tmp_path / "point_in_time_report.json").write_text(
        json.dumps(
            {
                "point_in_time_status": "LOCAL_SNAPSHOT_ONLY",
                "survivorship_risk_status": "NOT_CONTROLLED",
                "point_in_time_mode": "local_snapshot",
                "historical_membership_available": False,
            }
        ),
        encoding="utf-8",
    )


def test_sector_coverage_calculated_correctly() -> None:
    sector_map = {"AAA": "tech", "BBB": "tech", "CCC": "healthcare", "UNK": "unknown"}
    report = build_sector_mapping_report(
        config=_scoring_config(Path(".")),
        review_config=DataExpansionReviewConfig(),
        universe_tickers=["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "UNK"],
        sector_map=sector_map,
        candidate_snapshot=pd.DataFrame(),
        generated_at=GENERATED_AT,
    )
    assert report["ticker_count"] == 7
    assert report["mapped_ticker_count"] == 3
    assert report["unknown_ticker_count"] == 4
    assert report["coverage_rate"] == round(3 / 7, 4)


def test_unknown_ticker_list_produced() -> None:
    sector_map = {"AAA": "tech"}
    report = build_sector_mapping_report(
        config=_scoring_config(Path(".")),
        review_config=DataExpansionReviewConfig(),
        universe_tickers=["AAA", "ZZZ"],
        sector_map=sector_map,
        candidate_snapshot=pd.DataFrame(),
        generated_at=GENERATED_AT,
    )
    assert "ZZZ" in report["unknown_tickers"]


def test_candidate_snapshot_unknown_sector_count(tmp_path: Path) -> None:
    _write_fixture_inputs(tmp_path)
    config = _scoring_config(tmp_path)
    paths = update_manual_dry_run_design(config, GENERATED_AT)
    sector_report = json.loads(
        (tmp_path / "sector_mapping_expansion_report.json").read_text(encoding="utf-8")
    )
    snapshot = pd.read_csv(paths["manual_dry_run_candidate_snapshot"])
    primary = config.manual_dry_run_design.primary_candidate_configuration
    primary_selected = snapshot[
        (snapshot["candidate_name"] == primary) & (snapshot["selected_for_observation"] == True)  # noqa: E712
    ]
    expected = len({str(t) for t in primary_selected[primary_selected["sector_mapping_status"] == "UNKNOWN"]["ticker"]})
    assert sector_report["candidate_snapshot_unknown_count"] == expected


def test_pit_required_schema_in_report() -> None:
    report = build_pit_data_requirements_report(
        config=_scoring_config(Path(".")),
        inputs={"point_in_time_report": {}},
        generated_at=GENERATED_AT,
    )
    assert report["required_historical_membership_schema"] == list(PIT_REQUIRED_FIELDS)


def test_pit_gate_blocked_without_historical_membership() -> None:
    report = build_pit_data_requirements_report(
        config=_scoring_config(Path(".")),
        inputs={"point_in_time_report": {"historical_membership_available": False}},
        generated_at=GENERATED_AT,
    )
    assert report["gate_status"] == "BLOCKED"
    assert "HISTORICAL_MEMBERSHIP_MISSING" in report["blockers"]


def test_missing_data_valid_expansion_report(tmp_path: Path) -> None:
    config = _scoring_config(tmp_path)
    paths = update_data_expansion_review(config, GENERATED_AT, pd.DataFrame())
    sector = json.loads(paths["sector_mapping_expansion_report"].read_text(encoding="utf-8"))
    pit = json.loads(paths["pit_data_requirements_report"].read_text(encoding="utf-8"))
    assert "coverage_rate" in sector
    assert pit["gate_status"] == "BLOCKED"


def test_expansion_forbidden_language_absent(tmp_path: Path) -> None:
    _write_fixture_inputs(tmp_path)
    config = _scoring_config(tmp_path)
    inputs = {
        "point_in_time_report": json.loads((tmp_path / "point_in_time_report.json").read_text(encoding="utf-8")),
        "universe_snapshot": {},
    }
    results = run_data_expansion_review(
        config=config,
        review_config=config.data_expansion_review,
        inputs=inputs,
        candidate_snapshot=pd.DataFrame(),
        generated_at=GENERATED_AT,
    )
    assert not contains_forbidden_action_language(json.dumps(results))
