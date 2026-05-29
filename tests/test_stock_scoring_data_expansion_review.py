from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import DataExpansionReviewConfig, ManualDryRunDesignConfig, ScoringConfig
from src.stock_scoring.data_expansion_review import (
    PIT_REQUIRED_FIELDS,
    build_pit_data_requirements_report,
    build_sector_mapping_quality_report,
    contains_forbidden_action_language,
    run_data_expansion_review,
    update_data_expansion_review,
)
from src.stock_scoring.manual_dry_run_design import update_manual_dry_run_design
from src.stock_scoring.pit_membership import MEMBERSHIP_STATUS_MISSING
from src.stock_scoring.sector_mapping import (
    load_sector_map,
    load_ticker_categories,
    validate_no_duplicate_tickers,
)

GENERATED_AT = "2026-01-01T00:00:00+00:00"
FIXTURE_MEMBERSHIP = Path("tests/fixtures/stock_scoring/historical_membership.csv")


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
        data_expansion_review=DataExpansionReviewConfig(
            enabled=True,
            historical_membership_file=str(tmp_path / "missing_membership.csv"),
        ),
    )


def _write_fixture_inputs(tmp_path: Path) -> None:
    (tmp_path / "universe.txt").write_text(
        "AAA\nBBB\nCCC\nDDD\nEEE\nFFF\nUNK\n",
        encoding="utf-8",
    )
    (tmp_path / "ticker_categories.csv").write_text(
        "ticker,category,mapping_source,mapping_confidence\n"
        "AAA,Technology,manual_static,high\n"
        "BBB,Technology,manual_static,high\n"
        "CCC,Healthcare,manual_static,high\n"
        "UNK,Unknown,manual_static,high\n",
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


def test_duplicate_tickers_rejected_in_loader(tmp_path: Path) -> None:
    dup = tmp_path / "dup.csv"
    dup.write_text(
        "ticker,category\nAAA,Technology\nAAA,Healthcare\n",
        encoding="utf-8",
    )
    frame = load_ticker_categories(dup)
    assert validate_no_duplicate_tickers(frame) == []
    assert frame["ticker"].tolist() == ["AAA"]
    assert frame.iloc[0]["category"] == "Healthcare"


def test_coverage_rate_calculated_correctly() -> None:
    sector_map = {"AAA": "Technology", "BBB": "Technology", "CCC": "Healthcare", "UNK": "Unknown"}
    report = build_sector_mapping_quality_report(
        config=_scoring_config(Path(".")),
        review_config=DataExpansionReviewConfig(primary_observation_tickers=("AAA", "BBB")),
        universe_tickers=["AAA", "BBB", "CCC", "DDD", "UNK"],
        sector_map=sector_map,
        generated_at=GENERATED_AT,
    )
    assert report["ticker_count"] == 5
    assert report["mapped_ticker_count"] == 3
    assert report["coverage_rate"] == 0.6


def test_unknown_ticker_list_produced() -> None:
    sector_map = {"AAA": "Technology"}
    report = build_sector_mapping_quality_report(
        config=_scoring_config(Path(".")),
        review_config=DataExpansionReviewConfig(),
        universe_tickers=["AAA", "ZZZ"],
        sector_map=sector_map,
        generated_at=GENERATED_AT,
    )
    assert "ZZZ" in report["unknown_tickers"]


def test_primary_observation_unknown_count() -> None:
    sector_map = {
        "MU": "Semiconductors",
        "AMD": "Semiconductors",
        "INTC": "Unknown",
        "QCOM": "Semiconductors",
        "CSCO": "Technology",
    }
    report = build_sector_mapping_quality_report(
        config=_scoring_config(Path(".")),
        review_config=DataExpansionReviewConfig(
            primary_observation_tickers=("MU", "AMD", "INTC", "QCOM", "CSCO")
        ),
        universe_tickers=list(sector_map.keys()),
        sector_map=sector_map,
        generated_at=GENERATED_AT,
    )
    assert report["primary_observation_unknown_count"] == 1
    assert report["primary_observation_unknown_tickers"] == ["INTC"]


def test_extended_schema_backward_compatible(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.csv"
    legacy.write_text("ticker,category\nAAA,tech\n", encoding="utf-8")
    assert load_sector_map(legacy)["AAA"] == "Technology"


def test_mapping_source_column_does_not_break_loader(tmp_path: Path) -> None:
    extended = tmp_path / "extended.csv"
    extended.write_text(
        "ticker,category,mapping_source,mapping_confidence\n"
        "AAA,Technology,manual_static,high\n",
        encoding="utf-8",
    )
    frame = load_ticker_categories(extended)
    assert "mapping_source" in frame.columns
    assert load_sector_map(extended)["AAA"] == "Technology"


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
        membership_quality_report={
            "historical_membership_status": MEMBERSHIP_STATUS_MISSING,
            "pit_gate_status": "BLOCKED",
            "survivorship_risk_status": "NOT_CONTROLLED",
        },
    )
    assert report["gate_status"] == "BLOCKED"
    assert "HISTORICAL_MEMBERSHIP_MISSING" in report["blockers"]


def test_missing_data_valid_expansion_report(tmp_path: Path) -> None:
    config = _scoring_config(tmp_path)
    paths = update_data_expansion_review(config, GENERATED_AT, pd.DataFrame())
    assert (tmp_path / "sector_mapping_quality_report.json").exists()
    assert (tmp_path / "historical_membership_quality_report.json").exists()
    assert (tmp_path / "pit_membership_gap_report.csv").exists()
    assert (tmp_path / "data_readiness_gate_report.json").exists()
    membership = json.loads(paths["historical_membership_quality_report"].read_text(encoding="utf-8"))
    assert membership["historical_membership_status"] == MEMBERSHIP_STATUS_MISSING


def test_export_outputs_include_new_data_readiness_files(tmp_path: Path) -> None:
    _write_fixture_inputs(tmp_path)
    config = _scoring_config(tmp_path)
    update_manual_dry_run_design(config, GENERATED_AT)
    assert (tmp_path / "sector_mapping_quality_report.json").exists()
    readiness = json.loads((tmp_path / "data_readiness_gate_report.json").read_text(encoding="utf-8"))
    assert readiness["paper_readiness_impact"] == "still_not_paper_ready"
    assert readiness["pit_membership_gate"] == "BLOCKED"


def test_sp500_sector_coverage_improved_for_primary_basket() -> None:
    universe = Path("data/tickers_sp500.txt").read_text(encoding="utf-8").splitlines()
    universe_tickers = [line.strip().upper() for line in universe if line.strip()]
    sector_map = load_sector_map(Path("data/ticker_categories.csv"))
    report = build_sector_mapping_quality_report(
        config=ScoringConfig(
            universe="sp500",
            benchmark="SPY",
            ticker_file=Path("data/tickers_sp500.txt"),
            data_dir=Path("data/market_data/sp500"),
            benchmark_dir=Path("data/market_data/benchmarks"),
            output_dir=Path("outputs/scoring"),
        ),
        review_config=DataExpansionReviewConfig(
            primary_observation_tickers=("MU", "AMD", "INTC", "QCOM", "CSCO")
        ),
        universe_tickers=universe_tickers,
        sector_map=sector_map,
        generated_at=GENERATED_AT,
    )
    assert report["coverage_after"] >= 0.95
    assert report["primary_observation_unknown_count"] == 0
    assert report["coverage_after"] > report["coverage_before"]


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
    dataframe_keys = {
        "pit_membership_gap_report",
        "pit_coverage_by_replay_date",
        "pit_ticker_membership_coverage",
        "pit_membership_validation_issues",
    }
    text = json.dumps(
        {
            key: value
            for key, value in results.items()
            if key not in dataframe_keys
        }
    )
    assert not contains_forbidden_action_language(text)
    for key in dataframe_keys:
        gap = results[key]
        assert isinstance(gap, pd.DataFrame)
        assert not contains_forbidden_action_language(gap.to_csv(index=False))
