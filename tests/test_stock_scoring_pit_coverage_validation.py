from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import DataExpansionReviewConfig, ScoringConfig
from src.stock_scoring.data_expansion_review import contains_forbidden_action_language
from src.stock_scoring.pit_coverage_validation import (
    ISSUE_COLUMNS,
    REPLAY_COVERAGE_COLUMNS,
    TICKER_COVERAGE_COLUMNS,
    run_pit_coverage_validation,
)

GENERATED_AT = "2026-01-01T00:00:00+00:00"
FIXTURE_MEMBERSHIP = Path("tests/fixtures/stock_scoring/historical_membership.csv")

PROTECTED_SCORING_FILES = [
    Path("src/stock_scoring/factors.py"),
    Path("src/stock_scoring/normalizer.py"),
    Path("src/stock_scoring/scoring_engine.py"),
    Path("src/stock_scoring/label_engine.py"),
]


def _config(tmp_path: Path, membership_file: Path | None = None) -> ScoringConfig:
    return ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=tmp_path / "universe.txt",
        data_dir=tmp_path / "market",
        benchmark_dir=tmp_path / "market",
        output_dir=tmp_path,
        data_expansion_review=DataExpansionReviewConfig(
            enabled=True,
            historical_membership_file=str(membership_file or tmp_path / "missing_membership.csv"),
        ),
    )


def _run(tmp_path: Path, membership_file: Path, replay_dates: list[str] | None = None) -> dict[str, object]:
    return run_pit_coverage_validation(
        config=_config(tmp_path, membership_file),
        review_config=DataExpansionReviewConfig(historical_membership_file=str(membership_file)),
        generated_at=GENERATED_AT,
        replay_dates=replay_dates,
    )


def test_missing_membership_produces_blocked_readiness(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"
    results = _run(tmp_path, missing)
    readiness = results["pit_readiness_report"]
    assert isinstance(readiness, dict)
    assert readiness["historical_membership_status"] == "MISSING"
    assert readiness["pit_gate_status"] == "BLOCKED"
    assert readiness["survivorship_risk_status"] == "NOT_CONTROLLED"
    assert readiness["readiness_verdict"] == "PIT_DATASET_MISSING"
    assert readiness["paper_readiness_impact"] == "still_not_paper_ready"


def test_invalid_schema_produces_invalid_verdict(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("ticker,as_of_date\nAAA,2022-01-01\n", encoding="utf-8")
    results = _run(tmp_path, bad)
    readiness = results["pit_readiness_report"]
    assert isinstance(readiness, dict)
    assert readiness["historical_membership_status"] == "INVALID_SCHEMA"
    assert readiness["pit_gate_status"] == "BLOCKED"
    assert readiness["readiness_verdict"] == "PIT_DATASET_INVALID"


def test_valid_fixture_ticker_coverage(tmp_path: Path) -> None:
    (tmp_path / "universe.txt").write_text("AAA\nBBB\nCCC\n", encoding="utf-8")
    results = _run(tmp_path, FIXTURE_MEMBERSHIP, replay_dates=["2022-03-01", "2022-04-01"])
    readiness = results["pit_readiness_report"]
    assert isinstance(readiness, dict)
    assert readiness["ticker_coverage_rate"] == 1.0
    ticker_df = results["pit_ticker_membership_coverage"]
    assert isinstance(ticker_df, pd.DataFrame)
    assert list(ticker_df.columns) == TICKER_COVERAGE_COLUMNS
    assert set(ticker_df["ticker"]) == {"AAA", "BBB", "CCC"}


def test_replay_date_coverage_computed(tmp_path: Path) -> None:
    (tmp_path / "universe.txt").write_text("AAA\nBBB\nCCC\n", encoding="utf-8")
    replay_dates = ["2022-03-01", "2022-04-01"]
    results = _run(tmp_path, FIXTURE_MEMBERSHIP, replay_dates=replay_dates)
    replay_df = results["pit_coverage_by_replay_date"]
    assert isinstance(replay_df, pd.DataFrame)
    assert list(replay_df.columns) == REPLAY_COVERAGE_COLUMNS
    assert len(replay_df) == 2
    assert replay_df["coverage_rate"].min() == 1.0
    readiness = results["pit_readiness_report"]
    assert isinstance(readiness, dict)
    assert readiness["replay_date_coverage_rate"] == 1.0


def test_effective_date_ranges_evaluated(tmp_path: Path) -> None:
    (tmp_path / "universe.txt").write_text("AAA\n", encoding="utf-8")
    partial = tmp_path / "partial.csv"
    partial.write_text(
        "ticker,effective_from,effective_to,universe,source,source_as_of_date,notes\n"
        "AAA,2022-05-01,2026-12-31,fixture,manual,2026-01-01,late entry\n",
        encoding="utf-8",
    )
    results = _run(tmp_path, partial, replay_dates=["2022-03-01", "2022-06-01"])
    replay_df = results["pit_coverage_by_replay_date"]
    assert isinstance(replay_df, pd.DataFrame)
    march = replay_df[replay_df["replay_date"] == "2022-03-01"].iloc[0]
    june = replay_df[replay_df["replay_date"] == "2022-06-01"].iloc[0]
    assert march["pit_coverage_status"] == "MISSING"
    assert june["pit_coverage_status"] == "COVERED"


def test_overlap_detected_in_validation_issues(tmp_path: Path) -> None:
    overlap = tmp_path / "overlap.csv"
    overlap.write_text(
        "ticker,effective_from,effective_to,universe,source,source_as_of_date,notes\n"
        "AAA,2022-01-01,2024-12-31,fixture,manual,2026-01-01,a\n"
        "AAA,2024-06-01,2026-12-31,fixture,manual,2026-01-01,b\n",
        encoding="utf-8",
    )
    (tmp_path / "universe.txt").write_text("AAA\n", encoding="utf-8")
    results = _run(tmp_path, overlap, replay_dates=["2022-03-01"])
    issues = results["pit_membership_validation_issues"]
    assert isinstance(issues, pd.DataFrame)
    assert list(issues.columns) == ISSUE_COLUMNS
    overlap_issues = issues[issues["issue_type"] == "OVERLAPPING_EFFECTIVE_RANGE"]
    assert not overlap_issues.empty


def test_missing_source_detected(tmp_path: Path) -> None:
    no_source = tmp_path / "no_source.csv"
    no_source.write_text(
        "ticker,effective_from,effective_to,universe,source,source_as_of_date,notes\n"
        "AAA,2022-01-01,2026-12-31,fixture,,2026-01-01,missing source\n",
        encoding="utf-8",
    )
    (tmp_path / "universe.txt").write_text("AAA\n", encoding="utf-8")
    results = _run(tmp_path, no_source, replay_dates=["2022-03-01"])
    issues = results["pit_membership_validation_issues"]
    assert isinstance(issues, pd.DataFrame)
    assert not issues[issues["issue_type"] == "MISSING_SOURCE"].empty


def test_synthetic_source_not_production_ready(tmp_path: Path) -> None:
    (tmp_path / "universe.txt").write_text("AAA\nBBB\nCCC\n", encoding="utf-8")
    results = _run(tmp_path, FIXTURE_MEMBERSHIP, replay_dates=["2022-03-01"])
    readiness = results["pit_readiness_report"]
    assert isinstance(readiness, dict)
    assert readiness["synthetic_source_detected"] is True
    assert readiness["production_dataset_available"] is False
    assert readiness["readiness_verdict"] == "PIT_DATASET_SYNTHETIC_ONLY"
    assert readiness["pit_gate_status"] == "BLOCKED"
    issues = results["pit_membership_validation_issues"]
    assert isinstance(issues, pd.DataFrame)
    assert not issues[issues["issue_type"] == "SYNTHETIC_SOURCE_NOT_PRODUCTION_READY"].empty


def test_missing_ticker_membership_gap_in_outputs(tmp_path: Path) -> None:
    (tmp_path / "universe.txt").write_text("AAA\nZZZ\n", encoding="utf-8")
    results = _run(tmp_path, FIXTURE_MEMBERSHIP, replay_dates=["2022-03-01"])
    gap = results["pit_membership_gap_report"]
    assert isinstance(gap, pd.DataFrame)
    zzz = gap[gap["ticker"] == "ZZZ"]
    assert not zzz.empty
    assert zzz.iloc[0]["gap_type"] == "MISSING_TICKER_MEMBERSHIP"
    issues = results["pit_membership_validation_issues"]
    assert isinstance(issues, pd.DataFrame)
    assert not issues[issues["issue_type"] == "MISSING_TICKER_MEMBERSHIP"].empty


def test_forbidden_language_absent(tmp_path: Path) -> None:
    results = _run(tmp_path, FIXTURE_MEMBERSHIP, replay_dates=["2022-03-01"])
    readiness = results["pit_readiness_report"]
    assert isinstance(readiness, dict)
    assert not contains_forbidden_action_language(json.dumps(readiness))


def test_production_scoring_files_unchanged() -> None:
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in PROTECTED_SCORING_FILES}
    _run(Path("."), FIXTURE_MEMBERSHIP, replay_dates=["2022-03-01"])
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in PROTECTED_SCORING_FILES}
    assert before == after
