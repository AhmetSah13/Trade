from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.stock_scoring.config import DataExpansionReviewConfig, ScoringConfig
from src.stock_scoring.pit_membership import (
    GAP_COLUMNS,
    MEMBERSHIP_STATUS_INVALID_SCHEMA,
    MEMBERSHIP_STATUS_MISSING,
    MEMBERSHIP_STATUS_VALID,
    build_historical_membership_quality_report,
    build_pit_membership_gap_report,
    count_overlapping_membership_rows,
    load_historical_membership_file,
)
from src.stock_scoring.data_expansion_review import contains_forbidden_action_language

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


def test_missing_membership_file_status_and_blocked_gate(tmp_path: Path) -> None:
    report = build_historical_membership_quality_report(
        config=_config(tmp_path),
        review_config=DataExpansionReviewConfig(
            historical_membership_file=str(tmp_path / "missing.csv")
        ),
        generated_at=GENERATED_AT,
    )
    assert report["historical_membership_status"] == MEMBERSHIP_STATUS_MISSING
    assert report["pit_gate_status"] == "BLOCKED"


def test_invalid_schema_membership_blocked(tmp_path: Path) -> None:
    bad = tmp_path / "bad_membership.csv"
    bad.write_text("ticker,as_of_date\nAAA,2022-01-01\n", encoding="utf-8")
    frame, status, _ = load_historical_membership_file(bad)
    assert status == MEMBERSHIP_STATUS_INVALID_SCHEMA
    report = build_historical_membership_quality_report(
        config=_config(tmp_path, bad),
        review_config=DataExpansionReviewConfig(historical_membership_file=str(bad)),
        generated_at=GENERATED_AT,
    )
    assert report["historical_membership_status"] == MEMBERSHIP_STATUS_INVALID_SCHEMA
    assert report["pit_gate_status"] == "BLOCKED"


def test_valid_fixture_coverage_computed(tmp_path: Path) -> None:
    (tmp_path / "universe.txt").write_text("AAA\nBBB\nCCC\n", encoding="utf-8")
    pd.DataFrame({"run_date": ["2022-03-01", "2022-04-01"], "ticker": ["AAA", "BBB"]}).to_csv(
        tmp_path / "historical_replay_scores.csv",
        index=False,
    )
    report = build_historical_membership_quality_report(
        config=_config(tmp_path, FIXTURE_MEMBERSHIP),
        review_config=DataExpansionReviewConfig(
            historical_membership_file=str(FIXTURE_MEMBERSHIP),
            universe_file=str(tmp_path / "universe.txt"),
        ),
        generated_at=GENERATED_AT,
    )
    assert report["historical_membership_status"] == MEMBERSHIP_STATUS_VALID
    assert report["schema_valid"] is True
    assert report["row_count"] == 3
    assert report["ticker_coverage_rate"] == 1.0


def test_effective_date_range_processed(tmp_path: Path) -> None:
    frame, status, _ = load_historical_membership_file(FIXTURE_MEMBERSHIP)
    assert status == MEMBERSHIP_STATUS_VALID
    assert frame["effective_from"].notna().all()
    assert frame["effective_to"].notna().all()


def test_overlap_membership_detected(tmp_path: Path) -> None:
    overlap = tmp_path / "overlap.csv"
    overlap.write_text(
        "ticker,effective_from,effective_to,universe,source,source_as_of_date,notes\n"
        "AAA,2022-01-01,2024-12-31,fixture,manual,2026-01-01,a\n"
        "AAA,2024-06-01,2026-12-31,fixture,manual,2026-01-01,b\n",
        encoding="utf-8",
    )
    frame, status, _ = load_historical_membership_file(overlap)
    assert status == MEMBERSHIP_STATUS_VALID
    assert count_overlapping_membership_rows(frame) >= 1


def test_missing_ticker_membership_gap_reported(tmp_path: Path) -> None:
    (tmp_path / "universe.txt").write_text("AAA\nZZZ\n", encoding="utf-8")
    gap = build_pit_membership_gap_report(
        config=_config(tmp_path, FIXTURE_MEMBERSHIP),
        review_config=DataExpansionReviewConfig(
            historical_membership_file=str(FIXTURE_MEMBERSHIP),
            universe_file=str(tmp_path / "universe.txt"),
        ),
        generated_at=GENERATED_AT,
        replay_dates=["2022-03-01"],
    )
    assert list(gap.columns) == GAP_COLUMNS
    zzz = gap[gap["ticker"] == "ZZZ"]
    assert not zzz.empty
    assert zzz.iloc[0]["gap_type"] == "MISSING_TICKER_MEMBERSHIP"


def test_synthetic_fixture_keeps_pit_gate_blocked(tmp_path: Path) -> None:
    report = build_historical_membership_quality_report(
        config=_config(tmp_path, FIXTURE_MEMBERSHIP),
        review_config=DataExpansionReviewConfig(historical_membership_file=str(FIXTURE_MEMBERSHIP)),
        generated_at=GENERATED_AT,
    )
    assert report["pit_gate_status"] == "BLOCKED"
    assert report["survivorship_risk_status"] == "NOT_CONTROLLED"


def test_forbidden_language_absent_in_membership_reports(tmp_path: Path) -> None:
    report = build_historical_membership_quality_report(
        config=_config(tmp_path, FIXTURE_MEMBERSHIP),
        review_config=DataExpansionReviewConfig(historical_membership_file=str(FIXTURE_MEMBERSHIP)),
        generated_at=GENERATED_AT,
    )
    assert not contains_forbidden_action_language(json.dumps(report))


def test_production_scoring_files_unchanged() -> None:
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in PROTECTED_SCORING_FILES}
    build_historical_membership_quality_report(
        config=_config(Path("."), FIXTURE_MEMBERSHIP),
        review_config=DataExpansionReviewConfig(historical_membership_file=str(FIXTURE_MEMBERSHIP)),
        generated_at=GENERATED_AT,
    )
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in PROTECTED_SCORING_FILES}
    assert before == after
