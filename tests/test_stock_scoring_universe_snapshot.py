from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.stock_scoring.config import ScoringConfig, UniverseTrackingConfig
from src.stock_scoring.universe_snapshot import (
    MODE_HISTORICAL_MEMBERSHIP_FILE,
    MODE_LOCAL_SNAPSHOT,
    PIT_HISTORICAL_CONFIGURED,
    PIT_HISTORICAL_MISSING,
    PIT_INVALID_HISTORICAL,
    PIT_LOCAL_SNAPSHOT_ONLY,
    SURVIVORSHIP_CONTROLLED,
    SURVIVORSHIP_NOT_CONTROLLED,
    SURVIVORSHIP_PARTIAL,
    build_universe_tracking,
    normalize_tickers,
    ticker_hash,
    update_universe_tracking_exports,
    write_point_in_time_report,
    write_universe_snapshot,
)

FORBIDDEN_TERMS = [
    "buy",
    "sell",
    "recommendation",
    "point-in-time correct",
    "point in time correct",
    "guaranteed",
    "alpha",
    "profit",
    "undervalued",
    "overvalued",
]

HISTORICAL_FIXTURE = Path("tests/fixtures/stock_scoring/historical_membership.csv")


def _config(
    tmp_path: Path,
    *,
    mode: str = MODE_LOCAL_SNAPSHOT,
    historical_file: str | None = None,
    universe_as_of_date: str | None = None,
) -> ScoringConfig:
    return ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=tmp_path / "tickers.txt",
        data_dir=tmp_path / "market",
        benchmark_dir=tmp_path / "benchmarks",
        output_dir=tmp_path / "out",
        universe_tracking=UniverseTrackingConfig(
            enabled=True,
            point_in_time_mode=mode,
            universe_as_of_date=universe_as_of_date,
            universe_source="data/tickers_fixture.txt",
            historical_membership_file=historical_file,
            output_snapshot_file="universe_snapshot.json",
            output_report_file="point_in_time_report.json",
        ),
    )


def _metadata() -> dict:
    return {
        "run_date": "2026-05-28",
        "generated_at": "2026-05-28T00:00:00+00:00",
    }


def _market_data(available: list[str]) -> dict[str, pd.DataFrame]:
    frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-01-01"]),
            "Open": [1.0],
            "High": [1.0],
            "Low": [1.0],
            "Close": [1.0],
            "Volume": [1000.0],
        }
    )
    return {ticker: frame.copy() for ticker in available}


def test_normalize_tickers_and_deterministic_hash() -> None:
    tickers = normalize_tickers(["bbb", "aaa", "AAA", "  ccc  "])

    assert tickers == ["AAA", "BBB", "CCC"]
    assert ticker_hash(["bbb", "aaa"]) == ticker_hash(["AAA", "BBB"])
    assert ticker_hash(["AAA", "BBB"]) != ticker_hash(["AAA", "CCC"])


def test_local_snapshot_mode_statuses(tmp_path: Path) -> None:
    config = _config(tmp_path)

    snapshot, report, metadata_fields = build_universe_tracking(
        config,
        ["AAA", "BBB"],
        _metadata(),
        _market_data(["AAA", "BBB"]),
        pd.DataFrame({"Date": [1], "Close": [1]}),
    )

    assert snapshot["point_in_time_status"] == PIT_LOCAL_SNAPSHOT_ONLY
    assert snapshot["survivorship_risk_status"] == SURVIVORSHIP_NOT_CONTROLLED
    assert metadata_fields["point_in_time_status"] == PIT_LOCAL_SNAPSHOT_ONLY
    assert report["point_in_time_status"] == PIT_LOCAL_SNAPSHOT_ONLY


def test_market_data_availability_counts(tmp_path: Path) -> None:
    config = _config(tmp_path)

    _, report, _ = build_universe_tracking(
        config,
        ["AAA", "BBB", "CCC"],
        _metadata(),
        _market_data(["AAA", "CCC"]),
        None,
    )

    assert report["market_data_available_count"] == 2
    assert report["market_data_missing_count"] == 1


def test_missing_market_data_ticker_list(tmp_path: Path) -> None:
    config = _config(tmp_path)

    snapshot, _, _ = build_universe_tracking(
        config,
        ["AAA", "BBB"],
        _metadata(),
        _market_data(["AAA"]),
        None,
    )

    assert snapshot["missing_from_market_data"] == ["BBB"]
    assert snapshot["available_in_market_data"] == ["AAA"]


def test_benchmark_availability_flag(tmp_path: Path) -> None:
    config = _config(tmp_path)
    benchmark = pd.DataFrame(
        {
            "Date": pd.to_datetime(["2026-01-01"]),
            "Open": [1.0],
            "High": [1.0],
            "Low": [1.0],
            "Close": [1.0],
            "Volume": [1000.0],
        }
    )

    snapshot, report, _ = build_universe_tracking(config, ["AAA"], _metadata(), {}, benchmark)

    assert snapshot["benchmark_available"] is True
    assert report["benchmark_available"] is True


def test_historical_membership_missing_status(tmp_path: Path) -> None:
    missing = tmp_path / "missing_membership.csv"
    config = _config(
        tmp_path,
        mode=MODE_HISTORICAL_MEMBERSHIP_FILE,
        historical_file=str(missing),
    )

    snapshot, report, _ = build_universe_tracking(config, ["AAA"], _metadata(), {}, None)

    assert snapshot["point_in_time_status"] == PIT_HISTORICAL_MISSING
    assert report["historical_membership_available"] is False
    assert snapshot["survivorship_risk_status"] == SURVIVORSHIP_NOT_CONTROLLED


def test_historical_membership_configured_and_partial(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        mode=MODE_HISTORICAL_MEMBERSHIP_FILE,
        historical_file=str(HISTORICAL_FIXTURE),
        universe_as_of_date="2026-05-01",
    )

    snapshot, report, _ = build_universe_tracking(
        config,
        ["AAA", "BBB", "ZZZ"],
        _metadata(),
        _market_data(["AAA", "BBB", "ZZZ"]),
        None,
    )

    assert snapshot["point_in_time_status"] == PIT_HISTORICAL_CONFIGURED
    assert report["historical_membership_available"] is True
    assert snapshot["survivorship_risk_status"] == SURVIVORSHIP_PARTIAL
    assert any("not present" in warning for warning in report["warnings"])


def test_historical_membership_controlled_when_all_present(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        mode=MODE_HISTORICAL_MEMBERSHIP_FILE,
        historical_file=str(HISTORICAL_FIXTURE),
        universe_as_of_date="2026-05-01",
    )

    snapshot, _, _ = build_universe_tracking(config, ["AAA", "BBB"], _metadata(), {}, None)

    assert snapshot["point_in_time_status"] == PIT_HISTORICAL_CONFIGURED
    assert snapshot["survivorship_risk_status"] == SURVIVORSHIP_CONTROLLED


def test_invalid_historical_membership_schema(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid_membership.csv"
    invalid.write_text("symbol,as_of_date\nAAA,2026-05-01\n", encoding="utf-8")
    config = _config(
        tmp_path,
        mode=MODE_HISTORICAL_MEMBERSHIP_FILE,
        historical_file=str(invalid),
    )

    snapshot, report, _ = build_universe_tracking(config, ["AAA"], _metadata(), {}, None)

    assert snapshot["point_in_time_status"] == PIT_INVALID_HISTORICAL
    assert snapshot["survivorship_risk_status"] == SURVIVORSHIP_NOT_CONTROLLED
    assert any("invalid" in warning.lower() for warning in report["warnings"])


def test_required_json_fields_written(tmp_path: Path) -> None:
    config = _config(tmp_path)

    paths, metadata_fields = update_universe_tracking_exports(
        config,
        ["AAA"],
        _metadata(),
        _market_data(["AAA"]),
        None,
    )

    snapshot = json.loads(paths["universe_snapshot"].read_text(encoding="utf-8"))
    report = json.loads(paths["point_in_time_report"].read_text(encoding="utf-8"))

    assert paths["universe_snapshot"].name == "universe_snapshot.json"
    assert paths["point_in_time_report"].name == "point_in_time_report.json"
    assert "ticker_hash" in snapshot
    assert "limitations" in snapshot
    assert "recommended_next_steps" in report
    assert metadata_fields["survivorship_risk_status"] == SURVIVORSHIP_NOT_CONTROLLED


def test_write_helpers_create_files(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "universe_snapshot.json"
    report_path = tmp_path / "point_in_time_report.json"
    payload = {"universe": "fixture", "ticker_count": 0}

    write_universe_snapshot(snapshot_path, payload)
    write_point_in_time_report(report_path, payload)

    assert json.loads(snapshot_path.read_text(encoding="utf-8"))["universe"] == "fixture"


def test_forbidden_language_not_in_module_or_dashboard_view() -> None:
    paths = [
        Path("src/stock_scoring/universe_snapshot.py"),
        Path("dashboard/views/universe_snapshot.py"),
    ]
    combined = "\n".join(path.read_text(encoding="utf-8").lower() for path in paths)
    for term in FORBIDDEN_TERMS:
        assert term not in combined
