from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.stock_scoring.config import FundamentalDataConfig, ScoringConfig
from src.stock_scoring.fundamentals import (
    FUNDAMENTAL_SNAPSHOT_COLUMNS,
    STATUS_AVAILABLE,
    STATUS_INVALID_INPUT_SCHEMA,
    STATUS_MISSING_INPUT_FILE,
    STATUS_MISSING_TICKER_DATA,
    STATUS_PARTIAL,
    build_fundamental_exports,
    write_fundamental_coverage_report,
    write_fundamental_snapshot,
)

FORBIDDEN_TERMS = [
    "buy",
    "sell",
    "recommendation",
    "undervalued",
    "overvalued",
    "cheap",
    "expensive",
    "alpha",
    "profit",
]

FIXTURE_CSV = Path("tests/fixtures/stock_scoring/fundamentals.csv")


def _scores(tickers: list[str] | None = None) -> pd.DataFrame:
    tickers = tickers or ["AAA", "BBB", "DDD"]
    return pd.DataFrame(
        {
            "run_date": ["2026-05-28"] * len(tickers),
            "universe": ["fixture"] * len(tickers),
            "universe_display_name": ["Fixture Universe"] * len(tickers),
            "benchmark": ["SPY"] * len(tickers),
            "ticker": tickers,
        }
    )


def _config(input_file: Path, tmp_path: Path) -> ScoringConfig:
    return ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=Path("."),
        benchmark_dir=Path("."),
        output_dir=tmp_path,
        fundamental_data=FundamentalDataConfig(
            enabled=True,
            input_file=str(input_file),
            output_snapshot_file="fundamental_snapshot.csv",
            coverage_report_file="fundamental_coverage_report.json",
        ),
    )


def _metadata() -> dict:
    return {"run_date": "2026-05-28", "generated_at": "2026-05-28T00:00:00+00:00"}


def test_missing_input_file_produces_schema_and_status(tmp_path: Path) -> None:
    missing = tmp_path / "missing_fundamentals.csv"
    config = _config(missing, tmp_path)

    snapshot, coverage = build_fundamental_exports(config, _scores(["AAA"]), _metadata(), config.fundamental_data)

    assert list(snapshot.columns) == FUNDAMENTAL_SNAPSHOT_COLUMNS
    assert snapshot.iloc[0]["fundamental_data_status"] == STATUS_MISSING_INPUT_FILE
    assert coverage["input_status"] == "MISSING_INPUT_FILE"
    assert bool(snapshot.iloc[0]["has_fundamental_data"]) is False


def test_input_csv_reads_ticker_column(tmp_path: Path) -> None:
    path = tmp_path / "fundamentals.csv"
    path.write_text("ticker,pe_ratio\nAAA,10.0\n", encoding="utf-8")
    config = _config(path, tmp_path)

    snapshot, coverage = build_fundamental_exports(config, _scores(["AAA"]), _metadata(), config.fundamental_data)

    assert coverage["input_status"] == "LOADED"
    assert snapshot.iloc[0]["ticker"] == "AAA"
    assert float(snapshot.iloc[0]["pe_ratio"]) == pytest.approx(10.0)


def test_missing_ticker_data_status(tmp_path: Path) -> None:
    path = tmp_path / "fundamentals.csv"
    path.write_text("ticker,pe_ratio\nAAA,10.0\n", encoding="utf-8")
    config = _config(path, tmp_path)

    snapshot, _ = build_fundamental_exports(config, _scores(["AAA", "ZZZ"]), _metadata(), config.fundamental_data)
    zzz = snapshot[snapshot["ticker"] == "ZZZ"].iloc[0]

    assert zzz["fundamental_data_status"] == STATUS_MISSING_TICKER_DATA


def test_partial_fundamental_status_from_fixture(tmp_path: Path) -> None:
    config = _config(FIXTURE_CSV, tmp_path)

    snapshot, _ = build_fundamental_exports(config, _scores(["BBB"]), _metadata(), config.fundamental_data)
    row = snapshot.iloc[0]

    assert row["fundamental_data_status"] == STATUS_PARTIAL
    assert bool(row["has_fundamental_data"]) is True
    assert "forward_pe" in str(row["missing_fundamental_fields"])


def test_available_fundamental_status_from_fixture(tmp_path: Path) -> None:
    config = _config(FIXTURE_CSV, tmp_path)

    snapshot, _ = build_fundamental_exports(config, _scores(["AAA"]), _metadata(), config.fundamental_data)
    row = snapshot.iloc[0]

    assert row["fundamental_data_status"] == STATUS_AVAILABLE
    assert row["missing_fundamental_fields"] == ""
    assert bool(row["has_fundamental_data"]) is True


def test_missing_fundamental_fields_list(tmp_path: Path) -> None:
    path = tmp_path / "fundamentals.csv"
    path.write_text(
        "ticker,market_cap,pe_ratio,roe\nBBB,500000000,22.0,0.11\n",
        encoding="utf-8",
    )
    config = _config(path, tmp_path)

    snapshot, _ = build_fundamental_exports(config, _scores(["BBB"]), _metadata(), config.fundamental_data)
    missing = str(snapshot.iloc[0]["missing_fundamental_fields"])

    assert "forward_pe" in missing
    assert "revenue_growth" in missing


def test_coverage_report_counts(tmp_path: Path) -> None:
    config = _config(FIXTURE_CSV, tmp_path)

    snapshot, coverage = build_fundamental_exports(
        config,
        _scores(["AAA", "BBB", "DDD"]),
        _metadata(),
        config.fundamental_data,
    )

    assert coverage["ticker_count"] == 3
    assert coverage["available_count"] == 1
    assert coverage["partial_count"] == 1
    assert coverage["missing_count"] == 1
    assert coverage["coverage_rate"] == pytest.approx(2 / 3)
    assert "DDD" in coverage["missing_tickers"]
    assert coverage["missing_field_counts"]["pe_ratio"] >= 1
    assert snapshot.shape[0] == 3


def test_invalid_schema_when_ticker_column_missing(tmp_path: Path) -> None:
    path = tmp_path / "fundamentals.csv"
    path.write_text("symbol,pe_ratio\nAAA,10.0\n", encoding="utf-8")
    config = _config(path, tmp_path)

    snapshot, coverage = build_fundamental_exports(config, _scores(["AAA"]), _metadata(), config.fundamental_data)

    assert coverage["input_status"] == "INVALID_INPUT_SCHEMA"
    assert snapshot.iloc[0]["fundamental_data_status"] == STATUS_INVALID_INPUT_SCHEMA


def test_required_snapshot_columns(tmp_path: Path) -> None:
    config = _config(FIXTURE_CSV, tmp_path)
    snapshot, coverage = build_fundamental_exports(config, _scores(["AAA"]), _metadata(), config.fundamental_data)

    assert list(snapshot.columns) == FUNDAMENTAL_SNAPSHOT_COLUMNS
    assert "coverage_rate" in coverage
    assert "limitations" in coverage
    assert "data_sources" in coverage


def test_forbidden_language_not_in_module_or_dashboard_view() -> None:
    paths = [
        Path("src/stock_scoring/fundamentals.py"),
        Path("dashboard/views/fundamentals.py"),
    ]
    combined = "\n".join(path.read_text(encoding="utf-8").lower() for path in paths)
    for term in FORBIDDEN_TERMS:
        assert term not in combined


def test_write_empty_snapshot_schema(tmp_path: Path) -> None:
    path = tmp_path / "fundamental_snapshot.csv"

    write_fundamental_snapshot(path, pd.DataFrame())

    written = pd.read_csv(path)
    assert list(written.columns) == FUNDAMENTAL_SNAPSHOT_COLUMNS
    assert written.empty


def test_write_coverage_report_json(tmp_path: Path) -> None:
    path = tmp_path / "fundamental_coverage_report.json"
    report = {"coverage_rate": 0.5, "limitations": ["read-only"]}

    write_fundamental_coverage_report(path, report)

    assert path.exists()
