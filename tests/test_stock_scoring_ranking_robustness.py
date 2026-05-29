from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.stock_scoring.config import RankingRobustnessConfig, ScoringConfig
from src.stock_scoring.ranking_robustness import (
    OOS_COLUMNS,
    REGIME_COLUMNS,
    SECTOR_COLUMNS,
    YEARLY_COLUMNS,
    build_benchmark_regime_lookup,
    build_oos_robustness,
    build_regime_robustness,
    build_sector_robustness,
    build_yearly_robustness,
    compute_robustness_score_by_model,
    run_ranking_robustness,
    update_ranking_robustness,
)
from src.stock_scoring.score_return_validation import FORBIDDEN_LANGUAGE, VALIDATION_COMPLETED

PROTECTED_SCORING_FILES = [
    Path("src/stock_scoring/factors.py"),
    Path("src/stock_scoring/normalizer.py"),
    Path("src/stock_scoring/scoring_engine.py"),
    Path("src/stock_scoring/label_engine.py"),
]

GENERATED_AT = "2026-01-01T00:00:00+00:00"


def _hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _topn_row(
    *,
    model: str = "liquidity_heavy",
    run_date: str = "2022-06-30",
    horizon: int = 60,
    top_n: int = 5,
    cost_bps: int = 0,
    excess: float = 0.05,
    tickers: str = "AAA,BBB",
) -> dict[str, object]:
    after_cost = excess - (cost_bps / 10_000.0)
    return {
        "generated_at": GENERATED_AT,
        "ranking_model": model,
        "run_date": run_date,
        "horizon_days": horizon,
        "top_n": top_n,
        "cost_bps": cost_bps,
        "selected_tickers": tickers,
        "selected_count": len(tickers.split(",")),
        "completed_count": len(tickers.split(",")),
        "basket_forward_return": 0.06,
        "basket_benchmark_forward_return": 0.01,
        "basket_excess_forward_return": excess,
        "basket_forward_return_after_cost": 0.06 - (cost_bps / 10_000.0),
        "basket_excess_return_after_cost": after_cost,
        "validation_status": VALIDATION_COMPLETED,
    }


def _topn_fixture() -> pd.DataFrame:
    rows = [
        _topn_row(model="liquidity_heavy", run_date="2022-06-30", excess=0.08, cost_bps=0),
        _topn_row(model="liquidity_heavy", run_date="2022-09-30", excess=0.06, cost_bps=0),
        _topn_row(model="liquidity_heavy", run_date="2023-03-31", excess=0.04, cost_bps=0),
        _topn_row(model="liquidity_heavy", run_date="2025-02-28", excess=0.03, cost_bps=0),
        _topn_row(model="liquidity_heavy", run_date="2025-05-30", excess=0.02, cost_bps=50),
        _topn_row(
            model="production_final_score",
            run_date="2022-06-30",
            excess=0.01,
            cost_bps=0,
        ),
        _topn_row(
            model="production_final_score",
            run_date="2025-02-28",
            excess=0.005,
            cost_bps=50,
        ),
        _topn_row(
            model="no_risk_no_pullback",
            run_date="2022-06-30",
            excess=0.07,
            cost_bps=0,
            tickers="AAA,CCC",
        ),
    ]
    return pd.DataFrame(rows)


def _detail_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "run_date": "2022-06-30",
                "ranking_model": "liquidity_heavy",
                "ticker": "AAA",
                "horizon_days": 60,
                "excess_forward_return": 0.10,
            },
            {
                "run_date": "2022-06-30",
                "ranking_model": "liquidity_heavy",
                "ticker": "BBB",
                "horizon_days": 60,
                "excess_forward_return": 0.06,
            },
            {
                "run_date": "2022-06-30",
                "ranking_model": "no_risk_no_pullback",
                "ticker": "AAA",
                "horizon_days": 60,
                "excess_forward_return": 0.08,
            },
            {
                "run_date": "2022-06-30",
                "ranking_model": "no_risk_no_pullback",
                "ticker": "CCC",
                "horizon_days": 60,
                "excess_forward_return": 0.06,
            },
        ]
    )


def _benchmark_fixture() -> pd.DataFrame:
    dates = pd.bdate_range("2021-01-01", periods=900)
    close = pd.Series(range(100, 100 + len(dates)), index=dates, dtype=float)
    return pd.DataFrame({"Date": dates, "Close": close})


def test_yearly_aggregation_is_correct() -> None:
    topn = _topn_fixture()
    yearly = build_yearly_robustness(topn, GENERATED_AT)
    assert list(yearly.columns) == YEARLY_COLUMNS
    row_2022 = yearly[
        (yearly["ranking_model"] == "liquidity_heavy")
        & (yearly["year"] == 2022)
        & (yearly["horizon_days"] == 60)
        & (yearly["top_n"] == 5)
        & (yearly["cost_bps"] == 0)
    ].iloc[0]
    assert row_2022["completed_basket_count"] == 2
    assert row_2022["average_excess_return"] == pytest.approx(0.07)
    assert row_2022["positive_excess_basket_rate"] == pytest.approx(1.0)


def test_out_of_sample_split_is_correct() -> None:
    topn = _topn_fixture()
    oos = build_oos_robustness(topn, GENERATED_AT, "2025-01-01")
    assert list(oos.columns) == OOS_COLUMNS
    train = oos[
        (oos["ranking_model"] == "liquidity_heavy")
        & (oos["split_name"] == "train_dev")
        & (oos["cost_bps"] == 0)
    ].iloc[0]
    test = oos[
        (oos["ranking_model"] == "liquidity_heavy")
        & (oos["split_name"] == "out_of_sample")
        & (oos["cost_bps"] == 0)
    ].iloc[0]
    assert train["split_start"] == "2022-01-01"
    assert train["split_end"] == "2024-12-31"
    assert test["split_start"] == "2025-01-01"
    assert train["completed_basket_count"] == 3
    assert test["completed_basket_count"] == 1


def test_cost_adjusted_metrics_are_correct() -> None:
    topn = _topn_fixture()
    yearly = build_yearly_robustness(topn, GENERATED_AT)
    row = yearly[
        (yearly["ranking_model"] == "liquidity_heavy")
        & (yearly["year"] == 2025)
        & (yearly["cost_bps"] == 50)
    ].iloc[0]
    assert row["average_excess_return"] == pytest.approx(0.02)
    assert row["average_excess_return_after_cost"] == pytest.approx(0.015)


def test_regime_assignment_is_correct() -> None:
    topn = _topn_fixture()
    lookup = build_benchmark_regime_lookup(_benchmark_fixture())
    regime = build_regime_robustness(topn, lookup, GENERATED_AT)
    assert list(regime.columns) == REGIME_COLUMNS
    assert set(regime["regime_name"]) <= {
        "benchmark_60d_return_positive",
        "benchmark_60d_return_negative",
        "high_volatility",
        "low_volatility",
    }
    assert not regime.empty


def test_high_low_volatility_regime_is_correct() -> None:
    dates = pd.bdate_range("2021-01-01", periods=200)
    close = pd.Series(100.0, index=dates)
    close.iloc[120:] = close.iloc[120:].add(pd.Series(range(len(close) - 120), index=close.index[120:]))
    volatile = close.copy()
    volatile.iloc[150:170] = volatile.iloc[150:170] * (1.0 + pd.Series([0.05, -0.04] * 10, index=volatile.index[150:170]))
    benchmark = pd.DataFrame({"Date": dates, "Close": volatile})
    lookup = build_benchmark_regime_lookup(benchmark)
    assert "regime_volatility" in lookup.columns
    assert set(lookup["regime_volatility"].dropna()) <= {"high_volatility", "low_volatility"}


def test_sector_concentration_calculation_is_correct() -> None:
    topn = _topn_fixture()
    detail = _detail_fixture()
    sector_map = {"AAA": "Tech", "BBB": "Tech", "CCC": "Health"}
    sector = build_sector_robustness(topn, detail, sector_map, GENERATED_AT)
    assert list(sector.columns) == SECTOR_COLUMNS
    tech = sector[
        (sector["ranking_model"] == "liquidity_heavy")
        & (sector["sector"] == "Tech")
        & (sector["horizon_days"] == 60)
        & (sector["top_n"] == 5)
    ].iloc[0]
    assert tech["selected_count"] >= 1
    assert 0.0 < float(tech["selection_share"]) <= 1.0
    assert float(tech["average_excess_return"]) == pytest.approx(0.08)


def test_robustness_score_is_deterministic() -> None:
    topn = _topn_fixture()
    yearly = build_yearly_robustness(topn, GENERATED_AT)
    oos = build_oos_robustness(topn, GENERATED_AT, "2025-01-01")
    lookup = build_benchmark_regime_lookup(_benchmark_fixture())
    regime = build_regime_robustness(topn, lookup, GENERATED_AT)
    sector = build_sector_robustness(topn, _detail_fixture(), {"AAA": "Tech", "BBB": "Tech"}, GENERATED_AT)
    models = ("liquidity_heavy", "production_final_score", "no_risk_no_pullback")
    first = compute_robustness_score_by_model(
        yearly_df=yearly,
        oos_df=oos,
        regime_df=regime,
        sector_df=sector,
        models=models,
    )
    second = compute_robustness_score_by_model(
        yearly_df=yearly,
        oos_df=oos,
        regime_df=regime,
        sector_df=sector,
        models=models,
    )
    assert first == second
    assert all("robustness_score" in row for row in first)


def test_missing_input_produces_valid_empty_report() -> None:
    config = RankingRobustnessConfig(enabled=True)
    results = run_ranking_robustness(
        topn_df=pd.DataFrame(),
        detail_df=pd.DataFrame(),
        benchmark_df=pd.DataFrame(),
        sector_map={},
        generated_at=GENERATED_AT,
        config=config,
    )
    report = results["ranking_robustness_report"]
    assert report["status"] == "INSUFFICIENT_INPUT"
    assert results["ranking_robustness_yearly"].empty
    assert report["production_ready_for_scoring_change"] is False


def test_required_columns_exist() -> None:
    config = RankingRobustnessConfig(enabled=True)
    results = run_ranking_robustness(
        topn_df=_topn_fixture(),
        detail_df=_detail_fixture(),
        benchmark_df=_benchmark_fixture(),
        sector_map={"AAA": "Tech", "BBB": "Tech", "CCC": "Health"},
        generated_at=GENERATED_AT,
        config=config,
    )
    assert list(results["ranking_robustness_yearly"].columns) == YEARLY_COLUMNS
    assert list(results["ranking_robustness_oos"].columns) == OOS_COLUMNS
    assert list(results["ranking_robustness_regime"].columns) == REGIME_COLUMNS
    assert list(results["ranking_robustness_sector"].columns) == SECTOR_COLUMNS
    report = results["ranking_robustness_report"]
    for key in (
        "yearly_findings",
        "out_of_sample_findings",
        "regime_findings",
        "sector_concentration_findings",
        "robustness_score_by_model",
        "recommended_candidate_model",
        "weak_findings",
        "limitations",
        "interpretation_guardrails",
        "do_not_change_yet",
    ):
        assert key in report


def test_forbidden_language_not_in_report() -> None:
    config = RankingRobustnessConfig(enabled=True)
    results = run_ranking_robustness(
        topn_df=_topn_fixture(),
        detail_df=_detail_fixture(),
        benchmark_df=_benchmark_fixture(),
        sector_map={"AAA": "Tech", "BBB": "Tech"},
        generated_at=GENERATED_AT,
        config=config,
    )
    report = results["ranking_robustness_report"]
    text_parts = [
        *(str(item) for item in report.get("yearly_findings", [])),
        *(str(item) for item in report.get("out_of_sample_findings", [])),
        *(str(item) for item in report.get("regime_findings", [])),
        *(str(item) for item in report.get("sector_concentration_findings", [])),
        *(str(item) for item in report.get("weak_findings", [])),
        *(str(item) for item in report.get("limitations", [])),
        *(str(item) for item in report.get("interpretation_guardrails", [])),
        *(str(item) for item in report.get("do_not_change_yet", [])),
    ]
    report_text = " ".join(text_parts).lower()
    for token in FORBIDDEN_LANGUAGE:
        if token == "investment advice":
            continue
        assert token not in report_text


def test_model_scoring_files_are_unchanged_after_robustness_run(tmp_path: Path) -> None:
    before = _hashes(PROTECTED_SCORING_FILES)
    topn = _topn_fixture()
    topn.to_csv(tmp_path / "ranking_strategy_topn.csv", index=False)
    _detail_fixture().to_csv(tmp_path / "ranking_strategy_validation_detail.csv", index=False)
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path,
        ticker_categories_file=Path("data/ticker_categories.csv"),
        ranking_robustness=RankingRobustnessConfig(enabled=True, horizons=(60,), top_n_values=(5,), cost_bps_values=(0, 50)),
    )
    update_ranking_robustness(config, GENERATED_AT)
    after = _hashes(PROTECTED_SCORING_FILES)
    assert before == after
    report = json.loads((tmp_path / "ranking_robustness_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "SUCCESS"
