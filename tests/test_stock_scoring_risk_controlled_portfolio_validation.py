from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from src.stock_scoring.config import RiskControlledPortfolioValidationConfig, ScoringConfig
from src.stock_scoring.risk_controlled_portfolio_validation import (
    EQUITY_COLUMNS,
    SUMMARY_COLUMNS,
    TRADES_COLUMNS,
    apply_half_exposure_return,
    build_controlled_equity,
    build_controlled_summary,
    compute_drawdown_exposure,
    compute_period_exposure,
    compute_regime_exposure,
    run_risk_controlled_portfolio_validation,
    select_tickers_turnover_aware,
    select_tickers_with_sector_cap,
    update_risk_controlled_portfolio_validation,
)
from src.stock_scoring.score_return_validation import FORBIDDEN_LANGUAGE, VALIDATION_COMPLETED

PROTECTED_SCORING_FILES = [
    Path("src/stock_scoring/factors.py"),
    Path("src/stock_scoring/normalizer.py"),
    Path("src/stock_scoring/scoring_engine.py"),
    Path("src/stock_scoring/label_engine.py"),
]

GENERATED_AT = "2026-01-01T00:00:00+00:00"


def return_to_drawdown_ratio(total_return: float, max_drawdown: float) -> float | None:
    if max_drawdown >= 0:
        return None
    return total_return / abs(max_drawdown)


def _hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _regime_row(*, negative: bool = False, high_vol: bool = False) -> pd.Series:
    return pd.Series(
        {
            "regime_benchmark_60d_return": (
                "benchmark_60d_return_negative" if negative else "benchmark_60d_return_positive"
            ),
            "regime_volatility": "high_volatility" if high_vol else "low_volatility",
        }
    )


def _topn_row(
    *,
    run_date: str = "2022-01-31",
    horizon: int = 60,
    top_n: int = 5,
    cost_bps: int = 50,
    fwd: float = 0.10,
    bench: float = 0.02,
    tickers: str = "AAA,BBB,CCC,DDD,EEE",
) -> dict[str, object]:
    round_trip = 2.0 * cost_bps / 10_000.0
    return {
        "generated_at": GENERATED_AT,
        "ranking_model": "liquidity_heavy",
        "run_date": run_date,
        "horizon_days": horizon,
        "top_n": top_n,
        "cost_bps": cost_bps,
        "selected_tickers": tickers,
        "selected_count": len(tickers.split(",")),
        "completed_count": len(tickers.split(",")),
        "basket_forward_return": fwd,
        "basket_benchmark_forward_return": bench,
        "basket_excess_forward_return": fwd - bench,
        "basket_forward_return_after_cost": fwd - round_trip,
        "basket_excess_return_after_cost": fwd - bench - round_trip,
        "validation_status": VALIDATION_COMPLETED,
    }


def _detail_rows() -> pd.DataFrame:
    rows = []
    for idx, ticker in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"], start=1):
        rows.append(
            {
                "generated_at": GENERATED_AT,
                "ranking_model": "liquidity_heavy",
                "run_date": "2022-01-31",
                "universe": "fixture",
                "benchmark": "SPY",
                "ticker": ticker,
                "horizon_days": 60,
                "rank_by_model": idx,
                "ranking_score": 100 - idx,
                "production_final_score": 80.0,
                "label": "Watchlist",
                "forward_return": 0.08 + idx * 0.01,
                "benchmark_forward_return": 0.02,
                "excess_forward_return": 0.06 + idx * 0.01,
                "validation_status": VALIDATION_COMPLETED,
            }
        )
    return pd.DataFrame(rows)


def _benchmark_fixture() -> pd.DataFrame:
    dates = pd.bdate_range("2021-01-01", periods=400)
    close = pd.Series(range(100, 100 + len(dates)), dtype=float)
    return pd.DataFrame({"Date": dates, "Close": close})


def test_regime_filter_exposure_is_applied_correctly() -> None:
    assert compute_regime_exposure("skip_negative_benchmark_60d", _regime_row(negative=True)) == 0.0
    assert compute_regime_exposure("skip_negative_benchmark_60d", _regime_row(negative=False)) == 1.0
    assert compute_regime_exposure("half_exposure_high_volatility", _regime_row(high_vol=True)) == 0.5
    assert compute_regime_exposure("combined_regime_filter", _regime_row(negative=True, high_vol=True)) == 0.0
    assert compute_regime_exposure("combined_regime_filter", _regime_row(negative=True, high_vol=False)) == 0.5


def test_half_exposure_return_calculation_is_correct() -> None:
    assert apply_half_exposure_return(0.10, 0.5) == pytest.approx(0.05)
    assert apply_half_exposure_return(0.10, 0.0) == pytest.approx(0.0)


def test_drawdown_de_risking_works() -> None:
    assert compute_drawdown_exposure(-0.10) == 1.0
    assert compute_drawdown_exposure(-0.20) == 0.5
    assert compute_drawdown_exposure(-0.30) == 0.25
    assert compute_period_exposure("drawdown_de_risking", regime_row=None, current_drawdown=-0.20) == 0.5


def test_sector_cap_selection_works() -> None:
    ranked = ["A1", "A2", "A3", "B1", "B2", "C1"]
    sector_map = {"A1": "Tech", "A2": "Tech", "A3": "Tech", "B1": "Health", "B2": "Health", "C1": "Finance"}
    selected = select_tickers_with_sector_cap(ranked, top_n=5, max_sector_share=0.40, sector_map=sector_map)
    sectors = [sector_map[ticker] for ticker in selected]
    assert len(selected) == 5
    assert sectors.count("Tech") <= 2


def test_turnover_aware_selection_is_deterministic() -> None:
    ranked = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    first = select_tickers_turnover_aware(
        ranked, previous_tickers={"ZZZ"}, top_n=5, keep_threshold=10
    )
    second = select_tickers_turnover_aware(
        ranked, previous_tickers={"ZZZ"}, top_n=5, keep_threshold=10
    )
    assert first == second == ["AAA", "BBB", "CCC", "DDD", "EEE"]


def test_return_to_drawdown_ratio_is_correct() -> None:
    assert return_to_drawdown_ratio(0.40, -0.20) == pytest.approx(2.0)
    assert return_to_drawdown_ratio(0.10, 0.0) is None


def test_benchmark_comparison_in_summary() -> None:
    topn = pd.DataFrame(
        [
            _topn_row(run_date="2022-01-31", fwd=0.10, bench=0.02),
            _topn_row(run_date="2022-02-28", fwd=0.05, bench=0.01),
        ]
    )
    equity, _ = build_controlled_equity(
        topn,
        _detail_rows(),
        pd.DataFrame(
            {
                "run_date": ["2022-01-31", "2022-02-28"],
                "regime_benchmark_60d_return": [
                    "benchmark_60d_return_positive",
                    "benchmark_60d_return_positive",
                ],
                "regime_volatility": ["low_volatility", "low_volatility"],
            }
        ),
        {},
        GENERATED_AT,
        ("no_filter",),
    )
    summary = build_controlled_summary(equity, topn, GENERATED_AT)
    row = summary.iloc[0]
    assert row["benchmark_total_return"] == pytest.approx((1.02 * 1.01) - 1.0)
    assert row["excess_total_return"] == pytest.approx(float(row["total_return"]) - float(row["benchmark_total_return"]))


def test_empty_input_produces_valid_empty_report() -> None:
    config = RiskControlledPortfolioValidationConfig(enabled=True)
    results = run_risk_controlled_portfolio_validation(
        topn_df=pd.DataFrame(),
        detail_df=pd.DataFrame(),
        benchmark_df=pd.DataFrame(),
        sector_map={},
        generated_at=GENERATED_AT,
        config=config,
    )
    assert results["risk_controlled_portfolio_report"]["status"] == "INSUFFICIENT_INPUT"
    assert results["risk_controlled_portfolio_summary"].empty


def test_required_columns_exist() -> None:
    config = RiskControlledPortfolioValidationConfig(
        enabled=True,
        horizons=(60,),
        top_n_values=(5,),
        cost_bps_values=(50,),
        risk_control_rules=("no_filter", "drawdown_de_risking"),
    )
    topn = pd.DataFrame([_topn_row()])
    results = run_risk_controlled_portfolio_validation(
        topn_df=topn,
        detail_df=_detail_rows(),
        benchmark_df=_benchmark_fixture(),
        sector_map={"AAA": "Tech", "BBB": "Tech", "CCC": "Health"},
        generated_at=GENERATED_AT,
        config=config,
    )
    assert list(results["risk_controlled_portfolio_equity"].columns) == EQUITY_COLUMNS
    assert list(results["risk_controlled_portfolio_trades"].columns) == TRADES_COLUMNS
    assert list(results["risk_controlled_portfolio_summary"].columns) == SUMMARY_COLUMNS


def test_forbidden_language_not_in_report() -> None:
    config = RiskControlledPortfolioValidationConfig(
        enabled=True,
        horizons=(60,),
        top_n_values=(5,),
        cost_bps_values=(50,),
        risk_control_rules=("no_filter",),
    )
    results = run_risk_controlled_portfolio_validation(
        topn_df=pd.DataFrame([_topn_row()]),
        detail_df=_detail_rows(),
        benchmark_df=_benchmark_fixture(),
        sector_map={},
        generated_at=GENERATED_AT,
        config=config,
    )
    report = results["risk_controlled_portfolio_report"]
    text_parts = [
        *(str(item) for item in report.get("liquidity_heavy_risk_findings", [])),
        *(str(item) for item in report.get("no_risk_no_pullback_risk_findings", [])),
        *(str(item) for item in report.get("weak_findings", [])),
        *(str(item) for item in report.get("promising_findings", [])),
        *(str(item) for item in report.get("limitations", [])),
        *(str(item) for item in report.get("interpretation_guardrails", [])),
        *(str(item) for item in report.get("do_not_change_yet", [])),
    ]
    report_text = " ".join(text_parts).lower()
    for token in FORBIDDEN_LANGUAGE:
        if token == "investment advice":
            continue
        assert token not in report_text


def test_model_scoring_files_are_unchanged_after_validation_run(tmp_path: Path) -> None:
    before = _hashes(PROTECTED_SCORING_FILES)
    topn = pd.DataFrame([_topn_row()])
    topn.to_csv(tmp_path / "ranking_strategy_topn.csv", index=False)
    _detail_rows().to_csv(tmp_path / "ranking_strategy_validation_detail.csv", index=False)
    config = ScoringConfig(
        universe="fixture",
        benchmark="SPY",
        ticker_file=None,
        data_dir=tmp_path,
        benchmark_dir=tmp_path,
        output_dir=tmp_path,
        risk_controlled_portfolio_validation=RiskControlledPortfolioValidationConfig(
            enabled=True,
            horizons=(60,),
            top_n_values=(5,),
            cost_bps_values=(50,),
            risk_control_rules=("no_filter",),
        ),
    )
    update_risk_controlled_portfolio_validation(config, GENERATED_AT)
    after = _hashes(PROTECTED_SCORING_FILES)
    assert before == after
    report = json.loads((tmp_path / "risk_controlled_portfolio_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "SUCCESS"
