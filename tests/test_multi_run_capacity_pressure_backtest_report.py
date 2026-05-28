import json
from pathlib import Path

import pandas as pd

from src.multi_run_capacity_pressure_backtest_report import main


def _write_dataset(path: Path, rows):
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def test_smoke_writes_json_and_md(tmp_path: Path):
    reports = tmp_path / "reports"
    state = tmp_path / "state"
    reports.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)

    # 3 gün, 2 snapshot dosyası
    _write_dataset(
        reports / "execution_outcome_evaluation_dataset_20260401.csv",
        [
            {"ticker": "A", "signal_date": "2026-03-01", "risk_decision": "APPROVE", "ranking_score": 80, "realized_return": 0.01},
            {"ticker": "B", "signal_date": "2026-03-01", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 75, "realized_return": 0.02},
            {"ticker": "C", "signal_date": "2026-03-02", "risk_decision": "APPROVE", "ranking_score": 70, "realized_return": -0.01},
            {"ticker": "D", "signal_date": "2026-03-02", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 72, "realized_return": 0.03},
        ],
    )
    _write_dataset(
        reports / "execution_outcome_evaluation_dataset_20260402.csv",
        [
            {"ticker": "E", "signal_date": "2026-03-03", "risk_decision": "APPROVE", "ranking_score": 60, "realized_return": 0.00},
            {"ticker": "F", "signal_date": "2026-03-03", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 65, "realized_return": 0.01},
        ],
    )

    rc = main(["--state-dir", str(state), "--reports-dir", str(reports), "--lookback-runs", "30"])
    assert rc == 0
    assert (reports / "multi_run_capacity_pressure_backtest_report.json").exists()
    assert (reports / "multi_run_capacity_pressure_backtest_report.md").exists()
    payload = json.loads((reports / "multi_run_capacity_pressure_backtest_report.json").read_text(encoding="utf-8"))
    assert payload["executive_summary"]["dates_analyzed"] >= 3


def test_stability_persistent_signal_when_many_days_cap_better(tmp_path: Path):
    reports = tmp_path / "reports"
    state = tmp_path / "state"
    reports.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)

    # 5 gün; her gün capacity reject avg rr > approve avg rr
    rows = []
    for i in range(1, 6):
        d = f"2026-03-0{i}"
        rows.append({"ticker": f"A{i}", "signal_date": d, "risk_decision": "APPROVE", "ranking_score": 50, "realized_return": -0.01})
        rows.append(
            {
                "ticker": f"B{i}",
                "signal_date": d,
                "risk_decision": "REJECT",
                "normalized_risk_reason": "max_positions_reached",
                "risk_reject_class": "portfolio_capacity_reject",
                "ranking_score": 60,
                "realized_return": 0.02,
            }
        )
    _write_dataset(reports / "execution_outcome_evaluation_dataset_20260401.csv", rows)

    main(["--state-dir", str(state), "--reports-dir", str(reports), "--lookback-runs", "30"])
    payload = json.loads((reports / "multi_run_capacity_pressure_backtest_report.json").read_text(encoding="utf-8"))
    assert payload["stability_of_signal"]["assessment"] == "persistent_capacity_pressure_signal"


def test_counterfactual_plus_one_promising(tmp_path: Path):
    reports = tmp_path / "reports"
    state = tmp_path / "state"
    reports.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)

    # 4 gün; her gün capacity reject en iyi aday ve rr>0
    rows = []
    for i in range(1, 5):
        d = f"2026-03-1{i}"
        rows.append({"ticker": f"A{i}", "signal_date": d, "risk_decision": "APPROVE", "ranking_score": 10, "realized_return": -0.01})
        rows.append(
            {
                "ticker": f"B{i}",
                "signal_date": d,
                "risk_decision": "REJECT",
                "normalized_risk_reason": "max_positions_reached",
                "risk_reject_class": "portfolio_capacity_reject",
                "ranking_score": 99,
                "realized_return": 0.03,
            }
        )
    _write_dataset(reports / "execution_outcome_evaluation_dataset_20260401.csv", rows)
    main(["--state-dir", str(state), "--reports-dir", str(reports), "--lookback-runs", "30"])
    payload = json.loads((reports / "multi_run_capacity_pressure_backtest_report.json").read_text(encoding="utf-8"))
    assert payload["counterfactual_simulation_summary"]["plus_1_assessment"] == "promising"


def test_concentration_assessment_when_duplicate_tickers_high(tmp_path: Path):
    reports = tmp_path / "reports"
    state = tmp_path / "state"
    reports.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)

    # 3 gün; iki günde aynı ticker duplicate capacity reject
    rows = [
        {"ticker": "X", "signal_date": "2026-03-01", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 80, "realized_return": 0.01},
        {"ticker": "X", "signal_date": "2026-03-01", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 70, "realized_return": 0.00},
        {"ticker": "Y", "signal_date": "2026-03-02", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 60, "realized_return": 0.00},
        {"ticker": "Y", "signal_date": "2026-03-02", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 61, "realized_return": 0.00},
        {"ticker": "A", "signal_date": "2026-03-03", "risk_decision": "APPROVE", "ranking_score": 50, "realized_return": 0.0},
    ]
    _write_dataset(reports / "execution_outcome_evaluation_dataset_20260401.csv", rows)
    main(["--state-dir", str(state), "--reports-dir", str(reports), "--lookback-runs", "30"])
    payload = json.loads((reports / "multi_run_capacity_pressure_backtest_report.json").read_text(encoding="utf-8"))
    assert payload["concentration_patterns_over_time"]["assessment"] == "concentration_likely_contributes_to_capacity_pressure"


def test_recommendation_prefers_concentration_controls_when_concentration_strong(tmp_path: Path):
    reports = tmp_path / "reports"
    state = tmp_path / "state"
    reports.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)

    # En az 3 gün olacak şekilde, duplicate tickers ile konsantrasyon sinyali üret
    rows = [
        {"ticker": "X", "signal_date": "2026-03-01", "risk_decision": "APPROVE", "ranking_score": 10, "realized_return": 0.0},
        {"ticker": "X", "signal_date": "2026-03-01", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 90, "realized_return": 0.02},
        {"ticker": "X", "signal_date": "2026-03-01", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 89, "realized_return": 0.01},
        {"ticker": "Y", "signal_date": "2026-03-02", "risk_decision": "APPROVE", "ranking_score": 10, "realized_return": 0.0},
        {"ticker": "Y", "signal_date": "2026-03-02", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 90, "realized_return": 0.02},
        {"ticker": "Y", "signal_date": "2026-03-02", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 89, "realized_return": 0.01},
        {"ticker": "Z", "signal_date": "2026-03-03", "risk_decision": "APPROVE", "ranking_score": 10, "realized_return": 0.0},
        {"ticker": "Z", "signal_date": "2026-03-03", "risk_decision": "REJECT", "normalized_risk_reason": "max_positions_reached", "risk_reject_class": "portfolio_capacity_reject", "ranking_score": 90, "realized_return": 0.02},
    ]
    _write_dataset(reports / "execution_outcome_evaluation_dataset_20260401.csv", rows)
    main(["--state-dir", str(state), "--reports-dir", str(reports), "--lookback-runs", "30"])
    payload = json.loads((reports / "multi_run_capacity_pressure_backtest_report.json").read_text(encoding="utf-8"))
    assert payload["decision_recommendation"]["recommended_next_step"] == "improve_concentration_controls_before_capacity_change"


def test_history_snapshot_mode_uses_multiple_runs(tmp_path: Path):
    reports = tmp_path / "reports"
    history = reports / "history"
    state = tmp_path / "state"
    history.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)

    # ts1
    _write_dataset(
        history / "execution_outcome_evaluation_dataset_20260401_120000.csv",
        [
            {"ticker": "A", "signal_date": "2026-03-01", "risk_decision": "APPROVE", "ranking_score": 50, "realized_return": 0.0},
            {"ticker": "B", "signal_date": "2026-03-01", "risk_decision": "REJECT", "risk_reject_class": "portfolio_capacity_reject", "normalized_risk_reason": "max_positions_reached", "ranking_score": 60, "realized_return": 0.01},
        ],
    )
    (history / "execution_outcome_evaluation_summary_20260401_120000.json").write_text("{}", encoding="utf-8")
    # ts2
    _write_dataset(
        history / "execution_outcome_evaluation_dataset_20260402_120000.csv",
        [
            {"ticker": "C", "signal_date": "2026-03-02", "risk_decision": "APPROVE", "ranking_score": 52, "realized_return": -0.01},
            {"ticker": "D", "signal_date": "2026-03-02", "risk_decision": "REJECT", "risk_reject_class": "portfolio_capacity_reject", "normalized_risk_reason": "max_positions_reached", "ranking_score": 62, "realized_return": 0.02},
        ],
    )
    (history / "execution_outcome_evaluation_summary_20260402_120000.json").write_text("{}", encoding="utf-8")

    # Kök reports dosyası olsa bile history öncelikli olmalı
    _write_dataset(
        reports / "execution_outcome_evaluation_dataset.csv",
        [
            {"ticker": "X", "signal_date": "2026-01-01", "risk_decision": "APPROVE", "ranking_score": 1, "realized_return": 0.0},
        ],
    )

    main(["--state-dir", str(state), "--reports-dir", str(reports), "--lookback-runs", "30"])
    payload = json.loads((reports / "multi_run_capacity_pressure_backtest_report.json").read_text(encoding="utf-8"))
    assert payload["run_coverage"]["source_mode"] == "reports_history_snapshot_pairs"
    assert payload["run_coverage"]["runs_found"] > 1
    assert payload["run_coverage"]["dates_found"] >= 2


def test_history_empty_falls_back_to_root_reports_dataset(tmp_path: Path):
    reports = tmp_path / "reports"
    (reports / "history").mkdir(parents=True, exist_ok=True)  # boş history
    state = tmp_path / "state"
    reports.mkdir(parents=True, exist_ok=True)
    state.mkdir(parents=True, exist_ok=True)

    _write_dataset(
        reports / "execution_outcome_evaluation_dataset.csv",
        [
            {"ticker": "A", "signal_date": "2026-03-10", "risk_decision": "APPROVE", "ranking_score": 50, "realized_return": 0.01},
            {"ticker": "B", "signal_date": "2026-03-10", "risk_decision": "REJECT", "risk_reject_class": "portfolio_capacity_reject", "normalized_risk_reason": "max_positions_reached", "ranking_score": 55, "realized_return": 0.02},
        ],
    )

    main(["--state-dir", str(state), "--reports-dir", str(reports), "--lookback-runs", "30"])
    payload = json.loads((reports / "multi_run_capacity_pressure_backtest_report.json").read_text(encoding="utf-8"))
    assert payload["run_coverage"]["runs_found"] >= 1
    assert payload["run_coverage"]["source_mode"] in ("reports_dir_evaluator_datasets", "state_dir_best_effort_reconstruction")

