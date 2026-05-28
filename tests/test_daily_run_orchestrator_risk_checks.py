# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from src import daily_run_orchestrator as orchestrator
import src.execution_simulator as execution_simulator
import src.unified_decision_engine as unified_decision_engine


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_daily_orchestrator_refreshes_risk_checks_after_signal_sync(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    outputs_root = tmp_path / "outputs"
    daily_run_output = outputs_root / "daily_run"
    paper_state_dir = outputs_root / "paper_trading_pipeline"
    reports_dir = tmp_path / "reports"

    monkeypatch.setattr(orchestrator, "OUTPUTS_ROOT", outputs_root)
    monkeypatch.setattr(orchestrator, "DAILY_RUN_OUTPUT", daily_run_output)
    monkeypatch.setattr(
        orchestrator,
        "_cfg",
        {
            "unified_decision_engine": {"use_unified_decision_engine": True},
            "position": {"max_positions": 5},
            "execution": {"fixed_notional": 10_000.0},
        },
    )
    monkeypatch.setattr(
        orchestrator,
        "get_vix_reading",
        lambda use_cache=True: SimpleNamespace(
            value=12.0,
            regime=SimpleNamespace(value="NORMAL"),
            allow_new_positions=True,
            position_scale=1.0,
            message="ok",
        ),
    )
    monkeypatch.setattr(orchestrator, "run_preflight_checks", lambda *args, **kwargs: {"overall_status": "READY"})

    calls: list[str] = []

    def fake_run_module(module: str, args: list[str], cwd: Path, timeout_sec: int):
        calls.append(module)
        if module == "src.daily_signal_generator":
            _write_text(
                outputs_root / "daily_signals.csv",
                "signal_date,ticker,ranking_score\n2026-04-22,MSFT,1.0\n",
            )
            _write_text(outputs_root / "daily_signals.json", "[]\n")
        if module == "src.risk_engine":
            assert "--state-dir" in args
            state_dir = Path(args[args.index("--state-dir") + 1])
            _write_text(
                state_dir / "latest_risk_checks.csv",
                "ticker,decision,reason,ranking_score,position_weight_assumed,strategy_name\nMSFT,APPROVE,NONE,1.0,0.2,breakout\n",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(orchestrator, "_run_module", fake_run_module)

    def fake_make_unified_decision(*args, **kwargs):
        return SimpleNamespace(status="ALLOW")

    def fake_make_position_level_decisions(*args, **kwargs):
        return ([{"ticker": "MSFT", "status": "ALLOW", "signal_date": "2026-04-22"}], {"allowed_positions": 1})

    def fake_write_unified_decision_artifact(result, *, inputs=None, path=None, position_decisions=None, summary=None):
        out_path = Path(path)
        _write_text(out_path, '{"final":{"status":"ALLOW"}}\n')
        return out_path

    def fake_write_unified_position_decisions_csv(position_decisions, path=None):
        out_path = Path(path)
        _write_text(out_path, "ticker,status,signal_date\nMSFT,ALLOW,2026-04-22\n")
        return out_path

    monkeypatch.setattr(unified_decision_engine, "make_unified_decision", fake_make_unified_decision)
    monkeypatch.setattr(unified_decision_engine, "make_position_level_decisions", fake_make_position_level_decisions)
    monkeypatch.setattr(unified_decision_engine, "write_unified_decision_artifact", fake_write_unified_decision_artifact)
    monkeypatch.setattr(unified_decision_engine, "write_unified_position_decisions_csv", fake_write_unified_position_decisions_csv)

    def fake_load_execution_inputs(state_dir: Path):
        risk_df = pd.DataFrame([{"ticker": "MSFT", "decision": "APPROVE", "reason": "NONE"}])
        sig_df = pd.DataFrame([{"ticker": "MSFT", "signal_date": "2026-04-22", "ranking_score": 1.0}])
        return risk_df, sig_df, pd.DataFrame(), pd.DataFrame()

    def fake_get_approved_signals(risk_df, open_df, sig_df, guardrail_df=None):
        return pd.DataFrame(
            [
                {
                    "ticker": "MSFT",
                    "signal_date": "2026-04-22",
                    "strategy_name": "breakout",
                    "position_weight_assumed": 0.2,
                    "ranking_score": 1.0,
                }
            ]
        )

    def fake_run_execution_simulation(*args, **kwargs):
        order_log = pd.DataFrame([{"ticker": "MSFT", "signal_date": "2026-04-22", "order_status": "PLACED"}])
        execution_log = pd.DataFrame([{"ticker": "MSFT", "signal_date": "2026-04-22", "execution_status": "FAILED_DATA"}])
        approved_df = pd.DataFrame([{"ticker": "MSFT"}])
        metadata = {"total_approved": 1}
        return order_log, execution_log, approved_df, metadata

    def fake_write_outputs(state_dir: Path, order_log: pd.DataFrame, execution_log: pd.DataFrame):
        order_log.to_csv(Path(state_dir) / "order_log.csv", index=False)
        execution_log.to_csv(Path(state_dir) / "execution_log.csv", index=False)

    def fake_generate_report(*args, **kwargs):
        report_path = Path(args[-1])
        _write_text(report_path, "# fake execution report\n")

    monkeypatch.setattr(execution_simulator, "load_execution_inputs", fake_load_execution_inputs)
    monkeypatch.setattr(execution_simulator, "get_approved_signals", fake_get_approved_signals)
    monkeypatch.setattr(execution_simulator, "run_execution_simulation", fake_run_execution_simulation)
    monkeypatch.setattr(execution_simulator, "write_outputs", fake_write_outputs)
    monkeypatch.setattr(execution_simulator, "generate_report", fake_generate_report)

    cfg = orchestrator.DailyRunConfig(
        run_data_update=False,
        run_signal_generation=True,
        run_order_execution=False,
        run_paper_trading=False,
        run_monitoring=False,
        run_strategy_promotion=False,
        run_data_integrity_guard=False,
        output_dir=str(daily_run_output),
        paper_state_dir=str(paper_state_dir),
        ticker_file=str(tmp_path / "tickers.txt"),
    )

    summary = orchestrator.run_daily_orchestration(cfg)
    step_names = [s["step_name"] for s in summary["steps"]]

    assert "risk_checks" in step_names
    assert step_names.index("signal_generation") < step_names.index("risk_checks")
    assert "unified_decision" in step_names
    assert step_names.index("risk_checks") < step_names.index("unified_decision")
    assert "execution_simulation" in step_names
    assert step_names.index("unified_decision") < step_names.index("execution_simulation")
    risk_step = next(s for s in summary["steps"] if s["step_name"] == "risk_checks")
    assert risk_step["status"] == orchestrator.STATUS_SUCCESS
    unified_step = next(s for s in summary["steps"] if s["step_name"] == "unified_decision")
    assert unified_step["status"] == orchestrator.STATUS_SUCCESS
    execution_step = next(s for s in summary["steps"] if s["step_name"] == "execution_simulation")
    assert execution_step["status"] == orchestrator.STATUS_SUCCESS
    assert (paper_state_dir / "latest_risk_checks.csv").exists()
    assert (reports_dir / "unified_decision.json").exists()
    assert (reports_dir / "unified_position_decisions.csv").exists()
    assert (paper_state_dir / "order_log.csv").exists()
    assert (paper_state_dir / "execution_log.csv").exists()
    assert calls.index("src.daily_signal_generator") < calls.index("src.risk_engine")

    persisted = (daily_run_output / "daily_run_summary.json").read_text(encoding="utf-8")
    assert '"step_name": "risk_checks"' in persisted
    assert '"step_name": "unified_decision"' in persisted
    assert '"step_name": "execution_simulation"' in persisted
    assert (reports_dir / "evaluator_bundle_health.json").exists()


def test_daily_orchestrator_syncs_signals_today_with_latest_signals(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    outputs_root = tmp_path / "outputs"
    daily_run_output = outputs_root / "daily_run"
    paper_state_dir = outputs_root / "paper_trading_pipeline"

    monkeypatch.setattr(orchestrator, "OUTPUTS_ROOT", outputs_root)
    monkeypatch.setattr(orchestrator, "DAILY_RUN_OUTPUT", daily_run_output)

    monkeypatch.setattr(
        orchestrator,
        "get_vix_reading",
        lambda use_cache=True: SimpleNamespace(
            value=12.0,
            regime=SimpleNamespace(value="NORMAL"),
            allow_new_positions=True,
            position_scale=1.0,
            message="ok",
        ),
    )
    monkeypatch.setattr(orchestrator, "run_preflight_checks", lambda *args, **kwargs: {"overall_status": "READY"})

    def fake_run_module(module: str, args: list[str], cwd: Path, timeout_sec: int):
        if module == "src.daily_signal_generator":
            _write_text(
                outputs_root / "daily_signals.csv",
                "date,ticker,ranking_score\n2026-04-25,AAA,1.0\n2026-04-25,BBB,0.9\n2026-04-25,CCC,0.8\n"
                "2026-04-25,DDD,0.7\n2026-04-25,EEE,0.6\n2026-04-25,FFF,0.5\n",
            )
            _write_text(outputs_root / "daily_signals.json", "[]\n")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(orchestrator, "_run_module", fake_run_module)

    cfg = orchestrator.DailyRunConfig(
        run_data_update=False,
        run_signal_generation=True,
        run_order_execution=False,
        run_paper_trading=False,
        run_monitoring=False,
        run_strategy_promotion=False,
        run_data_integrity_guard=False,
        output_dir=str(daily_run_output),
        paper_state_dir=str(paper_state_dir),
        ticker_file=str(tmp_path / "tickers.txt"),
    )

    orchestrator.run_daily_orchestration(cfg)

    latest_path = paper_state_dir / "latest_signals.csv"
    today_path = paper_state_dir / "signals_today.csv"
    assert latest_path.exists() and latest_path.stat().st_size > 0
    assert today_path.exists() and today_path.stat().st_size > 0

    latest_df = pd.read_csv(latest_path)
    today_df = pd.read_csv(today_path)
    assert len(latest_df) == 6
    assert len(today_df) == 6


def test_daily_orchestrator_refreshes_signal_outcomes_before_evaluator_and_decision_report(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """
    Amaç:
    - Execution artefaktları üretildikten sonra orchestrator'ın signal_outcomes.csv'yi refresh etmesini,
      ardından evaluator ve daily_decision_report çağrılarının gelmesini doğrula.
    - Ağ/market data yok; ağır modüller mock.
    """
    monkeypatch.chdir(tmp_path)
    outputs_root = tmp_path / "outputs"
    daily_run_output = outputs_root / "daily_run"
    paper_state_dir = outputs_root / "paper_trading_pipeline"
    reports_dir = tmp_path / "reports"

    monkeypatch.setattr(orchestrator, "OUTPUTS_ROOT", outputs_root)
    monkeypatch.setattr(orchestrator, "DAILY_RUN_OUTPUT", daily_run_output)
    monkeypatch.setattr(
        orchestrator,
        "_cfg",
        {
            "unified_decision_engine": {"use_unified_decision_engine": True},
            "position": {"max_positions": 5},
            "execution": {"fixed_notional": 10_000.0},
        },
    )
    monkeypatch.setattr(
        orchestrator,
        "get_vix_reading",
        lambda use_cache=True: SimpleNamespace(
            value=12.0,
            regime=SimpleNamespace(value="NORMAL"),
            allow_new_positions=True,
            position_scale=1.0,
            message="ok",
        ),
    )
    monkeypatch.setattr(orchestrator, "run_preflight_checks", lambda *args, **kwargs: {"overall_status": "READY"})

    calls: list[str] = []

    def fake_run_module(module: str, args: list[str], cwd: Path, timeout_sec: int):
        calls.append(f"run_module:{module}")
        if module == "src.daily_signal_generator":
            _write_text(
                outputs_root / "daily_signals.csv",
                "signal_date,ticker,ranking_score,strategy_name\n2026-04-22,MSFT,1.0,breakout\n",
            )
            _write_text(outputs_root / "daily_signals.json", "[]\n")
        if module == "src.risk_engine":
            state_dir = Path(args[args.index("--state-dir") + 1])
            _write_text(
                state_dir / "latest_risk_checks.csv",
                "ticker,signal_date,decision,reason,ranking_score,position_weight_assumed,strategy_name\n"
                "MSFT,2026-04-22,APPROVE,NONE,1.0,0.2,breakout\n",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(orchestrator, "_run_module", fake_run_module)

    # Unified decision artefaktları
    monkeypatch.setattr(unified_decision_engine, "make_unified_decision", lambda *a, **k: SimpleNamespace(status="ALLOW"))
    monkeypatch.setattr(
        unified_decision_engine,
        "make_position_level_decisions",
        lambda *a, **k: ([{"ticker": "MSFT", "status": "ALLOW", "signal_date": "2026-04-22"}], {"allowed_positions": 1}),
    )

    def fake_write_unified_decision_artifact(result, *, inputs=None, path=None, position_decisions=None, summary=None):
        out_path = Path(path)
        _write_text(out_path, '{"final":{"status":"ALLOW"}}\n')
        return out_path

    def fake_write_unified_position_decisions_csv(position_decisions, path=None):
        out_path = Path(path)
        _write_text(out_path, "ticker,status,signal_date\nMSFT,ALLOW,2026-04-22\n")
        return out_path

    monkeypatch.setattr(unified_decision_engine, "write_unified_decision_artifact", fake_write_unified_decision_artifact)
    monkeypatch.setattr(unified_decision_engine, "write_unified_position_decisions_csv", fake_write_unified_position_decisions_csv)

    # Execution simülasyonu: ağır logic yok, sadece artefakt üretimi
    def fake_load_execution_inputs(state_dir: Path):
        risk_df = pd.DataFrame([{"ticker": "MSFT", "signal_date": "2026-04-22", "decision": "APPROVE", "reason": "NONE"}])
        sig_df = pd.DataFrame([{"ticker": "MSFT", "signal_date": "2026-04-22", "ranking_score": 1.0}])
        return risk_df, sig_df, pd.DataFrame(), pd.DataFrame()

    def fake_get_approved_signals(risk_df, open_df, sig_df, guardrail_df=None):
        return pd.DataFrame(
            [
                {
                    "ticker": "MSFT",
                    "signal_date": "2026-04-22",
                    "strategy_name": "breakout",
                    "position_weight_assumed": 0.2,
                    "ranking_score": 1.0,
                }
            ]
        )

    def fake_run_execution_simulation(*args, **kwargs):
        calls.append("execution_simulation:run")
        order_log = pd.DataFrame([{"ticker": "MSFT", "signal_date": "2026-04-22", "strategy_name": "breakout", "order_status": "PLACED"}])
        execution_log = pd.DataFrame([{"ticker": "MSFT", "signal_date": "2026-04-22", "strategy_name": "breakout", "execution_status": "FILLED"}])
        approved_df = pd.DataFrame([{"ticker": "MSFT"}])
        metadata = {"total_approved": 1}
        return order_log, execution_log, approved_df, metadata

    def fake_write_outputs(state_dir: Path, order_log: pd.DataFrame, execution_log: pd.DataFrame):
        calls.append("execution_simulation:write_outputs")
        state_dir = Path(state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        order_log.to_csv(state_dir / "order_log.csv", index=False)
        execution_log.to_csv(state_dir / "execution_log.csv", index=False)

    monkeypatch.setattr(execution_simulator, "load_execution_inputs", fake_load_execution_inputs)
    monkeypatch.setattr(execution_simulator, "get_approved_signals", fake_get_approved_signals)
    monkeypatch.setattr(execution_simulator, "run_execution_simulation", fake_run_execution_simulation)
    monkeypatch.setattr(execution_simulator, "write_outputs", fake_write_outputs)
    monkeypatch.setattr(execution_simulator, "generate_report", lambda *a, **k: None)

    # Outcome refresh mock: sadece dosya üret ve çağrı sırasını kaydet
    def fake_build_and_write_snapshot(*args, **kwargs):
        calls.append("outcome_refresh:signal_feature_snapshot")
        return None

    def fake_build_signal_outcomes(*args, **kwargs):
        calls.append("outcome_refresh:build_signal_outcomes")
        return pd.DataFrame([{"signal_id": "s1", "ticker": "MSFT", "signal_date": "2026-04-22", "outcome_status": "pending"}])

    def fake_write_signal_outcomes(*, state_dir: Path, outcomes_df: pd.DataFrame):
        calls.append("outcome_refresh:write_signal_outcomes")
        p = Path(state_dir) / "signal_outcomes.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        outcomes_df.to_csv(p, index=False)
        # freshness: execution_log'dan sonra yazılmış olmalı
        assert (Path(state_dir) / "execution_log.csv").exists()
        assert p.stat().st_mtime >= (Path(state_dir) / "execution_log.csv").stat().st_mtime
        return p

    monkeypatch.setattr("src.signal_feature_store.build_and_write_signal_feature_snapshot", fake_build_and_write_snapshot)
    monkeypatch.setattr("src.outcome_engine.build_signal_outcomes", fake_build_signal_outcomes)
    monkeypatch.setattr("src.outcome_engine.write_signal_outcomes", fake_write_signal_outcomes)
    monkeypatch.setattr("src.outcome_engine.summarize_signal_outcomes", lambda df: {"total_rows": int(len(df)), "pending_count": int(len(df))})
    monkeypatch.setattr("src.outcome_engine.write_outcome_engine_summary", lambda *a, **k: reports_dir / "outcome_engine_summary.json")
    monkeypatch.setattr("src.outcome_engine.write_no_execution_diagnostics", lambda *a, **k: {"no_execution_rows": 0})

    # Evaluator + decision report mock: outcome dosyası hazır olmalı
    def fake_write_execution_outcome_evaluation_artifacts(*, state_dir: Path, reports_dir: Path):
        calls.append("evaluator:run")
        assert (Path(state_dir) / "signal_outcomes.csv").exists()
        (Path(reports_dir) / "evaluator_bundle_health.json").parent.mkdir(parents=True, exist_ok=True)
        (Path(reports_dir) / "evaluator_bundle_health.json").write_text("{}", encoding="utf-8")
        (Path(reports_dir) / "execution_outcome_evaluation_dataset.csv").write_text("x\n", encoding="utf-8")
        (Path(reports_dir) / "execution_outcome_evaluation_summary.json").write_text("{}", encoding="utf-8")
        return Path(reports_dir) / "execution_outcome_evaluation_dataset.csv", Path(reports_dir) / "execution_outcome_evaluation_summary.json"

    def fake_write_daily_decision_report(*, state_dir: Path, reports_dir: Path, daily_run_dir: Path):
        calls.append("daily_decision_report:run")
        assert (Path(state_dir) / "signal_outcomes.csv").exists()
        (Path(reports_dir) / "daily_decision_report.json").write_text("{}", encoding="utf-8")
        (Path(reports_dir) / "daily_decision_report.md").write_text("# x\n", encoding="utf-8")
        return Path(reports_dir) / "daily_decision_report.json", Path(reports_dir) / "daily_decision_report.md", {"trading_readiness": {"status": "UNKNOWN"}}

    monkeypatch.setattr("src.execution_outcome_evaluator.write_execution_outcome_evaluation_artifacts", fake_write_execution_outcome_evaluation_artifacts)
    monkeypatch.setattr("src.daily_decision_report.write_daily_decision_report", fake_write_daily_decision_report)

    cfg = orchestrator.DailyRunConfig(
        run_data_update=False,
        run_signal_generation=True,
        run_order_execution=False,
        run_paper_trading=False,
        run_monitoring=False,
        run_strategy_promotion=False,
        run_data_integrity_guard=False,
        output_dir=str(daily_run_output),
        paper_state_dir=str(paper_state_dir),
        ticker_file=str(tmp_path / "tickers.txt"),
    )

    orchestrator.run_daily_orchestration(cfg)

    # Sıra kontrolü: execution çıktı -> outcome refresh -> evaluator -> daily_decision_report
    assert "execution_simulation:write_outputs" in calls
    assert "outcome_refresh:write_signal_outcomes" in calls
    assert "evaluator:run" in calls
    assert "daily_decision_report:run" in calls

    assert calls.index("execution_simulation:write_outputs") < calls.index("outcome_refresh:write_signal_outcomes")
    assert calls.index("outcome_refresh:write_signal_outcomes") < calls.index("evaluator:run")
    assert calls.index("evaluator:run") < calls.index("daily_decision_report:run")


def test_daily_orchestrator_signal_quality_report_uses_configured_runtime_state_dir(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    outputs_root = tmp_path / "outputs"
    daily_run_output = outputs_root / "daily_run"
    paper_state_dir = outputs_root / "paper_trading_pipeline"
    reports_dir = tmp_path / "reports"

    monkeypatch.setattr(orchestrator, "OUTPUTS_ROOT", outputs_root)
    monkeypatch.setattr(orchestrator, "DAILY_RUN_OUTPUT", daily_run_output)
    monkeypatch.setattr(orchestrator, "run_preflight_checks", lambda *args, **kwargs: {"overall_status": "READY"})
    monkeypatch.setattr(
        orchestrator,
        "get_vix_reading",
        lambda use_cache=True: SimpleNamespace(
            value=12.0,
            regime=SimpleNamespace(value="NORMAL"),
            allow_new_positions=True,
            position_scale=1.0,
            message="ok",
        ),
    )

    monkeypatch.setattr("src.signal_feature_store.build_and_write_signal_feature_snapshot", lambda *a, **k: None)
    monkeypatch.setattr("src.outcome_engine.build_signal_outcomes", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr("src.outcome_engine.write_signal_outcomes", lambda state_dir, outcomes_df: Path(state_dir) / "signal_outcomes.csv")
    monkeypatch.setattr("src.outcome_engine.summarize_signal_outcomes", lambda *a, **k: {})
    monkeypatch.setattr("src.outcome_engine.write_outcome_engine_summary", lambda *a, **k: reports_dir / "outcome_engine_summary.json")
    monkeypatch.setattr("src.outcome_engine.write_no_execution_diagnostics", lambda *a, **k: {"no_execution_rows": 0})
    monkeypatch.setattr(
        "src.execution_outcome_evaluator.write_execution_outcome_evaluation_artifacts",
        lambda state_dir, reports_dir: (
            Path(reports_dir) / "execution_outcome_evaluation_dataset.csv",
            Path(reports_dir) / "execution_outcome_evaluation_summary.json",
        ),
    )
    monkeypatch.setattr(
        "src.daily_decision_report.write_daily_decision_report",
        lambda state_dir, reports_dir, daily_run_dir: (
            Path(reports_dir) / "daily_decision_report.json",
            Path(reports_dir) / "daily_decision_report.md",
            {"trading_readiness": {"status": "UNKNOWN"}},
        ),
    )

    captured: dict[str, str] = {}

    def fake_write_signal_quality_report(*, state_dir, research_results_dir, md_path, json_path):
        captured["state_dir"] = str(state_dir)
        captured["research_results_dir"] = str(research_results_dir)
        captured["md_path"] = str(md_path)
        captured["json_path"] = str(json_path)
        return None

    monkeypatch.setattr("src.signal_quality_monitor.write_signal_quality_report", fake_write_signal_quality_report)

    cfg = orchestrator.DailyRunConfig(
        run_data_update=False,
        run_signal_generation=False,
        run_order_execution=False,
        run_paper_trading=False,
        run_monitoring=False,
        run_strategy_promotion=False,
        run_data_integrity_guard=False,
        output_dir=str(daily_run_output),
        paper_state_dir=str(paper_state_dir),
        ticker_file=str(tmp_path / "tickers.txt"),
    )

    summary = orchestrator.run_daily_orchestration(cfg)

    assert captured["state_dir"] == str(paper_state_dir)
    assert summary["signal_quality_report"]["status"] == "SUCCESS"
    assert summary["signal_quality_report"]["state_dir"] == str(paper_state_dir)
