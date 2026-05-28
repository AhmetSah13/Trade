# -*- coding: utf-8 -*-
"""
Edge policy evaluator testleri.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.edge_policy_evaluator import evaluate_edge_policy_modes


def _write_min_state(state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["ticker", "return_pct"]).to_csv(state_dir / "trade_history.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(state_dir / "open_positions.csv", index=False)


def test_evaluator_structure_and_graceful(tmp_path: Path) -> None:
    st = tmp_path / "state"
    rp = tmp_path / "reports"
    _write_min_state(st)
    rp.mkdir(parents=True, exist_ok=True)

    # Minimum artifacts: monitoring history + latest_signals + risk checks
    # Evaluator edge_decision.json'ı bilerek kullanmaz; monitoring geçmişinden türetir.
    (rp / "monitoring_key_metrics.csv").write_text(
        "run_id,signal_date,tier1_count,tier2_count,tier3_count,selected_position_count,total_allocated_capital,throttle_multiplier,recommended_min_breakout_strength,online_global_threshold,top_strategy_by_weight,probation_selected_count,shadow_selected_count,avg_ret_5d,win_rate_5d\n"
        "r0,2026-03-01,2,0,0,1,0.0,1.0,0.5,0.5,a,0,0,,\n"
        "r1,2026-03-02,2,0,0,1,0.0,1.0,0.5,0.5,a,0,0,,\n"
        "r2,2026-03-03,2,0,0,1,0.0,1.0,0.5,0.5,a,0,0,,\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"ticker": "AAPL", "signal_date": "2026-03-09", "signal_quality_band": "core"},
            {"ticker": "MSFT", "signal_date": "2026-03-09", "signal_quality_band": "expand"},
        ]
    ).to_csv(st / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "decision": "APPROVE"}, {"ticker": "MSFT", "decision": "APPROVE"}]).to_csv(
        st / "latest_risk_checks.csv", index=False
    )

    # base config path: minimal yaml
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "unified_decision_engine:\n  use_unified_decision_engine: true\n  reports_dir: \"" + str(rp).replace("\\", "/") + "\"\n  block_when_edge_missing: false\n  include_risk_drawdown_layer: false\n",
        encoding="utf-8",
    )

    out = evaluate_edge_policy_modes(state_dir=st, reports_dir=rp, base_config_path=cfg)
    assert "generated_at_utc" in out
    assert "modes" in out
    assert "deltas" in out
    assert "verdict" in out
    assert set(out["modes"].keys()) == {"baseline", "conservative", "moderate"}
    assert (rp / "edge_policy_mode_comparison.json").exists()


def test_verdict_prefers_conservative_when_it_unblocks(tmp_path: Path) -> None:
    st = tmp_path / "state"
    rp = tmp_path / "reports"
    _write_min_state(st)
    rp.mkdir(parents=True, exist_ok=True)

    (rp / "monitoring_key_metrics.csv").write_text(
        "run_id,signal_date,tier1_count,tier2_count,tier3_count,selected_position_count,total_allocated_capital,throttle_multiplier,recommended_min_breakout_strength,online_global_threshold,top_strategy_by_weight,probation_selected_count,shadow_selected_count,avg_ret_5d,win_rate_5d\n"
        # Borderline edge proxy: sel=5 => term_sel=1, cap~0.115 => edge_score ~0.115 (do_not_trade 0.12 altında)
        "r0,2026-03-01,2,0,0,5,0.115,1.0,0.5,0.5,S0,0,0,,\n"
        "r1,2026-03-02,2,0,0,5,0.115,1.0,0.5,0.5,S1,0,0,,\n"
        "r2,2026-03-03,2,0,0,5,0.115,1.0,0.5,0.5,S2,0,0,,\n"
        "r3,2026-03-04,2,0,0,5,0.115,1.0,0.5,0.5,S3,0,0,,\n"
        "r4,2026-03-05,2,0,0,5,0.115,1.0,0.5,0.5,S4,0,0,,\n"
        "r5,2026-03-06,2,0,0,5,0.115,1.0,0.5,0.5,S5,0,0,,\n"
        "r6,2026-03-07,2,0,0,5,0.115,1.0,0.5,0.5,S6,0,0,,\n"
        "r7,2026-03-08,2,0,0,5,0.115,1.0,0.5,0.5,S7,0,0,,\n"
        "r8,2026-03-09,2,0,0,5,0.115,1.0,0.5,0.5,S8,0,0,,\n"
        "r9,2026-03-10,2,0,0,5,0.115,1.0,0.5,0.5,S9,0,0,,\n"
        "r10,2026-03-11,2,0,0,5,0.115,1.0,0.5,0.5,S10,0,0,,\n",
        encoding="utf-8",
    )
    pd.DataFrame([{"ticker": "AAPL", "signal_date": "2026-03-09", "signal_quality_band": "core"}]).to_csv(st / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "decision": "APPROVE"}]).to_csv(st / "latest_risk_checks.csv", index=False)

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "unified_decision_engine:\n  use_unified_decision_engine: true\n  reports_dir: \"" + str(rp).replace("\\", "/") + "\"\n  block_when_edge_missing: false\n  include_risk_drawdown_layer: false\n",
        encoding="utf-8",
    )

    out = evaluate_edge_policy_modes(state_dir=st, reports_dir=rp, base_config_path=cfg)
    # baseline BLOCK olmalı; conservative softening ile BLOCK olmamalı
    assert out["modes"]["baseline"]["unified_status"] == "BLOCK"
    assert out["modes"]["conservative"]["unified_status"] != "BLOCK"
    assert out["verdict"]["recommended_mode"] in ("conservative", "moderate")


def test_verdict_baseline_when_no_improvement(tmp_path: Path) -> None:
    st = tmp_path / "state"
    rp = tmp_path / "reports"
    _write_min_state(st)
    rp.mkdir(parents=True, exist_ok=True)

    # Çok kötü edge proxy: monitoring geçmişi ile düşük edge_score üret (seçim/cap düşük)
    (rp / "monitoring_key_metrics.csv").write_text(
        "run_id,signal_date,tier1_count,tier2_count,tier3_count,selected_position_count,total_allocated_capital,throttle_multiplier,recommended_min_breakout_strength,online_global_threshold,top_strategy_by_weight,probation_selected_count,shadow_selected_count\n"
        + "\n".join(
            [
                f"r{i},2026-03-{i:02d},1,0,0,0,0.0,0.4,0.5,0.5,a,0,0"
                for i in range(1, 12)
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pd.DataFrame([{"ticker": "AAPL", "signal_date": "2026-03-09", "signal_quality_band": "core"}]).to_csv(st / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "AAPL", "decision": "APPROVE"}]).to_csv(st / "latest_risk_checks.csv", index=False)

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "unified_decision_engine:\n  use_unified_decision_engine: true\n  reports_dir: \"" + str(rp).replace("\\", "/") + "\"\n  block_when_edge_missing: false\n  include_risk_drawdown_layer: false\n",
        encoding="utf-8",
    )

    out = evaluate_edge_policy_modes(state_dir=st, reports_dir=rp, base_config_path=cfg)
    assert out["modes"]["baseline"]["unified_status"] == "BLOCK"
    assert out["modes"]["conservative"]["unified_status"] == "BLOCK"
    assert out["verdict"]["recommended_mode"] == "baseline"

