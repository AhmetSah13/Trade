# -*- coding: utf-8 -*-
"""Sinyal kalite bandı (core/expand/watch/reject) ve risk_engine uyumu."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.risk_engine import write_latest_risk_checks
from src.signal_quality_band import (
    assign_signal_quality_bands_to_dataframe,
    classify_row_signal_quality_band,
    merge_signal_quality_band_config,
    row_executable_for_risk,
)


def test_merge_defaults() -> None:
    m = merge_signal_quality_band_config(None)
    assert m.get("enabled") is False
    assert m.get("expand_execution_enabled") is False
    assert m.get("expand_observe_only") is True


def test_disabled_all_tier1_core() -> None:
    row = {
        "tier": 1,
        "quality_score": 0.4,
        "strategy_type": "breakout",
    }
    b, mult, _n = classify_row_signal_quality_band(row, {"enabled": False})
    assert b == "core"
    assert mult == 1.0


def test_enabled_splits_by_score() -> None:
    cfg = {
        "enabled": True,
        "core_min_quality_score": 0.7,
        "expand_min_quality_score": 0.5,
        "watch_floor_quality_score": 0.3,
        "reject_floor_quality_score": 0.2,
        "expand_multiplier": 0.4,
    }
    c, _, _ = classify_row_signal_quality_band({"tier": 1, "quality_score": 0.8, "strategy_type": "breakout"}, cfg)
    assert c == "core"
    e, em, _ = classify_row_signal_quality_band({"tier": 1, "quality_score": 0.55, "strategy_type": "breakout"}, cfg)
    assert e == "expand"
    assert em == 0.4
    w, wm, _ = classify_row_signal_quality_band(
        {"tier": 1, "quality_score": 0.35, "strategy_type": "breakout"},
        cfg,
    )
    assert w == "watch"
    assert wm == 0.0

    r, rm, _ = classify_row_signal_quality_band(
        {"tier": 1, "quality_score": 0.25, "strategy_type": "breakout"},
        cfg,
    )
    assert r == "reject"
    assert rm == 0.0


def test_tier3_watch() -> None:
    b, m, _ = classify_row_signal_quality_band({"tier": 3, "quality_score": 0.9, "strategy_type": "watchlist"}, {})
    assert b == "watch"
    assert m == 0.0


def test_row_executable_expand_observe() -> None:
    ok, r = row_executable_for_risk({"signal_quality_band": "expand"}, expand_observe_only=True)
    assert ok is False
    assert "EXPAND" in r
    ok2, _ = row_executable_for_risk({"signal_quality_band": "expand"}, expand_observe_only=False)
    assert ok2 is True


def test_risk_engine_rejects_watch_band(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    state_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "ticker": "AAA",
                "tier": 1,
                "ranking_score": 1.0,
                "signal_quality_band": "watch",
                "strategy_name": "x",
            }
        ]
    ).to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(state_dir / "open_positions.csv", index=False)
    rows, _ = write_latest_risk_checks(
        state_dir,
        max_positions=5,
        risk_cfg={"enabled": False},
        trade_returns=[],
        signal_quality_band_cfg={"expand_execution_enabled": False},
    )
    assert rows[0]["decision"] == "REJECT"


def test_risk_engine_rejects_reject_band(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_rj"
    state_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "ticker": "AAA",
                "tier": 1,
                "ranking_score": 1.0,
                "signal_quality_band": "reject",
                "strategy_name": "x",
            }
        ]
    ).to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(state_dir / "open_positions.csv", index=False)
    rows, _ = write_latest_risk_checks(
        state_dir,
        max_positions=5,
        risk_cfg={"enabled": False},
        trade_returns=[],
        signal_quality_band_cfg={"expand_execution_enabled": True},
    )
    assert rows[0]["decision"] == "REJECT"


def test_risk_engine_rejects_expand_when_expand_execution_disabled(tmp_path: Path) -> None:
    state_dir = tmp_path / "st_exp"
    state_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "ticker": "AAA",
                "tier": 1,
                "ranking_score": 1.0,
                "signal_quality_band": "expand",
                "strategy_name": "x",
            }
        ]
    ).to_csv(state_dir / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(state_dir / "open_positions.csv", index=False)
    rows, _ = write_latest_risk_checks(
        state_dir,
        max_positions=5,
        risk_cfg={"enabled": False},
        trade_returns=[],
        signal_quality_band_cfg={"expand_execution_enabled": False},
    )
    assert rows[0]["decision"] == "REJECT"


def test_backward_compat_empty_band_column(tmp_path: Path) -> None:
    state_dir = tmp_path / "st2"
    state_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"ticker": "BBB", "tier": 1, "ranking_score": 1.0}]).to_csv(
        state_dir / "latest_signals.csv", index=False
    )
    pd.DataFrame(columns=["ticker"]).to_csv(state_dir / "open_positions.csv", index=False)
    rows, _ = write_latest_risk_checks(
        state_dir,
        max_positions=5,
        risk_cfg={"enabled": False},
        trade_returns=[],
    )
    assert rows[0]["decision"] == "APPROVE"


def test_assign_dataframe_columns() -> None:
    df = pd.DataFrame(
        [
            {"tier": 1, "quality_score": 0.9, "strategy_type": "breakout"},
            {"tier": 2, "quality_score": 0.5, "strategy_type": "conditional"},
        ]
    )
    out = assign_signal_quality_bands_to_dataframe(df, {"signal_quality_band": {"enabled": False}})
    assert "signal_quality_band" in out.columns
    assert out.iloc[0]["signal_quality_band"] == "core"
    assert out.iloc[1]["signal_quality_band"] == "expand"
