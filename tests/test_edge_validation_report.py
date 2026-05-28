# -*- coding: utf-8 -*-
"""Edge validation report (strategy validity) testleri (90 gün roadmap)."""

from __future__ import annotations

import pandas as pd
import pytest
from pathlib import Path

from src.strategy_edge_validation_report import generate_edge_validation_report


def test_edge_validation_report_generates_file(tmp_path: Path) -> None:
    """Rapor dosyası oluşturulur."""
    out = tmp_path / "edge_validation_report.md"
    path = generate_edge_validation_report(
        output_path=out,
        strategy_name="test_strategy",
        universe_size=100,
    )
    assert path == out
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "Edge Validation Report" in text
    assert "Strategy Summary" in text
    assert "Final Decision" in text
    assert "test_strategy" in text


def test_edge_validation_report_pass_decision(tmp_path: Path) -> None:
    """Kriterler sağlanırsa PASS."""
    wf = pd.DataFrame([
        {
            "excess_vs_spy": 0.05,
            "test_total_trades": 60,
            "test_max_drawdown": -0.10,
        },
    ])
    out = tmp_path / "report_pass.md"
    generate_edge_validation_report(
        output_path=out,
        walk_forward_results=wf,
        strategy_name="s1",
        min_trade_count=50,
        max_drawdown_pct=0.30,
    )
    text = out.read_text(encoding="utf-8")
    assert "**PASS**" in text


def test_edge_validation_report_fail_decision(tmp_path: Path) -> None:
    """Kriter ihlalinde FAIL."""
    wf = pd.DataFrame([
        {
            "excess_vs_spy": -0.02,
            "test_total_trades": 10,
            "test_max_drawdown": -0.40,
        },
    ])
    out = tmp_path / "report_fail.md"
    generate_edge_validation_report(
        output_path=out,
        walk_forward_results=wf,
        strategy_name="s1",
        min_trade_count=50,
        max_drawdown_pct=0.30,
    )
    text = out.read_text(encoding="utf-8")
    assert "**FAIL**" in text
