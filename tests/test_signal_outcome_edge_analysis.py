# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.signal_outcome_edge_analysis import (
    EdgeThresholds,
    build_signal_outcome_edge_summary,
    render_markdown_report,
    write_signal_outcome_edge_artifacts,
)


def test_missing_signal_outcomes_produces_empty_schema(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = build_signal_outcome_edge_summary(state_dir=state_dir)
    assert summary["total_rows"] == 0
    overall = summary["overall"]
    assert overall["edge_state"] == "no_data"
    assert overall["trade_count"] == 0
    assert overall["realized_count"] == 0

    paths = write_signal_outcome_edge_artifacts(summary=summary, reports_dir=reports_dir)
    assert Path(paths["json"]).is_file()
    assert Path(paths["csv"]).is_file()
    assert Path(paths["md"]).is_file()


def test_only_pending_and_failed_rows_yield_no_data(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(
        [
            {"signal_id": "s1", "signal_quality_band": "core", "outcome_status": "pending"},
            {"signal_id": "s2", "signal_quality_band": "expand", "outcome_status": "failed"},
        ]
    )
    df.to_csv(state_dir / "signal_outcomes.csv", index=False)

    summary = build_signal_outcome_edge_summary(state_dir=state_dir, thresholds=EdgeThresholds(min_trades_for_data=3))
    assert summary["total_rows"] == 2
    overall = summary["overall"]
    assert overall["edge_state"] == "no_data"

    bands = summary["by_signal_quality_band"]
    assert bands["core"]["edge_state"] == "no_data"
    assert bands["expand"]["edge_state"] == "no_data"


def test_positive_expectancy_strong_or_weak(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 5 realized pozitif, 5 hafif negatif => pozitif expectancy ama win_rate ~0.5
    rows = []
    for i in range(5):
        rows.append(
            {
                "signal_id": f"s_pos_{i}",
                "signal_quality_band": "core",
                "outcome_status": "realized",
                "realized_return": 0.01,
            }
        )
    for i in range(5):
        rows.append(
            {
                "signal_id": f"s_neg_{i}",
                "signal_quality_band": "core",
                "outcome_status": "realized",
                "realized_return": -0.002,
            }
        )
    pd.DataFrame(rows).to_csv(state_dir / "signal_outcomes.csv", index=False)

    thr = EdgeThresholds(min_trades_for_data=5, strong_expectancy=0.005, strong_win_rate=0.6)
    summary = build_signal_outcome_edge_summary(state_dir=state_dir, thresholds=thr)
    overall = summary["overall"]
    # Ortalama realized_return > 0 ama strong eşiği geçmeyebilir -> en azından weak beklenir
    assert overall["realized_count"] == 10
    assert overall["expectancy"] is not None and overall["expectancy"] > 0.0
    assert overall["edge_state"] in {"weak", "strong"}


def test_negative_expectancy_segment_marked_negative(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(8):
        rows.append(
            {
                "signal_id": f"s_neg_{i}",
                "signal_quality_band": "expand",
                "outcome_status": "realized",
                "realized_return": -0.01,
            }
        )
    pd.DataFrame(rows).to_csv(state_dir / "signal_outcomes.csv", index=False)

    thr = EdgeThresholds(min_trades_for_data=5, strong_expectancy=0.005, strong_win_rate=0.6)
    summary = build_signal_outcome_edge_summary(state_dir=state_dir, thresholds=thr)
    bands = summary["by_signal_quality_band"]
    assert bands["expand"]["edge_state"] == "negative"
    assert bands["expand"]["expectancy"] < 0.0


def test_by_signal_quality_band_core_vs_expand_separated(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "signal_id": "c1",
            "signal_quality_band": "core",
            "outcome_status": "realized",
            "realized_return": 0.02,
        },
        {
            "signal_id": "c2",
            "signal_quality_band": "core",
            "outcome_status": "realized",
            "realized_return": 0.03,
        },
        {
            "signal_id": "e1",
            "signal_quality_band": "expand",
            "outcome_status": "realized",
            "realized_return": -0.02,
        },
        {
            "signal_id": "e2",
            "signal_quality_band": "expand",
            "outcome_status": "realized",
            "realized_return": -0.01,
        },
    ]
    pd.DataFrame(rows).to_csv(state_dir / "signal_outcomes.csv", index=False)

    thr = EdgeThresholds(min_trades_for_data=2, strong_expectancy=0.01, strong_win_rate=0.5)
    summary = build_signal_outcome_edge_summary(state_dir=state_dir, thresholds=thr)
    bands = summary["by_signal_quality_band"]

    assert "core" in bands and "expand" in bands
    assert bands["core"]["expectancy"] > 0
    assert bands["core"]["edge_state"] in {"weak", "strong"}
    assert bands["expand"]["expectancy"] < 0
    assert bands["expand"]["edge_state"] == "negative"


def test_artifacts_written_and_markdown_non_empty(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "signal_quality_band": "core",
                "outcome_status": "realized",
                "realized_return": 0.01,
            }
        ]
    ).to_csv(state_dir / "signal_outcomes.csv", index=False)

    summary = build_signal_outcome_edge_summary(state_dir=state_dir)
    paths = write_signal_outcome_edge_artifacts(summary=summary, reports_dir=reports_dir)

    json_path = Path(paths["json"])
    csv_path = Path(paths["csv"])
    md_path = Path(paths["md"])

    assert json_path.is_file()
    assert csv_path.is_file()
    assert md_path.is_file()

    # JSON parse edilebilir mi?
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert "overall" in data and "by_signal_quality_band" in data

    # MD raporu boş olmamalı ve expectancy formülünü içermeli
    md = md_path.read_text(encoding="utf-8")
    assert "Signal Outcome Edge Report" in md
    assert "expectancy" in md
    assert "expectancy = sum(realized_return_i)" in md


def test_enrichment_optional_graceful(tmp_path: Path) -> None:
    # score_bucket / execution_bucket kolonları yoksa bile crash etmemeli
    state_dir = tmp_path / "state"
    reports_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {
                "signal_id": "s1",
                "signal_quality_band": "core",
                "outcome_status": "realized",
                "realized_return": 0.01,
            },
            {
                "signal_id": "s2",
                "signal_quality_band": "expand",
                "outcome_status": "realized",
                "realized_return": -0.01,
            },
        ]
    ).to_csv(state_dir / "signal_outcomes.csv", index=False)

    summary = build_signal_outcome_edge_summary(state_dir=state_dir)
    # score_bucket / execution_bucket alanları JSON'da boş dict olmalı
    assert "by_score_bucket" in summary
    assert "by_execution_bucket" in summary
    assert summary["by_score_bucket"] == {}
    assert summary["by_execution_bucket"] == {}

    # Markdown render da crash etmemeli
    md = render_markdown_report(summary)
    assert "# Signal Outcome Edge Report" in md

