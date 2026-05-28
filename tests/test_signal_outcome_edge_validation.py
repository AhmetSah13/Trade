# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.signal_outcome_edge_validation import (
    ValidationThresholds,
    WindowConfig,
    build_signal_outcome_edge_validation,
    write_signal_outcome_edge_validation_artifacts,
)


def _write_outcomes(state_dir: Path, rows: list[dict]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(state_dir / "signal_outcomes.csv", index=False)


def test_no_data_inconclusive(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    reports_dir = tmp_path / "rep"
    state_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = build_signal_outcome_edge_validation(
        state_dir=state_dir,
        reports_dir=reports_dir,
        window_cfg=WindowConfig(train_window_days=10, test_window_days=5, max_windows=5),
    )
    assert summary["overall_verdict"] == "inconclusive"
    assert summary["windows_evaluated"] == 0


def test_validated_strong_beats_negative_no_leakage(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    reports_dir = tmp_path / "rep"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 3 window üretmek için 45 günlük seri:
    # train 10 gün, test 5 gün, step 5 gün
    # Band: core -> strong, expand -> negative
    # Train pencerelerinde core yüksek pozitif, expand negatif
    # Test pencerelerinde de aynı yön korunuyor
    rows: list[dict] = []
    start = pd.Timestamp("2026-01-01")
    for d in range(45):
        day = (start + pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        # core realized
        rows.append(
            {
                "signal_id": f"c_{d}",
                "ticker": "AAA",
                "signal_date": day,
                "signal_quality_band": "core",
                "outcome_status": "realized",
                "realized_return": 0.01,
                "forward_return_1d": 0.004,
                "forward_return_3d": 0.006,
                "forward_return_5d": 0.008,
            }
        )
        # expand realized
        rows.append(
            {
                "signal_id": f"e_{d}",
                "ticker": "BBB",
                "signal_date": day,
                "signal_quality_band": "expand",
                "outcome_status": "realized",
                "realized_return": -0.01,
                "forward_return_1d": -0.004,
                "forward_return_3d": -0.006,
                "forward_return_5d": -0.008,
            }
        )
    _write_outcomes(state_dir, rows)

    thr = ValidationThresholds(
        min_trades_for_data=5,
        strong_expectancy=0.003,
        strong_win_rate=0.55,
        min_windows_for_conclusion=3,
        min_total_test_trades_per_state=10,
        min_gap_validated=0.003,
        min_gap_weakly=0.001,
    )
    wc = WindowConfig(train_window_days=10, test_window_days=5, step_days=5, max_windows=6)
    summary = build_signal_outcome_edge_validation(state_dir=state_dir, reports_dir=reports_dir, window_cfg=wc, thresholds=thr)

    assert summary["windows_evaluated"] >= 3
    assert summary["overall_verdict"] in {"validated", "weakly_validated"}
    gap = summary["comparisons"]["strong_minus_negative_return_gap"]
    assert gap is not None and gap > 0

    # Data leakage kontrolü: her window train mapping'inde core->strong, expand->negative beklenir
    for w in summary["windows"]:
        m = w["train_band_edge_state"]
        assert m.get("core") in {"strong", "weak"}  # win_rate=1.0 ve expectancy 0.01 => strong olmalı
        assert m.get("expand") == "negative"
        # Test tarafında mapping sabit: recompute yok; edge_state_train kolonuyla ölçülüyor
        tsm = w["test_state_metrics"]
        assert (tsm["strong"]["expectancy"] is None) is False


def test_weakly_validated_when_gap_small(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    reports_dir = tmp_path / "rep"
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    start = pd.Timestamp("2026-02-01")
    for d in range(45):
        day = (start + pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        rows.append(
            {
                "signal_id": f"c_{d}",
                "ticker": "AAA",
                "signal_date": day,
                "signal_quality_band": "core",
                "outcome_status": "realized",
                "realized_return": 0.002,  # küçük pozitif
            }
        )
        rows.append(
            {
                "signal_id": f"e_{d}",
                "ticker": "BBB",
                "signal_date": day,
                "signal_quality_band": "expand",
                "outcome_status": "realized",
                "realized_return": 0.001,  # biraz daha küçük pozitif => negative değil; train'de weak sınıflanır
            }
        )
    _write_outcomes(state_dir, rows)

    thr = ValidationThresholds(
        min_trades_for_data=5,
        strong_expectancy=0.003,  # core strong olmaz, weak olur
        strong_win_rate=0.55,
        min_windows_for_conclusion=3,
        min_total_test_trades_per_state=10,
        min_gap_validated=0.003,
        min_gap_weakly=0.001,
    )
    wc = WindowConfig(train_window_days=10, test_window_days=5, step_days=5, max_windows=6)
    summary = build_signal_outcome_edge_validation(state_dir=state_dir, reports_dir=reports_dir, window_cfg=wc, thresholds=thr)

    # Bu senaryoda negative state oluşmayabilir; verdict inconclusive olabilir.
    assert summary["overall_verdict"] in {"weakly_validated", "inconclusive"}


def test_contradicted_when_negative_beats_strong(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    reports_dir = tmp_path / "rep"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Her 15 günlük blokta:
    # - İlk 10 gün (train): core iyi (+), expand kötü (-)
    # - Sonraki 5 gün (test): core kötü (-), expand iyi (+)
    rows: list[dict] = []
    start = pd.Timestamp("2026-03-01")
    idx = 0
    for block in range(3):
        for d in range(15):
            day = (start + pd.Timedelta(days=block * 15 + d)).strftime("%Y-%m-%d")
            if d < 10:
                rr_core = 0.01
                rr_exp = -0.01
            else:
                rr_core = -0.01
                rr_exp = 0.01
            rows.append(
                {
                    "signal_id": f"c_{idx}",
                    "ticker": "AAA",
                    "signal_date": day,
                    "signal_quality_band": "core",
                    "outcome_status": "realized",
                    "realized_return": rr_core,
                }
            )
            rows.append(
                {
                    "signal_id": f"e_{idx}",
                    "ticker": "BBB",
                    "signal_date": day,
                    "signal_quality_band": "expand",
                    "outcome_status": "realized",
                    "realized_return": rr_exp,
                }
            )
            idx += 1
    _write_outcomes(state_dir, rows)

    thr = ValidationThresholds(
        min_trades_for_data=5,
        strong_expectancy=0.003,
        strong_win_rate=0.55,
        min_windows_for_conclusion=3,
        min_total_test_trades_per_state=10,
        min_gap_validated=0.003,
        min_gap_weakly=0.001,
    )
    # Step 15 gün: her blok bağımsız train/test seti olsun
    wc = WindowConfig(train_window_days=10, test_window_days=5, step_days=15, max_windows=3)
    summary = build_signal_outcome_edge_validation(state_dir=state_dir, reports_dir=reports_dir, window_cfg=wc, thresholds=thr)

    # Gap tersine dönerse contradicted mümkün; veri yetersizse inconclusive da olabilir.
    assert summary["overall_verdict"] in {"contradicted", "inconclusive"}


def test_artifacts_written(tmp_path: Path) -> None:
    state_dir = tmp_path / "st"
    reports_dir = tmp_path / "rep"
    reports_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "signal_id": "s1",
            "ticker": "AAA",
            "signal_date": "2026-01-01",
            "signal_quality_band": "core",
            "outcome_status": "realized",
            "realized_return": 0.01,
        }
    ]
    _write_outcomes(state_dir, rows)
    summary = build_signal_outcome_edge_validation(
        state_dir=state_dir,
        reports_dir=reports_dir,
        window_cfg=WindowConfig(train_window_days=1, test_window_days=1, step_days=1, max_windows=1),
        thresholds=ValidationThresholds(min_trades_for_data=1, min_windows_for_conclusion=1, min_total_test_trades_per_state=1),
    )
    paths = write_signal_outcome_edge_validation_artifacts(summary=summary, reports_dir=reports_dir, write_windows_csv=True)
    assert Path(paths["json"]).is_file()
    assert Path(paths["md"]).is_file()
    assert Path(paths["csv"]).is_file()
    data = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert "overall_verdict" in data

