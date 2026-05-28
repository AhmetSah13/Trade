# -*- coding: utf-8 -*-
"""
Phase 9: Feature Analytics & Drift Detection testleri.

Kapsar: feature distribution aggregation, signal quality metrics, feature bucket,
drift detection, runner missing columns, output schema. Sentetik DataFrame kullanılır.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.feature_analytics import (
    compute_feature_distributions,
    compute_signal_quality_metrics,
    detect_feature_drift,
    feature_performance_by_bucket,
    feature_regime_analysis,
    run_feature_analytics,
    DEFAULT_DRIFT_THRESHOLD_SIGMA,
)


def _snapshot_df(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_feature_distribution_aggregation() -> None:
    """compute_feature_distributions zaman dilimi ve özellik bazında mean, median, std, sample_count üretir."""
    df = _snapshot_df([
        {"signal_date": "2026-03-01", "ranking_score": 0.5, "volume_ratio": 1.2},
        {"signal_date": "2026-03-01", "ranking_score": 0.7, "volume_ratio": 1.5},
        {"signal_date": "2026-03-02", "ranking_score": 0.6, "volume_ratio": 1.0},
    ])
    out = compute_feature_distributions(df, time_freq="D")
    assert not out.empty
    assert "feature_name" in out.columns
    assert "time_bucket" in out.columns
    assert "mean" in out.columns
    assert "median" in out.columns
    assert "std" in out.columns
    assert "sample_count" in out.columns
    r = out[out["feature_name"] == "ranking_score"]
    assert len(r) >= 1
    assert r["sample_count"].sum() >= 3


def test_signal_quality_metrics_computation() -> None:
    """compute_signal_quality_metrics signal_count, executed_count, win_rate (outcome varsa) üretir."""
    df = _snapshot_df([
        {"signal_date": "2026-03-01", "lifecycle_stage_final": "EXECUTED"},
        {"signal_date": "2026-03-01", "lifecycle_stage_final": "RISK_REJECTED"},
        {"signal_date": "2026-03-01", "lifecycle_stage_final": "EXECUTED"},
    ])
    out = compute_signal_quality_metrics(df, time_freq="D")
    assert not out.empty
    assert "time_bucket" in out.columns
    assert "signal_count" in out.columns
    assert "executed_count" in out.columns
    assert out["signal_count"].iloc[0] == 3
    assert out["executed_count"].iloc[0] == 2


def test_feature_bucket_classification() -> None:
    """feature_performance_by_bucket ranking_score kovalarında total_signals, executed_signals döner."""
    df = _snapshot_df([
        {"signal_id": "a", "ranking_score": 0.1, "lifecycle_stage_final": "EXECUTED"},
        {"signal_id": "b", "ranking_score": 0.3, "lifecycle_stage_final": "SIGNAL_ONLY"},
        {"signal_id": "c", "ranking_score": 0.9, "lifecycle_stage_final": "EXECUTED"},
    ])
    out = feature_performance_by_bucket(df, feature_name="ranking_score")
    assert not out.empty
    assert "feature_name" in out.columns
    assert "bucket_range" in out.columns
    assert "total_signals" in out.columns
    assert "executed_signals" in out.columns
    assert out["feature_name"].iloc[0] == "ranking_score"
    total = out["total_signals"].sum()
    assert total == 3


def test_feature_drift_detection_logic() -> None:
    """detect_feature_drift baseline vs recent mean/std ve drift_flag üretir."""
    # Eski tarihlerde düşük, yeni tarihlerde yüksek ranking_score → mean_shift pozitif
    rows = [
        {"signal_date": f"2026-01-{i:02d}", "ranking_score": 0.3}
        for i in range(1, 16)
    ] + [
        {"signal_date": f"2026-02-{i:02d}", "ranking_score": 0.8}
        for i in range(1, 16)
    ]
    df = _snapshot_df(rows)
    out = detect_feature_drift(
        df,
        feature_columns=["ranking_score"],
        baseline_ratio=0.5,
        recent_n=15,
        drift_threshold_sigma=1.0,
    )
    assert not out.empty
    assert "baseline_mean" in out.columns
    assert "recent_mean" in out.columns
    assert "mean_shift" in out.columns
    assert "drift_flag" in out.columns
    r = out[out["feature_name"] == "ranking_score"].iloc[0]
    assert r["baseline_mean"] < r["recent_mean"]
    assert r["mean_shift"] > 0


def test_runner_skips_missing_features_gracefully(tmp_path: Path) -> None:
    """run_feature_analytics eksik kolonlarda hata fırlatmaz; özet döner."""
    df = _snapshot_df([{"signal_date": "2026-03-01", "ticker": "A"}])
    summary = run_feature_analytics(
        snapshot_df=df,
        results_dir=tmp_path,
        write_csv=True,
    )
    assert "feature_distributions_written" in summary
    assert "notes" in summary
    # Sayısal özellik yoksa distribution boş olabilir
    assert isinstance(summary["notes"], list)


def test_runner_writes_correct_output_schema(tmp_path: Path) -> None:
    """run_feature_analytics çıktı CSV'leri doğru şemada yazar."""
    df = _snapshot_df([
        {"signal_date": "2026-03-01", "ranking_score": 0.5, "lifecycle_stage_final": "EXECUTED"},
        {"signal_date": "2026-03-02", "ranking_score": 0.6, "lifecycle_stage_final": "EXECUTED"},
    ])
    summary = run_feature_analytics(
        snapshot_df=df,
        results_dir=tmp_path,
        write_csv=True,
    )
    if summary.get("feature_distributions_written") and (tmp_path / "feature_distributions.csv").exists():
        dist = pd.read_csv(tmp_path / "feature_distributions.csv")
        assert "feature_name" in dist.columns and "time_bucket" in dist.columns
    if summary.get("signal_quality_written") and (tmp_path / "signal_quality_timeseries.csv").exists():
        qual = pd.read_csv(tmp_path / "signal_quality_timeseries.csv")
        assert "signal_count" in qual.columns and "executed_count" in qual.columns
    if summary.get("feature_drift_written") and (tmp_path / "feature_drift_report.csv").exists():
        drift = pd.read_csv(tmp_path / "feature_drift_report.csv")
        assert "drift_flag" in drift.columns
    if summary.get("feature_bucket_written") and (tmp_path / "feature_bucket_performance.csv").exists():
        buck = pd.read_csv(tmp_path / "feature_bucket_performance.csv")
        assert "bucket_range" in buck.columns and "total_signals" in buck.columns


def test_empty_snapshot_returns_empty_dataframes() -> None:
    """Boş snapshot ile tüm fonksiyonlar boş ama şemalı DataFrame döner."""
    empty = pd.DataFrame()
    assert compute_feature_distributions(empty).empty
    assert compute_signal_quality_metrics(empty).empty
    assert detect_feature_drift(empty).empty
    assert feature_performance_by_bucket(empty, feature_name="ranking_score").empty
    assert feature_regime_analysis(empty).empty


def test_regime_analysis_skipped_without_regime_column() -> None:
    """regime_label yoksa feature_regime_analysis boş DataFrame döner."""
    df = _snapshot_df([{"signal_date": "2026-03-01", "ranking_score": 0.5}])
    out = feature_regime_analysis(df, regime_col="regime_label")
    assert out.empty
