from pathlib import Path

from src.daily_pipeline_runner import _snapshot_reports_artifacts


def test_snapshots_created_for_existing_files(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "execution_outcome_evaluation_dataset.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (reports_dir / "execution_outcome_evaluation_summary.json").write_text("{}", encoding="utf-8")
    (reports_dir / "capacity_pressure_analysis.json").write_text("{}", encoding="utf-8")

    ts = "20260401_120000"
    res = _snapshot_reports_artifacts(reports_dir=reports_dir, timestamp_utc=ts)
    hist = reports_dir / "history"
    assert hist.exists()
    assert (hist / f"execution_outcome_evaluation_dataset_{ts}.csv").exists()
    assert (hist / f"execution_outcome_evaluation_summary_{ts}.json").exists()
    assert (hist / f"capacity_pressure_analysis_{ts}.json").exists()
    # latest dosyalar korunur
    assert (reports_dir / "execution_outcome_evaluation_dataset.csv").exists()


def test_missing_files_are_skipped_silently(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ts = "20260401_120000"
    res = _snapshot_reports_artifacts(reports_dir=reports_dir, timestamp_utc=ts)
    assert (reports_dir / "history").exists()
    assert "execution_outcome_evaluation_dataset.csv" in (res.get("skipped") or [])
    assert "execution_outcome_evaluation_summary.json" in (res.get("skipped") or [])


def test_no_overwrite_when_same_timestamp(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "execution_outcome_evaluation_dataset.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (reports_dir / "execution_outcome_evaluation_summary.json").write_text("{}", encoding="utf-8")
    ts = "20260401_120000"
    _snapshot_reports_artifacts(reports_dir=reports_dir, timestamp_utc=ts)
    # ikinci çağrı overwrite etmemeli
    res2 = _snapshot_reports_artifacts(reports_dir=reports_dir, timestamp_utc=ts)
    assert any("exists" in s for s in (res2.get("skipped") or []))

