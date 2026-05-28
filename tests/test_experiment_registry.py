# -*- coding: utf-8 -*-
"""
Experiment Registry + Reproducibility Layer testleri.

Kapsar: experiment_id formatı, manifest oluşturma, fingerprint, dizin yapısı,
snapshot kopyalama, eksik dosya atlama, experiment_index append, load_manifest, list/find.
Sentetik dosyalar ve tmp_path kullanılır; gerçek git gerekmez.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.experiment_registry import (
    PIPELINE_MODE_DAILY,
    PIPELINE_MODE_DIAGNOSTICS,
    append_to_experiment_index,
    collect_run_metadata,
    compute_file_fingerprint,
    copy_or_snapshot_key_outputs,
    create_experiment_output_dir,
    find_experiments_by_mode,
    find_experiments_by_strategy,
    generate_experiment_id,
    load_experiment_manifest,
    list_registered_experiments,
    write_experiment_manifest,
    register_experiment,
    DEFAULT_EXPERIMENTS_ROOT,
    INDEX_COLUMNS,
)


def test_generate_experiment_id_format() -> None:
    """experiment_id formatı YYYYMMDD_HHMMSS_<8 karakter hash>."""
    eid = generate_experiment_id()
    parts = eid.split("_")
    assert len(parts) == 3
    assert len(parts[0]) == 8 and parts[0].isdigit()
    assert len(parts[1]) == 6 and parts[1].isdigit()
    assert len(parts[2]) == 8 and all(c in "0123456789abcdef" for c in parts[2])


def test_collect_run_metadata_minimal() -> None:
    """Minimal metadata ile collect_run_metadata tüm alanları içerir; eksikler null olabilir."""
    meta = collect_run_metadata(PIPELINE_MODE_DAILY)
    assert "experiment_id" in meta
    assert "run_timestamp_utc" in meta
    assert meta["pipeline_mode"] == PIPELINE_MODE_DAILY
    assert "python_version" in meta
    assert "platform" in meta
    assert meta.get("config_path") is None or meta.get("config_path") == ""


def test_collect_run_metadata_with_args() -> None:
    """config_path, as_of_date, state_dir verildiğinde manifeste yansır."""
    meta = collect_run_metadata(
        PIPELINE_MODE_DAILY,
        experiment_id="test_123",
        as_of_date="2026-03-01",
        state_dir=Path("/tmp/state"),
        config_path=Path("configs/strategies.yaml"),
    )
    assert meta["experiment_id"] == "test_123"
    assert meta["as_of_date"] == "2026-03-01"
    assert "state" in (meta.get("state_dir") or "")
    assert "strategies" in (meta.get("config_path") or "")


def test_compute_file_fingerprint(tmp_path: Path) -> None:
    """Küçük dosya için sha256, size_bytes, modified_time_utc döner."""
    f = tmp_path / "tiny.txt"
    f.write_text("hello", encoding="utf-8")
    fp = compute_file_fingerprint(f)
    assert fp is not None
    assert fp["path"] == str(f.resolve())
    assert fp["size_bytes"] == 5
    assert fp["sha256"] == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    assert "modified_time_utc" in fp


def test_compute_file_fingerprint_missing() -> None:
    """Dosya yoksa None döner."""
    assert compute_file_fingerprint(Path("/nonexistent/file.txt")) is None


def test_create_experiment_output_dir(tmp_path: Path) -> None:
    """experiment_id altında config, outputs, reports, artifacts oluşturulur."""
    root = tmp_path / "experiments"
    exp_dir = create_experiment_output_dir("20260316_120000_abc12345", root)
    assert exp_dir == root / "20260316_120000_abc12345"
    assert (exp_dir / "config").is_dir()
    assert (exp_dir / "outputs").is_dir()
    assert (exp_dir / "reports").is_dir()
    assert (exp_dir / "artifacts").is_dir()


def test_write_experiment_manifest(tmp_path: Path) -> None:
    """manifest.json yazılır ve okunabilir."""
    exp_dir = tmp_path / "exp1"
    exp_dir.mkdir(parents=True)
    data = {"experiment_id": "exp1", "pipeline_mode": PIPELINE_MODE_DAILY, "run_timestamp_utc": "2026-03-16T12:00:00Z"}
    path = write_experiment_manifest(data, exp_dir)
    assert path == exp_dir / "manifest.json"
    assert path.exists()
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["experiment_id"] == "exp1"


def test_copy_or_snapshot_key_outputs_existing(tmp_path: Path) -> None:
    """Mevcut dosyalar outputs altına kopyalanır."""
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "latest_signals.csv").write_text("ticker,signal_date\nAAPL,2026-03-01", encoding="utf-8")
    (state_dir / "execution_log.csv").write_text("ticker,status\nAAPL,FILLED", encoding="utf-8")
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir(parents=True)
    (exp_dir / "outputs").mkdir(parents=True)
    n = copy_or_snapshot_key_outputs(exp_dir, state_dir=state_dir, pipeline_mode=PIPELINE_MODE_DAILY)
    assert n >= 2
    assert (exp_dir / "outputs" / "latest_signals.csv").exists()
    assert (exp_dir / "outputs" / "execution_log.csv").exists()


def test_copy_or_snapshot_key_outputs_missing_skipped(tmp_path: Path) -> None:
    """Eksik dosyalar atlanır; hata oluşmaz."""
    state_dir = tmp_path / "empty_state"
    state_dir.mkdir(parents=True)
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir(parents=True)
    (exp_dir / "outputs").mkdir(parents=True)
    n = copy_or_snapshot_key_outputs(exp_dir, state_dir=state_dir, pipeline_mode=PIPELINE_MODE_DAILY)
    assert n == 0


def test_append_to_experiment_index(tmp_path: Path) -> None:
    """experiment_index.csv oluşturulur ve satır append edilir."""
    root = tmp_path / "experiments"
    root.mkdir(parents=True)
    append_to_experiment_index(
        {
            "experiment_id": "id1",
            "run_timestamp_utc": "2026-03-16T12:00:00Z",
            "pipeline_mode": PIPELINE_MODE_DAILY,
            "strategy_name": "s1",
            "status": "success",
            "output_path": str(root / "id1"),
        },
        experiments_root=root,
    )
    index_path = root / "experiment_index.csv"
    assert index_path.exists()
    with index_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["experiment_id"] == "id1"
    assert rows[0]["pipeline_mode"] == PIPELINE_MODE_DAILY

    append_to_experiment_index(
        {"experiment_id": "id2", "pipeline_mode": PIPELINE_MODE_DIAGNOSTICS, "status": "success", "output_path": str(root / "id2")},
        experiments_root=root,
    )
    with index_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert len(rows) == 2


def test_load_experiment_manifest(tmp_path: Path) -> None:
    """Kayıtlı manifest load_experiment_manifest ile okunur."""
    root = tmp_path / "experiments"
    (root / "exp_abc").mkdir(parents=True)
    (root / "exp_abc" / "manifest.json").write_text(
        '{"experiment_id":"exp_abc","pipeline_mode":"daily_pipeline"}',
        encoding="utf-8",
    )
    loaded = load_experiment_manifest("exp_abc", root)
    assert loaded is not None
    assert loaded["experiment_id"] == "exp_abc"
    assert load_experiment_manifest("nonexistent", root) is None


def test_list_registered_experiments(tmp_path: Path) -> None:
    """list_registered_experiments indeks CSV'den satırları döner."""
    root = tmp_path / "experiments"
    root.mkdir(parents=True)
    append_to_experiment_index(
        {"experiment_id": "a1", "run_timestamp_utc": "2026-03-16T12:00:00Z", "pipeline_mode": PIPELINE_MODE_DAILY, "output_path": ""},
        experiments_root=root,
    )
    append_to_experiment_index(
        {"experiment_id": "a2", "run_timestamp_utc": "2026-03-16T13:00:00Z", "pipeline_mode": PIPELINE_MODE_DIAGNOSTICS, "output_path": ""},
        experiments_root=root,
    )
    rows = list_registered_experiments(root)
    assert len(rows) == 2
    rows_limited = list_registered_experiments(root, limit=1)
    assert len(rows_limited) == 1


def test_find_experiments_by_mode(tmp_path: Path) -> None:
    """find_experiments_by_mode sadece ilgili pipeline_mode döner."""
    root = tmp_path / "experiments"
    root.mkdir(parents=True)
    for eid, mode in [("e1", PIPELINE_MODE_DAILY), ("e2", PIPELINE_MODE_DAILY), ("e3", PIPELINE_MODE_DIAGNOSTICS)]:
        append_to_experiment_index(
            {"experiment_id": eid, "pipeline_mode": mode, "run_timestamp_utc": "2026-03-16T12:00:00Z", "output_path": ""},
            experiments_root=root,
        )
    found = find_experiments_by_mode(PIPELINE_MODE_DAILY, root)
    assert len(found) == 2
    assert all(r["pipeline_mode"] == PIPELINE_MODE_DAILY for r in found)


def test_find_experiments_by_strategy(tmp_path: Path) -> None:
    """find_experiments_by_strategy strategy_name içeren satırları döner."""
    root = tmp_path / "experiments"
    root.mkdir(parents=True)
    append_to_experiment_index(
        {"experiment_id": "s1", "pipeline_mode": PIPELINE_MODE_DAILY, "strategy_name": "breakout", "output_path": ""},
        experiments_root=root,
    )
    append_to_experiment_index(
        {"experiment_id": "s2", "pipeline_mode": PIPELINE_MODE_DAILY, "strategy_name": "momentum", "output_path": ""},
        experiments_root=root,
    )
    found = find_experiments_by_strategy("breakout", root)
    assert len(found) == 1
    assert found[0]["strategy_name"] == "breakout"


def test_register_experiment_full(tmp_path: Path) -> None:
    """register_experiment dizin açar, manifest yazar, çıktı kopyalar, indekse ekler; experiment_id döner."""
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    (state_dir / "latest_signals.csv").write_text("ticker\nAAPL", encoding="utf-8")
    root = tmp_path / "experiments"
    exp_id = register_experiment(
        PIPELINE_MODE_DAILY,
        state_dir=state_dir,
        as_of_date="2026-03-01",
        experiments_root=root,
    )
    assert exp_id is not None
    assert (root / exp_id).is_dir()
    assert (root / exp_id / "manifest.json").exists()
    manifest = load_experiment_manifest(exp_id, root)
    assert manifest is not None
    assert manifest["as_of_date"] == "2026-03-01"
    assert (root / exp_id / "outputs" / "latest_signals.csv").exists()
    index_rows = list_registered_experiments(root)
    assert any(r["experiment_id"] == exp_id for r in index_rows)


def test_register_experiment_graceful_no_state_dir(tmp_path: Path) -> None:
    """state_dir olmadan register hata vermeden experiment_id ve manifest üretir."""
    root = tmp_path / "experiments"
    exp_id = register_experiment(PIPELINE_MODE_DAILY, experiments_root=root)
    assert exp_id is not None
    assert (root / exp_id / "manifest.json").exists()
