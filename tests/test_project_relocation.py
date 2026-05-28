"""Proje tasima / venv dogrulama kontrolleri."""

from __future__ import annotations

from pathlib import Path

from src.preflight_check_engine import (
    PreflightConfig,
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_WARN,
    validate_project_relocation,
)


def test_relocation_passes_for_current_repo(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("config.paths.PROJECT_ROOT", tmp_path)
    cfg = PreflightConfig(check_project_relocation=True)
    results = validate_project_relocation(cfg, tmp_path)
    names = {r.check_name: r.status for r in results}
    assert names["project_root_consistent"] == STATUS_PASS
    assert names["venv_present"] == STATUS_WARN
    assert names["active_reports_stale_paths"] == STATUS_PASS


def test_relocation_fails_when_venv_points_to_old_path(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("config.paths.PROJECT_ROOT", tmp_path)
    venv_dir = tmp_path / "venv"
    scripts = venv_dir / "Scripts"
    scripts.mkdir(parents=True)
    (scripts / "python.exe").write_bytes(b"")
    old = Path(r"C:\old\location\Trade\venv")
    (venv_dir / "pyvenv.cfg").write_text(
        f"home = C:\\Python\ncommand = C:\\Python\\python.exe -m venv {old}\n",
        encoding="utf-8",
    )
    cfg = PreflightConfig(check_project_relocation=True)
    results = validate_project_relocation(cfg, tmp_path)
    by_name = {r.check_name: r for r in results}
    assert by_name["venv_creation_path"].status == STATUS_FAIL
    assert "recreate_venv" in by_name["venv_creation_path"].suggested_fix
