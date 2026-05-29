from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


REQUIRED_OUTPUT_FILES = {
    "scores": "stock_scores_latest.csv",
    "explanations": "stock_score_explanations_latest.json",
    "benchmark_context": "benchmark_context.json",
    "data_quality": "data_quality_report.json",
    "model_metadata": "model_metadata.json",
}

MISSING_OUTPUT_MESSAGE = (
    "Scoring çıktı dosyaları bulunamadı. Önce scoring export çalıştırın:\n"
    "venv\\Scripts\\python.exe -m src.stock_scoring.runner --config configs\\stock_scoring.yaml"
)

FORBIDDEN_LANGUAGE = ["buy", "sell", "recommendation"]


@dataclass(frozen=True)
class DashboardConfig:
    output_dir: Path
    page_title: str = "Stock Scoring Dashboard"
    model_metadata_file: str = "model_metadata.json"
    score_history_file: str = "score_history.csv"
    label_changes_file: str = "label_changes.csv"
    sector_breakdown_file: str = "sector_breakdown.csv"
    forward_shadow_registry_file: str = "forward_shadow_registry.csv"
    forward_shadow_outcomes_file: str = "forward_shadow_outcomes.csv"
    label_forward_summary_file: str = "label_forward_summary.csv"
    fundamental_snapshot_file: str = "fundamental_snapshot.csv"
    fundamental_coverage_report_file: str = "fundamental_coverage_report.json"
    universe_snapshot_file: str = "universe_snapshot.json"
    point_in_time_report_file: str = "point_in_time_report.json"


@dataclass(frozen=True)
class DashboardData:
    scores: pd.DataFrame
    explanations: dict[str, Any]
    benchmark_context: dict[str, Any]
    data_quality: dict[str, Any]
    model_metadata: dict[str, Any]
    score_history: pd.DataFrame | None
    label_changes: pd.DataFrame | None
    sector_breakdown: pd.DataFrame | None
    forward_shadow_registry: pd.DataFrame | None
    forward_shadow_outcomes: pd.DataFrame | None
    label_forward_summary: pd.DataFrame | None
    fundamental_snapshot: pd.DataFrame | None
    fundamental_coverage: dict[str, Any] | None
    universe_snapshot: dict[str, Any] | None
    point_in_time_report: dict[str, Any] | None
    paths: dict[str, Path]


@dataclass(frozen=True)
class LoadResult:
    ok: bool
    data: DashboardData | None = None
    missing_files: list[Path] | None = None
    message: str = ""


def load_dashboard_config(config_path: str | Path) -> DashboardConfig:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    return DashboardConfig(
        output_dir=Path(raw.get("output_dir", "outputs/scoring")),
        page_title=str(raw.get("page_title", "Stock Scoring Dashboard")),
        model_metadata_file=str(raw.get("model_metadata_file", "model_metadata.json")),
        score_history_file=str(raw.get("score_history_file", "score_history.csv")),
        label_changes_file=str(raw.get("label_changes_file", "label_changes.csv")),
        sector_breakdown_file=str(raw.get("sector_breakdown_file", "sector_breakdown.csv")),
        forward_shadow_registry_file=str(raw.get("forward_shadow_registry_file", "forward_shadow_registry.csv")),
        forward_shadow_outcomes_file=str(raw.get("forward_shadow_outcomes_file", "forward_shadow_outcomes.csv")),
        label_forward_summary_file=str(raw.get("label_forward_summary_file", "label_forward_summary.csv")),
        fundamental_snapshot_file=str(raw.get("fundamental_snapshot_file", "fundamental_snapshot.csv")),
        fundamental_coverage_report_file=str(
            raw.get("fundamental_coverage_report_file", "fundamental_coverage_report.json")
        ),
        universe_snapshot_file=str(raw.get("universe_snapshot_file", "universe_snapshot.json")),
        point_in_time_report_file=str(raw.get("point_in_time_report_file", "point_in_time_report.json")),
    )


def expected_output_paths(output_dir: str | Path, model_metadata_file: str = "model_metadata.json") -> dict[str, Path]:
    root = Path(output_dir)
    filenames = dict(REQUIRED_OUTPUT_FILES)
    filenames["model_metadata"] = model_metadata_file
    return {name: root / filename for name, filename in filenames.items()}


def validate_output_files(output_dir: str | Path, model_metadata_file: str = "model_metadata.json") -> tuple[bool, list[Path]]:
    paths = expected_output_paths(output_dir, model_metadata_file)
    missing = [path for path in paths.values() if not path.exists()]
    return len(missing) == 0, missing


def load_dashboard_data(config: DashboardConfig) -> LoadResult:
    ok, missing = validate_output_files(config.output_dir, config.model_metadata_file)
    if not ok:
        return LoadResult(ok=False, missing_files=missing, message=MISSING_OUTPUT_MESSAGE)

    paths = expected_output_paths(config.output_dir, config.model_metadata_file)
    history_path = config.output_dir / config.score_history_file
    label_changes_path = config.output_dir / config.label_changes_file
    sector_breakdown_path = config.output_dir / config.sector_breakdown_file
    scores = pd.read_csv(paths["scores"])
    explanations = _read_json(paths["explanations"])
    benchmark_context = _read_json(paths["benchmark_context"])
    data_quality = _read_json(paths["data_quality"])
    model_metadata = _read_json(paths["model_metadata"])
    score_history = pd.read_csv(history_path) if history_path.exists() else None
    label_changes = pd.read_csv(label_changes_path) if label_changes_path.exists() else None
    sector_breakdown = pd.read_csv(sector_breakdown_path) if sector_breakdown_path.exists() else None
    forward_registry_path = config.output_dir / config.forward_shadow_registry_file
    forward_outcomes_path = config.output_dir / config.forward_shadow_outcomes_file
    forward_shadow_registry = pd.read_csv(forward_registry_path) if forward_registry_path.exists() else None
    forward_shadow_outcomes = pd.read_csv(forward_outcomes_path) if forward_outcomes_path.exists() else None
    label_summary_path = config.output_dir / config.label_forward_summary_file
    label_forward_summary = pd.read_csv(label_summary_path) if label_summary_path.exists() else None
    fundamental_snapshot_path = config.output_dir / config.fundamental_snapshot_file
    fundamental_coverage_path = config.output_dir / config.fundamental_coverage_report_file
    fundamental_snapshot = (
        pd.read_csv(fundamental_snapshot_path) if fundamental_snapshot_path.exists() else None
    )
    fundamental_coverage = (
        _read_json(fundamental_coverage_path) if fundamental_coverage_path.exists() else None
    )
    universe_snapshot_path = config.output_dir / config.universe_snapshot_file
    point_in_time_report_path = config.output_dir / config.point_in_time_report_file
    universe_snapshot = _read_json(universe_snapshot_path) if universe_snapshot_path.exists() else None
    point_in_time_report = (
        _read_json(point_in_time_report_path) if point_in_time_report_path.exists() else None
    )
    return LoadResult(
        ok=True,
        data=DashboardData(
            scores=scores,
            explanations=explanations,
            benchmark_context=benchmark_context,
            data_quality=data_quality,
            model_metadata=model_metadata,
            score_history=score_history,
            label_changes=label_changes,
            sector_breakdown=sector_breakdown,
            forward_shadow_registry=forward_shadow_registry,
            forward_shadow_outcomes=forward_shadow_outcomes,
            label_forward_summary=label_forward_summary,
            fundamental_snapshot=fundamental_snapshot,
            fundamental_coverage=fundamental_coverage,
            universe_snapshot=universe_snapshot,
            point_in_time_report=point_in_time_report,
            paths=paths,
        ),
        missing_files=[],
        message="",
    )


def find_forbidden_language(payload: str) -> list[str]:
    lowered = payload.lower()
    return [word for word in FORBIDDEN_LANGUAGE if word in lowered]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
