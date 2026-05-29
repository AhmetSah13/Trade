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
    "Scoring output files were not found. Run the scoring export first:\n"
    "venv\\Scripts\\python.exe -m src.stock_scoring.runner --config configs\\stock_scoring.yaml"
)

FORBIDDEN_LANGUAGE = ["buy", "sell", "recommendation"]


@dataclass(frozen=True)
class DashboardConfig:
    output_dir: Path
    page_title: str = "Stock Scoring Dashboard"
    model_metadata_file: str = "model_metadata.json"


@dataclass(frozen=True)
class DashboardData:
    scores: pd.DataFrame
    explanations: dict[str, Any]
    benchmark_context: dict[str, Any]
    data_quality: dict[str, Any]
    model_metadata: dict[str, Any]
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
    scores = pd.read_csv(paths["scores"])
    explanations = _read_json(paths["explanations"])
    benchmark_context = _read_json(paths["benchmark_context"])
    data_quality = _read_json(paths["data_quality"])
    model_metadata = _read_json(paths["model_metadata"])
    return LoadResult(
        ok=True,
        data=DashboardData(
            scores=scores,
            explanations=explanations,
            benchmark_context=benchmark_context,
            data_quality=data_quality,
            model_metadata=model_metadata,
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
