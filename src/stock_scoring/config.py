from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ScoringConfig:
    universe: str
    benchmark: str
    ticker_file: Path | None
    data_dir: Path
    benchmark_dir: Path
    output_dir: Path
    model_version: str = "stock_scoring_mvp_v1"
    min_history_days: int = 120
    trend_window: int = 100
    stale_after_days: int = 3
    min_price: float = 5.0
    min_avg_volume: float = 200_000.0
    candidate_threshold: float = 75.0
    avoid_threshold: float = 35.0
    factor_weights: dict[str, float] = field(
        default_factory=lambda: {
            "relative_momentum_score": 0.30,
            "trend_quality_score": 0.25,
            "risk_volatility_score": 0.20,
            "liquidity_score": 0.15,
            "pullback_extension_score": 0.10,
        }
    )


def load_config(path: str | Path) -> ScoringConfig:
    config_path = Path(path)
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    weights = raw.get("factor_weights") or {}
    default_weights = ScoringConfig(
        universe=str(raw.get("universe", "sp500")),
        benchmark=str(raw.get("benchmark", "SPY")),
        ticker_file=None,
        data_dir=Path("."),
        benchmark_dir=Path("."),
        output_dir=Path("."),
    ).factor_weights
    default_weights.update({str(k): float(v) for k, v in weights.items()})

    ticker_file_value = raw.get("ticker_file")
    return ScoringConfig(
        universe=str(raw.get("universe", "sp500")),
        benchmark=str(raw.get("benchmark", "SPY")).upper(),
        ticker_file=Path(ticker_file_value) if ticker_file_value else None,
        data_dir=Path(raw.get("data_dir", f"data/market_data/{raw.get('universe', 'sp500')}")),
        benchmark_dir=Path(raw.get("benchmark_dir", "data/market_data/benchmarks")),
        output_dir=Path(raw.get("output_dir", "outputs/scoring")),
        model_version=str(raw.get("model_version", "stock_scoring_mvp_v1")),
        min_history_days=int(raw.get("min_history_days", 120)),
        trend_window=int(raw.get("trend_window", 100)),
        stale_after_days=int(raw.get("stale_after_days", 3)),
        min_price=float(raw.get("min_price", 5.0)),
        min_avg_volume=float(raw.get("min_avg_volume", 200_000.0)),
        candidate_threshold=float(raw.get("candidate_threshold", 75.0)),
        avoid_threshold=float(raw.get("avoid_threshold", 35.0)),
        factor_weights=default_weights,
    )

