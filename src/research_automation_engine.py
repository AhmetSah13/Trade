# -*- coding: utf-8 -*-
"""
Research Automation Engine.

Strateji keşfini otomatikleştirir: parametre kombinasyonları üretir, deney çalıştırır,
sağlamlık ve doğrulama kurallarını değerlendirir, sonuçları kaydedip stratejileri sıralar.
Mevcut research_runner, robustness_analysis ve validation_framework kullanır.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import yaml

from .canonical_strategy_runner import run_canonical_strategy
from .portfolio_backtest_runner import load_strategy_data
from .research_runner import generate_parameter_grid, run_single_experiment
from .robustness_analysis import parameter_robustness_analysis
from .validation_framework import (
    build_strategy_scorecard,
    evaluate_acceptance_rules,
    load_validation_inputs,
)
from .experiment_registry import (
    PIPELINE_MODE_RESEARCH_AUTOMATION,
    register_experiment,
)

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("outputs/research_results")
DEFAULT_EXPERIMENTS_ROOT = Path("outputs/experiments")

# Strateji skoru ağırlıkları (talep edilen formül)
WEIGHT_CUMULATIVE_RETURN = 0.4
WEIGHT_STABILITY = 0.3
WEIGHT_ROBUSTNESS = 0.2
WEIGHT_MAX_DRAWDOWN = -0.1  # eksi çünkü drawdown düşük olmalı


def load_search_space(path: Union[Path, str]) -> Dict[str, Any]:
    """research_search_space.yaml dosyasını yükler."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def generate_combinations(
    search_space: Dict[str, Any],
    mode: str = "grid_search",
    max_experiments: Optional[int] = None,
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Arama uzayından (strategy_name, params) çiftleri üretir.
    mode: grid_search -> tüm kombinasyonlar; random_search -> en fazla max_experiments örnek.
    """
    strategies = search_space.get("strategies") or {}
    out: List[Tuple[str, Dict[str, Any]]] = []
    for strategy_name, param_lists in strategies.items():
        if not isinstance(param_lists, dict):
            continue
        grid = generate_parameter_grid(param_lists)
        for params in grid:
            out.append((strategy_name, params))
    if mode == "random_search" and max_experiments is not None and len(out) > max_experiments:
        random.shuffle(out)
        out = out[:max_experiments]
    return out


def _data_cache_key(config: Dict[str, Any]) -> Tuple[Any, ...]:
    """Aynı veriyi paylaşan deneyler için önbellek anahtarı (indikatörler lookback/volume'e bağlı)."""
    return (
        config.get("ticker_file", "data/tickers_nasdaq100.txt"),
        config.get("period", "5y"),
        int(config.get("breakout_lookback", 10)),
        float(config.get("volume_spike_multiplier", 1.5)),
        config.get("strategy_mode", "breakout_volume_momentum_exit"),
    )


def make_cached_runner() -> Any:
    """
    Aynı (ticker_file, period, breakout_lookback, volume_spike_multiplier) için veriyi
    bir kez indirip önbellekte tutan runner döndürür. 120 deneyde 120 yerine onlarca indirme yeter.
    """
    cache: Dict[Tuple[Any, ...], Dict[str, pd.DataFrame]] = {}

    def runner(**kwargs: Any) -> Dict[str, Any]:
        config = kwargs
        key = _data_cache_key(config)
        if key not in cache:
            logger.info("Veri önbelleğe alınıyor: ticker_file=%s period=%s lookback=%s vol_mult=%s", key[0], key[1], key[2], key[3])
            cache[key] = load_strategy_data(
                ticker_file=config.get("ticker_file", "data/tickers_nasdaq100.txt"),
                period=config.get("period", "5y"),
                strategy_mode=config.get("strategy_mode", "breakout_volume_momentum_exit"),
                breakout_lookback=int(config.get("breakout_lookback", 10)),
                volume_spike_multiplier=float(config.get("volume_spike_multiplier", 1.5)),
            )
        return run_canonical_strategy(**kwargs, data_by_ticker=cache[key])

    return runner


def run_experiments(
    combinations: List[Tuple[str, Dict[str, Any]]],
    base_config: Dict[str, Any],
    output_base_dir: Path,
    experiment_runner: Optional[Any] = None,
) -> pd.DataFrame:
    """Her parametre seti için run_single_experiment çalıştırır; tüm satırları DataFrame'de toplar."""
    rows: List[Dict[str, Any]] = []
    for i, (strategy_name, params) in enumerate(combinations):
        config = {**base_config, "strategy_name": strategy_name, **params}
        logger.info("Deney %d/%d: %s %s", i + 1, len(combinations), strategy_name, params)
        row = run_single_experiment(
            config,
            output_base_dir=output_base_dir,
            experiment_runner=experiment_runner,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def compute_raw_score(row: Dict[str, Any]) -> float:
    """
    Ham skor: 0.4*cumulative_return + 0.3*stability_score + 0.2*robustness_score - 0.1*|max_drawdown|
    Eksik değerler 0 kabul edilir (stability/robustness yoksa skor düşer).
    """
    cr = _safe_float(row.get("cumulative_return"))
    stability = _safe_float(row.get("stability_score"))
    robustness = _safe_float(row.get("robustness_score"))
    dd = _safe_float(row.get("max_drawdown"))
    if dd is None:
        dd = 0.0
    return (
        WEIGHT_CUMULATIVE_RETURN * (cr or 0.0)
        + WEIGHT_STABILITY * (stability or 0.0)
        + WEIGHT_ROBUSTNESS * (robustness or 0.0)
        + WEIGHT_MAX_DRAWDOWN * abs(dd)
    )


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def normalize_scores(series: pd.Series) -> pd.Series:
    """Min-max normalizasyonu ile [0, 1] aralığına çeker. Tek değer varsa 1.0 döner."""
    if series.empty or series.isna().all():
        return series
    mn = series.min()
    mx = series.max()
    if mx == mn:
        return pd.Series(1.0, index=series.index)
    return (series - mn) / (mx - mn)


def run_research_automation(config: Dict[str, Any]) -> pd.DataFrame:
    """
    Araştırma otomasyonunu çalıştırır:
    1. Parametre kombinasyonları üretir
    2. Deneyleri çalıştırır (backtest)
    3. Robustness analizi yapar
    4. Doğrulama kurallarını değerlendirir
    5. Sonuçları kaydeder, stratejileri sıralar
    6. strategy_discovery_results.csv ve best_strategies_report.md yazar
    Döner: strategy_discovery_results DataFrame (final_score'a göre sıralı).
    """
    search_space_path = config.get("search_space_path") or "configs/research_search_space.yaml"
    search_space = load_search_space(search_space_path)
    if not search_space.get("strategies"):
        logger.warning("Arama uzayı boş veya strategies yok: %s", search_space_path)
        return pd.DataFrame()

    mode = config.get("mode", "grid_search")
    max_experiments = config.get("max_experiments")
    base_config = config.get("base_config") or {}
    output_dir = Path(config.get("output_dir") or DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_rules_path = config.get("validation_rules_path") or "configs/validation_rules.yaml"
    experiments_root = Path(config.get("experiments_root") or DEFAULT_EXPERIMENTS_ROOT)

    combinations = generate_combinations(search_space, mode=mode, max_experiments=max_experiments)
    if not combinations:
        return pd.DataFrame()

    # 1. Deneyleri çalıştır (veri önbelleği: aynı lookback/volume için tek indirme)
    experiment_runner = config.get("experiment_runner") or make_cached_runner()
    sweep_df = run_experiments(
        combinations,
        base_config,
        output_dir,
        experiment_runner=experiment_runner,
    )
    if sweep_df.empty:
        return pd.DataFrame()
    sweep_path = output_dir / "parameter_sweep_results.csv"
    sweep_df.to_csv(sweep_path, index=False)

    # 2. Robustness analizi (gruplu; sonra satır bazında eşleştireceğiz)
    param_cols = [c for c in sweep_df.columns if c in (
        "breakout_lookback", "volume_spike_multiplier", "holding_days", "stop_loss", "max_positions",
        "rs_window", "sizing_mode",
    )]
    robustness_df = parameter_robustness_analysis(
        sweep_df,
        param_columns=param_cols if param_cols else None,
    )
    if not robustness_df.empty:
        robustness_path = output_dir / "parameter_robustness.csv"
        robustness_df.to_csv(robustness_path, index=False)

    # 3. Her satır için robustness_score eşleştir (param kolonları üzerinden merge)
    merge_cols = [c for c in param_cols if c in robustness_df.columns]
    if merge_cols and not robustness_df.empty:
        rob_sub = robustness_df[merge_cols + ["robustness_score"]].drop_duplicates(merge_cols)
        sweep_df = sweep_df.merge(rob_sub, on=merge_cols, how="left")
    else:
        sweep_df["robustness_score"] = None

    # 4. Validation: girdileri yükle, her satır için scorecard + kural değerlendirmesi
    validation_inputs = load_validation_inputs(research_results_dir=output_dir, state_dir=None)
    validation_inputs["parameter_sweep_results"] = sweep_df
    if not robustness_df.empty:
        validation_inputs["parameter_robustness"] = robustness_df

    rules_config: Dict[str, Any] = {}
    if Path(validation_rules_path).exists():
        with open(validation_rules_path, "r", encoding="utf-8") as f:
            rules_config = yaml.safe_load(f) or {}

    discovery_rows: List[Dict[str, Any]] = []
    for idx, row in sweep_df.iterrows():
        exp_id = row.get("experiment_id", "")
        strategy_name = row.get("strategy_name", "default")
        # Tek satırlık sweep ve robustness ile scorecard
        single_sweep = pd.DataFrame([row])
        inputs = {**validation_inputs, "parameter_sweep_results": single_sweep}
        scorecard = build_strategy_scorecard(inputs, strategy_name=strategy_name, experiment_id=exp_id)
        rule_results, validation_status = evaluate_acceptance_rules(scorecard, rules_config)
        raw_score = compute_raw_score({**row, "stability_score": scorecard.get("stability_score"), "robustness_score": row.get("robustness_score") or scorecard.get("robustness_score")})
        discovery_rows.append({
            "experiment_id": exp_id,
            "strategy_name": strategy_name,
            "parameters": row.get("parameter_json", json.dumps({k: row[k] for k in param_cols if k in row}, default=str)),
            "cumulative_return": row.get("cumulative_return"),
            "max_drawdown": row.get("max_drawdown"),
            "stability_score": scorecard.get("stability_score"),
            "robustness_score": row.get("robustness_score"),
            "validation_status": validation_status,
            "final_score": raw_score,
        })

    discovery_df = pd.DataFrame(discovery_rows)
    discovery_df["final_score"] = normalize_scores(pd.to_numeric(discovery_df["final_score"], errors="coerce").fillna(0))
    discovery_df = discovery_df.sort_values("final_score", ascending=False).reset_index(drop=True)

    # 5. Çıktı dosyaları (outputs/research_results/ altında)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_csv = output_dir / "strategy_discovery_results.csv"
    discovery_df.to_csv(results_csv, index=False)
    logger.info("Strateji keşif sonuçları: %s", results_csv)

    # 6. En iyi 10 strateji raporu
    report_path = output_dir / "best_strategies_report.md"
    write_best_strategies_report(discovery_df.head(10), report_path)
    logger.info("En iyi stratejiler raporu: %s", report_path)

    # 7. Her deneyi registry'ye kaydet
    for _, r in sweep_df.iterrows():
        try:
            register_experiment(
                PIPELINE_MODE_RESEARCH_AUTOMATION,
                experiment_id=str(r.get("experiment_id", "")),
                strategy_name=str(r.get("strategy_name", "")),
                parameters={k: r[k] for k in param_cols if k in r},
                research_results_dir=output_dir,
                experiments_root=experiments_root,
            )
        except Exception:  # pylint: disable=broad-except
            pass

    return discovery_df


def write_best_strategies_report(top_df: pd.DataFrame, path: Path) -> None:
    """En iyi stratejiler için Markdown raporu yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# En İyi Stratejiler Raporu",
        "",
        f"Üretim zamanı: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Özet",
        "",
        f"İlk 10 strateji (final_score'a göre sıralı).",
        "",
        "---",
        "",
    ]
    for i, (_, row) in enumerate(top_df.iterrows(), 1):
        lines.append(f"## {i}. {row.get('strategy_name', '')} — {row.get('experiment_id', '')}")
        lines.append("")
        lines.append("- **Parametreler:** " + str(row.get("parameters", "")))
        lines.append(f"- **Cumulative return:** {row.get('cumulative_return')}")
        lines.append(f"- **Max drawdown:** {row.get('max_drawdown')}")
        lines.append(f"- **Stability score:** {row.get('stability_score')}")
        lines.append(f"- **Robustness score:** {row.get('robustness_score')}")
        lines.append(f"- **Validation:** {row.get('validation_status')}")
        lines.append(f"- **Final score:** {row.get('final_score')}")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    """CLI: --search-space, --mode grid|random, --max-experiments."""
    parser = argparse.ArgumentParser(description="Research Automation Engine")
    parser.add_argument("--search-space", default="configs/research_search_space.yaml", help="Arama uzayı YAML")
    parser.add_argument("--mode", choices=["grid", "random"], default="grid", help="grid_search veya random_search")
    parser.add_argument("--max-experiments", type=int, default=None, help="Random modda maksimum deney sayısı")
    parser.add_argument("--output-dir", default=None, help="Çıktı dizini")
    parser.add_argument("-v", "--verbose", action="store_true", help="Detaylı log")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    config = {
        "search_space_path": args.search_space,
        "mode": "random_search" if args.mode == "random" else "grid_search",
        "max_experiments": args.max_experiments,
        "output_dir": args.output_dir,
    }
    df = run_research_automation(config)
    return 0 if df is not None and not df.empty else 1


if __name__ == "__main__":
    sys.exit(main())
