"""
Senaryo motoru CLI giriş noktası.

Senaryo dosyasını yükler, tüm kombinasyonları çalıştırır,
mevcut experiment_runner.run_single_experiment kullanarak deneyleri yürütür
ve birleşik özet CSV yazar.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from dataclasses import asdict
from pathlib import Path

from .experiment_runner import run_single_experiment, _format_stop_loss_suffix
from .scenario_engine import expand_scenario, load_scenarios

logger = logging.getLogger(__name__)


def _build_experiment_name(
    scenario_name: str,
    ticker_file: str,
    period: str,
    strategy_mode: str,
    holding_days: int,
    stop_loss: float,
    breakout_lookback: int,
    volume_spike_multiplier: float,
) -> str:
    """experiment_runner ile uyumlu deney adı üretir."""
    suffix = f"_h{holding_days}_{_format_stop_loss_suffix(stop_loss)}_bl{breakout_lookback}_vm{volume_spike_multiplier}"
    stem = Path(ticker_file).stem
    return f"{scenario_name}_{stem}_{period}_{strategy_mode}{suffix}"


def run_all_scenarios(
    config_path: str | Path,
    output_path: str | Path,
    source_config_file: str | None = None,
    allow_large_grid: bool = False,
) -> None:
    """
    Senaryo dosyasını yükler, her kombinasyon için run_single_experiment çağırır,
    toplanan özetleri scenario_name (ve istenirse source_config_file) ile CSV'ye yazar.
    """
    config_path = Path(config_path)
    output_path = Path(output_path)
    source_label = source_config_file or str(config_path)

    try:
        scenarios = load_scenarios(config_path)
    except FileNotFoundError as e:
        print(f"Hata: {e}", file=sys.stderr)
        sys.exit(1)
    except (ValueError, ImportError) as e:
        print(f"Senaryo dosyası hatası: {e}", file=sys.stderr)
        sys.exit(1)

    all_rows: list[dict] = []
    rows_by_scenario: dict[str, list[dict]] = {}
    total = 0
    for sc in scenarios:
        for _ in expand_scenario(sc):
            total += 1

    logger.info("Senaryolardan tahmini deney kombinasyonu sayısı: %d", total)
    if total > 200 and not allow_large_grid:
        print(
            f"Uyarı: {total} adet deney kombinasyonu üretilecek. "
            "Bu, uzun süren bir koşuya yol açabilir. "
            "Devam etmek için --allow-large-grid bayrağını kullanın.",
            file=sys.stderr,
        )
        return

    run_index = 0
    for scenario in scenarios:
        expanded = expand_scenario(scenario)
        for params in expanded:
            run_index += 1
            exp_name = _build_experiment_name(
                params["scenario_name"],
                params["ticker_file"],
                params["period"],
                params["strategy_mode"],
                params["holding_days"],
                params["stop_loss"],
                params["breakout_lookback"],
                params["volume_spike_multiplier"],
            )
            print(f"[{run_index}/{total}] {exp_name}")

            try:
                summary = run_single_experiment(
                    experiment_name=exp_name,
                    ticker_file=params["ticker_file"],
                    period=params["period"],
                    strategy_mode=params["strategy_mode"],
                    walk_forward=params["walk_forward"],
                    holding_days=params["holding_days"],
                    stop_loss=params["stop_loss"],
                    breakout_lookback=params["breakout_lookback"],
                    volume_spike_multiplier=params["volume_spike_multiplier"],
                    ranking_mode=params.get("ranking_mode", "baseline"),
                    exit_mode=params.get("exit_mode"),
                    atr_period=params.get("atr_period"),
                    atr_multiplier=params.get("atr_multiplier"),
                    exit_lookback=params.get("exit_lookback"),
                    take_profit_pct=params.get("take_profit_pct"),
                )
            except Exception as e:
                logger.exception("Deney başarısız: %s", exp_name)
                print(f"  Atlandı (hata): {e}", file=sys.stderr)
                continue

            record = asdict(summary)
            record["scenario_name"] = params["scenario_name"]
            record["source_config_file"] = source_label
            all_rows.append(record)
            rows_by_scenario.setdefault(params["scenario_name"], []).append(record)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not all_rows:
        print("Hiçbir sonuç yazılmadı.", file=sys.stderr)
        return

    # Sütun sırası: scenario_name, source_config_file, sonra diğer alanlar
    extra = ("scenario_name", "source_config_file")
    fieldnames = list(extra) + [k for k in all_rows[0].keys() if k not in extra]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    print(f"Özet: {len(all_rows)} satır -> {output_path}")

    # İsteğe bağlı: her senaryo için top_n_candidates raporu (validation_excess_vs_spy desc)
    # Önce validation_total_trades >= 30 dene; aday yoksa >= 20 ile dene ki top dosyası yazılabilsin
    for scenario in scenarios:
        n = getattr(scenario, "top_n_candidates", None)
        if n is None or n <= 0:
            continue
        rows = rows_by_scenario.get(scenario.name, [])
        for min_validation_trades in (30, 20):
            filtered = [r for r in rows if (r.get("validation_total_trades") or 0) >= min_validation_trades]
            if filtered:
                break
        filtered.sort(
            key=lambda r: (r.get("validation_excess_vs_spy") is not None, r.get("validation_excess_vs_spy") or -1e9),
            reverse=True,
        )
        top = filtered[:n]
        if not top:
            logger.info("Senaryo %s: validation_total_trades >= 20 olan aday yok, top_candidates dosyası yazılmadı.", scenario.name)
            continue
        stem = output_path.stem
        suffix = f"_top{n}_{scenario.name}{output_path.suffix}"
        top_path = output_path.parent / (stem + suffix)
        with top_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in top:
                writer.writerow(row)
        print(f"Top {n} aday (validation_trades>={min_validation_trades}): {len(top)} satır -> {top_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Senaryo dosyasından deneyleri çalıştırıp birleşik CSV üretir.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="scenarios/default_scenarios.yaml",
        help="Senaryo YAML/JSON dosya yolu.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/experiments/scenario_runs_summary.csv",
        help="Çıktı CSV dosya yolu.",
    )
    parser.add_argument(
        "--allow-large-grid",
        action="store_true",
        help="200'den fazla kombinasyonlu büyük grid çalıştırılmasına izin ver.",
    )
    return parser.parse_args()


def main() -> int:
    from .utils import setup_logging
    setup_logging()
    args = parse_args()
    run_all_scenarios(
        config_path=args.config,
        output_path=args.output,
        source_config_file=args.config,
        allow_large_grid=args.allow_large_grid,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
