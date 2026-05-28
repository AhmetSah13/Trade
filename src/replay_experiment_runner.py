from __future__ import annotations

"""
Replay Experiment Runner (v1).

Amaç:
- Farklı strateji parametreleri ile birden fazla historical paper replay deneyi
  çalıştırmak ve tek bir karşılaştırma tablosu (CSV + Markdown) üretmek.

Notlar:
- Strateji ve günlük lifecycle mantığı historical_paper_replay + paper_trading_pipeline
  üzerinden yeniden kullanılır, burada sadece orkestrasyon ve agregasyon yapılır.
"""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .historical_paper_replay import ReplayConfig, run_historical_replay
from .experiment_metadata import write_run_metadata
from .sample_quality import compute_sample_quality_flag


logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    name: str
    breakout_lookback: int
    volume_spike_multiplier: float
    market_regime_filter: str
    relative_strength_filter: str = "none"
    trend_quality_filter: str = "none"
    use_signal_quality_filter: bool = True
    use_portfolio_construction: bool = True


EXPERIMENTS: List[ExperimentConfig] = [
    ExperimentConfig(
        name="baseline",
        breakout_lookback=10,
        volume_spike_multiplier=1.2,
        market_regime_filter="neutral_and_bullish",
    ),
    ExperimentConfig(
        name="bullish_only",
        breakout_lookback=10,
        volume_spike_multiplier=1.2,
        market_regime_filter="bullish_only",
    ),
    ExperimentConfig(
        name="short_breakout",
        breakout_lookback=5,
        volume_spike_multiplier=1.2,
        market_regime_filter="neutral_and_bullish",
    ),
    ExperimentConfig(
        name="short_breakout_bullish",
        breakout_lookback=5,
        volume_spike_multiplier=1.2,
        market_regime_filter="bullish_only",
    ),
]


def run_experiments(
    ticker_file: str,
    period: str,
    start_date: str,
    end_date: str,
    base_output_dir: str = "outputs/replay_experiments",
) -> pd.DataFrame:
    """
    Verilen tarih aralığında, sabit deney listesini çalıştırır ve toplu sonuç tablosu döndürür.
    """
    base_dir = Path(base_output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []

    for exp in EXPERIMENTS:
        logger.info("Running experiment: %s", exp.name)
        exp_dir = base_dir / exp.name
        exp_dir.mkdir(parents=True, exist_ok=True)

        cfg = ReplayConfig(
            ticker_file=ticker_file,
            period=period,
            start_date=start_date,
            end_date=end_date,
            output_dir=str(exp_dir),
            breakout_lookback=exp.breakout_lookback,
            volume_spike_multiplier=exp.volume_spike_multiplier,
            market_regime_filter=exp.market_regime_filter,
            relative_strength_filter=exp.relative_strength_filter,
            trend_quality_filter=exp.trend_quality_filter,
            use_signal_quality_filter=exp.use_signal_quality_filter,
            use_portfolio_construction=exp.use_portfolio_construction,
        )

        # Replay çalıştır
        summary = run_historical_replay(cfg)

        # replay_summary.json içinden ek doğrulama yapmak istersek:
        json_path = exp_dir / "replay_summary.json"
        if json_path.exists() and json_path.stat().st_size > 0:
            try:
                with json_path.open("r", encoding="utf-8") as f:
                    summary = json.load(f)
            except Exception:  # noqa: BLE001
                pass

        flag, trade_count, basis = compute_sample_quality_flag(summary.get("total_closed_trades"))

        row: Dict[str, Any] = {
            "name": exp.name,
            "trades": summary.get("total_closed_trades"),
            "win_rate": summary.get("win_rate"),
            "avg_return": summary.get("avg_trade_return"),
            "cumulative_return": summary.get("cumulative_return"),
            "max_drawdown": summary.get("max_drawdown"),
            "final_portfolio_value": summary.get("final_portfolio_value"),
            "sample_quality_flag": flag,
            "sample_quality_basis": basis,
            "sample_trade_count": trade_count,
        }
        results.append(row)

        logger.info(
            "Completed: %s | cum_return=%s win_rate=%s",
            exp.name,
            summary.get("cumulative_return"),
            summary.get("win_rate"),
        )

        # Deney metadata'sı (tek varyasyon içinde birden fazla parametre değişmiş olabilir;
        # bu yüzden changed_parameter alanını boş bırakıp parameter_overrides'u dolduruyoruz)
        meta: Dict[str, Any] = {
            "experiment_name": exp.name,
            "experiment_type": "historical_replay_experiment",
            "strategy_mode": "breakout_volume_momentum_exit",
            "ticker_file": ticker_file,
            "period": period,
            "date_range": {
                "start": start_date,
                "end": end_date,
            },
            "parameter_overrides": {
                "breakout_lookback": exp.breakout_lookback,
                "volume_spike_multiplier": exp.volume_spike_multiplier,
                "market_regime_filter": exp.market_regime_filter,
                "relative_strength_filter": exp.relative_strength_filter,
                "trend_quality_filter": exp.trend_quality_filter,
                "use_signal_quality_filter": exp.use_signal_quality_filter,
                "use_portfolio_construction": exp.use_portfolio_construction,
            },
            "market_regime_filter": exp.market_regime_filter,
            "relative_strength_filter": exp.relative_strength_filter,
            "trend_quality_filter": exp.trend_quality_filter,
            "breakout_lookback": exp.breakout_lookback,
            "volume_spike_multiplier": exp.volume_spike_multiplier,
            "min_recent_return": None,
            "breakout_buffer": None,
            "use_sma50_trend_filter": None,
            "breakout_quality_filter": "close_gt_sma20",
            "ranking_mode": "combined_score",
            "exit_mode": None,
            "holding_days": None,
            "stop_loss": None,
            "max_positions": None,
            "use_portfolio_construction": exp.use_portfolio_construction,
            "metadata_version": 1,
            "source_script": "replay_experiment_runner.py",
            "baseline_doc_ref": "docs/BASELINE_STRATEGY.md",
            "output_dir": str(exp_dir),
            "changed_parameter": None,
            "changed_from": None,
            "changed_to": None,
            "sample_quality_flag": flag,
            "sample_quality_basis": basis,
            "sample_trade_count": trade_count,
            "notes": None,
        }
        write_run_metadata(exp_dir, meta)

    # Sonuçları DataFrame'e dök
    df = pd.DataFrame(results)
    if not df.empty and "cumulative_return" in df.columns:
        df = df.sort_values("cumulative_return", ascending=False)

    # CSV çıktısı
    csv_path = base_dir / "experiment_results.csv"
    df.to_csv(csv_path, index=False)

    # Markdown çıktısı
    md_path = base_dir / "experiment_results.md"
    lines: List[str] = []
    lines.append("# Historical Replay Experiments")
    lines.append("")
    lines.append(f"- **ticker_file:** {ticker_file}")
    lines.append(f"- **period:** {period}")
    lines.append(f"- **tarih aralığı:** {start_date} → {end_date}")
    lines.append("")
    lines.append("## Sonuç tablosu")
    lines.append("")
    lines.append("| experiment | trades | win_rate | avg_return | cum_return | max_dd | final_portfolio_value | sample_flag |")
    lines.append("| ---------- | ------ | -------- | ---------- | ---------- | ------ | ---------------------- | ----------- |")
    for _, r in df.iterrows():
        lines.append(
            f"| {r['name']} | {r['trades']} | {r['win_rate']} | {r['avg_return']} | "
            f"{r['cumulative_return']} | {r['max_drawdown']} | {r['final_portfolio_value']} | {r.get('sample_quality_flag')} |"
        )
    lines.append("")

    # En iyi ve en kötü deney
    if not df.empty and "cumulative_return" in df.columns:
        best = df.iloc[0]
        worst = df.iloc[-1]
        lines.append("## Özet")
        lines.append("")
        lines.append(
            f"- **En iyi deney (cumulative_return):** {best['name']} "
            f"(cum_return={best['cumulative_return']}, win_rate={best['win_rate']})"
        )
        lines.append(
            f"- **En zayıf deney:** {worst['name']} "
            f"(cum_return={worst['cumulative_return']}, win_rate={worst['win_rate']})"
        )
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")

    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay experiment runner (v1).")
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="2y")
    parser.add_argument("--start-date", type=str, required=True)
    parser.add_argument("--end-date", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/replay_experiments")
    return parser.parse_args()


def main() -> None:
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = parse_args()
    run_experiments(
        ticker_file=args.ticker_file,
        period=args.period,
        start_date=args.start_date,
        end_date=args.end_date,
        base_output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

