from __future__ import annotations

"""
Replay Entry Quality Experiments (v1).

Amaç:
- Kısa breakout (short_breakout) baseline'ı üzerinde farklı giriş (entry) kalite
  filtre kombinasyonlarını historical replay ile karşılaştırmak.

Not:
- Strateji ve günlük lifecycle mantığı historical_paper_replay + paper_trading_pipeline
  üzerinden yeniden kullanılır; burada sadece orkestrasyon ve sonuç agregasyonu yapılır.
"""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from .historical_paper_replay import ReplayConfig, run_historical_replay
from .experiment_metadata import write_run_metadata
from .sample_quality import compute_sample_quality_flag


logger = logging.getLogger(__name__)


@dataclass
class EntryFilterConfig:
    name: str
    volume_spike_multiplier: float = 1.2
    min_recent_return: Optional[float] = None   # Örn: 0.02 = son N günde +%2
    require_breakout_buffer: Optional[float] = None  # Örn: 0.01 = breakout üstünde +1%
    use_signal_quality_filter: bool = True


EXPERIMENTS: List[EntryFilterConfig] = [
    EntryFilterConfig(
        name="baseline_short",
    ),
    EntryFilterConfig(
        name="higher_volume",
        volume_spike_multiplier=1.5,
    ),
    EntryFilterConfig(
        name="very_high_volume",
        volume_spike_multiplier=2.0,
    ),
    EntryFilterConfig(
        name="recent_strength",
        min_recent_return=0.02,
    ),
    EntryFilterConfig(
        name="strong_breakout",
        require_breakout_buffer=0.01,
    ),
    EntryFilterConfig(
        name="combined_strict",
        volume_spike_multiplier=1.5,
        min_recent_return=0.02,
        require_breakout_buffer=0.01,
    ),
]


MOMENTUM_SWEEP_VALUES: Sequence[float] = (0.0, 0.01, 0.02, 0.03, 0.05)

# Hızlı iterasyon için kısa ama daha yoğun koşular (4 deney)
FAST_GRID_BREAKOUT_LOOKBACK: Sequence[int] = (5, 10)
FAST_GRID_VOLUME_MULT: Sequence[float] = (1.0, 1.2)
FAST_GRID_MIN_RECENT_RETURN: float = 0.01
MIN_TRADES_FOR_VALID_SAMPLE: int = 10


def _run_single_entry_experiment(
    exp: EntryFilterConfig,
    ticker_file: str,
    period: str,
    start_date: str,
    end_date: str,
    exp_dir: Path,
    breakout_lookback: int = 5,
    market_regime_filter: str = "neutral_and_bullish",
    max_days: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Tek bir entry deneyini çalıştırır, replay_summary.json'dan metrikleri alır ve tek satır döndürür.
    """
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Short_breakout baz parametreleri + entry filtresine göre hacim/kalite ayarları
    cfg = ReplayConfig(
        ticker_file=ticker_file,
        period=period,
        start_date=start_date,
        end_date=end_date,
        output_dir=str(exp_dir),
        breakout_lookback=int(breakout_lookback),
        volume_spike_multiplier=exp.volume_spike_multiplier,
        market_regime_filter=str(market_regime_filter),
        relative_strength_filter="none",
        trend_quality_filter="none",
        use_signal_quality_filter=exp.use_signal_quality_filter,
        use_portfolio_construction=True,
        entry_filter_min_recent_return=exp.min_recent_return,
        entry_filter_breakout_buffer=exp.require_breakout_buffer,
        max_days=int(max_days) if max_days is not None else None,
    )

    summary = run_historical_replay(cfg)

    # replay_summary.json'dan okuma (güncel olsun)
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
        "breakout_lookback": int(breakout_lookback),
        "volume_spike_multiplier": exp.volume_spike_multiplier,
        "min_recent_return": exp.min_recent_return,
        "require_breakout_buffer": exp.require_breakout_buffer,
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

    logger.info(
        "Done: %s | trades=%s | valid_sample=%s | win_rate=%s | cum_return=%s",
        exp.name,
        row["trades"],
        row["sample_quality_flag"],
        row["win_rate"],
        row["cumulative_return"],
    )

    # Deney metadata'sı
    meta: Dict[str, Any] = {
        "experiment_name": exp.name,
        "experiment_type": "entry_quality_replay_experiment",
        "strategy_mode": "breakout_volume_momentum_exit",
        "ticker_file": ticker_file,
        "period": period,
        "date_range": {
            "start": start_date,
            "end": end_date,
        },
        "parameter_overrides": {
            "breakout_lookback": breakout_lookback,
            "volume_spike_multiplier": exp.volume_spike_multiplier,
            "min_recent_return": exp.min_recent_return,
            "breakout_buffer": exp.require_breakout_buffer,
            "market_regime_filter": "neutral_and_bullish",
        },
        "market_regime_filter": "neutral_and_bullish",
        "relative_strength_filter": "none",
        "trend_quality_filter": "none",
        "breakout_lookback": breakout_lookback,
        "volume_spike_multiplier": exp.volume_spike_multiplier,
        "min_recent_return": exp.min_recent_return,
        "breakout_buffer": exp.require_breakout_buffer,
        "use_sma50_trend_filter": None,
        "breakout_quality_filter": "close_gt_sma20",
        "ranking_mode": "combined_score",
        "exit_mode": "n_day_low_exit",
        "holding_days": 20,
        "stop_loss": 0.06,
        "max_positions": None,
        "use_portfolio_construction": True,
        "metadata_version": 1,
        "source_script": "replay_entry_quality_experiments.py",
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

    return row


def run_entry_quality_experiments(
    ticker_file: str,
    period: str,
    start_date: str,
    end_date: str,
    base_output_dir: str = "outputs/replay_entry_quality",
) -> pd.DataFrame:
    """
    Short_breakout baseline'ı üzerinde farklı entry kalite deneylerini çalıştırır.
    """
    base_dir = Path(base_output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []

    for exp in EXPERIMENTS:
        logger.info("Running entry experiment: %s", exp.name)
        exp_dir = base_dir / exp.name
        results.append(
            _run_single_entry_experiment(
                exp=exp,
                ticker_file=ticker_file,
                period=period,
                start_date=start_date,
                end_date=end_date,
                exp_dir=exp_dir,
                breakout_lookback=5,
                market_regime_filter="neutral_and_bullish",
            )
        )

    df = pd.DataFrame(results)
    if not df.empty and "cumulative_return" in df.columns:
        df = df.sort_values("cumulative_return", ascending=False)

    # CSV
    csv_path = base_dir / "entry_experiment_results.csv"
    df.to_csv(csv_path, index=False)

    # Markdown
    md_path = base_dir / "entry_experiment_results.md"
    lines: List[str] = []
    lines.append("# Entry Quality Experiments (short_breakout baseline)")
    lines.append("")
    lines.append(f"- **ticker_file:** {ticker_file}")
    lines.append(f"- **period:** {period}")
    lines.append(f"- **tarih aralığı:** {start_date} → {end_date}")
    lines.append("")
    lines.append("## Sonuç tablosu")
    lines.append("")
    lines.append("| experiment | vol_mult | min_recent_ret | breakout_buffer | trades | win_rate | avg_return | cum_return | max_dd | sample_flag |")
    lines.append("| ---------- | -------- | -------------- | ----------------| ------ | -------- | ---------- | ---------- | ------ | ----------- |")
    for _, r in df.iterrows():
        lines.append(
            f"| {r['name']} | {r['volume_spike_multiplier']} | {r['min_recent_return']} | "
            f"{r['require_breakout_buffer']} | {r['trades']} | {r['win_rate']} | {r['avg_return']} | "
            f"{r['cumulative_return']} | {r['max_drawdown']} | {r.get('sample_quality_flag')} |"
        )
    lines.append("")

    if not df.empty and "cumulative_return" in df.columns:
        best = df.iloc[0]
        worst = df.iloc[-1]
        lines.append("## Özet")
        lines.append("")
        lines.append(
            f"- **En iyi entry filtresi (cum_return):** {best['name']} "
            f"(cum_return={best['cumulative_return']}, win_rate={best['win_rate']})"
        )
        lines.append(
            f"- **En zayıf entry filtresi:** {worst['name']} "
            f"(cum_return={worst['cumulative_return']}, win_rate={worst['win_rate']})"
        )
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")

    return df


def run_min_recent_return_sweep(
    ticker_file: str,
    period: str,
    start_date: str,
    end_date: str,
    base_output_dir: str = "outputs/replay_entry_quality/min_recent_return_sweep",
    values: Sequence[float] = MOMENTUM_SWEEP_VALUES,
) -> pd.DataFrame:
    """
    Sadece min_recent_return eşiğini tarar (0.00, 0.01, 0.02, 0.03, 0.05).
    Diğer her şey short_breakout baseline'dır:
    - breakout_lookback=5
    - volume_spike_multiplier=1.2
    - market_regime_filter=neutral_and_bullish
    """
    base_dir = Path(base_output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    for v in values:
        exp = EntryFilterConfig(
            name=f"minret_{v:.2f}",
            volume_spike_multiplier=1.2,
            min_recent_return=float(v),
            require_breakout_buffer=None,
            use_signal_quality_filter=True,
        )
        logger.info("Running momentum sweep: min_recent_return=%.4f", float(v))
        exp_dir = base_dir / exp.name
        results.append(
            _run_single_entry_experiment(
                exp=exp,
                ticker_file=ticker_file,
                period=period,
                start_date=start_date,
                end_date=end_date,
                exp_dir=exp_dir,
                breakout_lookback=5,
                market_regime_filter="neutral_and_bullish",
            )
        )

    df = pd.DataFrame(results)
    if not df.empty and "cumulative_return" in df.columns:
        df = df.sort_values("cumulative_return", ascending=False)

    csv_path = base_dir / "momentum_sweep_results.csv"
    df.to_csv(csv_path, index=False)

    md_path = base_dir / "momentum_sweep_results.md"
    lines: List[str] = []
    lines.append("# min_recent_return Momentum Sweep (short_breakout baseline)")
    lines.append("")
    lines.append(f"- **ticker_file:** {ticker_file}")
    lines.append(f"- **period:** {period}")
    lines.append(f"- **tarih aralığı:** {start_date} → {end_date}")
    lines.append("")
    lines.append("## Sonuç tablosu (cumulative_return DESC)")
    lines.append("")
    lines.append("| experiment | min_recent_return | trades | win_rate | avg_return | cum_return | max_dd | final_portfolio_value |")
    lines.append("| ---------- | ----------------- | ------ | -------- | ---------- | ---------- | ------ | ---------------------- |")
    for _, r in df.iterrows():
        lines.append(
            f"| {r['name']} | {r['min_recent_return']} | {r['trades']} | {r['win_rate']} | {r['avg_return']} | "
            f"{r['cumulative_return']} | {r['max_drawdown']} | {r['final_portfolio_value']} |"
        )
    lines.append("")

    if not df.empty and "cumulative_return" in df.columns:
        best = df.iloc[0]
        worst = df.iloc[-1]
        lines.append("## Özet")
        lines.append("")
        lines.append(
            f"- **En iyi eşik (cumulative_return):** {best['min_recent_return']} "
            f"(cum_return={best['cumulative_return']}, trades={best['trades']}, win_rate={best['win_rate']})"
        )
        lines.append(
            f"- **En zayıf eşik:** {worst['min_recent_return']} "
            f"(cum_return={worst['cumulative_return']}, trades={worst['trades']}, win_rate={worst['win_rate']})"
        )
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Momentum sweep sonuçları yazıldı: %s", md_path)
    return df


def run_fast_frequency_grid(
    ticker_file: str,
    period: str,
    start_date: str,
    end_date: str,
    base_output_dir: str = "outputs/replay_entry_quality/fast_frequency_grid",
    max_days: int = 25,
) -> pd.DataFrame:
    """
    Hızlı iterasyon için 4 deneylik grid:
    - breakout_lookback: 5, 10
    - volume_spike_multiplier: 1.0, 1.2
    Sabit:
    - min_recent_return = 0.01
    - market_regime_filter = neutral_and_bullish
    - period önerisi: 6mo

    Eğer trades < 10 ise sample_valid=False işaretlenir ve "INVALID_SAMPLE" olarak değerlendirilir.
    """
    base_dir = Path(base_output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    for bl in FAST_GRID_BREAKOUT_LOOKBACK:
        for vm in FAST_GRID_VOLUME_MULT:
            exp = EntryFilterConfig(
                name=f"b{int(bl)}_v{vm:.1f}_minret{FAST_GRID_MIN_RECENT_RETURN:.2f}",
                volume_spike_multiplier=float(vm),
                min_recent_return=float(FAST_GRID_MIN_RECENT_RETURN),
                require_breakout_buffer=None,
                use_signal_quality_filter=True,
            )
            logger.info(
                "Running fast grid: breakout_lookback=%s volume_mult=%s min_recent_return=%s",
                bl,
                vm,
                FAST_GRID_MIN_RECENT_RETURN,
            )
            exp_dir = base_dir / exp.name
            results.append(
                _run_single_entry_experiment(
                    exp=exp,
                    ticker_file=ticker_file,
                    period=period,
                    start_date=start_date,
                    end_date=end_date,
                    exp_dir=exp_dir,
                    breakout_lookback=int(bl),
                    market_regime_filter="neutral_and_bullish",
                    max_days=int(max_days) if max_days is not None else None,
                )
            )

    df = pd.DataFrame(results)
    if not df.empty and "cumulative_return" in df.columns:
        df = df.sort_values("cumulative_return", ascending=False)

    csv_path = base_dir / "fast_frequency_results.csv"
    df.to_csv(csv_path, index=False)

    md_path = base_dir / "fast_frequency_results.md"
    lines: List[str] = []
    lines.append("# Fast Frequency Grid (entry frequency) — kısa koşu")
    lines.append("")
    lines.append(f"- **ticker_file:** {ticker_file}")
    lines.append(f"- **period:** {period}")
    lines.append(f"- **tarih aralığı:** {start_date} → {end_date}")
    lines.append(f"- **min_recent_return:** {FAST_GRID_MIN_RECENT_RETURN:.2f}")
    lines.append(f"- **min trades (valid sample):** {MIN_TRADES_FOR_VALID_SAMPLE}")
    lines.append("")
    lines.append("## Sonuç tablosu (cumulative_return DESC)")
    lines.append("")
    lines.append(
        "| breakout_lookback | volume_mult | trades | win_rate | avg_return | cum_return | max_dd | sample_valid |"
    )
    lines.append(
        "| ---------------: | ---------: | -----: | -------: | ---------: | ---------: | -----: | ----------: |"
    )
    for _, r in df.iterrows():
        lines.append(
            f"| {r['breakout_lookback']} | {r['volume_spike_multiplier']} | {r['trades']} | {r['win_rate']} | "
            f"{r['avg_return']} | {r['cumulative_return']} | {r['max_drawdown']} | {r['sample_valid']} |"
        )
    lines.append("")

    # Yorum: yeterli trade üretenler
    if "sample_valid" in df.columns and not df.empty:
        valid_df = df[df["sample_valid"] == True]
        lines.append("## Yorum")
        lines.append("")
        if valid_df.empty:
            lines.append(
                f"- **Yeterli örneklem yok:** Hiçbir konfigürasyon {MIN_TRADES_FOR_VALID_SAMPLE}+ kapanan trade üretmedi. "
                "Daha geniş evren (daha büyük ticker listesi) veya biraz daha uzun periyot (örn. 9mo–12mo) gerekir."
            )
        else:
            lines.append(f"- **Yeterli trade üreten konfig sayısı:** {len(valid_df)}")
            best = valid_df.sort_values("cumulative_return", ascending=False).iloc[0]
            lines.append(
                f"- **En iyi (valid) konfig:** breakout_lookback={best['breakout_lookback']}, "
                f"volume_mult={best['volume_spike_multiplier']} (cum_return={best['cumulative_return']}, "
                f"trades={best['trades']}, win_rate={best['win_rate']}, max_dd={best['max_drawdown']})"
            )
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Fast grid sonuçları yazıldı: %s", md_path)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay entry quality experiments (v1).")
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="2y")
    parser.add_argument("--start-date", type=str, required=True)
    parser.add_argument("--end-date", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/replay_entry_quality")
    parser.add_argument(
        "--max-days",
        type=int,
        default=25,
        help="Replay'i son N işlem günü ile sınırlar (hızlı iterasyon için).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=("full", "min_recent_return_sweep", "fast_frequency_grid"),
        help="full: sabit deney seti; min_recent_return_sweep: momentum eşiği taraması",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = parse_args()
    if args.mode == "min_recent_return_sweep":
        run_min_recent_return_sweep(
            ticker_file=args.ticker_file,
            period=args.period,
            start_date=args.start_date,
            end_date=args.end_date,
            base_output_dir=str(Path(args.output_dir) / "min_recent_return_sweep"),
        )
    elif args.mode == "fast_frequency_grid":
        run_fast_frequency_grid(
            ticker_file=args.ticker_file,
            period=args.period,
            start_date=args.start_date,
            end_date=args.end_date,
            base_output_dir=str(Path(args.output_dir) / "fast_frequency_grid"),
            max_days=int(args.max_days),
        )
    else:
        run_entry_quality_experiments(
            ticker_file=args.ticker_file,
            period=args.period,
            start_date=args.start_date,
            end_date=args.end_date,
            base_output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()

