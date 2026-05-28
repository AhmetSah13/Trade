"""
Rolling Window Edge Raporu CLI.

Aktif tez veya manuel parametrelerle rolling window edge analizi çalıştırıp
Markdown raporu üretir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .rolling_edge_analysis import (
    RollingConfig,
    generate_rolling_edge_report,
)


def _get_valid_strategy_modes() -> tuple:
    try:
        from config.settings import VALID_STRATEGY_MODES
        return VALID_STRATEGY_MODES
    except ImportError:
        return (
            "breakout_only",
            "breakout_and_trend",
            "breakout_and_volume",
            "volume_and_trend",
            "breakout_volume_trend",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rolling pencerelerde edge sağlamlık raporu üretir.",
    )
    parser.add_argument(
        "--use-active-thesis",
        action="store_true",
        help="Aktif tezi theses/active_thesis.yaml üzerinden kullan.",
    )
    parser.add_argument(
        "--ticker-file",
        type=str,
        default=None,
        help="Ticker listesi dosyası (manuel modda zorunlu).",
    )
    parser.add_argument(
        "--strategy-mode",
        type=str,
        default=None,
        help="Strateji modu (örn. breakout_and_volume).",
    )
    parser.add_argument(
        "--holding-days",
        type=int,
        default=None,
        help="Pozisyon elde tutma süresi (gün).",
    )
    parser.add_argument(
        "--stop-loss",
        type=float,
        default=None,
        help="Zarar durdurma oranı (örn. 0.05).",
    )
    parser.add_argument(
        "--breakout-lookback",
        type=int,
        default=None,
        metavar="N",
        help="Kırılma geriye bakış penceresi (gün). Manuel modda deney parametresi; verilmezse config varsayılanı kullanılır.",
    )
    parser.add_argument(
        "--volume-spike-multiplier",
        type=float,
        default=None,
        metavar="M",
        help="Hacim sıçraması çarpanı (Volume > M × PrevAvgVolume20). Manuel modda deney parametresi; verilmezse config varsayılanı kullanılır.",
    )
    parser.add_argument(
        "--window-months",
        type=int,
        default=6,
        help="Rolling pencere süresi (ay). Varsayılan: 6.",
    )
    parser.add_argument(
        "--step-months",
        type=int,
        default=3,
        help="Pencere adımı (ay). Varsayılan: 3.",
    )
    parser.add_argument(
        "--period",
        type=str,
        default="5y",
        help="Yüklenecek tarih aralığı (yfinance period). Varsayılan: 5y.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/reports/rolling/rolling_edge_report.md",
        help="Rapor çıktı dosyası. Varsayılan: outputs/reports/rolling/rolling_edge_report.md.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.use_active_thesis:
        from .thesis_registry import load_active_thesis, get_default_thesis_path
        thesis = load_active_thesis()
        if thesis is None:
            print(f"Aktif tez bulunamadı: {get_default_thesis_path()}. Önce promote_thesis ile tez atayın.")
            return 1
        ticker_file = thesis.get("ticker_file", "")
        strategy_mode = thesis.get("strategy_mode", "")
        holding_days = int(thesis.get("holding_days", 10))
        stop_loss = float(thesis.get("stop_loss", 0.05))
        universe_label = thesis.get("universe", "")
        strategy_version = thesis.get("strategy_version")
        signal_schema_version = thesis.get("signal_schema_version")
        backtest_engine_version = thesis.get("backtest_engine_version")
        breakout_lookback = thesis.get("breakout_lookback")
        volume_spike_multiplier = thesis.get("volume_spike_multiplier")
    else:
        if not args.ticker_file:
            print("Manuel modda --ticker-file zorunludur.")
            return 1
        ticker_file = args.ticker_file
        strategy_mode = args.strategy_mode or "breakout_volume_trend"
        holding_days = args.holding_days if args.holding_days is not None else 10
        stop_loss = args.stop_loss if args.stop_loss is not None else 0.05
        universe_label = Path(ticker_file).stem.replace("tickers_", "")
        strategy_version = None
        signal_schema_version = None
        backtest_engine_version = None
        breakout_lookback = args.breakout_lookback
        volume_spike_multiplier = args.volume_spike_multiplier

    valid_modes = _get_valid_strategy_modes()
    if strategy_mode not in valid_modes:
        print(f"Geçersiz strategy_mode: {strategy_mode}. Geçerli: {valid_modes}")
        return 1

    config = RollingConfig(
        ticker_file=ticker_file,
        strategy_mode=strategy_mode,
        holding_days=holding_days,
        stop_loss=stop_loss,
        period=args.period,
        window_months=args.window_months,
        step_months=args.step_months,
        universe_label=universe_label,
        breakout_lookback=breakout_lookback,
        volume_spike_multiplier=volume_spike_multiplier,
        strategy_version=strategy_version,
        signal_schema_version=signal_schema_version,
        backtest_engine_version=backtest_engine_version,
    )

    out_path = Path(args.output) if args.output else None
    path, msg = generate_rolling_edge_report(config, output_path=out_path)
    if path is None:
        print(msg)
        return 1
    print(f"{msg} Çıktı: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
