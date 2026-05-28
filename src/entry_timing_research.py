# -*- coding: utf-8 -*-
"""
Entry Timing Sensitivity Research.

Backtest'te kullanılan giriş modelinin (next bar close) değişmesiyle
performansın ne kadar değiştiğini ölçer; execution gap riskini değerlendirir.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .backtest import (
    ENTRY_MODELS,
    run_simple_strategy_backtest,
)
from .data_pipeline.market_data_store import (
    load_universe_from_store,
    period_to_date_range,
    _dataframe_to_datetime_index,
)
from .experiment_runner import (
    _enrich_data_with_smh_cycle,
    _enrich_data_with_smh_sma50,
    _enrich_data_with_spy_sma200,
)
from .indicators import enrich_with_indicators
from .main import compute_spy_benchmark_return
from .utils import read_tickers_file, setup_logging
from config.settings import DATA_SETTINGS, EXIT_SETTINGS

logger = logging.getLogger(__name__)


def _load_and_enrich_data_for_tickers(
    tickers: List[str],
    period: str,
    breakout_lookback: int,
    strategy_mode: str,
    universe: str = "nasdaq100",
) -> Dict[str, pd.DataFrame]:
    """Ticker listesi için veriyi data store'dan yükleyip zenginleştirir."""
    if not tickers:
        return {}
    start_date, end_date = period_to_date_range(period)
    raw = load_universe_from_store(universe, tickers, start_date=start_date, end_date=end_date)
    data: Dict[str, pd.DataFrame] = {}
    for ticker, df in raw.items():
        if df is None or df.empty:
            continue
        data[ticker] = enrich_with_indicators(
            _dataframe_to_datetime_index(df),
            breakout_lookback=breakout_lookback,
        )
    mode = (strategy_mode or "").strip().lower()
    if data and mode in (
        "breakout_volume_semis_cycle",
        "breakout_volume_momentum_exit_semis_cycle",
    ):
        _enrich_data_with_smh_cycle(data, period, provider=None)
    if data and mode == "breakout_volume_momentum_exit_smh50":
        _enrich_data_with_smh_sma50(data, period, provider=None)
    if data and mode == "breakout_volume_momentum_exit_spy200":
        _enrich_data_with_spy_sma200(data, period, provider=None)
    return data


def _compute_gap_and_close_move(
    data_by_ticker: Dict[str, pd.DataFrame],
    trades: List,
) -> pd.DataFrame:
    """
    Her trade için signal bar → ertesi bar gap ve close_move hesaplar.
    trade.entry_date = giriş barı tarihi; signal bar = entry_bar - 1 (next_close için).
    """
    rows: List[Dict] = []
    for t in trades:
        df = data_by_ticker.get(t.ticker)
        if df is None or df.empty:
            continue
        try:
            entry_bar = df.index.get_loc(t.entry_date)
        except KeyError:
            continue
        if entry_bar < 1:
            continue
        signal_bar = entry_bar - 1
        today_close = float(df.iloc[signal_bar]["Close"])
        tomorrow_open = float(df.iloc[entry_bar]["Open"])
        tomorrow_close = float(df.iloc[entry_bar]["Close"])
        gap = tomorrow_open / today_close - 1.0
        close_move = tomorrow_close / today_close - 1.0
        rows.append({
            "ticker": t.ticker,
            "entry_date": t.entry_date,
            "exit_date": t.exit_date,
            "return_pct": t.return_pct,
            "gap": gap,
            "close_move": close_move,
        })
    return pd.DataFrame(rows)


def run_entry_timing_research(
    ticker_file: str | Path,
    period: str = "5y",
    strategy_mode: str = "breakout_volume_momentum_exit",
    holding_days: int = 20,
    stop_loss: float = 0.06,
    exit_mode: Optional[str] = "n_day_low_exit",
    exit_lookback: Optional[int] = 20,
    breakout_lookback: Optional[int] = None,
    volume_spike_multiplier: Optional[float] = None,
    output_csv: str | Path = "outputs/entry_timing_research.csv",
    output_trade_csv: Optional[str | Path] = None,
    output_report: str | Path = "outputs/reports/entry_timing_research.md",
) -> pd.DataFrame:
    """
    Dört entry modeliyle backtest çalıştırır; özet CSV ve (opsiyonel) trade-level gap/close_move üretir.
    """
    from config.settings import BACKTEST_SETTINGS

    ticker_file = Path(ticker_file)
    if not ticker_file.exists():
        raise FileNotFoundError(f"Ticker dosyası bulunamadı: {ticker_file}")
    tickers = read_tickers_file(ticker_file)
    if not tickers:
        logger.warning("Ticker listesi boş.")
        return pd.DataFrame()

    b_lookback = breakout_lookback or DATA_SETTINGS.breakout_lookback
    v_mult = volume_spike_multiplier or DATA_SETTINGS.volume_spike_multiplier
    atr_p = EXIT_SETTINGS.atr_period
    atr_m = EXIT_SETTINGS.atr_multiplier
    tp_pct = EXIT_SETTINGS.take_profit_pct

    universe = "nasdaq100" if "nasdaq100" in str(ticker_file).lower() else "sp500" if "sp500" in str(ticker_file).lower() else "nasdaq100"
    data = _load_and_enrich_data_for_tickers(tickers, period, b_lookback, strategy_mode, universe=universe)
    if not data:
        logger.warning("Veri yok.")
        return pd.DataFrame()

    spy_return = compute_spy_benchmark_return(period)
    spy_val = float(spy_return) if spy_return is not None else 0.0

    summary_rows: List[Dict] = []
    all_trades_by_model: Dict[str, List] = {}

    for em in ENTRY_MODELS:
        logger.info("Entry model: %s", em)
        result = run_simple_strategy_backtest(
            data,
            trade_log_path=None,
            strategy_mode=strategy_mode,
            holding_days=holding_days,
            stop_loss=stop_loss,
            volume_spike_multiplier=v_mult,
            exit_mode=exit_mode,
            atr_period=atr_p,
            atr_multiplier=atr_m,
            exit_lookback=exit_lookback,
            take_profit_pct=tp_pct,
            entry_model=em,
            return_trades=True,
        )
        summary, trades = result
        all_trades_by_model[em] = trades
        excess = summary.cumulative_return - spy_val
        summary_rows.append({
            "entry_model": em,
            "total_trades": summary.total_trades,
            "win_rate": summary.win_rate,
            "cumulative_return": summary.cumulative_return,
            "max_drawdown": summary.max_drawdown,
            "spy_return": spy_val,
            "excess_vs_spy": excess,
            "average_return_per_trade": summary.average_return,
        })

    summary_df = pd.DataFrame(summary_rows)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)
    logger.info("Özet CSV: %s", out_path)

    # Trade-level gap/close_move (next_close trade listesi ile)
    gap_df = None
    trades_ref = all_trades_by_model.get("next_close", [])
    if trades_ref and hasattr(trades_ref[0], "entry_date"):
        gap_df = _compute_gap_and_close_move(data, trades_ref)
        if not gap_df.empty and output_trade_csv:
            Path(output_trade_csv).parent.mkdir(parents=True, exist_ok=True)
            gap_df.to_csv(output_trade_csv, index=False)

    # Kısa rapor
    _write_entry_timing_report(summary_df, gap_df, Path(output_report))
    return summary_df


def _write_entry_timing_report(
    summary_df: pd.DataFrame,
    gap_df: Optional[pd.DataFrame],
    output_path: Path,
) -> None:
    """Entry timing araştırması için kısa Markdown raporu."""
    lines: List[str] = []
    lines.append("# Entry Timing Sensitivity — Araştırma Özeti")
    lines.append("")
    lines.append("Backtest giriş modeli değiştiğinde performansın ne kadar değiştiği ölçüldü.")
    lines.append("")
    lines.append("## Karşılaştırma tablosu")
    lines.append("")
    lines.append(summary_df.to_string(index=False))
    lines.append("")
    lines.append("## Sorular ve yorumlar")
    lines.append("")
    lines.append("1. **Entry model değişince performans ne kadar değişiyor?** Tabloda cumulative_return ve excess_vs_spy sütunlarına bakın; modeller arası fark büyükse strateji entry timing'e duyarlıdır.")
    lines.append("")
    lines.append("2. **Edge sadece tek entry modelinde mi var?** Tüm modellerde excess_vs_spy > 0 ise edge birden fazla execution varsayımında ayakta kalıyor demektir.")
    lines.append("")
    lines.append("3. **Daha gerçekçi execution (next_open + slippage) altında edge ayakta mı?** next_open ve next_open_slippage satırlarında excess_vs_spy pozitif ve next_close'a yakınsa production için güvenilir.")
    lines.append("")
    lines.append("4. **Delayed entry edge'i öldürüyor mu?** delayed_open satırında getiri/drawdown ciddi kötüleşiyorsa execution gecikmesi riski yüksektir.")
    lines.append("")
    if gap_df is not None and not gap_df.empty:
        lines.append("## Gap vs intraday move (next_close trade'leri)")
        lines.append("")
        avg_gap = gap_df["gap"].mean()
        avg_close = gap_df["close_move"].mean()
        lines.append(f"- Ortalama gap (ertesi açılış / sinyal kapanış - 1): {avg_gap:.4f}")
        lines.append(f"- Ortalama close_move (ertesi kapanış / sinyal kapanış - 1): {avg_close:.4f}")
        lines.append("- Breakout sonrası hareketin ne kadarının gap, ne kadarının intraday olduğu bu oranlardan çıkarılabilir.")
        lines.append("")
    lines.append("## Öneriler")
    lines.append("")
    lines.append("- **En gerçekçi entry:** Canlıda genelde ertesi gün açılışta (next_open) veya limit ile doldurulur; next_close backtest’te muhafazakâr bir varsayımdır.")
    lines.append("- **Production için güvenli model:** next_open veya next_open_slippage sonuçları next_close’a yakınsa ve excess > 0 ise ertesi gün açılışta giriş kullanılabilir.")
    lines.append("- **Execution gap riski:** delayed_open’da performans çok düşüyorsa, sinyal üretiminden emir gönderimine gecikmeyi minimize etmek önemlidir.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Rapor: %s", output_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entry timing sensitivity araştırması.")
    p.add_argument("--ticker-file", type=str, default="data/tickers_semiconductors.txt")
    p.add_argument("--period", type=str, default="5y")
    p.add_argument("--strategy-mode", type=str, default="breakout_volume_momentum_exit")
    p.add_argument("--holding-days", type=int, default=20)
    p.add_argument("--stop-loss", type=float, default=0.06)
    p.add_argument("--exit-mode", type=str, default="n_day_low_exit")
    p.add_argument("--exit-lookback", type=int, default=20)
    p.add_argument("--breakout-lookback", type=int, default=None)
    p.add_argument("--volume-spike-multiplier", type=float, default=None)
    p.add_argument("--output", type=str, default="outputs/entry_timing_research.csv")
    p.add_argument("--output-trade-csv", type=str, default=None, help="Trade-level gap/close_move CSV")
    p.add_argument("--output-report", type=str, default="outputs/reports/entry_timing_research.md")
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    run_entry_timing_research(
        ticker_file=args.ticker_file,
        period=args.period,
        strategy_mode=args.strategy_mode,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        exit_mode=args.exit_mode,
        exit_lookback=args.exit_lookback,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        output_csv=args.output,
        output_trade_csv=args.output_trade_csv or None,
        output_report=args.output_report,
    )


if __name__ == "__main__":
    main()
