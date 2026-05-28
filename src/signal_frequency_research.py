# -*- coding: utf-8 -*-
"""
Signal Frequency Research.

Sinyal sıklığının portföy performansına etkisini araştırır: breakout_lookback ve
volume_spike_multiplier grid'inde daha gevşek ayarların sinyal sayısı, slot baskısı
ve edge'i nasıl etkilediğini ölçer. Araştırma aracıdır.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .main import compute_spy_benchmark_return
from .portfolio_backtest_runner import load_strategy_data
from .portfolio_construction import run_portfolio_simulation
from .utils import setup_logging
from config.settings import EXIT_SETTINGS

logger = logging.getLogger(__name__)

STRATEGY_MODE = "breakout_volume_momentum_exit"
EXIT_MODE = "n_day_low_exit"
HOLDING_DAYS = 20
STOP_LOSS = 0.06
EXIT_LOOKBACK = 20
MAX_POSITIONS = 5
POSITION_SIZING = "equal_weight"
RANKING_MODE = "combined_score"
DEFAULT_BREAKOUT_LOOKBACKS = [10, 15, 20]
DEFAULT_VOLUME_SPIKE_MULTIPLIERS = [1.2, 1.5, 2.0]


def run_single_signal_frequency_experiment(
    data: Dict[str, pd.DataFrame],
    ticker_file: str,
    period: str,
    breakout_lookback: int,
    volume_spike_multiplier: float,
    spy_return: float,
    max_positions: int = MAX_POSITIONS,
    position_sizing: str = POSITION_SIZING,
    ranking_mode: str = RANKING_MODE,
    strategy_mode: str = STRATEGY_MODE,
    exit_mode: str = EXIT_MODE,
    holding_days: int = HOLDING_DAYS,
    stop_loss: float = STOP_LOSS,
    exit_lookback: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Tek (breakout_lookback, volume_spike_multiplier) kombinasyonu için portföy
    simülasyonu çalıştırır; sinyal frekansı ve portföy metriklerini döndürür.
    """
    exit_lb = exit_lookback or EXIT_SETTINGS.exit_lookback
    result = run_portfolio_simulation(
        data_by_ticker=data,
        max_positions=max_positions,
        position_sizing=position_sizing,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        exit_mode=exit_mode,
        exit_lookback=exit_lb,
        ranking_mode=ranking_mode,
    )

    total_cand = result.total_candidate_trades
    skipped = result.skipped_trades_due_to_full_capacity
    slot_pressure = (skipped / total_cand) if total_cand > 0 else 0.0

    excess = result.cumulative_return - spy_return if not pd.isna(spy_return) else float("nan")
    dd_adj = excess - 0.5 * abs(result.max_drawdown) if not pd.isna(excess) else float("nan")

    return {
        "ticker_file": ticker_file,
        "period": period,
        "strategy_mode": strategy_mode,
        "max_positions": max_positions,
        "position_sizing": position_sizing,
        "ranking_mode": ranking_mode,
        "breakout_lookback": breakout_lookback,
        "volume_spike_multiplier": volume_spike_multiplier,
        "total_candidate_trades": total_cand,
        "accepted_trades": result.total_trades,
        "skipped_trades_due_to_full_capacity": skipped,
        "slot_pressure_ratio": slot_pressure,
        "same_day_competing_signal_days": result.same_day_competing_signal_days,
        "average_signals_per_active_day": result.average_signals_per_active_day,
        "total_trades": result.total_trades,
        "win_rate": result.win_rate,
        "cumulative_return": result.cumulative_return,
        "max_drawdown": result.max_drawdown,
        "spy_return": spy_return,
        "excess_vs_spy": excess,
        "average_return_per_trade": result.average_return_per_trade,
        "average_holding_duration_days": result.average_holding_duration_days,
        "average_concurrent_positions": result.average_concurrent_positions,
        "utilization_ratio": result.utilization_ratio,
        "dd_adjusted_score": dd_adj,
    }


def run_signal_frequency_research(
    ticker_file: str | Path = "data/tickers_nasdaq100.txt",
    period: str = "5y",
    breakout_lookbacks: Optional[List[int]] = None,
    volume_spike_multipliers: Optional[List[float]] = None,
    max_positions: int = MAX_POSITIONS,
    position_sizing: str = POSITION_SIZING,
    ranking_mode: str = RANKING_MODE,
    strategy_mode: str = STRATEGY_MODE,
    exit_mode: str = EXIT_MODE,
    holding_days: int = HOLDING_DAYS,
    stop_loss: float = STOP_LOSS,
    exit_lookback: Optional[int] = None,
) -> pd.DataFrame:
    """
    breakout_lookback × volume_spike_multiplier grid'inde portföy simülasyonu
    çalıştırır; her kombinasyon için sinyal frekansı ve portföy metriklerini toplar.
    """
    breakout_lookbacks = breakout_lookbacks or DEFAULT_BREAKOUT_LOOKBACKS
    volume_spike_multipliers = volume_spike_multipliers or DEFAULT_VOLUME_SPIKE_MULTIPLIERS

    spy_return = compute_spy_benchmark_return(period)
    spy_val = float(spy_return) if spy_return is not None else float("nan")

    ticker_file = str(ticker_file)
    rows: List[Dict[str, Any]] = []

    for bl in breakout_lookbacks:
        logger.info("Veri yükleniyor: breakout_lookback=%s", bl)
        data = load_strategy_data(
            ticker_file,
            period=period,
            strategy_mode=strategy_mode,
            breakout_lookback=bl,
            volume_spike_multiplier=2.0,
        )
        if not data:
            logger.warning("breakout_lookback=%s için veri yok, atlanıyor.", bl)
            continue

        for vm in volume_spike_multipliers:
            logger.info("Kombinasyon: breakout_lookback=%s, volume_spike_multiplier=%s", bl, vm)
            row = run_single_signal_frequency_experiment(
                data=data,
                ticker_file=ticker_file,
                period=period,
                breakout_lookback=bl,
                volume_spike_multiplier=vm,
                spy_return=spy_val,
                max_positions=max_positions,
                position_sizing=position_sizing,
                ranking_mode=ranking_mode,
                strategy_mode=strategy_mode,
                exit_mode=exit_mode,
                holding_days=holding_days,
                stop_loss=stop_loss,
                exit_lookback=exit_lookback,
            )
            rows.append(row)

    return pd.DataFrame(rows)


def generate_report(
    df: pd.DataFrame,
    output_path: Path,
    ticker_file: str,
    period: str,
    max_positions: int,
    position_sizing: str,
    ranking_mode: str,
    breakout_lookbacks: List[int],
    volume_spike_multipliers: List[float],
) -> None:
    """Markdown rapor üretir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        if pct:
            return f"{float(v):.2%}"
        return f"{float(v):.4f}"

    lines = [
        "# Signal Frequency Research Raporu",
        "",
        "## 1. Strateji bağlamı",
        "",
        f"- **Evren:** {ticker_file}",
        f"- **Periyot:** {period}",
        f"- **max_positions:** {max_positions}",
        f"- **position_sizing:** {position_sizing}",
        f"- **ranking_mode:** {ranking_mode}",
        f"- **breakout_lookback grid:** {breakout_lookbacks}",
        f"- **volume_spike_multiplier grid:** {volume_spike_multipliers}",
        "",
        "## 2. Tam karşılaştırma tablosu",
        "",
    ]

    if df.empty:
        lines.append("*Sonuç yok.*")
    else:
        cols = [
            "breakout_lookback", "volume_spike_multiplier",
            "total_candidate_trades", "accepted_trades", "skipped_trades_due_to_full_capacity",
            "slot_pressure_ratio", "same_day_competing_signal_days", "average_signals_per_active_day",
            "utilization_ratio", "win_rate", "cumulative_return", "excess_vs_spy", "dd_adjusted_score",
        ]
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines.append(header)
        lines.append(sep)
        for _, r in df.iterrows():
            cells = [
                str(int(r.get("breakout_lookback", 0))),
                str(float(r.get("volume_spike_multiplier", 0))),
                str(int(r.get("total_candidate_trades", 0))),
                str(int(r.get("accepted_trades", 0))),
                str(int(r.get("skipped_trades_due_to_full_capacity", 0))),
                _fmt(r.get("slot_pressure_ratio")),
                str(int(r.get("same_day_competing_signal_days", 0))),
                _fmt(r.get("average_signals_per_active_day")),
                _fmt(r.get("utilization_ratio")),
                _fmt(r.get("win_rate"), pct=True),
                _fmt(r.get("cumulative_return"), pct=True),
                _fmt(r.get("excess_vs_spy"), pct=True),
                _fmt(r.get("dd_adjusted_score")),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 3. Sinyal frekansı sıralaması")
    lines.append("")
    if not df.empty:
        for sort_col, title in [
            ("total_candidate_trades", "total_candidate_trades (en çok sinyal önce)"),
            ("slot_pressure_ratio", "slot_pressure_ratio (en yüksek baskı önce)"),
            ("utilization_ratio", "utilization_ratio (en yüksek kullanım önce)"),
        ]:
            if sort_col in df.columns:
                sub = df.sort_values(sort_col, ascending=False).head(5)
                lines.append(f"### {title}")
                lines.append("")
                for _, r in sub.iterrows():
                    bl, vm = int(r["breakout_lookback"]), float(r["volume_spike_multiplier"])
                    val = r.get(sort_col)
                    lines.append(f"- **bl={bl}, vm={vm}**: {_fmt(val)}")
                lines.append("")
    else:
        lines.append("*Veri yok.*")
        lines.append("")

    lines.append("## 4. Performans sıralaması")
    lines.append("")
    if not df.empty:
        for sort_col, title in [
            ("excess_vs_spy", "excess_vs_spy (en yüksek önce)"),
            ("dd_adjusted_score", "dd_adjusted_score (en yüksek önce)"),
            ("cumulative_return", "cumulative_return (en yüksek önce)"),
        ]:
            if sort_col in df.columns:
                sub = df.dropna(subset=[sort_col]).sort_values(sort_col, ascending=False).head(5)
                lines.append(f"### {title}")
                lines.append("")
                for _, r in sub.iterrows():
                    bl, vm = int(r["breakout_lookback"]), float(r["volume_spike_multiplier"])
                    lines.append(f"- **bl={bl}, vm={vm}**: {_fmt(r.get(sort_col), pct=(sort_col != 'dd_adjusted_score'))}")
                lines.append("")
    lines.append("")

    lines.append("## 5. Yorum")
    lines.append("")
    lines.append("- **Daha gevşek parametreler** (düşük lookback, düşük volume çarpanı) genelde daha fazla aday sinyal üretir.")
    lines.append("- **slot_pressure_ratio** yüksekse slot kısıtı devreye giriyor; ranking seçimi önem kazanır.")
    lines.append("- **utilization_ratio** düşükse portföy çoğu gün boşta; sinyal sıklığı artırılabilir.")
    lines.append("- Sinyal sayısı artarken **excess_vs_spy** veya **dd_adjusted_score** düşüyorsa ek sinyaller gürültü ekliyor olabilir.")
    lines.append("")

    lines.append("## 6. Verdict")
    lines.append("")
    verdict = _verdict_logic(df)
    lines.append(verdict)
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Signal frequency raporu yazıldı: %s", output_path)


def _verdict_logic(df: pd.DataFrame) -> str:
    """Hafif heuristic verdict metni."""
    if df.empty or len(df) < 2:
        return "Yeterli kombinasyon sonucu yok; daha fazla grid çalıştırılmalı."

    excess = df["excess_vs_spy"].dropna()
    dd_adj = df["dd_adjusted_score"].dropna()
    util = df["utilization_ratio"].dropna()
    slot_pressure = df["slot_pressure_ratio"].dropna()
    total_cand = df["total_candidate_trades"]

    if excess.empty:
        return "Excess vs SPY hesaplanamadı; verdict verilemiyor."

    # En iyi dd_adjusted_score ve excess konfigürasyonu
    best_dd_idx = dd_adj.idxmax() if len(dd_adj) else None
    best_excess_idx = excess.idxmax() if len(excess) else None
    best_dd_row = df.loc[best_dd_idx] if best_dd_idx is not None else None
    best_excess_row = df.loc[best_excess_idx] if best_excess_idx is not None else None

    parts = []

    # Çok kısıtlayıcı mı?
    if slot_pressure.max() < 0.05 and total_cand.max() < 100:
        parts.append("**Strateji hâlâ seyrek sinyal üretiyor.** Slot baskısı ve aynı gün rekabet düşük; ranking ve portföy optimizasyonunun etkisi sınırlı kalabilir.")
    elif len(util) and util.max() < 0.3:
        parts.append("**Portföy kullanım oranı düşük.** Daha fazla sinyal, utilization'ı artırabilir.")

    # Gevşek ayarlar hem utilization hem performansı iyileştirdi mi?
    if best_dd_row is not None and best_excess_row is not None:
        bl_best = int(best_dd_row.get("breakout_lookback", 20))
        vm_best = float(best_dd_row.get("volume_spike_multiplier", 2.0))
        default_row = df[(df["breakout_lookback"] == 20) & (df["volume_spike_multiplier"] == 2.0)]
        if not default_row.empty:
            default_dd = default_row["dd_adjusted_score"].iloc[0]
            if not pd.isna(default_dd) and not pd.isna(best_dd_row.get("dd_adjusted_score")):
                if best_dd_row["dd_adjusted_score"] > default_dd + 0.02:
                    parts.append(f"**Varsayılanlara göre daha iyi bir bölge görünüyor** (örn. bl={bl_best}, vm={vm_best}); mevcut varsayılanlar fazla kısıtlayıcı olabilir.")
        parts.append(f"**En yüksek dd_adjusted_score:** bl={bl_best}, vm={vm_best}.")

    # Gevşek = gürültü mü?
    if len(total_cand) and total_cand.max() > 0:
        looser = df[df["total_candidate_trades"] >= total_cand.quantile(0.7)]
        tighter = df[df["total_candidate_trades"] <= total_cand.quantile(0.3)]
        if not looser.empty and not tighter.empty:
            avg_ex_loose = looser["excess_vs_spy"].mean()
            avg_ex_tight = tighter["excess_vs_spy"].mean()
            if pd.notna(avg_ex_loose) and pd.notna(avg_ex_tight) and avg_ex_loose < avg_ex_tight - 0.05:
                parts.append("**Daha gevşek parametreler** ortalama excess'ı düşürüyor; ek sinyal sıklığı gürültü ekliyor gibi görünüyor.")

    if not parts:
        parts.append("Grid sonuçları karışık; net bir sinyal frekansı ‘tatlı noktası’ tek bir verdict ile öne çıkmadı. Farklı evren veya dönemle tekrarlanması önerilir.")

    return " ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sinyal frekansı araştırması: breakout_lookback ve volume_spike_multiplier grid'inde portföy sonuçlarını karşılaştırır.",
    )
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS)
    parser.add_argument("--position-sizing", type=str, default=POSITION_SIZING)
    parser.add_argument("--ranking-mode", type=str, default=RANKING_MODE)
    parser.add_argument("--breakout-lookbacks", type=int, nargs="+", default=None,
                        help="breakout_lookback değerleri (varsayılan: 10 15 20)")
    parser.add_argument("--volume-spike-multipliers", type=float, nargs="+", default=None,
                        help="volume_spike_multiplier değerleri (varsayılan: 1.2 1.5 2.0)")
    parser.add_argument("--output-csv", type=str, default="outputs/signal_frequency_research_summary.csv")
    parser.add_argument("--output-report", type=str, default="outputs/reports/signal_frequency_research_report.md")
    parser.add_argument("--holding-days", type=int, default=HOLDING_DAYS)
    parser.add_argument("--stop-loss", type=float, default=STOP_LOSS)
    parser.add_argument("--exit-lookback", type=int, default=None)
    parser.add_argument("--strategy-mode", type=str, default=STRATEGY_MODE)
    parser.add_argument("--exit-mode", type=str, default=EXIT_MODE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    breakout_lookbacks = args.breakout_lookbacks or DEFAULT_BREAKOUT_LOOKBACKS
    volume_spike_multipliers = args.volume_spike_multipliers or DEFAULT_VOLUME_SPIKE_MULTIPLIERS

    df = run_signal_frequency_research(
        ticker_file=args.ticker_file,
        period=args.period,
        breakout_lookbacks=breakout_lookbacks,
        volume_spike_multipliers=volume_spike_multipliers,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        ranking_mode=args.ranking_mode,
        strategy_mode=args.strategy_mode,
        exit_mode=args.exit_mode,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        exit_lookback=args.exit_lookback,
    )

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("Signal frequency CSV yazıldı: %s", out_csv)

    generate_report(
        df,
        output_path=Path(args.output_report),
        ticker_file=args.ticker_file,
        period=args.period,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        ranking_mode=args.ranking_mode,
        breakout_lookbacks=breakout_lookbacks,
        volume_spike_multipliers=volume_spike_multipliers,
    )


if __name__ == "__main__":
    main()
