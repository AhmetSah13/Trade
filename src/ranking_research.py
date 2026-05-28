# -*- coding: utf-8 -*-
"""
Ranking Research.

Aynı strateji ve evrende farklı sıralama (ranking) modlarını karşılaştırır:
Slot kısıtlıyken hangi sinyallerin öncelik alması gerektiğini araştırır.
Araştırma aracıdır; production kodu değildir.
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

# Varsayılan test edilen ranking modları
DEFAULT_RANKING_MODES = [
    "alphabetical",
    "breakout_strength",
    "volume_spike_strength",
    "momentum_strength",
    "combined_score",
]

STRATEGY_MODE = "breakout_volume_momentum_exit"
EXIT_MODE = "n_day_low_exit"
HOLDING_DAYS = 20
STOP_LOSS = 0.06
BREAKOUT_LOOKBACK = 20
VOLUME_SPIKE_MULTIPLIER = 2.0
EXIT_LOOKBACK = 20
MAX_POSITIONS = 5
POSITION_SIZING = "equal_weight"


def run_ranking_experiment(
    ticker_file: str | Path = "data/tickers_nasdaq100.txt",
    period: str = "5y",
    ranking_modes: Optional[List[str]] = None,
    max_positions: int = MAX_POSITIONS,
    position_sizing: str = POSITION_SIZING,
    strategy_mode: str = STRATEGY_MODE,
    exit_mode: str = EXIT_MODE,
    holding_days: int = HOLDING_DAYS,
    stop_loss: float = STOP_LOSS,
    breakout_lookback: int = BREAKOUT_LOOKBACK,
    volume_spike_multiplier: float = VOLUME_SPIKE_MULTIPLIER,
    exit_lookback: Optional[int] = None,
) -> pd.DataFrame:
    """
    Her ranking modu için portföy simülasyonu çalıştırır; metrikleri toplar.
    """
    ranking_modes = ranking_modes or DEFAULT_RANKING_MODES
    exit_lookback = exit_lookback or EXIT_SETTINGS.exit_lookback

    data = load_strategy_data(
        ticker_file,
        period=period,
        strategy_mode=strategy_mode,
        breakout_lookback=breakout_lookback,
        volume_spike_multiplier=volume_spike_multiplier,
    )
    if not data:
        raise ValueError("Yüklenecek veri yok.")

    spy_return = compute_spy_benchmark_return(period)
    spy_val = float(spy_return) if spy_return is not None else float("nan")

    rows: List[Dict[str, Any]] = []
    for mode in ranking_modes:
        logger.info("Ranking modu çalıştırılıyor: %s", mode)
        result = run_portfolio_simulation(
            data_by_ticker=data,
            max_positions=max_positions,
            position_sizing=position_sizing,
            holding_days=holding_days,
            stop_loss=stop_loss,
            strategy_mode=strategy_mode,
            volume_spike_multiplier=volume_spike_multiplier,
            exit_mode=exit_mode,
            exit_lookback=exit_lookback,
            ranking_mode=mode,
        )
        excess = result.cumulative_return - spy_val if not pd.isna(spy_val) else float("nan")
        dd_adj = excess - 0.5 * abs(result.max_drawdown) if not pd.isna(excess) else float("nan")
        rows.append({
            "ranking_mode": mode,
            "ticker_file": str(ticker_file),
            "period": period,
            "strategy_mode": strategy_mode,
            "max_positions": max_positions,
            "position_sizing": position_sizing,
            "total_trades": result.total_trades,
            "skipped_trades_due_to_full_capacity": result.skipped_trades_due_to_full_capacity,
            "win_rate": result.win_rate,
            "cumulative_return": result.cumulative_return,
            "max_drawdown": result.max_drawdown,
            "spy_return": spy_val,
            "excess_vs_spy": excess,
            "average_return_per_trade": result.average_return_per_trade,
            "average_holding_duration_days": result.average_holding_duration_days,
            "average_concurrent_positions": result.average_concurrent_positions,
            "utilization_ratio": result.utilization_ratio,
            "dd_adjusted_score": dd_adj,
        })

    return pd.DataFrame(rows)


def generate_report(
    df: pd.DataFrame,
    output_path: Path,
    ticker_file: str,
    period: str,
    max_positions: int,
    position_sizing: str,
    ranking_modes: List[str],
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
        "# Ranking Research Raporu",
        "",
        "## 1. Strateji bağlamı",
        "",
        f"- **Evren (ticker dosyası):** {ticker_file}",
        f"- **Periyot:** {period}",
        f"- **max_positions:** {max_positions}",
        f"- **position_sizing:** {position_sizing}",
        f"- **Test edilen ranking modları:** " + ", ".join(ranking_modes),
        "",
        "## 2. Ranking karşılaştırma tablosu",
        "",
    ]

    if df.empty:
        lines.append("*Sonuç yok.*")
    else:
        cols = [
            "ranking_mode", "total_trades", "skipped_trades_due_to_full_capacity",
            "win_rate", "cumulative_return", "max_drawdown", "excess_vs_spy", "dd_adjusted_score",
        ]
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines.append(header)
        lines.append(sep)
        for _, r in df.iterrows():
            cells = [
                str(r.get("ranking_mode", "")),
                str(int(r.get("total_trades", 0))),
                str(int(r.get("skipped_trades_due_to_full_capacity", 0))),
                _fmt(r.get("win_rate"), pct=True),
                _fmt(r.get("cumulative_return"), pct=True),
                _fmt(r.get("max_drawdown"), pct=True),
                _fmt(r.get("excess_vs_spy"), pct=True),
                _fmt(r.get("dd_adjusted_score")),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 3. En iyi ranking modları")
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
                    lines.append(f"- **{r['ranking_mode']}**: {_fmt(r.get(sort_col), pct=(sort_col != 'dd_adjusted_score'))}")
                lines.append("")
    else:
        lines.append("*Veri yok.*")
        lines.append("")

    lines.append("## 4. Yorum")
    lines.append("")
    lines.append("- **Ranking önemi:** En iyi ile en kötü mod arasında excess_vs_spy veya dd_adjusted_score farkı büyükse sıralama portföy sonucunu belirgin etkiliyor.")
    lines.append("- **Breakout / volume / momentum:** Hangi sinyal gücünün önceliklendirilmesi daha iyi sonuç veriyor?")
    lines.append("- **Combined score:** Çok faktörlü skor tek faktörden daha mı iyi?")
    lines.append("- **Alphabetical baseline:** Alfabetik sıra diğer modlara göre ne kadar geride kalıyor?")
    lines.append("")

    lines.append("## 5. Verdict")
    lines.append("")
    verdict = _verdict_logic(df)
    lines.append(verdict)
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Ranking research raporu yazıldı: %s", output_path)


def _verdict_logic(df: pd.DataFrame) -> str:
    """Hafif heuristic verdict metni."""
    if df.empty or len(df) < 2:
        return "Yeterli ranking modu sonucu yok; daha fazla doğrulama gerekli."

    excess = df["excess_vs_spy"].dropna()
    dd_adj = df["dd_adjusted_score"].dropna()
    if excess.empty:
        return "Excess vs SPY hesaplanamadı; verdict verilemiyor."

    best_excess = excess.max()
    worst_excess = excess.min()
    best_dd = dd_adj.max() if len(dd_adj) else float("nan")
    worst_dd = dd_adj.min() if len(dd_adj) else float("nan")
    diff_excess = best_excess - worst_excess
    diff_dd = best_dd - worst_dd if not pd.isna(best_dd) and not pd.isna(worst_dd) else 0.0

    # Ranking önemi
    if diff_excess > 0.15 or diff_dd > 0.12:
        verdict_parts = ["**Ranking portföy sonucunu belirgin etkiliyor.** En iyi ile en kötü mod arasında anlamlı fark var."]
    elif diff_excess > 0.05 or diff_dd > 0.04:
        verdict_parts = ["**Ranking orta düzeyde etkili.** Modlar arası fark görülüyor ancak çok büyük değil."]
    else:
        verdict_parts = ["**Ranking seçiminin etkisi sınırlı.** Mevcut strateji ve slot sayısında modlar birbirine yakın sonuç veriyor."]

    best_mode_excess = df.loc[df["excess_vs_spy"].idxmax(), "ranking_mode"] if not df["excess_vs_spy"].isna().all() else ""
    best_mode_dd = df.loc[df["dd_adjusted_score"].idxmax(), "ranking_mode"] if "dd_adjusted_score" in df.columns and not df["dd_adjusted_score"].isna().all() else ""

    if best_mode_excess == "breakout_strength" or best_mode_dd == "breakout_strength":
        verdict_parts.append(" **Breakout strength** en iyi veya en iyilerden biri; kırılım gücü önceliklendirmek faydalı görünüyor.")
    if best_mode_excess == "volume_spike_strength" or best_mode_dd == "volume_spike_strength":
        verdict_parts.append(" **Volume spike strength** güçlü; hacim sinyali sıralama için bilgi taşıyor.")
    if best_mode_excess == "combined_score" or best_mode_dd == "combined_score":
        verdict_parts.append(" **Combined score** en iyi veya en iyilerden; çok faktörlü sıralama portföyü iyileştiriyor.")
    if best_mode_excess == "alphabetical" or best_mode_dd == "alphabetical":
        verdict_parts.append(" **Alphabetical** baseline beklenenden iyi çıktı; sıralama katkısı sınırlı olabilir.")

    return " ".join(verdict_parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ranking araştırması: farklı sıralama modlarının portföy performansını karşılaştırır.",
    )
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS)
    parser.add_argument("--position-sizing", type=str, default=POSITION_SIZING)
    parser.add_argument("--ranking-modes", type=str, nargs="+", default=None,
                        help="Test edilecek modlar (varsayılan: alphabetical breakout_strength volume_spike_strength momentum_strength combined_score)")
    parser.add_argument("--output-csv", type=str, default="outputs/ranking_research_summary.csv")
    parser.add_argument("--output-report", type=str, default="outputs/reports/ranking_research_report.md")
    parser.add_argument("--holding-days", type=int, default=HOLDING_DAYS)
    parser.add_argument("--stop-loss", type=float, default=STOP_LOSS)
    parser.add_argument("--breakout-lookback", type=int, default=BREAKOUT_LOOKBACK)
    parser.add_argument("--volume-spike-multiplier", type=float, default=VOLUME_SPIKE_MULTIPLIER)
    parser.add_argument("--exit-lookback", type=int, default=None)
    parser.add_argument("--strategy-mode", type=str, default=STRATEGY_MODE)
    parser.add_argument("--exit-mode", type=str, default=EXIT_MODE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    ranking_modes = args.ranking_modes or DEFAULT_RANKING_MODES
    df = run_ranking_experiment(
        ticker_file=args.ticker_file,
        period=args.period,
        ranking_modes=ranking_modes,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        strategy_mode=args.strategy_mode,
        exit_mode=args.exit_mode,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        exit_lookback=args.exit_lookback,
    )

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("Ranking research CSV yazıldı: %s", out_csv)

    generate_report(
        df,
        output_path=Path(args.output_report),
        ticker_file=args.ticker_file,
        period=args.period,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        ranking_modes=ranking_modes,
    )


if __name__ == "__main__":
    main()
