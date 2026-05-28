from __future__ import annotations

# -*- coding: utf-8 -*-
"""
Portföy aday karşılaştırma raporu.

inputs:
- outputs/portfolio_candidate_comparison.csv

output:
- outputs/reports/portfolio_candidate_report.md
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from .utils import setup_logging


def _safe_float(val: object) -> float:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _fmt_pct(x: float) -> str:
    return f"%{x * 100:.2f}"


def generate_report(df: pd.DataFrame) -> str:
    if df.empty:
        return "# Portföy Aday Karşılaştırma Raporu\n\nVeri yok."

    lines: list[str] = []

    # Drawdown ayarlı skor: excess_vs_spy - 0.5 * |max_drawdown|
    df = df.copy()
    df["excess_vs_spy"] = df["excess_vs_spy"].astype(float)
    df["max_drawdown"] = df["max_drawdown"].astype(float)
    df["dd_adjusted_score"] = df["excess_vs_spy"] - 0.5 * df["max_drawdown"].abs()

    best_excess = df.sort_values("excess_vs_spy", ascending=False).iloc[0]
    best_dd_adj = df.sort_values("dd_adjusted_score", ascending=False).iloc[0]

    lines.append("# Portföy Aday Karşılaştırma Raporu")
    lines.append("")
    lines.append("Bu rapor, exit research sonrası seçilen aday konfigürasyonların çoklu-pozisyon portföy backtest’lerindeki performansını karşılaştırır.")
    lines.append("")

    # Top performing configuration
    lines.append("## 1. En iyi konfigürasyonlar")
    lines.append("")
    lines.append("### 1.1 Excess vs SPY açısından en iyi")
    lines.append("")
    lines.append(f"- **strategy_name:** `{best_excess['strategy_name']}`")
    lines.append(f"- **exit_mode:** `{best_excess['exit_mode']}`")
    lines.append(f"- **holding_days:** {int(best_excess['holding_days'])}")
    lines.append(f"- **max_positions:** {int(best_excess['max_positions'])}")
    lines.append(f"- **ranking_mode:** `{best_excess['ranking_mode']}`")
    lines.append(f"- **Excess vs SPY:** {_fmt_pct(_safe_float(best_excess['excess_vs_spy']))}")
    lines.append(f"- **Max drawdown:** {_fmt_pct(_safe_float(best_excess['max_drawdown']))}")
    lines.append("")

    lines.append("### 1.2 Drawdown ayarlı skor açısından en iyi")
    lines.append("")
    lines.append(f"- **strategy_name:** `{best_dd_adj['strategy_name']}`")
    lines.append(f"- **exit_mode:** `{best_dd_adj['exit_mode']}`")
    lines.append(f"- **holding_days:** {int(best_dd_adj['holding_days'])}")
    lines.append(f"- **max_positions:** {int(best_dd_adj['max_positions'])}")
    lines.append(f"- **ranking_mode:** `{best_dd_adj['ranking_mode']}`")
    lines.append(f"- **Excess vs SPY:** {_fmt_pct(_safe_float(best_dd_adj['excess_vs_spy']))}")
    lines.append(f"- **Max drawdown:** {_fmt_pct(_safe_float(best_dd_adj['max_drawdown']))}")
    lines.append(f"- **Drawdown ayarlı skor:** {best_dd_adj['dd_adjusted_score']:.4f}")
    lines.append("")

    # Comparison table
    lines.append("## 2. Tüm adayların karşılaştırma tablosu")
    lines.append("")
    lines.append("| strategy_name | exit_mode | holding | max_pos | ranking | trades | win_rate | cum_ret | max_dd | excess_vs_spy | dd_adj_score | avg_concurrent | util | skipped |")
    lines.append("|---------------|-----------|--------:|--------:|---------|-------:|---------:|--------:|-------:|--------------:|-------------:|---------------:|-----:|--------:|")
    for _, r in df.sort_values(["strategy_name", "max_positions", "ranking_mode"]).iterrows():
        lines.append(
            "| {strategy_name} | {exit_mode} | {holding} | {max_pos} | {rank} | {trades} | {win} | {cum} | {dd} | {excess} | {ddscore} | {avgconc} | {util} | {skipped} |".format(
                strategy_name=r["strategy_name"],
                exit_mode=r["exit_mode"],
                holding=int(r["holding_days"]),
                max_pos=int(r["max_positions"]),
                rank=r["ranking_mode"],
                trades=int(r["total_trades"]),
                win=_fmt_pct(_safe_float(r["win_rate"])),
                cum=_fmt_pct(_safe_float(r["cumulative_return"])),
                dd=_fmt_pct(_safe_float(r["max_drawdown"])),
                excess=_fmt_pct(_safe_float(r["excess_vs_spy"])),
                ddscore=_safe_float(r["dd_adjusted_score"]),
                avgconc=f"{_safe_float(r['average_concurrent_positions']):.2f}",
                util=f"{_safe_float(r['utilization_ratio']):.2f}",
                skipped=int(_safe_float(r["skipped_trades_due_to_full_capacity"])),
            )
        )
    lines.append("")

    # Observations
    lines.append("## 3. Gözlemler")
    lines.append("")
    lines.append("### 3.1 Portföy kapasitesi ve utilization")
    lines.append("")
    lines.append("- **average_concurrent_positions** ve **utilization_ratio**, sinyal yoğunluğu ile max_positions kısıtının etkileşimini gösterir.")
    lines.append("- Yüksek utilization + yüksek skipped_trades_due_to_full_capacity, sinyal bolluğu nedeniyle kapasite tavanına sık sık vurulduğunu gösterir.")
    lines.append("")

    lines.append("### 3.2 Drawdown davranışı")
    lines.append("")
    lines.append("- `max_drawdown`, agresif exit’lerin (özellikle uzun holding ve trend-capture konfigürasyonlarının) ne kadar risk aldığına işaret eder.")
    lines.append("- Drawdown ayarlı skor, yüksek excess_vs_spy üreten ama çok derin drawdown yaratan adayları cezalandırır.")
    lines.append("")

    lines.append("### 3.3 Excess vs SPY ve strateji seçimi")
    lines.append("")
    lines.append("- `excess_vs_spy` metriği, portföyün aynı period için SPY benchmark’a göre ne kadar fazla getiri ürettiğini özetler.")
    lines.append("- En yüksek excess_vs_spy her zaman en makul seçim olmayabilir; drawdown profili ve kapasite metrikleriyle birlikte değerlendirilmelidir.")
    lines.append("")

    lines.append("## 4. Özet yorum")
    lines.append("")
    lines.append("- Bu rapor, single-position backtest’lerde iyi görünen exit konfigürasyonlarının portföy düzeyinde nasıl davrandığını gösterir.")
    lines.append("- Son aday seçiminde, sadece raw getiri değil; drawdown, kapasite kullanımı ve portföyde kaç trade’in gerçekten çalıştırılabildiği birlikte ele alınmalıdır.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*Rapor, `portfolio_candidate_research` tarafından üretilen CSV'den otomatik olarak oluşturulmuştur.*")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Portföy aday karşılaştırma CSV'sinden Markdown rapor üretir."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Aday karşılaştırma CSV (örn. outputs/portfolio_candidate_comparison.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/reports/portfolio_candidate_report.md",
        help="Markdown rapor çıktı yolu",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = _parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Girdi CSV bulunamadı: {input_path}")

    df = pd.read_csv(input_path)
    report = generate_report(df)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"Rapor yazıldı: {out_path}")


if __name__ == "__main__":
    main()

