from __future__ import annotations

# -*- coding: utf-8 -*-
"""
Ranking Robustness Report.

Deterministik ranking (baseline, breakout_strength) ile random ranking dağılımını
karşılaştırır ve ranking edge'ini yorumlar.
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


def _classify_ranking_edge(det_excess: float, rand_med: float, rand_p95: float) -> (str, float):
    """
    Basit kural tabanlı ranking edge etiketi ve skor.
    - det_excess: breakout_strength excess_vs_spy
    - rand_med, rand_p95: random dağılım medyanı ve %95 yüzdelik
    """
    gap_med = det_excess - rand_med
    gap_p95 = det_excess - rand_p95

    # Skor 0–100 arası, kabaca gap_med'e göre ölçeklenir
    score = 50.0 + 400.0 * gap_med  # ~0.25 gap → +100
    score = max(0.0, min(100.0, score))

    if det_excess > rand_p95 + 0.02:
        label = "strong_ranking_edge"
    elif det_excess > rand_med + 0.01:
        label = "moderate_ranking_edge"
    elif det_excess > rand_med:
        label = "weak_ranking_edge"
    else:
        label = "no_clear_ranking_edge"

    return label, score


def generate_report(df: pd.DataFrame) -> str:
    lines: list[str] = []
    if df.empty:
        return "# Ranking Robustness Raporu\n\nVeri yok."

    # Deterministik ve random satırları ayır
    det = df[df["ranking_mode"].isin(["baseline", "breakout_strength"])]
    rnd = df[df["ranking_mode"] == "random"]

    # Varsayılan: tek strateji ve period bekliyoruz
    row0 = df.iloc[0]
    strategy_name = row0.get("strategy_name", "")
    ticker_file = row0.get("ticker_file", "")
    period = row0.get("period", "")
    exit_mode = row0.get("exit_mode", "")
    holding_days = int(_safe_float(row0.get("holding_days", 0)))

    lines.append("# Ranking Robustness Raporu")
    lines.append("")
    lines.append("Bu rapor, breakout_volume_momentum_exit stratejisinin portföy sonuçlarında ranking katmanının gerçek katkısını test eder.")
    lines.append("")

    # 1. Strategy under test
    lines.append("## 1. İncelenen strateji")
    lines.append("")
    lines.append("| Parametre | Değer |")
    lines.append("|-----------|-------|")
    lines.append(f"| strategy_name | {strategy_name} |")
    lines.append(f"| ticker_file | {ticker_file} |")
    lines.append(f"| period | {period} |")
    lines.append(f"| exit_mode | {exit_mode} |")
    lines.append(f"| holding_days | {holding_days} |")
    lines.append(f"| test edilen max_positions | {', '.join(str(int(x)) for x in sorted(df['max_positions'].unique()))} |")
    lines.append("")

    # 2. Deterministic ranking results
    lines.append("## 2. Deterministik ranking sonuçları (baseline ve breakout_strength)")
    lines.append("")
    lines.append("| max_pos | ranking_mode | trades | win_rate | cum_ret | max_dd | excess_vs_spy |")
    lines.append("|--------:|-------------|-------:|---------:|--------:|-------:|--------------:|")
    for _, r in det.sort_values(["max_positions", "ranking_mode"]).iterrows():
        lines.append(
            "| {max_pos} | {rm} | {trades} | {win} | {cum} | {dd} | {excess} |".format(
                max_pos=int(r["max_positions"]),
                rm=r["ranking_mode"],
                trades=int(_safe_float(r["total_trades"])),
                win=_fmt_pct(_safe_float(r["win_rate"])),
                cum=_fmt_pct(_safe_float(r["cumulative_return"])),
                dd=_fmt_pct(_safe_float(r["max_drawdown"])),
                excess=_fmt_pct(_safe_float(r["excess_vs_spy"])),
            )
        )
    lines.append("")

    # 3. Random ranking distribution
    lines.append("## 3. Random ranking dağılımı")
    lines.append("")
    lines.append("| max_pos | runs | mean_cum_ret | median_cum_ret | std_cum_ret | mean_excess | median_excess | p05_excess | p95_excess | mean_max_dd | median_max_dd |")
    lines.append("|--------:|-----:|-------------:|---------------:|------------:|-----------:|--------------:|-----------:|-----------:|------------:|--------------:|")
    for _, r in rnd.sort_values("max_positions").iterrows():
        lines.append(
            "| {max_pos} | {runs} | {mcr} | {medcr} | {sd} | {mex} | {medex} | {p05} | {p95} | {mdd} | {meddd} |".format(
                max_pos=int(r["max_positions"]),
                runs=int(_safe_float(r["random_runs"])),
                mcr=_fmt_pct(_safe_float(r["random_mean_cumulative_return"])),
                medcr=_fmt_pct(_safe_float(r["random_median_cumulative_return"])),
                sd=f"{_safe_float(r['random_std_cumulative_return']):.4f}",
                mex=_fmt_pct(_safe_float(r["random_mean_excess_vs_spy"])),
                medex=_fmt_pct(_safe_float(r["random_median_excess_vs_spy"])),
                p05=_fmt_pct(_safe_float(r["random_p05_excess_vs_spy"])),
                p95=_fmt_pct(_safe_float(r["random_p95_excess_vs_spy"])),
                mdd=_fmt_pct(_safe_float(r["random_mean_max_drawdown"])),
                meddd=_fmt_pct(_safe_float(r["random_median_max_drawdown"])),
            )
        )
    lines.append("")

    # 4. Ranking edge comparison
    lines.append("## 4. Ranking edge karşılaştırması")
    lines.append("")
    lines.append("| max_pos | breakout_strength_excess | random_median_excess | random_p95_excess | edge_label | edge_score |")
    lines.append("|--------:|-------------------------:|---------------------:|------------------:|-----------|-----------:|")

    # Hesap: breakout_strength vs random için her max_pos
    for max_pos in sorted(df["max_positions"].unique()):
        det_bs = det[(det["max_positions"] == max_pos) & (det["ranking_mode"] == "breakout_strength")]
        rnd_row = rnd[rnd["max_positions"] == max_pos]
        if det_bs.empty or rnd_row.empty:
            continue
        det_excess = _safe_float(det_bs.iloc[0]["excess_vs_spy"])
        rand_med = _safe_float(rnd_row.iloc[0]["random_median_excess_vs_spy"])
        rand_p95 = _safe_float(rnd_row.iloc[0]["random_p95_excess_vs_spy"])
        label, score = _classify_ranking_edge(det_excess, rand_med, rand_p95)

        lines.append(
            "| {max_pos} | {det} | {med} | {p95} | `{label}` | {score:.1f} |".format(
                max_pos=int(max_pos),
                det=_fmt_pct(det_excess),
                med=_fmt_pct(rand_med),
                p95=_fmt_pct(rand_p95),
                label=label,
                score=score,
            )
        )
    lines.append("")

    # 5. Final interpretation
    lines.append("## 5. Yorum ve sonuç")
    lines.append("")
    lines.append("- Eğer breakout_strength satırları random median ve özellikle random p95 aralığının **belirgin üzerinde** ise, bu güçlü bir ranking edge kanıtıdır.")
    lines.append("- Eğer breakout_strength sadece random median'ın biraz üzerindeyse, ranking katkısı zayıf/orta düzeydedir.")
    lines.append("- Eğer breakout_strength sonuçları random dağılım aralığının içinde kalıyorsa, portföydeki edge büyük ölçüde ranking’ten bağımsız olabilir (sinyal ve exit katmanı baskındır).")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*Rapor, `ranking_robustness_research` tarafından üretilen CSV'den otomatik oluşturulmuştur.*")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ranking robustness CSV'sinden Markdown rapor üretir."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Ana karşılaştırma CSV (örn. outputs/ranking_robustness_comparison.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/reports/ranking_robustness_report.md",
        help="Markdown rapor çıktı yolu",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = _parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    path = Path(args.input)
    if not path.exists():
        raise FileNotFoundError(f"Girdi CSV bulunamadı: {path}")

    df = pd.read_csv(path)
    report = generate_report(df)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"Rapor yazıldı: {out_path}")


if __name__ == "__main__":
    main()

