from __future__ import annotations

# -*- coding: utf-8 -*-
"""
Ranking Research V2 Report.

Farklı ranking modlarının (baseline, breakout_strength, volume_ratio, trend_strength,
composite_equal, composite_momentum_heavy) ve random kontrolün portföy düzeyindeki
sonuçlarını karşılaştırır.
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


def _classify_ranking_mode(
    excess: float,
    baseline_excess: float,
    rand_median: float,
    rand_p95: float,
) -> str:
    """
    Basit etiket:
    - strong_candidate
    - promising
    - neutral
    - dominated_by_baseline
    - not_better_than_random
    """
    if excess <= rand_median:
        return "not_better_than_random"
    if excess < baseline_excess:
        return "dominated_by_baseline"
    # excess >= baseline and > random median
    if excess > rand_p95 + 0.02 and excess > baseline_excess + 0.02:
        return "strong_candidate"
    if excess > baseline_excess + 0.005:
        return "promising"
    return "neutral"


def generate_report(df: pd.DataFrame) -> str:
    if df.empty:
        return "# Ranking Research V2 Raporu\n\nVeri yok."

    lines: list[str] = []

    # Ayır: deterministik vs random aggregated
    det = df[~df["ranking_mode"].isin(["random"])]
    rnd = df[df["ranking_mode"] == "random"]

    row0 = df.iloc[0]
    strategy_name = row0.get("strategy_name", "")
    ticker_file = row0.get("ticker_file", "")
    period = row0.get("period", "")
    exit_mode = row0.get("exit_mode", "")
    holding_days = int(_safe_float(row0.get("holding_days", 0)))

    lines.append("# Ranking Research V2 Raporu")
    lines.append("")
    lines.append("Bu rapor, breakout_volume_momentum_exit + n_day_low_exit (holding_days=20) stratejisinde farklı ranking formüllerinin portföy düzeyindeki etkisini karşılaştırır.")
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

    # 2. Ranking modes compared
    lines.append("## 2. Karşılaştırılan ranking modları")
    lines.append("")
    modes = sorted(det["ranking_mode"].unique())
    lines.append(", ".join(f"`{m}`" for m in modes) + ".")
    lines.append("")

    # 3. Performans tablosu (deterministik)
    lines.append("## 3. Deterministik ranking sonuçları (max_positions bazında)")
    lines.append("")
    lines.append("| max_pos | ranking_mode | trades | win_rate | cum_ret | max_dd | excess_vs_spy | dd_adj_score |")
    lines.append("|--------:|-------------|-------:|---------:|--------:|-------:|--------------:|-------------:|")
    det = det.copy()
    det["dd_adjusted_score"] = det["excess_vs_spy"].astype(float) - 0.5 * det["max_drawdown"].abs().astype(float)
    for _, r in det.sort_values(["max_positions", "ranking_mode"]).iterrows():
        lines.append(
            "| {max_pos} | {rm} | {trades} | {win} | {cum} | {dd} | {excess} | {ddscore:.4f} |".format(
                max_pos=int(r["max_positions"]),
                rm=r["ranking_mode"],
                trades=int(_safe_float(r["total_trades"])),
                win=_fmt_pct(_safe_float(r["win_rate"])),
                cum=_fmt_pct(_safe_float(r["cumulative_return"])),
                dd=_fmt_pct(_safe_float(r["max_drawdown"])),
                excess=_fmt_pct(_safe_float(r["excess_vs_spy"])),
                ddscore=_safe_float(r["dd_adjusted_score"]),
            )
        )
    lines.append("")

    # 4. Random control summary
    lines.append("## 4. Random ranking dağılımı (kontrol)")
    lines.append("")
    lines.append("| max_pos | runs | mean_excess | median_excess | p05_excess | p95_excess | mean_max_dd | median_max_dd |")
    lines.append("|--------:|-----:|------------:|--------------:|-----------:|-----------:|------------:|--------------:|")
    for _, r in rnd.sort_values("max_positions").iterrows():
        lines.append(
            "| {max_pos} | {runs} | {mex} | {medex} | {p05} | {p95} | {mdd} | {meddd} |".format(
                max_pos=int(r["max_positions"]),
                runs=int(_safe_float(r["random_runs"])),
                mex=_fmt_pct(_safe_float(r["random_mean_excess_vs_spy"])),
                medex=_fmt_pct(_safe_float(r["random_median_excess_vs_spy"])),
                p05=_fmt_pct(_safe_float(r["random_p05_excess_vs_spy"])),
                p95=_fmt_pct(_safe_float(r["random_p95_excess_vs_spy"])),
                mdd=_fmt_pct(_safe_float(r["random_mean_max_drawdown"])),
                meddd=_fmt_pct(_safe_float(r["random_median_max_drawdown"])),
            )
        )
    lines.append("")

    # 5. Best ranking by metrics (per max_positions)
    lines.append("## 5. En iyi ranking modları (her max_positions için)")
    lines.append("")
    lines.append("| max_pos | kriter | ranking_mode | excess_vs_spy | dd_adj_score | ranking_vs_random_gap | ranking_vs_baseline_gap | label |")
    lines.append("|--------:|--------|-------------|--------------:|-------------:|-----------------------:|------------------------:|--------|")

    for max_pos in sorted(df["max_positions"].unique()):
        det_mp = det[det["max_positions"] == max_pos]
        rnd_mp = rnd[rnd["max_positions"] == max_pos]
        if det_mp.empty or rnd_mp.empty:
            continue
        rand_med = float(rnd_mp.iloc[0]["random_median_excess_vs_spy"])
        rand_p95 = float(rnd_mp.iloc[0]["random_p95_excess_vs_spy"])
        base_row = det_mp[det_mp["ranking_mode"] == "baseline"].iloc[0]
        base_excess = float(base_row["excess_vs_spy"])

        # raw excess_vs_spy'e göre en iyi
        best_raw = det_mp.sort_values("excess_vs_spy", ascending=False).iloc[0]
        # drawdown-ayarlı skora göre en iyi
        best_dd = det_mp.sort_values("dd_adjusted_score", ascending=False).iloc[0]

        for label_name, row in [("raw_excess_vs_spy", best_raw), ("dd_adjusted_score", best_dd)]:
            excess = float(row["excess_vs_spy"])
            dd_adj = float(row["dd_adjusted_score"])
            vs_rand = excess - rand_med
            vs_base = excess - base_excess
            status = _classify_ranking_mode(excess, base_excess, rand_med, rand_p95)

            lines.append(
                "| {max_pos} | {crit} | {rm} | {excess} | {dd} | {vsrand:.4f} | {vsbase:.4f} | `{label}` |".format(
                    max_pos=int(max_pos),
                    crit=label_name,
                    rm=row["ranking_mode"],
                    excess=_fmt_pct(excess),
                    dd=f"{dd_adj:.4f}",
                    vsrand=vs_rand,
                    vsbase=vs_base,
                    label=status,
                )
            )
    lines.append("")

    # 6. Yorumlar
    lines.append("## 6. Yorumlar ve değerlendirme")
    lines.append("")
    lines.append("- `ranking_vs_random_gap` pozitif ve özellikle random p95'in üzerinde olduğunda, ranking formülü random seçimden anlamlı şekilde daha iyi kabul edilebilir.")
    lines.append("- `ranking_vs_baseline_gap` pozitif olduğunda, yeni ranking formülü baseline'a göre değer katıyor; negatif olduğunda baseline hâlâ üstün demektir.")
    lines.append("- `strong_candidate` etiketli kombinasyonlar, hem random dağılıma hem de baseline'a göre belirgin üstünlük gösterir.")
    lines.append("- `dominated_by_baseline` veya `not_better_than_random` etiketli kombinasyonlar, kullanıcıya bu ranking formülünün portföy seçim kalitesine anlamlı katkı yapmadığını gösterir.")
    lines.append("")

    # 7. Final recommendation (özet metin, kullanıcı CSV/rapora bakarak kararı detaylandırabilir)
    lines.append("## 7. Öneri (yüksek seviyede)")
    lines.append("")
    lines.append("- Tablo 5'te, her max_positions için `strong_candidate` veya `promising` etiketi alan ranking modları, bir sonraki portföy araştırma turunda öncelikli adaylar olarak değerlendirilebilir.")
    lines.append("- Eğer hiçbir ranking modu baseline'a göre anlamlı ve tutarlı bir üstünlük göstermiyorsa, baseline ranking korunmalı ve araştırma daha çok sinyal/exit/portföy katmanlarına odaklanmalıdır.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*Rapor, `ranking_research_v2` tarafından üretilen CSV'den otomatik olarak oluşturulmuştur.*")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ranking Research V2 karşılaştırma CSV'sinden Markdown rapor üretir."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Ana karşılaştırma CSV (örn. outputs/ranking_research_v2_comparison.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/reports/ranking_research_v2_report.md",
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

