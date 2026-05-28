# -*- coding: utf-8 -*-
"""
Leave-One-Ticker-Out (LOTO) sonuçlarından Markdown rapor üretir.
CSV'deki performance_drop_vs_baseline'a göre ticker etki sınıflandırması yapar.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd


def _dependency_label(performance_drop: float) -> str:
    """
    performance_drop_vs_baseline değerine göre etiket döndürür.
    """
    if performance_drop > 0.50:
        return "critical_dependency"
    if performance_drop > 0.20:
        return "strong_dependency"
    if performance_drop > 0.05:
        return "moderate_dependency"
    return "low_dependency"


def generate_report(
    input_path: str | Path,
    output_path: str | Path = "outputs/reports/leave_one_ticker_out_report.md",
) -> str:
    """
    LOTO sonuç CSV'sini okuyup Markdown rapor üretir.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.exists():
        raise FileNotFoundError(f"LOTO sonuç dosyası bulunamadı: {input_path}")

    df = pd.read_csv(input_path)
    if df.empty:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            f.write("# Leave-One-Ticker-Out Raporu\n\nSonuç verisi boş.\n")
        return str(output_path)

    # Baseline satırı (excluded_ticker == NONE)
    baseline = df[df["excluded_ticker"] == "NONE"]
    loto_runs = df[df["excluded_ticker"] != "NONE"].copy()
    loto_runs["dependency_label"] = loto_runs["performance_drop_vs_baseline"].map(_dependency_label)

    lines: list[str] = []
    lines.append("# Leave-One-Ticker-Out (LOTO) Robustness Raporu")
    lines.append("")
    lines.append("Stratejinin performansının tek veya birkaç hisseye aşırı bağımlı olup olmadığını ölçer.")
    lines.append("")

    # 1) Baseline sonuçları
    lines.append("## 1. Baseline sonuçları (tüm ticker'lar)")
    lines.append("")
    if not baseline.empty:
        row = baseline.iloc[0]
        lines.append(f"- **Toplam trade:** {int(row.get('total_trades', 0))}")
        lines.append(f"- **Kazanma oranı:** {float(row.get('win_rate', 0)):.4f}")
        lines.append(f"- **Kümülatif getiri:** {float(row.get('cumulative_return', 0)):.4f}")
        lines.append(f"- **Maks. drawdown:** {float(row.get('max_drawdown', 0)):.4f}")
        lines.append(f"- **SPY getiri:** {float(row.get('spy_return', 0)):.4f}")
        lines.append(f"- **SPY üzeri fazla getiri (excess_vs_spy):** {float(row.get('excess_vs_spy', 0)):.4f}")
        lines.append("")
    else:
        lines.append("Baseline satırı bulunamadı.")
        lines.append("")

    # 2) Her ticker çıkarıldığında performans değişimi
    lines.append("## 2. Ticker çıkarıldığında performans değişimi")
    lines.append("")
    if loto_runs.empty:
        lines.append("LOTO koşusu bulunamadı.")
        lines.append("")
    else:
        # Sıralama: performance_drop_vs_baseline azalan (en kritik üstte)
        loto_sorted = loto_runs.sort_values("performance_drop_vs_baseline", ascending=False)
        lines.append("| Çıkarılan ticker | Trade | Win rate | Cum. getiri | Max DD | Excess vs SPY | Performans düşüşü | Etki |")
        lines.append("|-----------------|-------|----------|-------------|--------|---------------|-------------------|------|")
        for _, r in loto_sorted.iterrows():
            ticker = str(r["excluded_ticker"])
            trades = int(r.get("total_trades", 0))
            wr = float(r.get("win_rate", 0))
            cum = float(r.get("cumulative_return", 0))
            dd = float(r.get("max_drawdown", 0))
            excess = float(r.get("excess_vs_spy", 0))
            drop = float(r.get("performance_drop_vs_baseline", 0))
            label = r["dependency_label"]
            lines.append(f"| {ticker} | {trades} | {wr:.2%} | {cum:.2%} | {dd:.2%} | {excess:.2%} | {drop:.2%} | {label} |")
        lines.append("")
        lines.append("*Performans düşüşü = baseline excess_vs_spy − bu run excess_vs_spy. Yüksek değer, o ticker çıkarılınca getirinin ciddi düştüğünü gösterir.*")
        lines.append("")

    # 3) En kritik ticker listesi (etiketlere göre)
    lines.append("## 3. En kritik ticker listesi (etki sınıfına göre)")
    lines.append("")
    if loto_runs.empty:
        lines.append("Veri yok.")
        lines.append("")
    else:
        critical = loto_runs[loto_runs["dependency_label"] == "critical_dependency"]
        strong = loto_runs[loto_runs["dependency_label"] == "strong_dependency"]
        moderate = loto_runs[loto_runs["dependency_label"] == "moderate_dependency"]
        low = loto_runs[loto_runs["dependency_label"] == "low_dependency"]

        lines.append("- **critical_dependency** (performans düşüşü > %50): Strateji bu hisseye çok bağımlı.")
        if not critical.empty:
            ticks = ", ".join(critical["excluded_ticker"].astype(str).tolist())
            lines.append(f"  - {ticks}")
        else:
            lines.append("  - Yok")
        lines.append("")

        lines.append("- **strong_dependency** (düşüş > %20): Bu hisse çıkarılınca performans belirgin düşüyor.")
        if not strong.empty:
            ticks = ", ".join(strong["excluded_ticker"].astype(str).tolist())
            lines.append(f"  - {ticks}")
        else:
            lines.append("  - Yok")
        lines.append("")

        lines.append("- **moderate_dependency** (düşüş > %5): Orta seviye etki.")
        if not moderate.empty:
            ticks = ", ".join(moderate["excluded_ticker"].astype(str).tolist())
            lines.append(f"  - {ticks}")
        else:
            lines.append("  - Yok")
        lines.append("")

        lines.append("- **low_dependency** (düşüş ≤ %5): Evren genelinde performans; bu hisse tek başına belirleyici değil.")
        if not low.empty:
            ticks = ", ".join(low["excluded_ticker"].astype(str).tolist())
            lines.append(f"  - {ticks}")
        else:
            lines.append("  - Yok")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("*Rapor, leave_one_ticker_out_research.py çıktısından üretilmiştir.*")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return str(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LOTO sonuç CSV'sinden Markdown rapor üretir.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="outputs/leave_one_ticker_out_results.csv",
        help="LOTO sonuç CSV dosyası.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/reports/leave_one_ticker_out_report.md",
        help="Çıktı Markdown rapor dosyası.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = generate_report(input_path=args.input, output_path=args.output)
    print(f"Rapor yazıldı: {out}")


if __name__ == "__main__":
    main()
