# -*- coding: utf-8 -*-
"""
Parametre stabilite testi sonuçlarından Markdown rapor üretir.
CSV: parameter_group, tested_parameter, tested_value, metrikler, dd_adjusted_score, stability_flag.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd


def generate_report(
    input_path: str | Path = "outputs/parameter_stability_results.csv",
    output_path: str | Path = "outputs/reports/parameter_stability_report.md",
) -> str:
    """
    Parametre stabilite CSV'sini okuyup rapor bölümlerini üretir.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Parametre stabilite CSV bulunamadı: {input_path}")

    df = pd.read_csv(input_path)
    if df.empty:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            f.write("# Parametre Stabilite Raporu\n\nSonuç verisi boş.\n")
        return str(output_path)

    lines: List[str] = []

    # 1) Test edilen base strategy
    lines.append("# Parametre Stabilite Raporu")
    lines.append("")
    lines.append("## 1. Test edilen base strategy")
    lines.append("")
    lines.append("- **Strateji modu:** `breakout_volume_momentum_exit`")
    lines.append("- **Çıkış modu:** `n_day_low_exit`")
    ref = df["base_config_reference"].iloc[0] if "base_config_reference" in df.columns else ""
    lines.append(f"- **Base konfig referansı:** {ref}")
    lines.append("")
    lines.append("One-factor-at-a-time: Her parametre tek tek taranır, diğerleri base değerde sabit tutulur.")
    lines.append("")

    # 2) Her parametre için tablo
    lines.append("## 2. Parametre bazlı sonuçlar")
    lines.append("")

    for group in df["parameter_group"].unique():
        sub = df[df["parameter_group"] == group].sort_values("tested_value").copy()
        if sub.empty:
            continue
        flag = sub["stability_flag"].iloc[0] if "stability_flag" in sub.columns else ""
        lines.append(f"### {group} (stability: **{flag}**)")
        lines.append("")
        lines.append("| Değer | Trade | Win rate | Cum. getiri | Max DD | Excess vs SPY | Ort. getiri/trade | DD-adj skor |")
        lines.append("|-------|-------|----------|-------------|--------|---------------|-------------------|--------------|")
        for _, r in sub.iterrows():
            val = r["tested_value"]
            trades = int(r.get("total_trades", 0))
            wr = float(r.get("win_rate", 0))
            cum = float(r.get("cumulative_return", 0))
            dd = float(r.get("max_drawdown", 0))
            excess = float(r.get("excess_vs_spy", 0))
            avg_ret = float(r.get("average_return_per_trade", 0))
            dd_adj = float(r.get("dd_adjusted_score", 0))
            lines.append(f"| {val} | {trades} | {wr:.2%} | {cum:.2%} | {dd:.2%} | {excess:.2%} | {avg_ret:.2%} | {dd_adj:.4f} |")
        lines.append("")

    # 3) En stabil bölgeler
    lines.append("## 3. En stabil bölgeler")
    lines.append("")
    robust_groups = df[df["stability_flag"] == "robust"]["parameter_group"].unique().tolist()
    if robust_groups:
        lines.append("Aşağıdaki parametreler komşu değerlerde tutarlı performans gösteriyor (robust):")
        for g in robust_groups:
            lines.append(f"- **{g}**")
        lines.append("")
    else:
        lines.append("Robust olarak işaretlenmiş parametre grubu yok.")
        lines.append("")

    # 4) En kırılgan parametreler
    lines.append("## 4. En kırılgan parametreler")
    lines.append("")
    fragile_groups = df[df["stability_flag"] == "fragile"]["parameter_group"].unique().tolist()
    if fragile_groups:
        lines.append("Aşağıdaki parametrelerde tek noktada sıçrama var; edge belirli bir değere aşırı bağımlı (fragile):")
        for g in fragile_groups:
            lines.append(f"- **{g}**")
        lines.append("")
    else:
        lines.append("Fragile olarak işaretlenmiş parametre grubu yok.")
        lines.append("")

    # 5) Genel karar: strategy parameter robustness verdict
    lines.append("## 5. Genel karar: Strategy parameter robustness verdict")
    lines.append("")
    n_robust = len(robust_groups)
    moderate_groups = df[df["stability_flag"] == "moderate"]["parameter_group"].unique().tolist()
    n_moderate = len(moderate_groups)
    n_fragile = len(fragile_groups)
    total_groups = len(df["parameter_group"].unique())

    if n_fragile >= 2:
        verdict = "**Fragile.** Strateji birkaç parametrede tek noktaya bağımlı; parametre seçimi şanslı olabilir."
    elif n_robust >= 3 and n_fragile == 0:
        verdict = "**Robust.** Parametrelerin çoğunda komşu değerlerde benzer performans; edge geniş bir bölgede geçerli."
    elif n_fragile == 1:
        verdict = "**Moderate.** Çoğu parametre makul stabil; bir parametre hassas. O parametrede dikkatli kalibrasyon önerilir."
    else:
        verdict = "**Moderate.** Ne tam robust ne de belirgin fragile; parametre seçiminde makul tolerans kullanılmalı."

    lines.append(verdict)
    lines.append("")
    lines.append(f"Özet: {n_robust} robust, {n_moderate} moderate, {n_fragile} fragile parametre grubu (toplam {total_groups}).")
    lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return str(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parametre stabilite CSV'sinden Markdown rapor üretir.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="outputs/parameter_stability_results.csv",
        help="Parametre stabilite sonuç CSV yolu.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/reports/parameter_stability_report.md",
        help="Rapor çıktı Markdown yolu.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = generate_report(input_path=args.input, output_path=args.output)
    print(f"Rapor yazıldı: {out}")


if __name__ == "__main__":
    main()
