# -*- coding: utf-8 -*-
"""
Çıkış stratejisi karşılaştırma raporu.
Deney/scenario özet CSV'lerini okuyup exit_mode'a göre karşılaştırır;
total_trades, win_rate, cumulative_return, max_drawdown, excess_vs_spy, ortalama elde tutma süresi vb.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def _safe_agg(series: pd.Series, name: str) -> str:
    if series is None or series.empty:
        return ""
    try:
        if name in ("cumulative_return", "excess_return_vs_spy", "max_drawdown", "win_rate", "spy_return"):
            return f"{series.mean():.4f}"
        if name == "total_trades":
            return f"{int(series.sum())}"
        return f"{series.mean():.4f}"
    except Exception:  # pylint: disable=broad-except
        return ""


def _score_row(row: pd.Series) -> float:
    """
    Basit skor: cumulative_return - 0.5 * |max_drawdown| + 0.2 * win_rate (ölçeksiz).
    Sadece sıralama için; şeffaf ve değiştirilebilir.
    """
    ret = float(row.get("cumulative_return", 0) or 0)
    dd = float(row.get("max_drawdown", 0) or 0)
    wr = float(row.get("win_rate", 0) or 0)
    return ret - 0.5 * abs(dd) + 0.2 * wr


def generate_exit_report(
    input_csv: Path,
    output_path: Optional[Path] = None,
) -> tuple[Optional[Path], str]:
    """
    CSV'yi okuyup exit_mode bazında özetler ve Markdown raporu yazar.
    """
    if not input_csv.exists():
        return None, f"Dosya bulunamadı: {input_csv}"

    try:
        df = pd.read_csv(input_csv)
    except Exception as e:
        return None, f"CSV okunamadı: {e}"

    if df.empty:
        return None, "CSV boş."

    # exit_mode kolonu yoksa uyarı ve tüm satırları "legacy" gibi tek grupta topla
    if "exit_mode" not in df.columns:
        df["exit_mode"] = "legacy"
        logger.warning("exit_mode kolonu yok; tüm satırlar 'legacy' olarak gruplandı.")

    # NaN exit_mode'u stringe çevir
    df["exit_mode"] = df["exit_mode"].fillna("legacy").astype(str).str.strip().str.lower()

    sections: List[str] = []
    sections.append("# Çıkış stratejisi karşılaştırma raporu\n")
    sections.append(f"Kaynak: `{input_csv.name}`\n")

    # exit_mode'a göre özet
    agg_map: Dict[str, Any] = {
        "total_trades": "sum",
        "win_rate": "mean",
        "cumulative_return": "mean",
        "max_drawdown": "mean",
        "spy_return": "mean",
    }
    if "excess_return_vs_spy" in df.columns:
        agg_map["excess_return_vs_spy"] = "mean"
    if "holding_days" in df.columns:
        agg_map["holding_days"] = "mean"

    by_exit = df.groupby("exit_mode", dropna=False).agg(agg_map).reset_index()
    by_exit["_score"] = by_exit.apply(_score_row, axis=1)
    by_exit = by_exit.sort_values("_score", ascending=False)

    sections.append("## exit_mode özeti\n")
    sections.append("| exit_mode | total_trades | win_rate | cumulative_return | max_drawdown | excess_vs_spy |")
    sections.append("|-----------|--------------|----------|-------------------|--------------|---------------|")
    for _, row in by_exit.iterrows():
        exc = row.get("excess_return_vs_spy", "")
        exc_str = f"{exc:.4f}" if pd.notna(exc) and exc != "" else ""
        sections.append(
            f"| {row['exit_mode']} | {int(row['total_trades'])} | {row['win_rate']:.4f} | "
            f"{row['cumulative_return']:.4f} | {row['max_drawdown']:.4f} | {exc_str} |"
        )

    # En iyi / en kötü parametre kombinasyonları (exit_mode + atr_multiplier, exit_lookback, take_profit_pct)
    key_cols = ["exit_mode", "period", "holding_days"]
    for c in ["atr_multiplier", "exit_lookback", "take_profit_pct"]:
        if c in df.columns:
            key_cols.append(c)
    if key_cols:
        df["_score"] = df.apply(_score_row, axis=1)
        df_sorted = df.sort_values("_score", ascending=False)
        sections.append("\n## En iyi 10 kombinasyon (skor: ret - 0.5*|dd| + 0.2*win_rate)\n")
        sections.append("| " + " | ".join(key_cols + ["cumulative_return", "max_drawdown", "win_rate"]) + " |")
        sections.append("|" + " --- |" * (len(key_cols) + 3))
        for i, row in df_sorted.head(10).iterrows():
            vals = [str(row.get(k, "")) for k in key_cols]
            vals += [f"{row.get('cumulative_return', 0):.4f}", f"{row.get('max_drawdown', 0):.4f}", f"{row.get('win_rate', 0):.4f}"]
            sections.append("| " + " | ".join(vals) + " |")
        sections.append("\n## En kötü 5 kombinasyon\n")
        sections.append("| " + " | ".join(key_cols + ["cumulative_return", "max_drawdown", "win_rate"]) + " |")
        sections.append("|" + " --- |" * (len(key_cols) + 3))
        for i, row in df_sorted.tail(5).iterrows():
            vals = [str(row.get(k, "")) for k in key_cols]
            vals += [f"{row.get('cumulative_return', 0):.4f}", f"{row.get('max_drawdown', 0):.4f}", f"{row.get('win_rate', 0):.4f}"]
            sections.append("| " + " | ".join(vals) + " |")

    sections.append("\n---\n*Skor: cumulative_return - 0.5*|max_drawdown| + 0.2*win_rate (sadece sıralama için).*")

    report_text = "\n".join(sections)

    if output_path is None:
        output_path = Path("outputs/reports/exit/exit_strategy_report.md")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    return output_path, "Rapor yazıldı."


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description="Deney özet CSV'den çıkış stratejisi karşılaştırma raporu üretir.",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Özet CSV (örn. outputs/experiments/scenario_runs_summary.csv).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/reports/exit/exit_strategy_report.md",
        help="Rapor Markdown dosyası.",
    )
    args = parser.parse_args()
    path, msg = generate_exit_report(Path(args.input), Path(args.output))
    if path is None:
        print(msg)
        return 1
    print(f"{msg} Çıktı: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
