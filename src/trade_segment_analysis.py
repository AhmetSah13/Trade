# -*- coding: utf-8 -*-
"""
Trade Segment Analysis.

Walk-forward OOS trade'leri üzerinden ticker bazında katkı analizi yapar:
hangi hisseler toplam kâra veya zarara en fazla katkıyı sağlıyor?
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from .utils import setup_logging

logger = logging.getLogger(__name__)


def load_oos_trades(path: Path) -> pd.DataFrame:
    """Walk-forward OOS trade CSV'sini yükler."""
    if not path.exists():
        raise FileNotFoundError(f"OOS trade CSV bulunamadı: {path}")
    df = pd.read_csv(path)
    if "ticker" not in df.columns or "return_pct" not in df.columns:
        raise ValueError("OOS trade CSV beklenen kolonları içermiyor (ticker, return_pct).")
    if "holding_days" not in df.columns:
        df["holding_days"] = pd.NA
    return df


def compute_ticker_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Ticker bazında özet metrikleri hesaplar."""
    grouped = df.groupby("ticker", as_index=False)
    summary = grouped.agg(
        total_trades=("return_pct", "count"),
        win_rate=("return_pct", lambda x: float((x > 0).mean())),
        cumulative_return=("return_pct", lambda x: float((1.0 + x).prod() - 1.0)),
        mean_return=("return_pct", "mean"),
        median_return=("return_pct", "median"),
        average_holding_days=("holding_days", "mean"),
    )
    summary = summary.sort_values("cumulative_return", ascending=False)
    return summary


def generate_report(
    summary: pd.DataFrame,
    top_n: int,
    output_path: Path,
    oos_path: Path,
) -> None:
    """Markdown rapor üretir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _v(v, pct: bool = False) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        if pct:
            return f"{float(v):.2%}"
        return f"{float(v):.4f}"

    lines: list[str] = [
        "# Trade Segment Analysis Raporu",
        "",
        "## 1. Strateji bağlamı",
        "",
        f"- **Kaynak OOS trades:** {oos_path}",
        f"- **Toplam ticker sayısı:** {int(summary['ticker'].nunique()) if not summary.empty else 0}",
        f"- **Toplam trade sayısı:** {int(summary['total_trades'].sum()) if not summary.empty else 0}",
        "",
        "## 2. En çok kazandıran ticker'lar",
        "",
    ]

    if summary.empty:
        lines.append("*Veri yok.*")
    else:
        top = summary.head(top_n)
        cols = [
            "ticker",
            "total_trades",
            "win_rate",
            "cumulative_return",
            "mean_return",
            "median_return",
            "average_holding_days",
        ]
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines.append(header)
        lines.append(sep)
        for _, r in top.iterrows():
            cells = [
                str(r["ticker"]),
                str(int(r["total_trades"])),
                _v(r["win_rate"], pct=True),
                _v(r["cumulative_return"]),
                _v(r["mean_return"]),
                _v(r["median_return"]),
                _v(r["average_holding_days"]),
            ]
            lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("## 3. En kötü ticker'lar")
    lines.append("")

    if not summary.empty:
        bottom = summary.sort_values("cumulative_return", ascending=True).head(top_n)
        cols = [
            "ticker",
            "total_trades",
            "win_rate",
            "cumulative_return",
            "mean_return",
            "median_return",
            "average_holding_days",
        ]
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines.append(header)
        lines.append(sep)
        for _, r in bottom.iterrows():
            cells = [
                str(r["ticker"]),
                str(int(r["total_trades"])),
                _v(r["win_rate"], pct=True),
                _v(r["cumulative_return"]),
                _v(r["mean_return"]),
                _v(r["median_return"]),
                _v(r["average_holding_days"]),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    else:
        lines.append("*Veri yok.*")

    lines.append("")
    lines.append("## 4. Ticker'lar arasında trade dağılımı")
    lines.append("")

    if not summary.empty:
        total_trades = summary["total_trades"].sum()
        # En çok trade alan 20 ticker
        freq = summary.sort_values("total_trades", ascending=False).head(top_n)
        for _, r in freq.iterrows():
            share = float(r["total_trades"]) / float(total_trades) if total_trades > 0 else 0.0
            lines.append(
                f"- {r['ticker']}: trades={int(r['total_trades'])}, payı={_v(share, pct=True)}, cum_return={_v(r['cumulative_return'])}"
            )
    else:
        lines.append("*Veri yok.*")

    lines.append("")
    lines.append("## 5. Yorum")
    lines.append("")
    lines.append(
        "- Bu tablo, walk-forward OOS döneminde hangi ticker'ların toplam sonuca en çok katkıyı "
        "veya zararı getirdiğini gösterir. En çok zarar yazan isimler için isim/segment bazlı "
        "filtreleme veya ek risk kontrolleri düşünülmelidir."
    )
    lines.append(
        "- Eğer getiri birkaç ticker'da yoğunlaşıyorsa, strateji edge'inin belirli isimlere "
        "veya sektörlere aşırı bağımlı olabileceği unutulmamalıdır."
    )
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Trade segment raporu yazıldı: %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Walk-forward OOS trade'leri üzerinden ticker bazında katkı analizi.",
    )
    parser.add_argument(
        "--oos-trades",
        type=str,
        default="outputs/walk_forward_validation_oos_trades.csv",
        help="Walk-forward OOS trade CSV yolu.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="outputs/trade_segment_ticker_summary.csv",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="outputs/reports/trade_segment_analysis_report.md",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="En iyi/en kötü ticker listeleri için N.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    oos_path = Path(args.oos_trades)
    df = load_oos_trades(oos_path)

    summary = compute_ticker_summary(df)

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)
    logger.info("Ticker bazlı özet CSV yazıldı: %s", out_csv)

    generate_report(
        summary=summary,
        top_n=args.top_n,
        output_path=Path(args.output_report),
        oos_path=oos_path,
    )


if __name__ == "__main__":
    main()

