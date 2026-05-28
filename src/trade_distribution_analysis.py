# -*- coding: utf-8 -*-
"""
Trade Distribution & Tail Dependence Analysis.

Strateji edge'inin çok sayıda trade'den mi yoksa birkaç ekstrem kazanan trade'den mi
geldiğini doğrulayan robustness testi. trade_log.csv üzerinden dağılım, kuyruk katkısı
ve konsantrasyon metrikleri hesaplanır.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .utils import resolve_trade_log_path

logger = logging.getLogger(__name__)

# Deney trade log'unda kullanılan getiri sütunu (backtest return_pct decimal yazar)
RETURN_COLUMN_CANDIDATES = ("return_pct", "return")


def _detect_return_column(df: pd.DataFrame) -> str:
    """CSV'de getiri sütununu tespit eder (return_pct veya return)."""
    for col in RETURN_COLUMN_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(
        f"Getiri sütunu bulunamadı. Beklenen: {RETURN_COLUMN_CANDIDATES}. Mevcut: {list(df.columns)}"
    )


def _ensure_decimal_returns(series: pd.Series) -> pd.Series:
    """Getirileri ondalık formata çevirir (örn. 5 -> 0.05)."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return s
    # Değerler mutlak olarak 1'den büyükse yüzde formunda kabul et
    if (s.abs() > 1.0).any():
        s = s / 100.0
    return s


def load_trade_log(experiment_path: str | Path) -> pd.DataFrame:
    """
    Deney klasöründen trade_log.csv yükler.
    experiment_path: outputs/experiments/my_experiment veya doğrudan trade_log.csv yolu.
    """
    csv_path = resolve_trade_log_path(experiment_path)
    df = pd.read_csv(csv_path)
    if df.empty:
        logger.warning("Trade log boş: %s", csv_path)
    return df


def compute_basic_stats(returns: pd.Series) -> Dict[str, Any]:
    """Temel istatistikler: total_trades, mean, median, std, win_rate."""
    n = len(returns)
    if n == 0:
        return {
            "total_trades": 0,
            "mean_return": float("nan"),
            "median_return": float("nan"),
            "std_return": float("nan"),
            "win_rate": 0.0,
        }
    win_rate = float((returns > 0).sum() / n)
    return {
        "total_trades": n,
        "mean_return": float(returns.mean()),
        "median_return": float(returns.median()),
        "std_return": float(returns.std()) if n > 1 else 0.0,
        "win_rate": win_rate,
    }


def compute_percentiles(returns: pd.Series) -> Dict[str, float]:
    """Yüzdelikler ve min/max: p10, p25, p50, p75, p90, min_trade_return, max_trade_return."""
    if returns.empty:
        return {
            "p10": float("nan"),
            "p25": float("nan"),
            "p50": float("nan"),
            "p75": float("nan"),
            "p90": float("nan"),
            "min_trade_return": float("nan"),
            "max_trade_return": float("nan"),
        }
    q = returns.quantile([0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "p10": float(q[0.10]),
        "p25": float(q[0.25]),
        "p50": float(q[0.50]),
        "p75": float(q[0.75]),
        "p90": float(q[0.90]),
        "min_trade_return": float(returns.min()),
        "max_trade_return": float(returns.max()),
    }


def compute_tail_contributions(returns: pd.Series) -> Dict[str, float]:
    """
    En iyi N trade'in toplam getiriye katkısı: sum(top_N) / sum(all).
    Sıfır toplamda 0 döner.
    """
    if returns.empty:
        return {
            "top_1_trade_contribution": 0.0,
            "top_3_trades_contribution": 0.0,
            "top_5_trades_contribution": 0.0,
            "top_10_trades_contribution": 0.0,
        }
    total = float(returns.sum())
    if total == 0:
        return {
            "top_1_trade_contribution": 0.0,
            "top_3_trades_contribution": 0.0,
            "top_5_trades_contribution": 0.0,
            "top_10_trades_contribution": 0.0,
        }
    desc = returns.sort_values(ascending=False)
    def contrib(k: int) -> float:
        return float(desc.head(k).sum() / total)
    return {
        "top_1_trade_contribution": contrib(1),
        "top_3_trades_contribution": contrib(3),
        "top_5_trades_contribution": contrib(5),
        "top_10_trades_contribution": contrib(10),
    }


def _gini_simple(values: pd.Series) -> float:
    """Non-negative değerler için standart Gini katsayısı (eşit dağılımda 0)."""
    n = len(values)
    if n < 2 or values.sum() <= 0:
        return 0.0
    y = values.sort_values(ascending=True).reset_index(drop=True)
    total = float(y.sum())
    # Gini = (2 * sum((i+1)*y_i) - (n+1)*total) / (n * total)
    weighted = sum((i + 1) * y.iloc[i] for i in range(n))
    gini = (2.0 * weighted - (n + 1) * total) / (n * total)
    return float(max(0.0, min(1.0, gini)))


def compute_gini_coefficient(returns: pd.Series) -> float:
    """
    Getiriler üzerinde Gini katsayısı (kâr dağılımının konsantrasyonu).
    Negatif getirileri kaydırarak non-negative yapıp standart Gini uygulanır.
    """
    if returns.empty or len(returns) < 2:
        return 0.0
    r = returns - returns.min()
    if r.sum() <= 0:
        return 0.0
    return _gini_simple(r)


def compute_median_vs_mean_ratio(mean_return: float, median_return: float) -> float:
    """median / mean. Çok düşükse strateji ekstrem kazananlara bağımlı."""
    if mean_return == 0 or pd.isna(mean_return):
        return float("nan")
    return float(median_return / mean_return)


def compute_loss_metrics(returns: pd.Series) -> Dict[str, float]:
    """Zarar tarafı: largest_loss, average_loss, loss_tail_percentile (p10)."""
    losses = returns[returns < 0]
    if losses.empty:
        return {
            "largest_loss": 0.0,
            "average_loss": 0.0,
            "loss_tail_percentile": 0.0,
        }
    p10 = returns.quantile(0.10)
    return {
        "largest_loss": float(losses.min()),
        "average_loss": float(losses.mean()),
        "loss_tail_percentile": float(p10),
    }


def run_analysis(
    trade_log_path: str | Path,
    output_csv: str | Path = "outputs/trade_distribution_analysis.csv",
    output_report: Optional[str | Path] = "outputs/reports/trade_distribution_report.md",
) -> pd.DataFrame:
    """
    Trade log'u okuyup dağılım analizini çalıştırır; CSV ve isteğe bağlı rapor yazar.
    """
    df = load_trade_log(trade_log_path)
    ret_col = _detect_return_column(df)
    returns = _ensure_decimal_returns(df[ret_col])

    if returns.empty:
        logger.warning("Geçerli getiri verisi yok; boş metrikler yazılacak.")
        row = {
            "total_trades": 0,
            "mean_return": float("nan"),
            "median_return": float("nan"),
            "std_return": float("nan"),
            "win_rate": 0.0,
            "p10": float("nan"),
            "p25": float("nan"),
            "p50": float("nan"),
            "p75": float("nan"),
            "p90": float("nan"),
            "min_trade_return": float("nan"),
            "max_trade_return": float("nan"),
            "top_1_trade_contribution": 0.0,
            "top_3_trades_contribution": 0.0,
            "top_5_trades_contribution": 0.0,
            "top_10_trades_contribution": 0.0,
            "gini_coefficient": 0.0,
            "median_vs_mean_ratio": float("nan"),
            "largest_loss": 0.0,
            "average_loss": 0.0,
            "loss_tail_percentile": 0.0,
        }
    else:
        basic = compute_basic_stats(returns)
        percentiles = compute_percentiles(returns)
        tail = compute_tail_contributions(returns)
        gini = compute_gini_coefficient(returns)
        med_mean_ratio = compute_median_vs_mean_ratio(
            basic["mean_return"], basic["median_return"]
        )
        loss = compute_loss_metrics(returns)
        row = {
            **basic,
            **percentiles,
            **tail,
            "gini_coefficient": gini,
            "median_vs_mean_ratio": med_mean_ratio,
            **loss,
        }

    # Çıktı sütun sırası (talep edilen sıra)
    column_order = [
        "total_trades", "mean_return", "median_return", "std_return", "win_rate",
        "p10", "p25", "p50", "p75", "p90", "min_trade_return", "max_trade_return",
        "top_1_trade_contribution", "top_3_trades_contribution", "top_5_trades_contribution",
        "top_10_trades_contribution", "gini_coefficient", "median_vs_mean_ratio",
        "largest_loss", "average_loss", "loss_tail_percentile",
    ]
    out_df = pd.DataFrame([row], columns=column_order)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    logger.info("Analiz CSV yazıldı: %s", out_path)

    if output_report is not None:
        generate_report(
            metrics_row=row,
            output_path=Path(output_report),
            source_path=Path(trade_log_path) if Path(trade_log_path).is_file() else Path(trade_log_path) / "trade_log.csv",
        )

    return out_df


def _fmt(v: Any, fmt_pct: bool = False) -> str:
    """Sayıyı rapor için formatlar; NaN ise '—' döner."""
    if pd.isna(v):
        return "—"
    if fmt_pct:
        return f"{float(v):.2%}"
    return f"{float(v):.4f}"


def generate_report(
    metrics_row: Dict[str, Any],
    output_path: Path,
    source_path: Optional[Path] = None,
) -> None:
    """Metrik satırından Markdown rapor üretir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = int(metrics_row.get("total_trades", 0))
    win_rate = metrics_row.get("win_rate", 0.0)
    mean_ret = metrics_row.get("mean_return", float("nan"))
    median_ret = metrics_row.get("median_return", float("nan"))
    top5 = metrics_row.get("top_5_trades_contribution", 0.0)
    med_mean = metrics_row.get("median_vs_mean_ratio", float("nan"))

    lines = [
        "# Trade Distribution & Tail Dependence Raporu",
        "",
        "## 1. Strateji özeti",
        "",
        f"- **Toplam trade:** {n}",
        f"- **Kazanma oranı:** {_fmt(win_rate, fmt_pct=True)}",
        f"- **Ortalama getiri:** {_fmt(mean_ret)}",
        f"- **Medyan getiri:** {_fmt(median_ret)}",
        f"- **Medyan/Ortalama oranı:** {_fmt(med_mean)} (düşükse sağ kuyruk ağır)",
        "",
        "## 2. Dağılım özeti (yüzdelikler)",
        "",
        "| Metrik | Değer |",
        "|--------|-------|",
        f"| p10 | {_fmt(metrics_row.get('p10'))} |",
        f"| p25 | {_fmt(metrics_row.get('p25'))} |",
        f"| p50 (medyan) | {_fmt(metrics_row.get('p50'))} |",
        f"| p75 | {_fmt(metrics_row.get('p75'))} |",
        f"| p90 | {_fmt(metrics_row.get('p90'))} |",
        f"| Min trade getirisi | {_fmt(metrics_row.get('min_trade_return'))} |",
        f"| Max trade getirisi | {_fmt(metrics_row.get('max_trade_return'))} |",
        "",
        "## 3. Kuyruk bağımlılığı (üst kazananların katkısı)",
        "",
        "| Metrik | Değer |",
        "|--------|-------|",
        f"| Top 1 trade katkısı | {_fmt(metrics_row.get('top_1_trade_contribution'), fmt_pct=True)} |",
        f"| Top 3 trade katkısı | {_fmt(metrics_row.get('top_3_trades_contribution'), fmt_pct=True)} |",
        f"| Top 5 trade katkısı | {_fmt(metrics_row.get('top_5_trades_contribution'), fmt_pct=True)} |",
        f"| Top 10 trade katkısı | {_fmt(metrics_row.get('top_10_trades_contribution'), fmt_pct=True)} |",
        "",
        "**Gini katsayısı (getiri konsantrasyonu):** " + _fmt(metrics_row.get("gini_coefficient")) + " (1'e yakınsa kâr birkaç trade'de yoğun).",
        "",
        "Edge yoğunlaşmış mı: En iyi 5 trade toplam getirinin büyük kısmını oluşturuyorsa edge birkaç trade'e bağımlıdır.",
        "",
        "## 4. Risk analizi",
        "",
        f"- **En büyük tek zarar:** {_fmt(metrics_row.get('largest_loss'))}",
        f"- **Ortalama zarar (zarar eden trade'ler):** {_fmt(metrics_row.get('average_loss'))}",
        f"- **Zarar kuyruğu (p10):** {_fmt(metrics_row.get('loss_tail_percentile'))}",
        "",
        "## 5. Verdict",
        "",
    ]

    # Verdict mantığı
    if n == 0:
        verdict = "Veri yok; sonuç çıkarılamaz."
    elif top5 > 0.6:
        verdict = "**Strateji büyük ölçüde birkaç trade'e bağımlı.** En iyi 5 trade toplam getirinin %60'tan fazlasını oluşturuyor; edge geniş dağılmıyor."
    elif pd.notna(med_mean) and med_mean < 0.3:
        verdict = "**Sağ kuyruk ağır.** Medyan/ortalama oranı düşük; getiri dağılımı birkaç ekstrem kazancın etkisinde."
    else:
        verdict = "**Edge geniş dağılmış görünüyor.** Hem kuyruk katkıları hem medyan/ortalama oranı makul; strateji çok sayıda trade'den besleniyor."

    lines.append(verdict)
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Rapor yazıldı: %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trade dağılımı ve kuyruk bağımlılığı analizi; trade_log.csv üzerinden metrik ve rapor üretir.",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Deney klasörü (örn. outputs/experiments/my_experiment); trade_log.csv bu klasörün içinden okunur.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Doğrudan trade log CSV yolu (--experiment yerine kullanılabilir).",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="outputs/trade_distribution_analysis.csv",
        help="Metrik CSV çıktı yolu.",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="outputs/reports/trade_distribution_report.md",
        help="Markdown rapor çıktı yolu.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.input is not None:
        trade_log_path = Path(args.input)
    elif args.experiment is not None:
        trade_log_path = Path(args.experiment)
    else:
        raise SystemExit("--experiment veya --input belirtin. Örnek: --experiment outputs/experiments/my_experiment")

    run_analysis(
        trade_log_path=trade_log_path,
        output_csv=args.output_csv,
        output_report=args.output_report,
    )


if __name__ == "__main__":
    main()
