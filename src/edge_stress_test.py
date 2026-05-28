"""
Edge stress test: mevcut tez edge'inin ne kadar sağlam/fragile olduğunu
deney CSV çıktıları üzerinden salt okuma analizi ile değerlendirir.

Sinyal, backtest veya monitör mantığı değiştirilmez.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .utils import setup_logging


logger = logging.getLogger(__name__)

DEFAULT_INPUT = "outputs/experiments/sector_strategy_summary.csv"
REPORT_PATH = Path("outputs/reports/analysis/edge_stress_test_report.md")

# Trade sayısı bu eşiğin altındaysa "düşük istatistiksel güven" işareti
MIN_TRADES_FOR_CONFIDENCE = 10


def _safe_read_csv(path: Path) -> Optional[pd.DataFrame]:
    """CSV oku; yoksa/boşsa/hata varsa None döner."""
    if not path.exists():
        logger.warning("Dosya bulunamadı: %s", path)
        return None
    try:
        df = pd.read_csv(path)
        if df.empty:
            logger.warning("Dosya boş: %s", path)
            return None
        return df
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("CSV okunamadı: %s | %s", path, exc)
        return None


def _section_period_stability(df: pd.DataFrame) -> str:
    """Period bazında ortalama cumulative_return, excess_return_vs_spy, deney sayısı."""
    lines = []
    if "period" not in df.columns:
        return "period sütunu yok.\n"
    for col in ("cumulative_return", "excess_return_vs_spy"):
        if col not in df.columns:
            return f"{col} sütunu yok.\n"
    g = df.groupby("period", dropna=False).agg(
        avg_cumulative_return=("cumulative_return", "mean"),
        avg_excess_return_vs_spy=("excess_return_vs_spy", "mean"),
        experiment_count=("period", "count"),
    ).round(4)
    lines.append(g.to_string())
    return "\n".join(lines) + "\n"


def _section_parameter_stability(df: pd.DataFrame) -> tuple[str, bool]:
    """
    holding_days, stop_loss bazında özet. Edge sadece tek parametre kombinasyonunda
    iyiyse fragile=True döner.
    """
    lines = []
    fragile = False
    need = ["holding_days", "stop_loss", "cumulative_return", "excess_return_vs_spy"]
    for c in need:
        if c not in df.columns:
            return f"{c} sütunu yok.\n", False
    if "win_rate" in df.columns:
        agg_dict = {
            "avg_cumulative_return": ("cumulative_return", "mean"),
            "avg_excess_return_vs_spy": ("excess_return_vs_spy", "mean"),
            "avg_win_rate": ("win_rate", "mean"),
            "count": ("holding_days", "count"),
        }
    else:
        agg_dict = {
            "avg_cumulative_return": ("cumulative_return", "mean"),
            "avg_excess_return_vs_spy": ("excess_return_vs_spy", "mean"),
            "count": ("holding_days", "count"),
        }
    g = df.groupby(["holding_days", "stop_loss"], dropna=False).agg(
        **{k: v for k, v in agg_dict.items()}
    ).round(4)
    lines.append(g.to_string())
    # Fragile: pozitif excess sadece tek (holding_days, stop_loss) kombinasyonunda
    if "excess_return_vs_spy" in df.columns:
        positive_excess = df.groupby(["holding_days", "stop_loss"], dropna=False)["excess_return_vs_spy"].mean()
        positive_combos = (positive_excess > 0).sum()
        if positive_combos <= 1 and len(positive_excess) > 1:
            fragile = True
            lines.append("\nUyarı: Edge yalnızca tek parametre kombinasyonunda pozitif; parametre açısından 'fragile' işareti verilebilir.")
    return "\n".join(lines) + "\n", fragile


def _section_trade_diagnostics(df: pd.DataFrame) -> tuple[str, bool]:
    """total_trades: ortalama, medyan, min, max. Çok düşükse low_confidence=True."""
    lines = []
    low_confidence = False
    if "total_trades" not in df.columns:
        return "total_trades sütunu yok.\n", False
    s = pd.to_numeric(df["total_trades"], errors="coerce").dropna()
    if s.empty:
        return "total_trades verisi yok.\n", True
    lines.append(f"- Ortalama total_trades: {s.mean():.1f}")
    lines.append(f"- Medyan total_trades: {s.median():.1f}")
    lines.append(f"- Min: {s.min():.0f}, Max: {s.max():.0f}")
    if s.median() < MIN_TRADES_FOR_CONFIDENCE:
        low_confidence = True
        lines.append(f"\nUyarı: Medyan trade sayısı {MIN_TRADES_FOR_CONFIDENCE}'dan düşük; 'düşük istatistiksel güven' işareti verilebilir.")
    return "\n".join(lines) + "\n", low_confidence


def _section_universe_behavior(df: pd.DataFrame) -> str:
    """Universe (universe_name veya universe_label) bazında validation_excess / cumulative_return."""
    lines = []
    universe_col = "universe_name" if "universe_name" in df.columns else "universe_label"
    if universe_col not in df.columns:
        return "universe_name / universe_label sütunu yok.\n"
    agg_dict = {"avg_cumulative_return": ("cumulative_return", "mean")}
    if "validation_excess_vs_spy" in df.columns:
        agg_dict["avg_validation_excess_vs_spy"] = ("validation_excess_vs_spy", "mean")
    elif "excess_return_vs_spy" in df.columns:
        agg_dict["avg_excess_return_vs_spy"] = ("excess_return_vs_spy", "mean")
    g = df.groupby(universe_col, dropna=False).agg(**agg_dict).round(4)
    lines.append(g.to_string())
    return "\n".join(lines) + "\n"


def _edge_robustness_score(
    df: pd.DataFrame,
    multi_period: bool,
    param_fragile: bool,
    trade_low_confidence: bool,
) -> tuple[int, str]:
    """
    Skor 0–4: +1 çoklu period, +1 parametre sağlam, +1 yeterli trade, +1 excess pozitif.
    """
    score = 0
    reasons = []
    if multi_period:
        score += 1
        reasons.append("edge birden fazla periodda görülüyor")
    else:
        reasons.append("edge tek periodda veya period ayrımı yok")
    if not param_fragile:
        score += 1
        reasons.append("parametre stabilitesi makul")
    else:
        reasons.append("parametre açısından fragile")
    if not trade_low_confidence:
        score += 1
        reasons.append("trade sayısı güven eşiğinin üstünde")
    else:
        reasons.append("düşük trade sayısı (istatistiksel güven zayıf)")
    if "excess_return_vs_spy" in df.columns:
        avg_excess = df["excess_return_vs_spy"].mean()
        if pd.notna(avg_excess) and avg_excess > 0:
            score += 1
            reasons.append("ortalama excess return vs SPY pozitif")
        else:
            reasons.append("ortalama excess return vs SPY pozitif değil")
    if score <= 1:
        label = "zayıf / fragile edge"
    elif score == 2:
        label = "ılımlı edge adayı"
    else:
        label = "güçlü aday edge"
    interp = f"Skor: {score}/4 — {label}.\n" + "\n".join(f"- {r}" for r in reasons)
    return score, interp


def generate_report(csv_path: Optional[Path] = None, report_path: Optional[Path] = None) -> None:
    """CSV'yi okuyup edge stress test raporu üretir; terminale yazdırır ve MD kaydeder."""
    csv_path = csv_path or Path(DEFAULT_INPUT)
    report_path = report_path or REPORT_PATH
    df = _safe_read_csv(csv_path)
    if df is None:
        msg = (
            f"Edge stress test raporu üretilemedi: {csv_path} bulunamadı veya boş. "
            "Önce deney koşucuları (örn. sector_strategy_runner, experiment_runner) ile CSV üretin, "
            "sonra: python -m src.edge_stress_test --file <dosya.csv>"
        )
        print(msg)
        logger.warning("%s", msg)
        return
    sections = []
    sections.append("# Edge Stress Test Raporu\n")
    sections.append(f"**Girdi:** {csv_path}\n")

    sections.append("## 1. Period stabilitesi\n")
    sections.append(_section_period_stability(df))

    sections.append("## 2. Parametre stabilitesi\n")
    param_text, param_fragile = _section_parameter_stability(df)
    sections.append(param_text)

    sections.append("## 3. Trade sayısı tanıları\n")
    trade_text, trade_low_conf = _section_trade_diagnostics(df)
    sections.append(trade_text)

    sections.append("## 4. Universe davranışı\n")
    sections.append(_section_universe_behavior(df))

    # Çoklu period: birden fazla period varsa ve en az birinde pozitif excess varsa
    multi_period = False
    if "period" in df.columns and "excess_return_vs_spy" in df.columns:
        by_period = df.groupby("period", dropna=False)["excess_return_vs_spy"].mean()
        multi_period = (by_period > 0).sum() >= 2 if len(by_period) >= 2 else (by_period > 0).any()

    sections.append("## 5. Edge robustness skoru\n")
    score, interp = _edge_robustness_score(df, multi_period, param_fragile, trade_low_conf)
    sections.append(interp)

    sections.append("\n## 6. Yorum\n")
    if score <= 1:
        sections.append("Edge şu veri setinde zayıf veya parametreye çok duyarlı görünüyor. ")
    elif score == 2:
        sections.append("Edge ılımlı bir aday; ek doğrulama ve farklı dönem testleri faydalı olur. ")
    else:
        sections.append("Edge bu tanılara göre görece sağlam bir aday; yine de gelecek performans garantisi taşımaz. ")
    sections.append("Bu rapor yalnızca mevcut deney çıktılarına dayalı betimleyici bir analizdir.\n")

    report_content = "\n".join(sections)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_content, encoding="utf-8")
    logger.info("Edge stress test raporu kaydedildi: %s", report_path)
    print(report_content)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deney CSV çıktıları üzerinden tez edge'inin sağlamlık analizi (salt okuma).",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=DEFAULT_INPUT,
        help="Analiz edilecek deney özet CSV dosyası (varsayılan: outputs/experiments/sector_strategy_summary.csv).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPORT_PATH),
        help="Raporun yazılacağı Markdown dosyası.",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    generate_report(csv_path=Path(args.file), report_path=Path(args.output))


if __name__ == "__main__":
    main()
