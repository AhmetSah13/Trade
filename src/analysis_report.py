from __future__ import annotations

"""
Basit offline analiz aracı.
Mevcut CSV çıktılarından araştırma odaklı kısa bir özet üretir.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .utils import setup_logging


logger = logging.getLogger(__name__)


def _safe_read_csv(path: str | Path) -> Optional[pd.DataFrame]:
    file_path = Path(path)
    if not file_path.exists():
        logger.warning("Analiz için dosya bulunamadı: %s", file_path)
        return None
    try:
        return pd.read_csv(file_path)
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("Dosya okunurken hata oluştu: %s | Hata: %s", file_path, exc)
        return None


def _summarize_experiments(df: Optional[pd.DataFrame]) -> str:
    if df is None or df.empty or "excess_return_vs_spy" not in df.columns:
        return "Deney özeti: uygun veri bulunamadı.\n"

    text_lines: list[str] = []
    clean_df = df.dropna(subset=["excess_return_vs_spy"])
    if clean_df.empty:
        return "Deney özeti: excess_return_vs_spy sütunu boş.\n"

    top5 = clean_df.sort_values(by="excess_return_vs_spy", ascending=False).head(5)
    bottom5 = clean_df.sort_values(by="excess_return_vs_spy", ascending=True).head(5)

    # Eski dosyalarda universe_label veya strategy_mode olmayabilir; mevcut kolonlara göre seçelim.
    base_cols = ["experiment_name", "period", "excess_return_vs_spy"]
    if "universe_label" in clean_df.columns:
        cols = ["experiment_name", "universe_label", "period", "excess_return_vs_spy"]
    else:
        cols = base_cols
    if "strategy_mode" in clean_df.columns:
        cols = list(cols) + ["strategy_mode"]
    if "holding_days" in clean_df.columns:
        cols = list(cols) + ["holding_days"]
    if "stop_loss" in clean_df.columns:
        cols = list(cols) + ["stop_loss"]

    text_lines.append("En iyi 5 deney (excess_return_vs_spy):")
    text_lines.append(
        top5[cols].to_string(index=False)
        + "\n"
    )

    text_lines.append("En zayıf 5 deney (excess_return_vs_spy):")
    text_lines.append(
        bottom5[cols].to_string(index=False)
        + "\n"
    )

    return "\n".join(text_lines) + "\n"


def _summarize_strategy_modes(df: Optional[pd.DataFrame]) -> str:
    """Strateji modlarına göre ortalama excess_return_vs_spy özeti."""
    if df is None or df.empty:
        return "Strateji modu özeti: uygun veri bulunamadı.\n"
    if "strategy_mode" not in df.columns or "excess_return_vs_spy" not in df.columns:
        return "Strateji modu özeti: strategy_mode veya excess_return_vs_spy sütunu yok.\n"

    clean = df.dropna(subset=["excess_return_vs_spy", "strategy_mode"])
    if clean.empty:
        return "Strateji modu özeti: veri boş.\n"

    agg = (
        clean.groupby("strategy_mode", dropna=False)["excess_return_vs_spy"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "avg_excess_return_vs_spy", "count": "run_count"})
    )
    agg = agg.sort_values(by="avg_excess_return_vs_spy", ascending=False)

    text_lines = [
        "En iyi strateji modları (ortalama excess_return_vs_spy):",
        agg.head(5).to_string(index=False) + "\n",
        "En zayıf strateji modları (ortalama excess_return_vs_spy):",
        agg.tail(5).to_string(index=False) + "\n",
    ]
    return "\n".join(text_lines) + "\n"


# Doğrulama döneminde trade sayısı bu değerin altındaysa sonuçlar zayıf örneklem uyarısıyla işaretlenir.
VALIDATION_TRADES_MIN_THRESHOLD = 5
# En iyi parametre adayları için minimum doğrulama trade sayısı (daha güvenilir karşılaştırma).
VALIDATION_TRADES_FOR_PARAM_GRID = 10


def _summarize_best_parameter_candidates(df: Optional[pd.DataFrame]) -> str:
    """
    Walk-forward sonuçlarında validation_total_trades >= 10 olan satırlardan
    en iyi parametre kombinasyonlarını validation_excess_vs_spy ve validation_cumulative_return'a göre listeler.
    """
    if df is None or df.empty:
        return "En iyi parametre adayları: uygun veri yok.\n"
    for col in ("validation_excess_vs_spy", "validation_cumulative_return", "strategy_mode"):
        if col not in df.columns:
            return "En iyi parametre adayları: gerekli sütunlar yok (walk-forward + parametre taraması çıktısı gerekir).\n"
    has_param_cols = "holding_days" in df.columns and "stop_loss" in df.columns
    has_val_trades = "validation_total_trades" in df.columns

    clean = df.dropna(subset=["validation_excess_vs_spy", "validation_cumulative_return"])
    if clean.empty:
        return "En iyi parametre adayları: validation verisi boş.\n"
    if has_val_trades:
        clean = clean[clean["validation_total_trades"].fillna(0) >= VALIDATION_TRADES_FOR_PARAM_GRID]
    if clean.empty:
        return f"En iyi parametre adayları: validation_total_trades >= {VALIDATION_TRADES_FOR_PARAM_GRID} olan satır yok.\n"

    base_cols = ["experiment_name", "strategy_mode", "period", "validation_excess_vs_spy", "validation_cumulative_return"]
    if has_param_cols:
        base_cols = ["experiment_name", "strategy_mode", "holding_days", "stop_loss", "period",
                     "validation_total_trades", "validation_excess_vs_spy", "validation_cumulative_return"]
    if has_val_trades and "validation_total_trades" not in base_cols:
        base_cols.insert(-2, "validation_total_trades")
    if "max_drawdown" in clean.columns:
        base_cols.append("max_drawdown")
    cols = [c for c in base_cols if c in clean.columns]

    lines: list[str] = []
    lines.append("En iyi 10 (validation_excess_vs_spy'ye göre):")
    top_excess = clean.sort_values(by="validation_excess_vs_spy", ascending=False).head(10)
    lines.append(top_excess[cols].to_string(index=False) + "\n")
    lines.append("En iyi 10 (validation_cumulative_return'a göre):")
    top_cum = clean.sort_values(by="validation_cumulative_return", ascending=False).head(10)
    lines.append(top_cum[cols].to_string(index=False) + "\n")
    return "\n".join(lines) + "\n"


def _summarize_risky_strong_candidates(df: Optional[pd.DataFrame]) -> str:
    """
    Doğrulama getirisi iyi ama drawdown'ı büyük olan parametreleri listeler (daha riskli ama güçlü adaylar).
    """
    if df is None or df.empty:
        return "Daha riskli ama güçlü adaylar: uygun veri yok.\n"
    for col in ("validation_excess_vs_spy", "max_drawdown"):
        if col not in df.columns:
            return "Daha riskli ama güçlü adaylar: gerekli sütunlar yok.\n"
    has_param_cols = "holding_days" in df.columns and "stop_loss" in df.columns
    has_val_trades = "validation_total_trades" in df.columns

    clean = df.dropna(subset=["validation_excess_vs_spy", "max_drawdown"])
    clean = clean[clean["validation_excess_vs_spy"] > 0]
    clean = clean[clean["max_drawdown"] < -0.15]
    if has_val_trades:
        clean = clean[clean["validation_total_trades"].fillna(0) >= VALIDATION_TRADES_MIN_THRESHOLD]
    if clean.empty:
        return "Daha riskli ama güçlü adaylar: uygun satır bulunamadı (pozitif validation_excess_vs_spy ve belirgin drawdown).\n"

    base_cols = ["experiment_name", "strategy_mode", "period", "validation_excess_vs_spy", "validation_cumulative_return", "max_drawdown"]
    if has_param_cols:
        base_cols = ["experiment_name", "strategy_mode", "holding_days", "stop_loss", "period",
                     "validation_total_trades", "validation_excess_vs_spy", "validation_cumulative_return", "max_drawdown"]
    if has_val_trades and "validation_total_trades" not in base_cols:
        base_cols.insert(base_cols.index("validation_excess_vs_spy"), "validation_total_trades")
    cols = [c for c in base_cols if c in clean.columns]

    top = clean.sort_values(by="validation_excess_vs_spy", ascending=False).head(10)
    return "Daha riskli ama güçlü adaylar (yüksek doğrulama getirisi ancak büyük drawdown):\n" + top[cols].to_string(index=False) + "\n\n"


def _summarize_walk_forward_overfitting(df: Optional[pd.DataFrame]) -> str:
    """
    Walk-forward sonuçlarında keşif dönemi iyi ama doğrulama döneminde performans çöken
    stratejileri listeler (olası overfitting). Örneklem büyüklüğüne göre "güçlü kanıt" veya
    "düşük örneklem dikkat" olarak ayırır.
    """
    if df is None or df.empty:
        return "Walk-forward overfitting özeti: uygun veri yok.\n"
    for col in ("discovery_cumulative_return", "validation_cumulative_return",
                "discovery_excess_vs_spy", "validation_excess_vs_spy"):
        if col not in df.columns:
            return "Walk-forward overfitting özeti: discovery/validation sütunları yok (--walk-forward ile deney çalıştırın).\n"

    clean = df.dropna(subset=["discovery_excess_vs_spy", "validation_excess_vs_spy"])
    if clean.empty:
        return "Walk-forward overfitting özeti: discovery/validation verisi boş.\n"

    has_trade_counts = "validation_total_trades" in clean.columns and "discovery_total_trades" in clean.columns
    n_low = 0
    if has_trade_counts:
        low_val = clean["validation_total_trades"].fillna(0) < VALIDATION_TRADES_MIN_THRESHOLD
        n_low = int(low_val.sum())
        clean = clean.copy()
        clean["_low_sample"] = low_val

    # Keşifte iyi (SPY'ye göre pozitif fazla getiri), doğrulamada çöküş (çok daha düşük veya negatif)
    discovery_iyi = clean["discovery_excess_vs_spy"] > 0.02
    validation_cokus = clean["validation_excess_vs_spy"] < clean["discovery_excess_vs_spy"] - 0.10
    adaylar = clean[discovery_iyi & validation_cokus].copy()

    # Ortak split_date bilgisi varsa, özetin başında kısaca belirtelim.
    split_info = ""
    if "walk_forward_split_date" in df.columns:
        unique_dates = (
            df["walk_forward_split_date"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        if unique_dates:
            # Birden fazla deneyde aynı tarih beklenir, yine de ilk birkaçını gösterelim.
            shown = ", ".join(unique_dates[:3])
            if len(unique_dates) > 3:
                shown += ", ..."
            split_info = f"Ortak walk-forward bölme tarih(ler)i (discovery < tarih, validation ≥ tarih): {shown}\n\n"

    if adaylar.empty:
        msg = "Walk-forward: Keşif iyi ama doğrulama çöken deney bulunamadı.\n"
        if has_trade_counts and n_low > 0:
            msg += (
                f"\nUyarı: {n_low} deneyde doğrulama trade sayısı < {VALIDATION_TRADES_MIN_THRESHOLD}; "
                "sonuçlar zayıf örneklem nedeniyle güvenilir olmayabilir.\n"
            )
        return split_info + msg

    # Tabloda trade sayılarını da göster
    base_cols = ["experiment_name", "period", "strategy_mode",
                 "discovery_excess_vs_spy", "validation_excess_vs_spy",
                 "discovery_cumulative_return", "validation_cumulative_return"]
    if has_trade_counts:
        base_cols = ["experiment_name", "period", "strategy_mode",
                     "discovery_total_trades", "validation_total_trades",
                     "discovery_excess_vs_spy", "validation_excess_vs_spy",
                     "discovery_cumulative_return", "validation_cumulative_return"]
    cols = [c for c in base_cols if c in adaylar.columns]

    # Güçlü kanıt: doğrulama trade sayısı yeterli; değilse düşük örneklem dikkat
    if has_trade_counts:
        adaylar = adaylar.copy()
        adaylar["_low_sample"] = adaylar["validation_total_trades"].fillna(0) < VALIDATION_TRADES_MIN_THRESHOLD
        strong = adaylar[~adaylar["_low_sample"]]
        low_sample = adaylar[adaylar["_low_sample"]]
    else:
        strong = pd.DataFrame()
        low_sample = adaylar

    text_lines: list[str] = []

    if split_info:
        text_lines.append(split_info.strip() + "\n")

    if has_trade_counts and n_low > 0:
        text_lines.append(f"Uyarı: {n_low} deneyde doğrulama trade sayısı < {VALIDATION_TRADES_MIN_THRESHOLD}; bu deneylerde walk-forward sonuçları zayıf örneklem nedeniyle güvenilir olmayabilir.\n")

    if not strong.empty:
        text_lines.append("Keşif iyi / doğrulama çöken — daha güçlü overfitting işareti (doğrulama trade sayısı yeterli):")
        text_lines.append(strong[cols].sort_values(by="discovery_excess_vs_spy", ascending=False).to_string(index=False) + "\n")

    if not low_sample.empty:
        label = "Düşük örneklem dikkat (doğrulama trade sayısı düşük; overfitting yorumu zayıf):" if has_trade_counts else "Keşif iyi / doğrulama çöken (olası overfitting; trade sayısı bilgisi yok):"
        text_lines.append(label)
        text_lines.append(low_sample[cols].sort_values(by="discovery_excess_vs_spy", ascending=False).to_string(index=False) + "\n")

    return "\n".join(text_lines) + "\n"


def _summarize_category_trades(df: Optional[pd.DataFrame]) -> str:
    if df is None or df.empty or "average_return" not in df.columns:
        return "Kategori trade özeti: uygun veri bulunamadı.\n"

    text_lines: list[str] = []

    best = df.sort_values(by="average_return", ascending=False).head(5)
    worst = df.sort_values(by="average_return", ascending=True).head(5)

    text_lines.append("Ortalama getiriye göre en iyi kategoriler:")
    text_lines.append(
        best[
            ["category", "average_return", "total_trades", "win_rate"]
        ].to_string(index=False)
        + "\n"
    )

    text_lines.append("Ortalama getiriye göre en zayıf kategoriler:")
    text_lines.append(
        worst[
            ["category", "average_return", "total_trades", "win_rate"]
        ].to_string(index=False)
        + "\n"
    )

    return "\n".join(text_lines) + "\n"


def _summarize_exit_reasons(trade_log: Optional[pd.DataFrame], portfolio_trade_log: Optional[pd.DataFrame]) -> str:
    text_lines: list[str] = []

    def summarize(name: str, df: Optional[pd.DataFrame]) -> None:
        if df is None or df.empty or "exit_reason" not in df.columns:
            text_lines.append(f"{name} için exit_reason bilgisi yok veya dosya bulunamadı.\n")
            return
        counts = df["exit_reason"].value_counts()
        text_lines.append(f"{name} için exit_reason dağılımı:")
        text_lines.append(counts.to_string() + "\n")

    summarize("Tek-pozisyon backtest", trade_log)
    summarize("Portföy backtest", portfolio_trade_log)

    return "\n".join(text_lines) + "\n"


def _summarize_portfolio_validation(df: Optional[pd.DataFrame]) -> str:
    if df is None or df.empty:
        return "Portföy doğrulama: uygun veri bulunamadı.\n"

    row = df.iloc[0]
    skipped = row.get("skipped_trades_due_to_full_capacity", 0)
    overlap = row.get("slot_overlap_violations", 0)
    total_accepted = row.get("total_accepted_trades", 0)

    text_lines = [
        "Portföy doğrulama özeti:",
        f"- Toplam kabul edilen trade: {total_accepted}",
        f"- Kapasite nedeniyle atlanan trade sayısı: {skipped}",
        f"- Slot overlap ihlali sayısı: {overlap}",
    ]

    if overlap == 0:
        text_lines.append("- Slot overlap kontrolü: UYGUN (ihlal yok)")
    else:
        text_lines.append("- Slot overlap kontrolü: DIKKAT (ihlal tespit edildi)")

    return "\n".join(text_lines) + "\n"


def generate_analysis_report() -> None:
    """
    Mevcut CSV çıktılarından basit bir analiz raporu üretir ve terminale özet yazar.
    """
    setup_logging()

    outputs_dir = Path("outputs")
    experiments_dir = outputs_dir / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    report_path = outputs_dir / "reports" / "analysis" / "analysis_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    experiments_df = _safe_read_csv(experiments_dir / "experiments_summary.csv")
    category_summary_df = _safe_read_csv(experiments_dir / "category_summary.csv")
    category_trade_summary_df = _safe_read_csv(experiments_dir / "category_trade_summary.csv")
    signal_contribution_df = _safe_read_csv(experiments_dir / "signal_contribution.csv")
    trade_log_df = _safe_read_csv(experiments_dir / "trade_log.csv")
    portfolio_trade_log_df = _safe_read_csv(experiments_dir / "portfolio_trade_log.csv")
    portfolio_validation_df = _safe_read_csv(experiments_dir / "portfolio_validation.csv")

    sections: list[str] = []

    sections.append("# Analiz Özeti\n")

    # Deneyler
    sections.append("## Deneyler (experiments_summary.csv)\n")
    sections.append(_summarize_experiments(experiments_df))

    # Strateji modları (experiments_summary'de strategy_mode varsa)
    sections.append("## Strateji modlarına göre performans (experiments_summary.csv)\n")
    sections.append(_summarize_strategy_modes(experiments_df))

    # Walk-forward: keşif iyi doğrulama çöken deneyler (olası overfitting)
    sections.append("## Walk-forward: olası overfitting (experiments_summary.csv)\n")
    sections.append(_summarize_walk_forward_overfitting(experiments_df))

    # En iyi parametre adayları (walk-forward validation)
    sections.append("## En iyi parametre adayları (walk-forward validation)\n")
    sections.append(_summarize_best_parameter_candidates(experiments_df))

    # Daha riskli ama güçlü adaylar
    sections.append("## Daha riskli ama güçlü adaylar\n")
    sections.append(_summarize_risky_strong_candidates(experiments_df))

    # Kategori trade özeti
    sections.append("## Kategori bazlı trade performansı (category_trade_summary.csv)\n")
    sections.append(_summarize_category_trades(category_trade_summary_df))

    # Sinyal katkı özeti (varsa ham tabloyu ekleyelim)
    sections.append("## Sinyal katkı özeti (signal_contribution.csv)\n")
    if signal_contribution_df is not None and not signal_contribution_df.empty:
        sections.append(signal_contribution_df.to_string(index=False) + "\n")
    else:
        sections.append("Uygun veri bulunamadı.\n")

    # Exit reason dağılımları
    sections.append("## Çıkış sebepleri (exit_reason dağılımı)\n")
    sections.append(_summarize_exit_reasons(trade_log_df, portfolio_trade_log_df))

    # Portföy doğrulama
    sections.append("## Portföy doğrulama (portfolio_validation.csv)\n")
    sections.append(_summarize_portfolio_validation(portfolio_validation_df))

    report_content = "\n".join(sections)

    report_path.write_text(report_content, encoding="utf-8")
    logger.info("Analiz raporu oluşturuldu: %s", report_path)

    # Terminale de kısa bir özet yazalım.
    print(report_content)


def main() -> None:
    generate_analysis_report()


if __name__ == "__main__":
    main()

