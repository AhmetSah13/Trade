from __future__ import annotations

# -*- coding: utf-8 -*-
"""
Signal Decay Analysis raporu — detay + özet CSV'den Markdown üretir.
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


def generate_report(detail_df: pd.DataFrame, summary_df: pd.DataFrame) -> str:
    lines: list[str] = []
    if detail_df.empty:
        return "# Signal Decay Analiz Raporu\n\nVeri yok."

    summary = summary_df.iloc[0] if not summary_df.empty else None

    def sv(key: str, default: object = None) -> object:
        if summary is None:
            return default
        val = summary.get(key)
        return default if (val is None or (isinstance(val, float) and pd.isna(val))) else val

    base = detail_df[detail_df.get("bucket_label", "") == ""]

    lines.append("# Signal Decay Analiz Raporu")
    lines.append("")
    lines.append("Bu rapor, gerçek giriş sinyallerinin farklı forward horizon'lardaki performans profilini özetler. Çıkış mantığı kullanılmaz; sadece giriş kapanışına göre ileri kapanışlar incelenir.")
    lines.append("")

    # 1. Strateji özeti
    lines.append("## 1. Strateji özeti")
    lines.append("")
    lines.append("| Parametre | Değer |")
    lines.append("|-----------|-------|")
    lines.append(f"| Strateji modu | {sv('strategy_name', '')} |")
    lines.append(f"| Ticker dosyası | {sv('ticker_file', '')} |")
    lines.append(f"| Periyot | {sv('period', '')} |")
    lines.append(f"| Tutma günü (mevcut) | {sv('current_holding_days', '')} |")
    lines.append(f"| Toplam sinyal sayısı | {int(_safe_float(sv('signal_count', 0)))} |")
    lines.append("")

    # 2. Signal decay tablosu
    lines.append("## 2. Horizon bazında signal decay tablosu")
    lines.append("")
    lines.append("| Horizon (gün) | Örnek sayısı | Ortalama | Medyan | Std | Win rate | P25 | P75 | Sharpe-benzeri | Downside frekansı |")
    lines.append("|---------------|-------------:|---------:|-------:|----:|---------:|----:|----:|---------------:|-------------------:|")
    for _, r in base.sort_values("horizon_days").iterrows():
        h = int(r["horizon_days"])
        n = int(r["sample_count"])
        mean = _fmt_pct(_safe_float(r["mean_forward_return"]))
        med = _fmt_pct(_safe_float(r["median_forward_return"]))
        std = _fmt_pct(_safe_float(r["std_forward_return"]))
        win = _fmt_pct(_safe_float(r["win_rate"]))
        p25 = _fmt_pct(_safe_float(r["p25_forward_return"]))
        p75 = _fmt_pct(_safe_float(r["p75_forward_return"]))
        sharpe_like = f"{_safe_float(r['sharpe_like']):.2f}"
        down = _fmt_pct(_safe_float(r["downside_freq"]))
        lines.append(f"| {h} | {n} | {mean} | {med} | {std} | {win} | {p25} | {p75} | {sharpe_like} | {down} |")
    lines.append("")

    # 3. Peak horizon analizi
    lines.append("## 3. Peak horizon analizi")
    lines.append("")
    peak_mean_h = int(_safe_float(sv("peak_mean_horizon", 0)))
    peak_mean_ret = _fmt_pct(_safe_float(sv("peak_mean_return", 0.0)))
    peak_med_h = int(_safe_float(sv("peak_median_horizon", 0)))
    peak_med_ret = _fmt_pct(_safe_float(sv("peak_median_return", 0.0)))
    lines.append(f"- **Peak mean horizon:** {peak_mean_h} gün — ortalama forward getiri: **{peak_mean_ret}**")
    lines.append(f"- **Peak median horizon:** {peak_med_h} gün — medyan forward getiri: **{peak_med_ret}**")
    lines.append("")

    # 4. Mevcut tutma süresi vs peak
    lines.append("## 4. Mevcut holding vs peak karşılaştırması")
    lines.append("")
    curr_h = int(_safe_float(sv("current_holding_days", 0)))
    curr_mean = _fmt_pct(_safe_float(sv("current_holding_mean_return", 0.0)))
    curr_med = _fmt_pct(_safe_float(sv("current_holding_median_return", 0.0)))
    diff_mean = _fmt_pct(_safe_float(sv("difference_current_vs_peak_mean", 0.0)))
    diff_med = _fmt_pct(_safe_float(sv("difference_current_vs_peak_median", 0.0)))
    lines.append(f"- **Mevcut holding horizon:** {curr_h} gün → ortalama: {curr_mean}, medyan: {curr_med}")
    lines.append(f"- **Mevcut − peak mean farkı:** {diff_mean}")
    lines.append(f"- **Mevcut − peak median farkı:** {diff_med}")
    lines.append("")
    if _safe_float(sv("difference_current_vs_peak_mean", 0.0)) > -0.005:
        lines.append("**Yorum:** Mevcut holding süresi peak'e oldukça yakın; çıkış zamanlaması makul görünüyor.")
    else:
        lines.append("**Yorum:** Mevcut holding süresi peak'ten sonra; sinyal gücü azaldıktan sonra pozisyonda kalınıyor olabilir.")
    lines.append("")

    # 5. Half-life tahmini
    lines.append("## 5. Half-life (yarı ömür) tahmini")
    lines.append("")
    hl = sv("half_life_estimate", "")
    if hl != "" and not pd.isna(hl):
        lines.append(f"- Tahmini half-life: **{int(hl)} gün** (ortalama getiri, peak'in yaklaşık yarısına bu horizon civarında düşüyor).")
    else:
        lines.append("- Half-life net tespit edilemedi; eğri ya çok düz ya da gürültülü.")
    lines.append("")

    # 6. Decay shape yorumu
    lines.append("## 6. Decay shape yorumu")
    lines.append("")
    label = str(sv("decay_shape_label", "noisy_flat"))
    lines.append(f"- Sınıflandırma etiketi: `{label}`")
    lines.append("")
    if label == "front_loaded":
        lines.append("**Yorum:** Sinyal front-loaded; erken günlerde zirve yapıyor ve hızlıca zayıflıyor. Kısa holding daha uygun olabilir.")
    elif label == "gradual_decay":
        lines.append("**Yorum:** Sinyal kademeli olarak zayıflıyor; orta horizonlarda da anlamlı getiri sunuyor.")
    elif label == "persistent":
        lines.append("**Yorum:** Sinyal görece kalıcı; birçok horizon boyunca pozitif ve benzer büyüklükte getiri üretiyor.")
    elif label == "reversal_prone":
        lines.append("**Yorum:** Uzun horizonlarda getiriler negatife dönüyor; sinyalin tersine dönme eğilimi olabilir.")
    else:
        lines.append("**Yorum:** Eğri gürültülü veya düz; net bir decay şekli tespit etmek zor.")
    lines.append("")

    # 7. Opsiyonel grouped analiz (bucket'lara göre)
    if "bucket_label" in detail_df.columns:
        buckets = detail_df[detail_df["bucket_label"] != ""]
        if not buckets.empty:
            lines.append("## 7. Skor bucket'larına göre decay (opsiyonel görünüm)")
            lines.append("")
            for bucket in ["low", "medium", "high"]:
                sub = buckets[buckets["bucket_label"] == bucket]
                if sub.empty:
                    continue
                lines.append(f"### Bucket: {bucket}")
                lines.append("")
                lines.append("| Horizon | Örnek | Ortalama | Medyan |")
                lines.append("|---------|------:|---------:|-------:|")
                for _, r in sub.sort_values("horizon_days").iterrows():
                    h = int(r["horizon_days"])
                    n = int(r["sample_count"])
                    mean = _fmt_pct(_safe_float(r["mean_forward_return"]))
                    med = _fmt_pct(_safe_float(r["median_forward_return"]))
                    lines.append(f"| {h} | {n} | {mean} | {med} |")
                lines.append("")

    # 8. Pratik çıkarım
    lines.append("## 8. Pratik çıkarım (özet)")
    lines.append("")
    lines.append("- Signal decay analizi **tanımsaldır**; tek başına kanıt niteliği taşımaz.")
    lines.append("- Ortalama yüksek, medyan zayıfsa sonuçlar outlier'lara duyarlı olabilir; medyana ve p25–p75 aralığına özellikle bakılmalıdır.")
    lines.append("- Peak horizon, olası optimal çıkış süresi için güçlü bir ipucu verir ancak tek kriter olamaz; exit stratejisi, portföy kısıtları ve false-edge testleri ile birlikte değerlendirilmelidir.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*Rapor, `signal_decay_analysis` çıktılarından üretilmiştir.*")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Signal decay detay + özet CSV'den Markdown rapor üretir."
    )
    parser.add_argument("--input", type=str, required=True, help="Detay CSV (horizon bazlı).")
    parser.add_argument(
        "--summary-input",
        type=str,
        required=True,
        help="Özet CSV (tek satır).",
    )
    parser.add_argument("--output", type=str, required=True, help="Markdown rapor yolu.")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    detail_path = Path(args.input)
    summary_path = Path(args.summary_input)
    if not detail_path.exists():
        raise FileNotFoundError(f"Detay CSV bulunamadı: {detail_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"Özet CSV bulunamadı: {summary_path}")

    detail_df = pd.read_csv(detail_path)
    summary_df = pd.read_csv(summary_path)
    report = generate_report(detail_df, summary_df)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"Rapor yazıldı: {out_path}")


if __name__ == "__main__":
    main()

