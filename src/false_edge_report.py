# -*- coding: utf-8 -*-
"""
False Edge test çıktılarını okuyup Markdown raporu üretir (V2).
Hem detay CSV (section sütunlu) hem özet CSV (tek satır) formatını destekler.
"""

from __future__ import annotations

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


def _is_detail_format(df: pd.DataFrame) -> bool:
    return "section" in df.columns and df["section"].notna().any()


def _get_detail(df: pd.DataFrame, section: str, key: str, default: object = None) -> object:
    sub = df.loc[df["section"] == section]
    if sub.empty:
        return default
    val = sub.iloc[0].get(key)
    return default if (val is None or (isinstance(val, float) and pd.isna(val))) else val


def _get_summary(df: pd.DataFrame, key: str, default: object = None) -> object:
    if df.empty:
        return default
    val = df.iloc[0].get(key)
    return default if (val is None or (isinstance(val, float) and pd.isna(val))) else val


def generate_report(df: pd.DataFrame) -> str:
    """DataFrame (detay veya özet CSV) için Markdown rapor metni üretir."""
    lines: list[str] = []
    is_detail = _is_detail_format(df)

    def g(section: str, key: str, default: object = None) -> object:
        if is_detail:
            return _get_detail(df, section, key, default)
        # Özet format: ilk satırdan doğrudan sütun adıyla al
        if section == "baseline":
            key_map = {
                "strategy_mode": "strategy_mode", "exit_mode": "exit_mode",
                "holding_days": "holding_days", "stop_loss": "stop_loss",
                "period": "period", "ticker_file": "ticker_file",
                "total_trades": "baseline_total_trades", "win_rate": "baseline_win_rate",
                "mean_return": "baseline_mean_return",
                "cumulative_return": "baseline_cumulative_return", "max_drawdown": "baseline_max_drawdown",
                "edge_confidence_label": "edge_confidence_label", "edge_confidence_score": "edge_confidence_score",
            }
            c = key_map.get(key, key)
            return _get_summary(df, c, default)
        if section == "random_entry":
            return _get_summary(df, "random_entry_mean_return" if key == "mean_return" else key, default)
        if section == "time_shuffle":
            return _get_summary(df, "time_shuffle_mean_return" if key == "mean_return" else key, default)
        if section == "cross_sectional_reassignment":
            return _get_summary(df, "cross_sectional_mean_return" if key == "mean_return" else key, default)
        if section == "monte_carlo_trade_order":
            return _get_summary(df, {"median_equity": "monte_carlo_median_final_equity", "p5_equity": "monte_carlo_p05_final_equity", "p95_equity": "monte_carlo_p95_final_equity", "median_max_drawdown": "monte_carlo_median_max_drawdown"}.get(key, key), default)
        if section == "bootstrap":
            return _get_summary(df, {"median_return": "bootstrap_median_return", "p5_return": "bootstrap_p05_return", "median_max_drawdown": "bootstrap_median_max_drawdown"}.get(key, key), default)
        if section == "block_bootstrap":
            return _get_summary(df, {"median_return": "block_bootstrap_median_return", "p5_return": "block_bootstrap_p05_return", "median_max_drawdown": "block_bootstrap_median_max_drawdown"}.get(key, key), default)
        return _get_summary(df, key, default)

    lines.append("# False Edge Analiz Raporu (V2)")
    lines.append("")
    lines.append("Bu rapor, strateji getirisinin gerçek sinyal yapısından mı yoksa rastgele/bozulmuş koşullardan mı geldiğini **sağlamlık testi** ile değerlendirir. Kesin kanıt sunmaz; falsification amaçlıdır.")
    lines.append("")

    # --- Strateji özeti ---
    lines.append("## 1. Strateji özeti")
    lines.append("")
    lines.append("| Parametre | Değer |")
    lines.append("|-----------|-------|")
    lines.append(f"| Strateji modu | {g('baseline', 'strategy_mode', '')} |")
    lines.append(f"| Çıkış modu | {g('baseline', 'exit_mode', '')} |")
    lines.append(f"| Tutma süresi (gün) | {g('baseline', 'holding_days', '')} |")
    lines.append(f"| Stop loss | {_fmt_pct(_safe_float(g('baseline', 'stop_loss')))} |")
    lines.append(f"| Periyot | {g('baseline', 'period', '')} |")
    lines.append(f"| Ticker dosyası | {g('baseline', 'ticker_file', '')} |")
    lines.append("")

    lines.append("### Baseline (gerçek strateji) sonuçları")
    lines.append("")
    total_trades = int(_safe_float(g("baseline", "total_trades")))
    lines.append(f"- **Toplam işlem:** {total_trades}")
    lines.append(f"- **Kazanma oranı:** {_fmt_pct(_safe_float(g('baseline', 'win_rate')))}")
    lines.append(f"- **Ortalama getiri (işlem başı):** {_fmt_pct(_safe_float(g('baseline', 'mean_return')))}")
    lines.append(f"- **Birikimli getiri:** {_fmt_pct(_safe_float(g('baseline', 'cumulative_return')))}")
    lines.append(f"- **Maksimum drawdown:** {_fmt_pct(_safe_float(g('baseline', 'max_drawdown')))}")
    lines.append("")
    baseline_mean = _safe_float(g("baseline", "mean_return"))

    # --- Test 1: Random entry ---
    lines.append("## 2. Rastgele giriş (Random Entry)")
    lines.append("")
    lines.append("*Ne test eder:* Giriş sinyali kaldırılıp yerine rastgele giriş günleri konur; çıkış kuralları aynı kalır. Performans büyük ölçüde çıkıştan mı geliyor?")
    lines.append("")
    r1_mean = _safe_float(g("random_entry", "mean_return"))
    if is_detail or "random_entry_mean_return" in df.columns or "mean_return" in df.columns:
        lines.append(f"- **Ortalama getiri (run ort.):** {_fmt_pct(r1_mean)}")
        if is_detail:
            lines.append(f"- Medyan getiri: **{_fmt_pct(_safe_float(g('random_entry', 'median_return')))}**")
            lines.append(f"- Std: **{_fmt_pct(_safe_float(g('random_entry', 'std_return')))}**")
            lines.append(f"- En iyi / en kötü run: **{_fmt_pct(_safe_float(g('random_entry', 'best_run')))}** / **{_fmt_pct(_safe_float(g('random_entry', 'worst_run')))}**")
        lines.append("")
        if baseline_mean - r1_mean > 0.015:
            lines.append("**Yorum:** Performans rastgele girişten belirgin şekilde daha iyi → giriş sinyalinde **edge** olabilir.")
        elif baseline_mean - r1_mean > 0.005:
            lines.append("**Yorum:** Performans rastgele girişten bir miktar daha iyi → **zayıf sinyal**.")
        else:
            lines.append("**Yorum:** Performans rastgele girişe yakın → edge büyük ölçüde **girişte değil**; çıkış kuralları baskın olabilir.")
        lines.append("")
    else:
        lines.append("Bu test için sonuç yok.")
        lines.append("")

    # --- Test 2a: Time shuffle ---
    lines.append("## 3. Zaman karıştırma (Time Shuffle)")
    lines.append("")
    lines.append("*Ne test eder:* Ticker sabit; her hisse için sinyal sayısı aynı, sadece giriş tarihleri o hissenin geçerli günleri içinde rastgele atanır. **Zamanlama** önemli mi?")
    lines.append("")
    t_mean = _safe_float(g("time_shuffle", "mean_return"))
    if is_detail or "time_shuffle_mean_return" in df.columns:
        lines.append(f"- **Ortalama getiri:** {_fmt_pct(t_mean)}")
        lines.append("")
        if baseline_mean - t_mean > 0.015:
            lines.append("**Yorum:** Zaman karışınca performans düşüyor → **zamanlama edge’i** anlamlı görünüyor.")
        elif baseline_mean - t_mean > 0.005:
            lines.append("**Yorum:** Zamanlama bir miktar önemli.")
        else:
            lines.append("**Yorum:** Zaman karışınca performans benzer → zamanlama **kritik değil**.")
        lines.append("")
    else:
        lines.append("Bu test için sonuç yok.")
        lines.append("")

    # --- Test 2b: Cross-sectional ---
    lines.append("## 4. Kesit yeniden atama (Cross-Sectional Reassignment)")
    lines.append("")
    lines.append("*Ne test eder:* Gerçek giriş tarihleri havuzu korunur; (ticker, tarih) eşlemesi evren genelinde rastgele yeniden atanır. **Ticker seçimi** önemli mi?")
    lines.append("")
    c_mean = _safe_float(g("cross_sectional_reassignment", "mean_return"))
    if is_detail or "cross_sectional_mean_return" in df.columns:
        lines.append(f"- **Ortalama getiri:** {_fmt_pct(c_mean)}")
        lines.append("")
        if baseline_mean - c_mean > 0.015:
            lines.append("**Yorum:** Ticker–tarih eşlemesi bozulunca performans düşüyor → **ticker seçimi edge’i** anlamlı.")
        elif baseline_mean - c_mean > 0.005:
            lines.append("**Yorum:** Ticker ataması bir miktar önemli.")
        else:
            lines.append("**Yorum:** Ticker ataması bozulunca performans benzer → ticker seçimi **kritik değil**.")
        lines.append("")
    else:
        lines.append("Bu test için sonuç yok.")
        lines.append("")

    # --- Monte Carlo ---
    lines.append("## 5. Monte Carlo işlem sırası (Trade Order)")
    lines.append("")
    lines.append("*Ne test eder:* Gerçek işlem getirilerinin sırası rastgele permüte edilir; özsermaye eğrisi ve drawdown her run’da yeniden hesaplanır. Getiri **şanslı sıraya** mı bağımlı?")
    lines.append("")
    mc_p5 = _safe_float(g("monte_carlo_trade_order", "p5_equity"))
    mc_md = _safe_float(g("monte_carlo_trade_order", "median_max_drawdown"))
    if is_detail or "monte_carlo_median_final_equity" in df.columns:
        lines.append(f"- **Medyan / 5. / 95. yüzdelik özsermaye:** {_safe_float(g('monte_carlo_trade_order', 'median_equity')):.3f} / {mc_p5:.3f} / {_safe_float(g('monte_carlo_trade_order', 'p95_equity')):.3f}")
        lines.append(f"- **Medyan max drawdown:** {_fmt_pct(mc_md)}")
        lines.append("")
        if mc_p5 < 0.8 or mc_md < -0.15:
            lines.append("**Yorum:** Özsermaye eğrisi **sıraya çok bağımlı**; downside ciddi.")
        elif mc_md < -0.08:
            lines.append("**Yorum:** Drawdown dağılımı zayıf; strateji **kırılgan** olabilir.")
        else:
            lines.append("**Yorum:** Sıra değişse bile dağılım makul.")
        lines.append("")
    else:
        lines.append("Bu test için sonuç yok.")
        lines.append("")

    # --- Bootstrap ---
    lines.append("## 6. Bootstrap (yerine koyarak örnekleme)")
    lines.append("")
    lines.append("*Ne test eder:* Gerçek işlem getirilerinden yerine koyarak örnekleme; her run’da birikimli getiri ve max drawdown. Sonuç **belirli örneğe** ne kadar bağımlı?")
    lines.append("")
    boot_p5 = _safe_float(g("bootstrap", "p5_return"))
    boot_md = _safe_float(g("bootstrap", "median_max_drawdown"))
    if is_detail or "bootstrap_median_return" in df.columns:
        lines.append(f"- **Medyan birikimli getiri:** {_fmt_pct(_safe_float(g('bootstrap', 'median_return')))}")
        lines.append(f"- **5. yüzdelik getiri:** {_fmt_pct(boot_p5)}")
        lines.append(f"- **Medyan max drawdown:** {_fmt_pct(boot_md)}")
        lines.append("")
        if boot_p5 < -0.2 or boot_md < -0.15:
            lines.append("**Yorum:** Bootstrap **downside ağır**; örnekleme riski yüksek.")
        else:
            lines.append("**Yorum:** Bootstrap dağılımı kabul edilebilir.")
        lines.append("")
    else:
        lines.append("Bu test için sonuç yok.")
        lines.append("")

    # --- Block bootstrap ---
    lines.append("## 7. Block bootstrap")
    lines.append("")
    lines.append("*Ne test eder:* İşlem getirileri ardışık bloklar halinde örneklenir; yerel seri yapısı kısmen korunur. **Seri kümelenmesine** kırılgan mı?")
    lines.append("")
    bb_p5 = _safe_float(g("block_bootstrap", "p5_return"))
    bb_md = _safe_float(g("block_bootstrap", "median_max_drawdown"))
    if is_detail or "block_bootstrap_median_return" in df.columns:
        lines.append(f"- **Medyan birikimli getiri:** {_fmt_pct(_safe_float(g('block_bootstrap', 'median_return')))}")
        lines.append(f"- **5. yüzdelik getiri:** {_fmt_pct(bb_p5)}")
        lines.append(f"- **Medyan max drawdown:** {_fmt_pct(bb_md)}")
        lines.append("")
        if bb_md < -0.15 and boot_md > bb_md + 0.05:
            lines.append("**Yorum:** Block bootstrap normal bootstrap’tan çok kötü → **seri yapısına kırılgan**.")
        else:
            lines.append("**Yorum:** Block bootstrap ile tutarlı.")
        lines.append("")
    else:
        lines.append("Bu test için sonuç yok.")
        lines.append("")

    # --- Edge confidence verdict ---
    lines.append("## 8. Edge güven değerlendirmesi")
    lines.append("")
    label = g("baseline", "edge_confidence_label")
    score = _safe_float(g("baseline", "edge_confidence_score"))
    if label is not None or score > 0:
        lines.append(f"- **Skor (0–100):** {score:.1f}")
        lines.append(f"- **Etiket:** `{label or '—'}`")
        lines.append("")
        label_str = str(label).strip().lower() if label else ""
        if "strong" in label_str:
            lines.append("**Genel değerlendirme:** Baseline kontrollere göre belirgin üstün; downside kabul edilebilir. Edge **güçlü aday** olarak işaretlenebilir (kesinlik iddia edilmez).")
        elif "promising" in label_str or "fragile" in label_str:
            lines.append("**Genel değerlendirme:** Baseline daha iyi ancak drawdown / yüzdelikler zayıf. **Umut verici ama kırılgan**.")
        elif "weak" in label_str:
            lines.append("**Genel değerlendirme:** Baseline sadece mütevazı şekilde kontrollerden iyi. **Zayıf sinyal**.")
        else:
            lines.append("**Genel değerlendirme:** Baseline rastgele/karıştırılmış sonuçlara yakın. **Muhtemelen spurious**; edge kanıtı zayıf.")
        lines.append("")
    else:
        lines.append("Edge güven skoru/etiketi yok (eski CSV formatı).")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("*Rapor, false_edge_analysis V2 çıktısından üretilmiştir. Testler kesin kanıt sunmaz; sağlamlık ve falsification amaçlıdır.*")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="False Edge test CSV'sinden Markdown rapor üretir (detay veya özet format)."
    )
    parser.add_argument("--input", type=str, required=True,
                        help="False edge detay veya özet CSV")
    parser.add_argument("--output", type=str, required=True,
                        help="Markdown rapor çıktı yolu")
    parser.add_argument("-v", "--verbose", action="store_true", help="Detaylı log")
    args = parser.parse_args()

    setup_logging()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    path = Path(args.input)
    if not path.exists():
        raise FileNotFoundError(f"Girdi dosyası bulunamadı: {path}")

    df = pd.read_csv(path)
    report = generate_report(df)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"Rapor yazıldı: {out_path}")


if __name__ == "__main__":
    main()
