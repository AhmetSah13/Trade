# -*- coding: utf-8 -*-
"""
Edge Decomposition sonuç CSV'sinden Markdown raporu üretir.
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


def generate_report(df: pd.DataFrame) -> str:
    """Edge decomposition CSV (tek veya çok satır) için Markdown rapor metni."""
    lines: list[str] = []
    if df.empty:
        return "# Edge Decomposition Raporu\n\nVeri yok."

    row = df.iloc[0]

    def v(key: str, default: object = None) -> object:
        if key not in df.columns:
            return default
        val = row.get(key)
        return default if (val is None or (isinstance(val, float) and pd.isna(val))) else val

    lines.append("# Edge Decomposition Raporu")
    lines.append("")
    lines.append("Bu rapor, strateji getirisinin **hangi katmanlardan** (giriş, çıkış, portföy, evren, rejim) geldiğini ayrıştırır. Kesin nedensellik iddia etmez; tanı amaçlıdır.")
    lines.append("")

    # 1. Strategy baseline summary
    lines.append("## 1. Strateji baseline özeti")
    lines.append("")
    lines.append("| Parametre | Değer |")
    lines.append("|-----------|-------|")
    lines.append(f"| Strateji adı | {v('strategy_name', '')} |")
    lines.append(f"| Strateji modu | {v('strategy_mode', '')} |")
    lines.append(f"| Çıkış modu | {v('exit_mode', '')} |")
    lines.append(f"| Ticker dosyası | {v('ticker_file', '')} |")
    lines.append(f"| Periyot | {v('period', '')} |")
    lines.append(f"| Tutma günü | {v('holding_days', '')} |")
    lines.append(f"| Stop loss | {_fmt_pct(_safe_float(v('stop_loss')))} |")
    lines.append("")
    lines.append("| Metrik | Değer |")
    lines.append("|--------|-------|")
    lines.append(f"| Birikimli getiri | **{_fmt_pct(_safe_float(v('baseline_return')))}** |")
    lines.append(f"| Benchmark (SPY) getirisi | {_fmt_pct(_safe_float(v('benchmark_return')))} |")
    lines.append(f"| Fazla getiri (baseline − benchmark) | {_fmt_pct(_safe_float(v('baseline_excess_vs_benchmark')))} |")
    lines.append(f"| Maksimum drawdown | {_fmt_pct(_safe_float(v('baseline_drawdown')))} |")
    lines.append(f"| İşlem sayısı | {int(_safe_float(v('baseline_trade_count')))} |")
    lines.append(f"| Kazanma oranı | {_fmt_pct(_safe_float(v('baseline_win_rate')))} |")
    lines.append("")

    # 2. Entry contribution
    lines.append("## 2. Giriş katkısı (Entry contribution)")
    lines.append("")
    entry_contrib = _safe_float(v("entry_contribution"))
    random_ret = _safe_float(v("random_entry_return"))
    lines.append("| Kontrol | Açıklama |")
    lines.append("|---------|----------|")
    lines.append("| Rastgele giriş | Giriş sinyali kaldırılıp rastgele günlerden giriş; çıkış aynı. |")
    lines.append("")
    lines.append(f"- **Rastgele giriş (medyan birikimli getiri):** {_fmt_pct(random_ret)}")
    lines.append(f"- **Marjinal katkı (baseline − rastgele giriş):** **{_fmt_pct(entry_contrib)}**")
    lines.append("")
    if entry_contrib > 0.05:
        lines.append("**Yorum:** Strateji edge’inin büyük kısmı **giriş zamanlamasından** geliyor gibi görünüyor.")
    elif entry_contrib > 0.01:
        lines.append("**Yorum:** Giriş sinyali **ölçülebilir katkı** sağlıyor.")
    elif entry_contrib > 0:
        lines.append("**Yorum:** Giriş katkısı **mütevazı**.")
    else:
        lines.append("**Yorum:** Rastgele giriş baseline’a yakın veya daha iyi; giriş sinyalinde **belirgin edge yok**.")
    lines.append("")

    # 3. Exit contribution
    lines.append("## 3. Çıkış katkısı (Exit contribution)")
    lines.append("")
    exit_contrib = _safe_float(v("exit_contribution"))
    best_exit = _safe_float(v("best_exit_return"))
    lines.append(f"- **Baseline çıkış getirisi:** {_fmt_pct(_safe_float(v('baseline_return')))}")
    lines.append(f"- **En iyi alternatif çıkış getirisi:** {_fmt_pct(best_exit)}")
    lines.append(f"- **Marjinal katkı (en iyi çıkış − baseline çıkış):** **{_fmt_pct(exit_contrib)}**")
    lines.append("")
    if exit_contrib > 0.02:
        lines.append("**Yorum:** Farklı bir çıkış kuralı **ek getiri** sağlayabilir; mevcut çıkış iyileştirilebilir.")
    elif exit_contrib > 0:
        lines.append("**Yorum:** Çıkış mantığı **küçük ek katkı** sağlıyor veya alternatifler benzer.")
    else:
        lines.append("**Yorum:** Mevcut çıkış zaten en iyilere yakın; çıkış katkısı **sınırlı**.")
    lines.append("")

    # 4. Portfolio contribution
    lines.append("## 4. Portföy yapısı katkısı (Portfolio contribution)")
    lines.append("")
    port_contrib = _safe_float(v("portfolio_contribution"))
    single_ret = _safe_float(v("single_position_return"))
    pf3_ret = _safe_float(v("max_positions_3_return"))
    lines.append("| Yapı | Açıklama |")
    lines.append("|------|----------|")
    lines.append("| Tek pozisyon | Aynı anda tek işlem (basit backtest). |")
    lines.append("| max_positions=3 | Aynı anda en fazla 3 pozisyon, eşit ağırlık. |")
    lines.append("")
    lines.append(f"- **Tek pozisyon getirisi:** {_fmt_pct(single_ret)}")
    lines.append(f"- **max_positions=3 getirisi:** {_fmt_pct(pf3_ret)}")
    lines.append(f"- **Marjinal katkı (portföy − tek pozisyon):** **{_fmt_pct(port_contrib)}**")
    lines.append("")
    if port_contrib > 0.02:
        lines.append("**Yorum:** Portföy kısıtları ve çeşitlendirme **ek değer** katıyor.")
    elif port_contrib > 0:
        lines.append("**Yorum:** Portföy yapısı **hafif olumlu** katkı sağlıyor.")
    else:
        lines.append("**Yorum:** Portföy kısıtları getiriyi **düşürüyor** veya etkisiz; tek pozisyon daha iyi sonuç vermiş olabilir.")
    lines.append("")

    # 5. Universe portability
    lines.append("## 5. Evren taşınabilirliği (Universe contribution)")
    lines.append("")
    univ_contrib = _safe_float(v("universe_contribution"))
    lines.append(f"- **Marjinal katkı (birincil evren − geniş piyasa):** **{_fmt_pct(univ_contrib)}**")
    lines.append("")
    if univ_contrib > 0.03:
        lines.append("**Yorum:** Edge büyük ölçüde **seçilen evrene** (örn. yarı iletkenler) bağımlı; evren seçimi önemli.")
    elif univ_contrib > 0.01:
        lines.append("**Yorum:** Evren seçimi **ölçülebilir katkı** yapıyor.")
    else:
        lines.append("**Yorum:** Edge seçilen evrene **güçlü bağımlı** görünmüyor veya geniş piyasa da benzer getiri veriyor.")
    lines.append("")

    # 6. Regime sensitivity
    lines.append("## 6. Rejim duyarlılığı (Regime contribution)")
    lines.append("")
    regime_contrib = _safe_float(v("regime_contribution"))
    lines.append("| Rejim | Açıklama |")
    lines.append("|-------|----------|")
    lines.append("| Filtresiz | Tüm günlerde giriş. |")
    lines.append("| SPY > SMA200 | Sadece SPY SMA200 üstünde giriş. |")
    lines.append("| SMH > SMA50 | Sadece SMH SMA50 üstünde giriş (sektör rejimi). |")
    lines.append("")
    lines.append(f"- **Marjinal katkı (filtreli − filtresiz):** **{_fmt_pct(regime_contrib)}**")
    lines.append("")
    if regime_contrib > 0.02:
        lines.append("**Yorum:** Performans **rejim filtrelerine** belirgin şekilde bağımlı; rejim seçimi önemli.")
    elif regime_contrib > 0:
        lines.append("**Yorum:** Rejim filtresi **hafif ek katkı** sağlıyor.")
    else:
        lines.append("**Yorum:** Rejim filtresi **ek değer** sağlamıyor veya getiriyi düşürüyor.")
    lines.append("")

    # 7. Final decomposition summary
    lines.append("## 7. Özet: Marjinal katkılar")
    lines.append("")
    lines.append("| Katman | Marjinal katkı |")
    lines.append("|--------|----------------|")
    lines.append(f"| Giriş (baseline − rastgele) | {_fmt_pct(entry_contrib)} |")
    lines.append(f"| Çıkış (en iyi − baseline) | {_fmt_pct(exit_contrib)} |")
    lines.append(f"| Portföy (max_pos=3 − tek pozisyon) | {_fmt_pct(port_contrib)} |")
    lines.append(f"| Evren (birincil − geniş) | {_fmt_pct(univ_contrib)} |")
    lines.append(f"| Rejim (filtreli − filtresiz) | {_fmt_pct(regime_contrib)} |")
    lines.append("")
    total_contrib = entry_contrib + exit_contrib + port_contrib + univ_contrib + regime_contrib
    baseline_ret = _safe_float(v("baseline_return"))
    lines.append(f"*Baseline birikimli getiri: {_fmt_pct(baseline_ret)}. Katkılar toplamı (yaklaşık): {_fmt_pct(total_contrib)}.*")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*Rapor, `edge_decomposition` çıktı CSV'den üretilmiştir.*")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Edge decomposition CSV'sinden Markdown rapor üretir."
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Edge decomposition CSV (örn. outputs/edge_decomposition_results.csv)")
    parser.add_argument("--output", type=str, required=True,
                        help="Markdown rapor çıktı yolu (örn. outputs/reports/edge_decomposition_report.md)")
    parser.add_argument("-v", "--verbose", action="store_true")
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
