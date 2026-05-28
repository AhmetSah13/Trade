"""
Rolling aday karşılaştırma aracı.

Üç rolling edge raporunu (Markdown) okuyup metrikleri çıkarır,
yan yana karşılaştırma tablosu ve araştırma kararı üretir.
rolling_edge_analysis.build_rolling_edge_summary çıktı formatına göre yazılmıştır.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class RollingReportMetrics:
    """Tek bir rolling raporundan çıkarılan metrikler."""

    label: str
    path: str
    verdict: Optional[str] = None
    positive_excess_pct: Optional[float] = None
    avg_excess_vs_spy: Optional[float] = None
    median_cumulative_return: Optional[float] = None
    total_windows: Optional[int] = None
    longest_negative_streak: Optional[int] = None
    longest_positive_streak: Optional[int] = None
    avg_trade_count: Optional[float] = None
    missing: List[str] = field(default_factory=list)


def _parse_float(s: str) -> Optional[float]:
    try:
        return float(s.strip().replace(",", "."))
    except (ValueError, TypeError):
        return None


def _parse_int(s: str) -> Optional[int]:
    try:
        return int(s.strip())
    except (ValueError, TypeError):
        return None


def extract_metrics_from_report(path: Path, label: str) -> RollingReportMetrics:
    """
    Bir rolling edge raporu Markdown dosyasından metrikleri çıkarır.
    Rapor yapısı: rolling_edge_analysis.build_rolling_edge_summary çıktısı.
    Eksik alanlar missing listesine eklenir; uydurma yapılmaz.
    """
    m = RollingReportMetrics(label=label, path=str(path))
    if not path.exists():
        m.missing = ["dosya bulunamadı"]
        return m

    text = path.read_text(encoding="utf-8")

    # Verdict: tablo satırı | **Verdict** | **weak** | veya F. bölümü **Verdict: weak**
    match = re.search(r"\|\s*\*\*Verdict\*\*\s*\|\s*\*\*(\w+)\*\*\s*\|", text)
    if match:
        m.verdict = match.group(1).strip().lower()
    else:
        match = re.search(r"\*\*Verdict:\s*(\w+)\*\*", text, re.IGNORECASE)
        if match:
            m.verdict = match.group(1).strip().lower()
    if not m.verdict:
        m.missing.append("verdict")

    # Pozitif excess oranı: tablo | **Pozitif excess oranı** | 25.0% | veya D. bölümü "Pozitif excess olan pencerelerin oranı: 25.0%"
    match = re.search(r"\*\*Pozitif excess oranı\*\*\s*\|\s*([\d.]+)\s*%", text)
    if match:
        m.positive_excess_pct = _parse_float(match.group(1))
    if m.positive_excess_pct is None:
        match = re.search(r"Pozitif excess olan pencerelerin oranı:\s*([\d.]+)\s*%", text)
        if match:
            m.positive_excess_pct = _parse_float(match.group(1))
    if m.positive_excess_pct is None:
        m.missing.append("positive_excess_pct")

    # Ortalama excess vs SPY: tabloda sayı — yorum veya D. bölümü "Ortalama excess vs SPY: -0.2025"
    match = re.search(r"\*\*Ortalama excess vs SPY\*\*\s*\|\s*(-?[\d.]+)", text)
    if match:
        m.avg_excess_vs_spy = _parse_float(match.group(1))
    if m.avg_excess_vs_spy is None:
        match = re.search(r"Ortalama excess vs SPY:\s*(-?[\d.]+)", text)
        if match:
            m.avg_excess_vs_spy = _parse_float(match.group(1))
    if m.avg_excess_vs_spy is None:
        m.missing.append("avg_excess_vs_spy")

    # Başarıyla değerlendirilen pencere sayısı
    match = re.search(r"Başarıyla değerlendirilen pencere sayısı:\s*(\d+)", text)
    if match:
        m.total_windows = _parse_int(match.group(1))
    if m.total_windows is None:
        m.missing.append("total_windows")

    # En uzun negatif streak: tablo | **En uzun negatif streak** | 6 pencere | veya D. "En uzun ardışık negatif excess serisi: 6 pencere"
    match = re.search(r"\*\*En uzun negatif streak\*\*\s*\|\s*(\d+)\s*pencere", text)
    if match:
        m.longest_negative_streak = _parse_int(match.group(1))
    if m.longest_negative_streak is None:
        match = re.search(r"En uzun ardışık negatif excess serisi:\s*(\d+)\s*pencere", text)
        if match:
            m.longest_negative_streak = _parse_int(match.group(1))
    if m.longest_negative_streak is None:
        m.missing.append("longest_negative_streak")

    # En uzun pozitif streak (opsiyonel)
    match = re.search(r"En uzun ardışık pozitif excess serisi:\s*(\d+)\s*pencere", text)
    if match:
        m.longest_positive_streak = _parse_int(match.group(1))

    # Medyan kümülatif getiri (D. bölümü)
    match = re.search(r"Medyan kümülatif getiri:\s*(-?[\d.]+)", text)
    if match:
        m.median_cumulative_return = _parse_float(match.group(1))

    # Pencere başına ortalama trade sayısı
    match = re.search(r"Pencere başına ortalama trade sayısı:\s*([\d.]+)", text)
    if match:
        m.avg_trade_count = _parse_float(match.group(1))

    return m


# Verdict sıralaması: daha güçlü = daha iyi (sayısal karşılaştırma için)
VERDICT_ORDER = {"robust": 4, "promising": 3, "unstable": 2, "weak": 1}


def _verdict_rank(v: Optional[str]) -> int:
    if not v:
        return 0
    return VERDICT_ORDER.get(v.lower(), 0)


def rank_candidates(metrics_list: List[RollingReportMetrics]) -> List[Tuple[int, RollingReportMetrics]]:
    """
    Adayları sıralar: önce verdict (yüksek daha iyi), sonra positive_excess_pct (yüksek iyi),
    sonra avg_excess_vs_spy (yüksek iyi), sonra longest_negative_streak (düşük iyi).
    Eksik metrik o alanda en kötü kabul edilir (sıralamada alta iter).
    """
    def key(m: RollingReportMetrics) -> Tuple:
        v_rank = _verdict_rank(m.verdict)
        pct = m.positive_excess_pct if m.positive_excess_pct is not None else -1.0
        avg_ex = m.avg_excess_vs_spy if m.avg_excess_vs_spy is not None else -999.0
        neg_streak = m.longest_negative_streak if m.longest_negative_streak is not None else 999
        return (v_rank, pct, avg_ex, -neg_streak)

    indexed = [(key(m), m) for m in metrics_list]
    indexed.sort(key=lambda x: x[0], reverse=True)
    return [(i + 1, m) for i, (_, m) in enumerate(indexed)]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Üç rolling edge raporunu karşılaştırıp tek bir Markdown raporu üretir.",
    )
    parser.add_argument(
        "--reports",
        nargs="+",
        default=[
            "outputs/reports/rolling/rolling_edge_report_bl55_vm15_h7_s006.md",
            "outputs/reports/rolling/rolling_edge_report_bl100_vm15_h7_s006.md",
            "outputs/reports/rolling/rolling_edge_report_bl20_vm15_h7_s006.md",
        ],
        help="Karşılaştırılacak rapor dosyaları (sıra: Aday A, Aday B, Aday C).",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["A (bl=55, vm=1.5, h=7, s=0.06)", "B (bl=100, vm=1.5, h=7, s=0.06)", "C (bl=20, vm=1.5, h=7, s=0.06)"],
        help="Aday etiketleri (reports ile aynı sırada).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/reports/rolling/rolling_candidates_comparison.md",
        help="Çıktı Markdown dosyası.",
    )
    args = parser.parse_args()

    if len(args.reports) != 3 or len(args.labels) != 3:
        print("Hata: --reports ve --labels için tam 3 değer verin.")
        return 1

    base = Path.cwd()
    metrics_list: List[RollingReportMetrics] = []
    for path_str, label in zip(args.reports, args.labels):
        path = Path(path_str)
        if not path.is_absolute():
            path = base / path
        metrics_list.append(extract_metrics_from_report(path, label))

    ranking = rank_candidates(metrics_list)
    report_clean = _build_report_final(metrics_list, ranking)
    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = base / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_clean, encoding="utf-8")
    print(f"Karşılaştırma raporu yazıldı: {out_path}")
    return 0


def _build_report_final(metrics_list: List[RollingReportMetrics], ranking: List[Tuple[int, RollingReportMetrics]]) -> str:
    """Nihai raporu (3. bölüm düzgün) üretir."""
    lines: List[str] = []
    lines.append("# Rolling Adayları Karşılaştırma Raporu\n")
    lines.append("## 1. Özet\n")
    best = ranking[0][1] if ranking else None
    if best and best.verdict and best.verdict in ("robust", "promising"):
        lines.append("En iyi aday **" + best.label + "** " + best.verdict + " verdict ile öne çıkıyor. ")
        lines.append("Bu strateji ailesinin devam ettirilmesi kısmen destekleniyor; ek doğrulama önerilir.\n")
    elif best:
        lines.append("En iyi sıralanan aday **" + best.label + "** (" + (best.verdict or "n/a") + "). ")
        lines.append("Tüm adaylar weak/unstable ise strateji ailesinin pivot veya reddi düşünülmeli.\n")
    else:
        lines.append("Rapor okunamadı veya aday yok.\n")

    lines.append("## 2. Yan Yana Metrik Tablosu\n")
    lines.append("| Metrik | " + " | ".join(m.label for m in metrics_list) + " |")
    lines.append("|--------|" + "|".join("--------" for _ in metrics_list) + "|")

    def _cell(val: Any, fmt: str = "{}") -> str:
        if val is None:
            return "n/a"
        if isinstance(val, float):
            if "%" in fmt:
                return fmt.format(val)
            return fmt.format(val)
        return fmt.format(val)

    lines.append("| **Verdict** | " + " | ".join(m.verdict or "n/a" for m in metrics_list) + " |")
    lines.append("| **Pozitif excess oranı (%)** | " + " | ".join(
        f"{m.positive_excess_pct:.1f}%" if m.positive_excess_pct is not None else "n/a" for m in metrics_list
    ) + " |")
    lines.append("| **Ortalama excess vs SPY** | " + " | ".join(
        _cell(m.avg_excess_vs_spy, "{:.4f}") for m in metrics_list
    ) + " |")
    lines.append("| **Değerlendirilen pencere sayısı** | " + " | ".join(
        _cell(m.total_windows) for m in metrics_list
    ) + " |")
    lines.append("| **En uzun negatif streak (pencere)** | " + " | ".join(
        _cell(m.longest_negative_streak) for m in metrics_list
    ) + " |")
    lines.append("| **Medyan kümülatif getiri** | " + " | ".join(
        f"{m.median_cumulative_return:.4f}" if m.median_cumulative_return is not None else "n/a" for m in metrics_list
    ) + " |")
    lines.append("| **Pencere başına ortalama trade** | " + " | ".join(
        f"{m.avg_trade_count:.1f}" if m.avg_trade_count is not None else "n/a" for m in metrics_list
    ) + " |")
    lines.append("")

    if any(m.missing for m in metrics_list):
        for m in metrics_list:
            if m.missing:
                lines.append(f"- **{m.label}** eksik alanlar: {', '.join(m.missing)}")
        lines.append("")

    lines.append("## 3. Sıralama (en iyiden en kötüye)\n")
    for rank, m in ranking:
        pct_str = f"{m.positive_excess_pct:.1f}%" if m.positive_excess_pct is not None else "n/a"
        ex_str = f"{m.avg_excess_vs_spy:.4f}" if m.avg_excess_vs_spy is not None else "n/a"
        streak_str = str(m.longest_negative_streak) if m.longest_negative_streak is not None else "n/a"
        lines.append(f"{rank}. **{m.label}** — verdict: {m.verdict or 'n/a'}, pozitif excess: {pct_str}, ortalama excess: {ex_str}, negatif streak: {streak_str}")
    lines.append("")

    lines.append("## 4. Araştırma Kararı\n")
    if not ranking:
        lines.append("Karar verilemedi (yeterli veri yok).\n")
    else:
        best = ranking[0][1]
        verdict = (best.verdict or "").lower()
        pct = best.positive_excess_pct
        avg_ex = best.avg_excess_vs_spy

        lines.append("- **En güçlü aday:** " + best.label + "\n")
        if verdict in ("robust", "promising") and pct is not None and pct >= 50 and (avg_ex is None or avg_ex > 0):
            lines.append("- **Strateji ailesi:** Devam ettirilebilir; bu aday tradeable aday olarak izlenmeli.\n")
        elif pct is not None and pct >= 40 and (avg_ex is None or avg_ex > -0.05):
            lines.append("- **Strateji ailesi:** İzleme listesinde tutulabilir; ek pencereler veya farklı evren ile tekrarlanabilir.\n")
        else:
            lines.append("- **Strateji ailesi:** Mevcut kanıtla tradeable edge yok; pivot veya red önerilir.\n")

        lines.append("**Sıralama mantığı:** Önce verdict gücü (robust > promising > unstable > weak), ")
        lines.append("sonra pozitif excess oranı (yüksek iyi), ortalama excess vs SPY (yüksek iyi), ")
        lines.append("en uzun negatif streak (düşük iyi). Eksik metrik o boyutta en kötü kabul edilir.\n")

    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
