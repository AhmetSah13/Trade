"""
Meta analytics (araştırma sorgu) katmanı.

Amaç:
- research_memory/runs içindeki JSON kayıtları ve promotion decision raporlarını okuyup
  evren, strateji modu, parametre ve versiyon bazında meta-analiz üretmek.

Bu modül:
- Tüm research run'ları ve adayları yükler,
- Basit özet istatistikler hesaplar,
- Markdown formatında meta analytics raporu üretir.
"""

from __future__ import annotations

import logging
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .research_memory import (
    get_reports_dir,
    list_research_runs,
    load_research_run,
)
from .research_memory import get_research_memory_dir

logger = logging.getLogger(__name__)


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def load_all_research_runs(base_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Tüm research run JSON kayıtlarını güvenli şekilde yükler."""
    runs: List[Dict[str, Any]] = []
    for p in list_research_runs(base_dir=base_dir):
        try:
            runs.append(load_research_run(p))
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Research run dosyası okunamadı: %s | %s", p, exc)
    return runs


def extract_all_candidates(runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Tüm run'lardaki top_candidates listesini tek bir düz listeye indirir.
    Her aday sözlüğüne run_id, timestamp ve strategy_versions eklenir.
    """
    candidates: List[Dict[str, Any]] = []
    for r in runs:
        run_id = r.get("run_id")
        ts = r.get("timestamp")
        versions = r.get("strategy_versions") or {}
        for cand in r.get("top_candidates") or []:
            if not isinstance(cand, dict):
                continue
            c = dict(cand)
            c["_run_id"] = run_id
            c["_timestamp"] = ts
            c["_strategy_versions"] = versions
            candidates.append(c)
    return candidates


def compute_universe_performance(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Evren bazında görünme sayısı, ortalama excess ve ortalama trade sayısı."""
    by_universe: Dict[str, List[Tuple[float, float]]] = {}
    for c in candidates:
        u = str(c.get("universe", "")).strip() or "unknown"
        v_ex = _safe_float(c.get("validation_excess_vs_spy"))
        v_tr = _safe_float(c.get("validation_total_trades"))
        if v_ex is None:
            continue
        by_universe.setdefault(u, []).append((v_ex, v_tr or 0.0))

    rows: List[Dict[str, Any]] = []
    for u, vals in sorted(by_universe.items()):
        excess_vals = [v for v, _ in vals]
        trade_vals = [t for _, t in vals]
        rows.append(
            {
                "universe": u,
                "appearances": len(vals),
                "avg_excess": statistics.mean(excess_vals) if excess_vals else 0.0,
                "avg_trades": statistics.mean(trade_vals) if trade_vals else 0.0,
            }
        )
    return rows


def compute_strategy_mode_frequency(candidates: List[Dict[str, Any]]) -> List[Tuple[str, int]]:
    """Strateji modu bazında sıklık."""
    freq: Dict[str, int] = {}
    for c in candidates:
        m = str(c.get("strategy_mode", "")).strip() or "unknown"
        freq[m] = freq.get(m, 0) + 1
    return sorted(freq.items(), key=lambda kv: kv[1], reverse=True)


def compute_holding_days_distribution(candidates: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """holding_days değerleri için frekans tablosu."""
    freq: Dict[int, int] = {}
    for c in candidates:
        h = c.get("holding_days")
        try:
            h_int = int(h)
        except (TypeError, ValueError):
            continue
        freq[h_int] = freq.get(h_int, 0) + 1
    return sorted(freq.items())


def compute_stop_loss_distribution(candidates: List[Dict[str, Any]]) -> List[Tuple[float, int]]:
    """stop_loss değerleri için frekans tablosu."""
    freq: Dict[float, int] = {}
    for c in candidates:
        sl = _safe_float(c.get("stop_loss"))
        if sl is None:
            continue
        freq[sl] = freq.get(sl, 0) + 1
    return sorted(freq.items())


def compute_strategy_version_statistics(
    runs: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Versiyon bundle (strategy_version, signal_schema_version, backtest_engine_version)
    bazında run sayısı, aday sayısı ve ortalama validation_excess_vs_spy hesaplar.
    """
    # Versiyon key'i: (strategy, signal, backtest)
    def _bundle_key(v: Dict[str, Any]) -> Tuple[str, str, str]:
        return (
            str(v.get("strategy_version", "unknown")),
            str(v.get("signal_schema_version", "unknown")),
            str(v.get("backtest_engine_version", "unknown")),
        )

    run_counts: Dict[Tuple[str, str, str], int] = {}
    for r in runs:
        v = r.get("strategy_versions") or {}
        key = _bundle_key(v)
        run_counts[key] = run_counts.get(key, 0) + 1

    cand_group: Dict[Tuple[str, str, str], List[float]] = {}
    for c in candidates:
        v = c.get("_strategy_versions") or {}
        key = _bundle_key(v)
        ex = _safe_float(c.get("validation_excess_vs_spy"))
        if ex is None:
            continue
        cand_group.setdefault(key, []).append(ex)

    rows: List[Dict[str, Any]] = []
    keys = set(run_counts.keys()) | set(cand_group.keys())
    for key in sorted(keys):
        s_v, sig_v, bt_v = key
        ex_vals = cand_group.get(key, [])
        rows.append(
            {
                "strategy_version": s_v,
                "signal_schema_version": sig_v,
                "backtest_engine_version": bt_v,
                "run_count": run_counts.get(key, 0),
                "candidate_count": len(ex_vals),
                "avg_excess": statistics.mean(ex_vals) if ex_vals else None,
            }
        )
    return rows


def _list_decision_reports(base_dir: Optional[Path] = None) -> List[Path]:
    """Karar raporu Markdown dosyalarını listeler."""
    root = get_research_memory_dir(base_dir=base_dir)
    decisions_dir = root / "decisions"
    if not decisions_dir.exists():
        return []
    return sorted(decisions_dir.glob("*.md"))


def compute_promotion_confidence_statistics(
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Karar raporlarından high/medium/low sayıları ve son düşük güvenli terfileri çıkarır.
    """
    files = _list_decision_reports(base_dir=base_dir)
    if not files:
        return {
            "counts": {},
            "recent_low_confidence": [],
        }

    counts: Dict[str, int] = {}
    low_records: List[Tuple[str, str, str]] = []  # (timestamp, thesis_name, confidence)

    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:  # pylint: disable=broad-except
            continue
        ts = ""
        thesis_name = ""
        confidence = ""
        for line in text.splitlines():
            if "**Timestamp**" in line:
                # örn: "- **Timestamp**: 2026-03-13T..."
                parts = line.split(":", 1)
                if len(parts) == 2:
                    ts = parts[1].strip()
            elif "**Promoted thesis**" in line:
                parts = line.split(":", 1)
                if len(parts) == 2:
                    thesis_name = parts[1].strip()
            elif "**Decision confidence**" in line:
                parts = line.split(":", 1)
                if len(parts) == 2:
                    confidence = parts[1].strip().lower()
        if not confidence:
            continue
        counts[confidence] = counts.get(confidence, 0) + 1
        if confidence == "low":
            low_records.append((ts, thesis_name, confidence))

    # Son düşük güvenli terfiler (timestamp'e göre sıralı, son 5)
    low_sorted = sorted(
        [r for r in low_records if r[0]],
        key=lambda r: r[0],
    )[-5:]

    recent = [
        {"timestamp": ts, "thesis_name": name, "confidence": conf}
        for ts, name, conf in low_sorted
    ]

    return {
        "counts": counts,
        "recent_low_confidence": recent,
    }


def compute_recurring_candidate_patterns(
    candidates: List[Dict[str, Any]],
) -> List[Tuple[str, int]]:
    """
    (universe, strategy_mode, holding_days, stop_loss) kombinasyonlarının tekrar sayısını döndürür.
    """
    freq: Dict[str, int] = {}
    for c in candidates:
        u = str(c.get("universe", "")).strip() or "unknown"
        m = str(c.get("strategy_mode", "")).strip() or "unknown"
        h = c.get("holding_days")
        sl = c.get("stop_loss")
        try:
            h_int = int(h)
            sl_f = float(sl)
        except (TypeError, ValueError):
            continue
        key = f"{u}|{m}|h{h_int}|sl{sl_f}"
        freq[key] = freq.get(key, 0) + 1
    return sorted(freq.items(), key=lambda kv: kv[1], reverse=True)


def build_meta_analytics_summary(
    runs: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    base_dir: Optional[Path] = None,
) -> str:
    """
    Yukarıdaki yardımcı fonksiyonlardan gelen verilerle Markdown raporu üretir.
    """
    lines: List[str] = []
    lines.append("# Meta Analytics Raporu\n")

    # 1. Özet
    lines.append("## 1. Research Dataset Summary\n")
    lines.append(f"- Toplam research run sayısı: {len(runs)}")
    lines.append(f"- Toplam aday strateji sayısı: {len(candidates)}")
    timestamps = sorted(
        [str(r.get("timestamp")) for r in runs if isinstance(r.get("timestamp"), str)]
    )
    if timestamps:
        lines.append(f"- Zaman aralığı: {timestamps[0]} — {timestamps[-1]}")
    lines.append("")

    # 2. Universe performansı
    lines.append("## 2. Universe Performance\n")
    uni_rows = compute_universe_performance(candidates)
    if not uni_rows:
        lines.append("Uygun aday verisi bulunamadı.\n")
    else:
        lines.append("| Universe | Appearances | Avg Excess vs SPY | Avg Trades |")
        lines.append("|----------|------------:|------------------:|-----------:|")
        for r in uni_rows:
            lines.append(
                f"| {r['universe']} | {r['appearances']} | {r['avg_excess']:.4f} | {r['avg_trades']:.1f} |"
            )
    lines.append("")

    # 3. Strategy mode frequency
    lines.append("## 3. Strategy Mode Frequency\n")
    mode_freq = compute_strategy_mode_frequency(candidates)
    if not mode_freq:
        lines.append("Veri yok.\n")
    else:
        lines.append("| Strategy Mode | Frequency |")
        lines.append("|---------------|----------:|")
        for mode, cnt in mode_freq:
            lines.append(f"| {mode} | {cnt} |")
    lines.append("")

    # 4. Holding days distribution
    lines.append("## 4. Holding Days Distribution\n")
    h_dist = compute_holding_days_distribution(candidates)
    if not h_dist:
        lines.append("Veri yok.\n")
    else:
        lines.append("| Holding Days | Frequency |")
        lines.append("|-------------:|----------:|")
        for h, cnt in h_dist:
            lines.append(f"| {h} | {cnt} |")
    lines.append("")

    # 5. Stop loss distribution
    lines.append("## 5. Stop Loss Distribution\n")
    sl_dist = compute_stop_loss_distribution(candidates)
    if not sl_dist:
        lines.append("Veri yok.\n")
    else:
        lines.append("| Stop Loss | Frequency |")
        lines.append("|----------:|----------:|")
        for sl, cnt in sl_dist:
            lines.append(f"| {sl:.3f} | {cnt} |")
    lines.append("")

    # 6. Strategy version performance
    lines.append("## 6. Strategy Version Performance\n")
    ver_rows = compute_strategy_version_statistics(runs, candidates)
    if not ver_rows:
        lines.append("Veri yok.\n")
    else:
        lines.append(
            "| Strategy Version | Signal Schema Version | Backtest Engine Version | Runs | Candidates | Avg Excess |"
        )
        lines.append(
            "|------------------|-----------------------|-------------------------|-----:|----------:|----------:|"
        )
        for r in ver_rows:
            avg_ex = (
                f"{r['avg_excess']:.4f}" if r.get("avg_excess") is not None else "n/a"
            )
            lines.append(
                f"| {r['strategy_version']} | {r['signal_schema_version']} | {r['backtest_engine_version']} | "
                f"{r['run_count']} | {r['candidate_count']} | {avg_ex} |"
            )
    lines.append("")

    # 7. Promotion confidence statistics
    lines.append("## 7. Promotion Confidence Statistics\n")
    conf_stats = compute_promotion_confidence_statistics(base_dir=base_dir)
    counts = conf_stats.get("counts") or {}
    if not counts:
        lines.append("Karar raporları bulunamadı veya confidence bilgisi okunamadı.\n")
    else:
        lines.append("| Confidence | Count |")
        lines.append("|-----------:|------:|")
        for level, cnt in sorted(counts.items(), key=lambda kv: kv[0]):
            lines.append(f"| {level} | {cnt} |")
        lines.append("")
        recent = conf_stats.get("recent_low_confidence") or []
        if recent:
            lines.append("Son düşük güvenli terfiler:")
            lines.append("| Timestamp | Thesis Name | Confidence |")
            lines.append("|-----------|------------|-----------:|")
            for r in recent:
                lines.append(
                    f"| {r['timestamp']} | {r['thesis_name']} | {r['confidence']} |"
                )
        else:
            lines.append("Kayıtlı düşük güvenli terfi bulunamadı.")
    lines.append("")

    # 8. Recurring candidate patterns
    lines.append("## 8. Recurring Candidate Patterns\n")
    patterns = compute_recurring_candidate_patterns(candidates)
    if not patterns:
        lines.append("Tekrarlayan konfigürasyon bulunamadı.\n")
    else:
        lines.append("| Configuration (universe|mode|h|sl) | Frequency |")
        lines.append("|------------------------------------|----------:|")
        for key, cnt in patterns[:30]:
            lines.append(f"| {key} | {cnt} |")
    lines.append("")

    return "\n".join(lines)


def generate_meta_analytics_report(
    base_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Research memory loglarından meta analytics Markdown raporu üretir.
    """
    runs = load_all_research_runs(base_dir=base_dir)
    candidates = extract_all_candidates(runs)

    reports_dir = get_reports_dir(base_dir=base_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = output_path or (reports_dir / "meta_analytics_report.md")

    if not runs:
        out.write_text(
            "# Meta Analytics Raporu\n\nKayıtlı research run bulunamadı.\n",
            encoding="utf-8",
        )
        logger.info("Meta analytics raporu (boş veri) yazıldı: %s", out)
        return out

    content = build_meta_analytics_summary(runs, candidates, base_dir=base_dir)
    out.write_text(content, encoding="utf-8")
    logger.info("Meta analytics raporu yazıldı: %s", out)
    return out

