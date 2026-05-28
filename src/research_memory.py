"""
Research memory (araştırma hafızası) modülü.

Amaç:
- Deney/senaryo çıktıları ve tez terfi adımlarından küçük, yapılandırılmış JSON kayıtları üretmek
- Zaman içinde hangi koşuların, hangi adayların ve hangi tezlerin öne çıktığını hatırlamak

Bu modül:
- research_memory/ dizinini ve alt klasörlerini yönetir
- Araştırma koşularını JSON olarak kaydeder
- Kayıtları yüklemek ve özet rapor üretmek için yardımcı fonksiyonlar sağlar
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .strategy_version import get_version_bundle

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RESEARCH_MEMORY_DIRNAME = "research_memory"
RUNS_DIRNAME = "runs"
REPORTS_DIRNAME = "reports"


def get_research_memory_dir(base_dir: Optional[Path] = None) -> Path:
    """Research memory ana klasörünü döndürür."""
    root = Path(base_dir) if base_dir is not None else BASE_DIR
    return root / DEFAULT_RESEARCH_MEMORY_DIRNAME


def get_runs_dir(base_dir: Optional[Path] = None) -> Path:
    """Araştırma koşularının JSON kayıtlarının yazıldığı klasörü döndürür."""
    return get_research_memory_dir(base_dir=base_dir) / RUNS_DIRNAME


def get_reports_dir(base_dir: Optional[Path] = None) -> Path:
    """Araştırma hafızası raporlarının yazıldığı klasörü döndürür."""
    return get_research_memory_dir(base_dir=base_dir) / REPORTS_DIRNAME


def _sanitize_filename(text: str) -> str:
    """Dosya adı için güvenli ve okunabilir bir parça üretir."""
    s = str(text).strip()
    bad = '<>:"/\\\\|?*'
    for ch in bad:
        s = s.replace(ch, "-")
    s = s.replace(" ", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("._-") or "unknown"


def log_research_run(
    source_csv: str,
    source_runner: str,
    row_count: int,
    top_candidates: List[Dict[str, Any]],
    promoted_thesis_name: Optional[str],
    base_dir: Optional[Path] = None,
) -> Path:
    """
    Araştırma koşusunu JSON kayıt olarak yazar.

    - source_csv: Kullanılan özet CSV (örn. outputs/experiments/scenario_runs_summary.csv)
    - source_runner: Bu CSV'yi üreten koşucu/komut (örn. run_scenarios, experiment_runner)
    - row_count: CSV'deki satır sayısı
    - top_candidates: En iyi birkaç adayın küçük listesi (sadece özet alanlar)
    - promoted_thesis_name: Terfi edilen tezin adı (varsa)
    """
    runs_dir = get_runs_dir(base_dir=base_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    run_id = now.isoformat()
    ts_tag = _sanitize_filename(run_id)
    csv_tag = _sanitize_filename(Path(source_csv).name)
    filename = f"{ts_tag}_{csv_tag.replace('.csv', '')}.json"
    path = runs_dir / filename

    record: Dict[str, Any] = {
        "run_id": run_id,
        "timestamp": run_id,
        "source_csv": source_csv,
        "source_runner": source_runner,
        "row_count": int(row_count),
        "top_candidates": top_candidates,
        "promoted_thesis": promoted_thesis_name,
    }

    # Strateji versiyon bilgisi
    record["strategy_versions"] = get_version_bundle()

    with path.open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    logger.info("Research memory kaydı yazıldı: %s", path)
    return path


def list_research_runs(base_dir: Optional[Path] = None) -> List[Path]:
    """Tüm research run JSON dosyalarını (yeni -> eski) listeler."""
    runs_dir = get_runs_dir(base_dir=base_dir)
    if not runs_dir.exists():
        return []
    return sorted(runs_dir.glob("*.json"), key=lambda p: p.name, reverse=True)


def load_research_run(path: Path) -> Dict[str, Any]:
    """Tek bir research run JSON dosyasını sözlük olarak döndürür."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Research run dosyası bulunamadı: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Research run JSON beklenenden farklı: {type(data)}")
    return data


def generate_research_summary(
    base_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Tüm research run kayıtlarını okuyup Markdown formatında özet rapor üretir.
    """
    runs = list_research_runs(base_dir=base_dir)
    reports_dir = get_reports_dir(base_dir=base_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    out = output_path or (reports_dir / "research_memory_report.md")

    if not runs:
        content = "# Araştırma Hafızası Raporu\n\nKayıtlı research run bulunamadı.\n"
        out.write_text(content, encoding="utf-8")
        return out

    loaded: List[Dict[str, Any]] = []
    for p in runs:
        try:
            loaded.append(load_research_run(p))
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception("Research run dosyası okunamadı: %s | %s", p, exc)

    if not loaded:
        content = "# Araştırma Hafızası Raporu\n\nGeçerli research run kaydı bulunamadı.\n"
        out.write_text(content, encoding="utf-8")
        return out

    # Toplam çalışma ve zaman aralığı
    timestamps: List[str] = []
    for r in loaded:
        ts = r.get("timestamp")
        if isinstance(ts, str):
            timestamps.append(ts)
    timestamps_sorted = sorted(timestamps) if timestamps else []

    # Universe / strategy / parametre istatistikleri için top_candidates üzerinden özet
    import statistics

    universe_stats: Dict[str, List[float]] = {}
    mode_stats: Dict[str, List[float]] = {}
    holding_stats: Dict[int, List[float]] = {}
    stoploss_stats: Dict[float, List[float]] = {}
    candidate_freq: Dict[str, int] = {}
    promoted_history: List[tuple[str, str]] = []

    for r in loaded:
        prom = r.get("promoted_thesis")
        ts = r.get("timestamp", "")
        if prom:
            promoted_history.append((ts, str(prom)))
        for cand in r.get("top_candidates", []) or []:
            v = cand.get("validation_excess_vs_spy")
            try:
                v_float = float(v)
            except (TypeError, ValueError):
                continue
            universe = str(cand.get("universe", "")).strip() or "unknown"
            mode = str(cand.get("strategy_mode", "")).strip() or "unknown"
            h = int(cand.get("holding_days", 0))
            sl = float(cand.get("stop_loss", 0.0))

            universe_stats.setdefault(universe, []).append(v_float)
            mode_stats.setdefault(mode, []).append(v_float)
            holding_stats.setdefault(h, []).append(v_float)
            stoploss_stats.setdefault(sl, []).append(v_float)

            key = f"{universe}|{mode}|h{h}|sl{sl}"
            candidate_freq[key] = candidate_freq.get(key, 0) + 1

    lines: List[str] = []
    lines.append("# Araştırma Hafızası Raporu\n")

    lines.append("## 1. Research özet\n")
    lines.append(f"- Toplam research run sayısı: {len(loaded)}")
    if timestamps_sorted:
        lines.append(f"- Zaman aralığı: {timestamps_sorted[0]} — {timestamps_sorted[-1]}")
    lines.append("")

    lines.append("## 2. Universe performansı (validation_excess_vs_spy ortalamaları)\n")
    if universe_stats:
        lines.append("| Universe | Ortalama validation_excess_vs_spy | Kayıt sayısı |")
        lines.append("|----------|------------------------------------|-------------:|")
        for u, vals in sorted(universe_stats.items()):
            lines.append(f"| {u} | {statistics.mean(vals):.4f} | {len(vals)} |")
    else:
        lines.append("Uygun kayıt bulunamadı.\n")
    lines.append("")

    lines.append("## 3. Strateji modu performansı\n")
    if mode_stats:
        lines.append("| strategy_mode | Ortalama validation_excess_vs_spy | Kayıt sayısı |")
        lines.append("|---------------|------------------------------------|-------------:|")
        for m, vals in sorted(mode_stats.items()):
            lines.append(f"| {m} | {statistics.mean(vals):.4f} | {len(vals)} |")
    else:
        lines.append("Uygun kayıt bulunamadı.\n")
    lines.append("")

    lines.append("## 4. Parametre stabilitesi (holding_days / stop_loss)\n")
    if holding_stats:
        lines.append("### holding_days özeti\n")
        lines.append("| holding_days | Ortalama validation_excess_vs_spy | Kayıt sayısı |")
        lines.append("|-------------:|------------------------------------|-------------:|")
        for h, vals in sorted(holding_stats.items()):
            lines.append(f"| {h} | {statistics.mean(vals):.4f} | {len(vals)} |")
        lines.append("")
    if stoploss_stats:
        lines.append("### stop_loss özeti\n")
        lines.append("| stop_loss | Ortalama validation_excess_vs_spy | Kayıt sayısı |")
        lines.append("|----------:|------------------------------------|-------------:|")
        for sl, vals in sorted(stoploss_stats.items()):
            lines.append(f"| {sl:.3f} | {statistics.mean(vals):.4f} | {len(vals)} |")
        lines.append("")

    lines.append("## 5. Aday konfigürasyon sıklığı\n")
    if candidate_freq:
        lines.append("| Config (universe|mode|h|sl) | Görülme sayısı |")
        lines.append("|-----------------------------|---------------:|")
        for key, cnt in sorted(candidate_freq.items(), key=lambda kv: kv[1], reverse=True)[:20]:
            lines.append(f"| {key} | {cnt} |")
    else:
        lines.append("Aday konfigürasyon kaydı yok.\n")
    lines.append("")

    lines.append("## 6. Terfi edilen tezler (promoted_thesis)\n")
    if promoted_history:
        lines.append("| Zaman | Tez adı |")
        lines.append("|-------|---------|")
        for ts, name in sorted(promoted_history):
            lines.append(f"| {ts} | {name} |")
    else:
        lines.append("Kayıtlı promoted_thesis bulunamadı.\n")
    lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Research memory raporu yazıldı: %s", out)
    return out

