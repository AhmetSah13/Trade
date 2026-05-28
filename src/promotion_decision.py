"""
Terfi (promotion) karar raporu modülü.

Amaç:
- Bir terfi işlemi sonrasında, hangi adaylar arasından ve hangi kurallarla seçimin yapıldığını
  insan-okunur bir Markdown raporunda özetlemek.

Bu modül:
- karar sözlüğü (decision dict) oluşturur,
- bunu Markdown string'e dönüştürür,
- research_memory/decisions/ altına dosya olarak kaydeder.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .research_memory import get_research_memory_dir
from .strategy_version import get_version_bundle

logger = logging.getLogger(__name__)

DECISIONS_DIRNAME = "decisions"


def get_decisions_dir(base_dir: Optional[Path] = None) -> Path:
    """
    Promotion karar raporlarının yazılacağı klasörü döndürür.
    Varsayılan: <proje>/research_memory/decisions
    """
    root = get_research_memory_dir(base_dir=base_dir)
    return root / DECISIONS_DIRNAME


def _sanitize_filename(text: str) -> str:
    s = str(text).strip()
    bad = '<>:"/\\\\|?*'
    for ch in bad:
        s = s.replace(ch, "-")
    s = s.replace(" ", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("._-") or "unknown"


def _compute_confidence_and_flags(
    ranked_df: pd.DataFrame,
    excess_col: Optional[str],
    trades_col: Optional[str],
    cumret_col: Optional[str],
    winrate_col: Optional[str],
) -> Dict[str, Any]:
    """
    Basit, kural tabanlı güven skoru ve uyarı listesi üretir.
    """
    flags: List[str] = []
    score = 2  # 0=low,1=medium,2=high başlangıç

    if ranked_df is None or ranked_df.empty or not excess_col or excess_col not in ranked_df.columns:
        flags.append("validation_excess_vs_spy sütunu yok; seçim mantığı sınırlı.")
        return {"decision_confidence": "low", "caution_flags": flags}

    top = ranked_df.iloc[0]
    v_excess = float(top[excess_col])
    v_trades = float(top[trades_col]) if trades_col and trades_col in ranked_df.columns else 0.0

    # 1) Trade sayısı düşükse güveni azalt
    if v_trades < 10:
        flags.append("validation_total_trades düşük (<10); istatistiksel güven sınırlı.")
        score -= 1

    # 2) Excess pozitif değilse veya çok zayıfsa
    if v_excess <= 0:
        flags.append("validation_excess_vs_spy ≤ 0; edge kanıtı zayıf.")
        score -= 1
    elif v_excess < 0.05:
        flags.append("validation_excess_vs_spy düşük (<0.05); edge zayıf olabilir.")
        score -= 0  # sadece uyarı

    # 3) Runner-up ile fark çok küçükse
    if len(ranked_df) >= 2:
        runner = ranked_df.iloc[1]
        v2 = float(runner[excess_col])
        gap = v_excess - v2
        if abs(gap) < 0.02:
            flags.append("İlk iki adayın validation_excess_vs_spy farkı çok küçük (<0.02).")
            score -= 1

    # 4) Opsiyonel kolonların yokluğu
    if not cumret_col or cumret_col not in ranked_df.columns:
        flags.append("validation_cumulative_return sütunu yok; karar kısmen eksik bilgiyle verildi.")
    if not winrate_col or winrate_col not in ranked_df.columns:
        flags.append("validation win_rate sütunu yok veya kullanılamıyor.")

    if score <= 0:
        conf = "low"
    elif score == 1:
        conf = "medium"
    else:
        conf = "high"
    return {"decision_confidence": conf, "caution_flags": flags}


def build_promotion_decision(
    thesis: Dict[str, Any],
    source_csv: str,
    source_runner: str,
    ranked_df: Optional[pd.DataFrame],
    excess_col: Optional[str],
    trades_col: Optional[str],
    cumret_col: Optional[str],
    winrate_col: Optional[str],
    manual_filter_used: bool,
    filter_params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Terfi kararı için yapılandırılmış sözlük döndürür.
    """
    now = datetime.now(timezone.utc).isoformat()
    decision: Dict[str, Any] = {
        "timestamp": now,
        "source_csv": source_csv,
        "source_runner": source_runner,
        "thesis": thesis,
        "strategy_versions": get_version_bundle(),
        "manual_filter_used": manual_filter_used,
        "filter_params": filter_params,
        "ranking_columns": {
            "validation_excess_vs_spy": excess_col,
            "validation_total_trades": trades_col,
            "validation_cumulative_return": cumret_col,
            "win_rate": winrate_col,
        },
        "top_candidates": [],
        "runner_up_comparison": None,
    }

    if ranked_df is None or ranked_df.empty:
        meta = _compute_confidence_and_flags(
            ranked_df=ranked_df or pd.DataFrame(),
            excess_col=excess_col,
            trades_col=trades_col,
            cumret_col=cumret_col,
            winrate_col=winrate_col,
        )
        decision.update(meta)
        return decision

    # Top candidate'ları küçük bir listeye indir
    head = ranked_df.head(5)
    tc_list: List[Dict[str, Any]] = []
    for idx, (_, row) in enumerate(head.iterrows(), start=1):
        cand: Dict[str, Any] = {"rank": idx}
        for key in ["universe", "universe_name", "universe_label"]:
            if key in row.index:
                cand["universe"] = str(row[key])
                break
        if "strategy_mode" in row.index:
            cand["strategy_mode"] = str(row["strategy_mode"])
        if "holding_days" in row.index:
            cand["holding_days"] = int(row["holding_days"])
        if "stop_loss" in row.index:
            cand["stop_loss"] = float(row["stop_loss"])
        if excess_col and excess_col in row.index:
            cand["validation_excess_vs_spy"] = float(row[excess_col])
        if trades_col and trades_col in row.index:
            cand["validation_total_trades"] = float(row[trades_col])
        if cumret_col and cumret_col in row.index:
            cand["validation_cumulative_return"] = float(row[cumret_col])
        if winrate_col and winrate_col in row.index:
            cand["validation_win_rate"] = float(row[winrate_col])
        tc_list.append(cand)

    decision["top_candidates"] = tc_list

    # Runner-up karşılaştırması
    if len(tc_list) >= 2:
        c1, c2 = tc_list[0], tc_list[1]
        ru = {
            "same_universe": c1.get("universe") == c2.get("universe"),
            "same_strategy_mode": c1.get("strategy_mode") == c2.get("strategy_mode"),
            "delta_validation_excess_vs_spy": (
                c1.get("validation_excess_vs_spy", 0.0) - c2.get("validation_excess_vs_spy", 0.0)
            ),
            "delta_validation_total_trades": (
                c1.get("validation_total_trades", 0.0) - c2.get("validation_total_trades", 0.0)
            ),
            "candidate_1": c1,
            "candidate_2": c2,
        }
        decision["runner_up_comparison"] = ru

    meta = _compute_confidence_and_flags(
        ranked_df=ranked_df,
        excess_col=excess_col,
        trades_col=trades_col,
        cumret_col=cumret_col,
        winrate_col=winrate_col,
    )
    decision.update(meta)
    return decision


def render_promotion_decision_markdown(decision: Dict[str, Any]) -> str:
    """
    Decision sözlüğünden insan-okunur Markdown raporu üretir.
    """
    thesis = decision.get("thesis", {}) or {}
    tc = decision.get("top_candidates", []) or []
    ru = decision.get("runner_up_comparison")
    versions = decision.get("strategy_versions", {}) or {}

    lines: List[str] = []
    lines.append("# Promotion Decision Report\n")

    # A. Özet
    lines.append("## A. Promotion Summary\n")
    lines.append(f"- **Timestamp**: {decision.get('timestamp')}")
    lines.append(f"- **Source CSV**: {decision.get('source_csv')}")
    lines.append(f"- **Source runner**: {decision.get('source_runner')}")
    lines.append(f"- **Promoted thesis**: {thesis.get('thesis_name')}")
    lines.append(
        f"- **Universe / Strategy**: {thesis.get('universe')} / {thesis.get('strategy_mode')}"
    )
    lines.append(
        f"- **Params**: holding_days={thesis.get('holding_days')}, stop_loss={thesis.get('stop_loss')}"
    )
    lines.append(
        f"- **Decision confidence**: {decision.get('decision_confidence', 'unknown')}"
    )
    lines.append("")

    # Strategy version context
    lines.append("## Strategy Version Context\n")
    lines.append(f"- Strategy Version: {versions.get('strategy_version', 'unknown')}")
    lines.append(
        f"- Signal Schema Version: {versions.get('signal_schema_version', 'unknown')}"
    )
    lines.append(
        f"- Backtest Engine Version: {versions.get('backtest_engine_version', 'unknown')}"
    )
    lines.append("")

    # B. Seçim temeli
    lines.append("## B. Selection Basis\n")
    rc = decision.get("ranking_columns", {}) or {}
    lines.append(
        "- **Ranking columns**: "
        f"validation_excess_vs_spy={rc.get('validation_excess_vs_spy')}, "
        f"validation_total_trades={rc.get('validation_total_trades')}, "
        f"validation_cumulative_return={rc.get('validation_cumulative_return')}, "
        f"win_rate={rc.get('win_rate')}"
    )
    lines.append(
        f"- **Mode**: {'manual filter + ranking' if decision.get('manual_filter_used') else 'automatic ranking'}"
    )
    filters = decision.get("filter_params") or {}
    if filters:
        lines.append(f"- **Applied filters**: {filters}")
    if tc:
        best = tc[0]
        lines.append(
            "- **Winning candidate metrics**: "
            f"validation_excess_vs_spy={best.get('validation_excess_vs_spy')}, "
            f"validation_total_trades={best.get('validation_total_trades')}, "
            f"validation_cumulative_return={best.get('validation_cumulative_return')}, "
            f"validation_win_rate={best.get('validation_win_rate')}"
        )
    lines.append("")

    # C. Top candidates tablosu
    lines.append("## C. Top Candidates\n")
    if not tc:
        lines.append("Uygun aday bulunamadı.\n")
    else:
        lines.append(
            "| Rank | Universe | Strategy | h | sl | val_excess_vs_spy | val_trades | "
            "val_cum_ret | val_win_rate |"
        )
        lines.append(
            "|-----:|----------|----------|---:|---:|------------------:|----------:|"
            "------------:|------------:|"
        )
        for c in tc:
            lines.append(
                f"| {c.get('rank')} | {c.get('universe', '')} | {c.get('strategy_mode', '')} | "
                f"{c.get('holding_days', '')} | {c.get('stop_loss', '')} | "
                f"{c.get('validation_excess_vs_spy', '')} | {c.get('validation_total_trades', '')} | "
                f"{c.get('validation_cumulative_return', '')} | {c.get('validation_win_rate', '')} |"
            )
    lines.append("")

    # D. Karar notları
    lines.append("## D. Promotion Decision Notes\n")
    flags = decision.get("caution_flags") or []
    conf = decision.get("decision_confidence", "unknown")
    if conf == "high":
        lines.append(
            "- Seçim kuralları açısından bu tez yüksek güven düzeyine sahip görünüyor (validation_excess_vs_spy pozitif ve trade sayısı makul)."
        )
    elif conf == "medium":
        lines.append(
            "- Seçim orta güven düzeyinde; bazı metrikler destekleyici olsa da uyarılar dikkate alınmalıdır."
        )
    else:
        lines.append(
            "- Seçim düşük güven düzeyinde; uyarılar ve örneklem büyüklüğü mutlaka gözden geçirilmelidir."
        )
    if flags:
        lines.append("- Uyarılar:")
        for f in flags:
            lines.append(f"  - {f}")
    else:
        lines.append("- Belirgin bir uyarı bayrağı yok.")
    lines.append("")

    # E. Runner-up karşılaştırması
    lines.append("## E. Runner-Up Comparison\n")
    if not ru:
        lines.append("İkinci bir aday yok; seçim tek aday üzerinden yapıldı.\n")
    else:
        c1 = ru.get("candidate_1", {})
        c2 = ru.get("candidate_2", {})
        lines.append(
            f"- Aynı universe mi?: {ru.get('same_universe')} "
            f"({c1.get('universe')} vs {c2.get('universe')})"
        )
        lines.append(
            f"- Aynı strategy_mode mu?: {ru.get('same_strategy_mode')} "
            f"({c1.get('strategy_mode')} vs {c2.get('strategy_mode')})"
        )
        lines.append(
            f"- validation_excess_vs_spy farkı (1-2): "
            f"{ru.get('delta_validation_excess_vs_spy')}"
        )
        lines.append(
            f"- validation_total_trades farkı (1-2): "
            f"{ru.get('delta_validation_total_trades')}"
        )
    lines.append("")

    # F. Caution Flags özet
    lines.append("## F. Caution Flags\n")
    if flags:
        for f in flags:
            lines.append(f"- {f}")
    else:
        lines.append("- Caution flag bulunmuyor.")
    lines.append("")

    return "\n".join(lines)


def save_promotion_decision(
    decision: Dict[str, Any],
    base_dir: Optional[Path] = None,
    path: Optional[Path] = None,
) -> Path:
    """
    Karar raporunu Markdown olarak research_memory/decisions altına yazar.
    Çakışmalarda _n2, _n3 eklenerek üzerine yazma engellenir.
    """
    decisions_dir = get_decisions_dir(base_dir=base_dir)
    decisions_dir.mkdir(parents=True, exist_ok=True)

    if path is not None:
        target = Path(path)
    else:
        ts = _sanitize_filename(decision.get("timestamp", ""))
        csv = _sanitize_filename(Path(decision.get("source_csv", "source.csv")).name)
        filename = f"{ts}_{csv.replace('.csv', '')}_promotion_decision.md"
        target = decisions_dir / filename
        if target.exists():
            stem = target.stem
            suffix = 2
            while True:
                cand = decisions_dir / f"{stem}_n{suffix}.md"
                if not cand.exists():
                    target = cand
                    break
                suffix += 1

    content = render_promotion_decision_markdown(decision)
    target.write_text(content, encoding="utf-8")
    logger.info("Promotion karar raporu yazıldı: %s", target)
    return target

