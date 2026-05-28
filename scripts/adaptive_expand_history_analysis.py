import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.unified_decision_engine import (
    compute_adaptive_expand_base_multiplier,
    compute_recent_expand_performance,
)


def _parse_date_from_dirname(dirname: str) -> Optional[str]:
    """
    Örn:
      paper_trading_pipeline_probe_20260309b -> "20260309"
      paper_trading_pipeline_probe_20260310_success -> "20260310"
      paper_trading_pipeline_probe_adapt_20260309 -> "20260309"
    """
    m = re.search(r"(20\d{6})", dirname)
    if m:
        return m.group(1)
    m2 = re.search(r"(20\d{2}-\d{2}-\d{2})", dirname)
    if m2:
        return m2.group(1).replace("-", "")
    return None


def _format_pct(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}%"


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    reports_dir = repo_root / "reports"
    baseline_path = repo_root / "configs" / "baseline.yaml"

    cfg = yaml.safe_load(baseline_path.read_text(encoding="utf-8"))
    adaptive_cfg = cfg["signal_quality_bands"]["adaptive_expand"]

    default_base = float(
        adaptive_cfg.get(
            "default_base_multiplier",
            cfg["signal_quality_bands"].get("expand_multiplier", 0.35),
        )
    )
    sufficient_trade_count = int(adaptive_cfg.get("sufficient_trade_count", 10))

    # Analiz: mevcut workspace'te bulunan probe state_dir'leri.
    # Not: root `reports/adaptive_expand_state.json` her koşuda overwrite edildiği için,
    # zaman serisini state_dir üzerinden hesaplamak zorundayız.
    state_dirs: List[Path] = []
    state_dirs.append(repo_root / "outputs" / "paper_trading_pipeline")
    state_dirs += sorted(Path(repo_root / "outputs").glob("paper_trading_pipeline_probe_*"))
    state_dirs += sorted(Path(repo_root / "outputs").glob("paper_trading_pipeline_probe_adapt_*"))

    items: List[Tuple[float, Optional[str], Path]] = []
    for p in state_dirs:
        if not p.exists() or not p.is_dir():
            continue
        # Sıralama için execution_log.csv yoksa mtime fallback.
        marker = p / "execution_log.csv"
        if marker.exists():
            mtime = marker.stat().st_mtime
        else:
            mtime = p.stat().st_mtime
        date_key = _parse_date_from_dirname(p.name)
        items.append((mtime, date_key, p))

    # Son 30 run (mtime ile) al.
    items = sorted(items, key=lambda x: x[0])
    items = items[-30:]

    # Adaptive zinciri: önce varsayılan base ile başlat.
    prev_base = default_base

    rows: List[Dict[str, Any]] = []
    for _, date_key, p in items:
        perf = compute_recent_expand_performance(
            state_dir=p,
            reports_dir=reports_dir,
            adaptive_cfg=adaptive_cfg,
        )
        calc = compute_adaptive_expand_base_multiplier(
            previous_multiplier=float(prev_base),
            default_base_multiplier=float(default_base),
            performance_summary=perf,
            adaptive_cfg=adaptive_cfg,
        )
        chosen_base = float(calc.get("base_multiplier", default_base))

        rows.append(
            {
                "dir": str(p),
                "date_key": date_key,
                "perf_state": perf.get("state"),
                "trade_count": perf.get("trade_count", 0),
                "match_rate": perf.get("match_rate", 0.0),
                "chosen_base": chosen_base,
                "prev_base": float(prev_base),
                "action": calc.get("action"),
            }
        )
        prev_base = chosen_base

    # A) STATE DAĞILIMI
    cnt = Counter(r["perf_state"] for r in rows)
    N = len(rows)

    print("A) STATE DAĞILIMI")
    print("toplam_run:", N)
    for k in ["no_data", "neutral", "strong", "weak"]:
        c = cnt.get(k, 0)
        pct = (c / N * 100.0) if N else 0.0
        print(f"- {k}: {c} ({_format_pct(pct)})")

    # B) MULTIPLIER EVRİMİ
    chosen_bases = [float(r["chosen_base"]) for r in rows if r["chosen_base"] is not None]
    min_b = min(chosen_bases) if chosen_bases else default_base
    max_b = max(chosen_bases) if chosen_bases else default_base
    avg_b = mean(chosen_bases) if chosen_bases else default_base

    changed = sum(1 for r in rows if abs(float(r["chosen_base"]) - default_base) > 1e-9)

    action_cnt = Counter(r["action"] for r in rows)
    print("\nB) MULTIPLIER EVRİMİ")
    print("default_base:", default_base)
    print("chosen_base_min:", min_b)
    print("chosen_base_max:", max_b)
    print("chosen_base_avg:", avg_b)
    print("default_disi_degisik_run:", changed, " / ", N)
    print("action_counts:")
    for k, v in action_cnt.items():
        print(f"- {k}: {v}")

    # C) VERİ YETERLİLİĞİ
    avg_trade_count = mean([float(r["trade_count"]) for r in rows]) if rows else 0.0
    suff_runs = sum(1 for r in rows if int(r["trade_count"]) >= sufficient_trade_count)
    avg_match_rate = mean([float(r["match_rate"]) for r in rows]) if rows else 0.0

    print("\nC) VERİ YETERLİLİĞİ")
    print("avg_trade_count:", avg_trade_count)
    print(
        f"trade_count>={sufficient_trade_count}: {suff_runs} / {N} ({_format_pct(suff_runs / N * 100.0) if N else '0.0%'})"
    )
    print("avg_match_rate:", avg_match_rate)
    suff_match_ratio = (
        mean([float(r["match_rate"]) for r in rows if int(r["trade_count"]) >= sufficient_trade_count])
        if suff_runs > 0
        else 0.0
    )
    print("avg_match_rate_on_sufficient_trade_runs:", suff_match_ratio)

    # D) ETKİ ANALİZİ (tarihsel unified_position_decisions olmadığı için proxy)
    adaptive_changed_runs = sum(1 for r in rows if abs(float(r["chosen_base"]) - default_base) > 1e-9)
    print("\nD) ETKİ ANALİZİ (proxy)")
    print("adaptive_base_default_disi_run:", adaptive_changed_runs, "/", N)

    # E) ANOMALİLER
    consecutive_no_data = 0
    max_consecutive_no_data = 0
    consecutive_states: List[str] = []
    for r in rows:
        consecutive_states.append(r["perf_state"])
    for s in consecutive_states:
        if s == "no_data":
            consecutive_no_data += 1
            max_consecutive_no_data = max(max_consecutive_no_data, consecutive_no_data)
        else:
            consecutive_no_data = 0
    # hızlı zıplama: ardışık chosen_base delta
    jumps: List[float] = []
    for i in range(1, len(rows)):
        jumps.append(abs(float(rows[i]["chosen_base"]) - float(rows[i - 1]["chosen_base"])))
    max_jump = max(jumps) if jumps else 0.0
    print("\nE) ANOMALİLER")
    print("max_consecutive_no_data:", max_consecutive_no_data)
    print("max_abs_jump_in_chosen_base:", max_jump)

    # Compact tablo
    print("\nRUN_TABLE (özet)")
    header = [
        "idx",
        "date_key",
        "perf_state",
        "trade_count",
        "match_rate",
        "prev_base",
        "chosen_base",
        "action",
    ]
    print("\t".join(header))
    for i, r in enumerate(rows):
        print(
            "\t".join(
                [
                    str(i),
                    str(r.get("date_key") or ""),
                    str(r.get("perf_state") or ""),
                    str(int(r.get("trade_count") or 0)),
                    f"{float(r.get('match_rate') or 0.0):.3f}",
                    f"{float(r.get('prev_base') or default_base):.4f}",
                    f"{float(r.get('chosen_base') or default_base):.4f}",
                    str(r.get("action") or ""),
                ]
            )
        )


if __name__ == "__main__":
    main()

