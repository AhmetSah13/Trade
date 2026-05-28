from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from collections import Counter

try:
    from src.experiment_metadata import BASELINE_NAME as _DEFAULT_BASELINE_NAME
except Exception:
    _DEFAULT_BASELINE_NAME = "canonical_breakout_v2_paper_baseline"


logger = logging.getLogger(__name__)


UNIFIED_COLUMNS: List[str] = [
    # Kimlik
    "baseline_name",
    "experiment_name",
    "experiment_type",
    "source_script",
    "output_dir",
    # Deney tanımı
    "changed_parameter",
    "changed_from",
    "changed_to",
    "parameter_overrides",
    # Konfig
    "ticker_file",
    "universe_name",
    "period",
    "date_range_start",
    "date_range_end",
    "strategy_mode",
    "breakout_lookback",
    "volume_spike_multiplier",
    "min_recent_return",
    "breakout_buffer",
    "use_sma50_trend_filter",
    "breakout_quality_filter",
    "market_regime_filter",
    "relative_strength_filter",
    "trend_quality_filter",
    "ranking_mode",
    "exit_mode",
    "holding_days",
    "stop_loss",
    "max_positions",
    "use_portfolio_construction",
    # Sonuç
    "total_closed_trades",
    "win_rate",
    "avg_trade_return",
    "cumulative_return",
    "max_drawdown",
    "final_portfolio_value",
    # Kalite / karar
    "sample_quality_flag",
    "sample_quality_basis",
    "sample_trade_count",
    "verdict",
]


@dataclass(frozen=True)
class RunFiles:
    run_dir: str
    run_metadata_path: Optional[str]
    replay_summary_path: Optional[str]


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        if isinstance(x, str) and x.strip() == "":
            return None
        return float(x)
    except Exception:
        return None


def _safe_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    try:
        if isinstance(x, bool):
            return int(x)
        if isinstance(x, str) and x.strip() == "":
            return None
        return int(x)
    except Exception:
        return None


def _safe_bool(x: Any) -> Optional[bool]:
    if x is None:
        return None
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    if isinstance(x, str):
        s = x.strip().lower()
        if s in {"true", "1", "yes", "y", "evet"}:
            return True
        if s in {"false", "0", "no", "n", "hayır", "hayir"}:
            return False
    return None


def load_json_if_exists(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    try:
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning("JSON okunamadı (%s): %s", str(p), str(e))
        return None


def _infer_experiment_type(root: str, run_dir: str, metadata: Optional[Dict[str, Any]]) -> Optional[str]:
    if metadata and metadata.get("experiment_type"):
        try:
            return str(metadata.get("experiment_type"))
        except Exception:
            pass

    s_root = str(root).replace("\\", "/").lower()
    s_dir = str(run_dir).replace("\\", "/").lower()

    if "historical_paper_replay" in s_root or "historical_paper_replay" in s_dir:
        return "historical_replay"
    if "replay_experiments" in s_root or "replay_experiments" in s_dir:
        return "replay_experiment_runner"
    if "replay_entry_quality" in s_root or "replay_entry_quality" in s_dir:
        return "replay_entry_quality_experiments"

    return None


def _infer_experiment_name(run_dir: str, metadata: Optional[Dict[str, Any]]) -> str:
    if metadata and metadata.get("experiment_name"):
        try:
            s = str(metadata.get("experiment_name")).strip()
            if s:
                return s
        except Exception:
            pass
    return Path(run_dir).name


def _normalize_date_range(meta: Optional[Dict[str, Any]]) -> Tuple[Optional[str], Optional[str]]:
    if not meta:
        return None, None

    # Tercih edilen: date_range_start/date_range_end
    drs = meta.get("date_range_start")
    dre = meta.get("date_range_end")
    if drs or dre:
        return (str(drs) if drs is not None else None, str(dre) if dre is not None else None)

    # Alternatif: date_range (string/dict/list)
    dr = meta.get("date_range")
    if dr is None:
        return None, None
    if isinstance(dr, dict):
        start = dr.get("start") or dr.get("date_range_start") or dr.get("from")
        end = dr.get("end") or dr.get("date_range_end") or dr.get("to")
        return (str(start) if start is not None else None, str(end) if end is not None else None)
    if isinstance(dr, (list, tuple)) and len(dr) >= 2:
        return (str(dr[0]) if dr[0] is not None else None, str(dr[1]) if dr[1] is not None else None)
    if isinstance(dr, str):
        s = dr.strip()
        if ".." in s:
            a, b = s.split("..", 1)
            return (a.strip() or None, b.strip() or None)
        if "-" in s and len(s) >= 21 and " " not in s:
            # çok kaba bir fallback; yanlış pozitif istemiyoruz
            return None, None
        return None, None
    return None, None


def build_unified_row(
    root: str,
    run_dir: str,
    metadata: Optional[Dict[str, Any]],
    replay_summary: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    row: Dict[str, Any] = {k: None for k in UNIFIED_COLUMNS}

    # Kimlik
    row["baseline_name"] = (metadata or {}).get("baseline_name") or _DEFAULT_BASELINE_NAME
    row["experiment_name"] = _infer_experiment_name(run_dir, metadata)
    row["experiment_type"] = _infer_experiment_type(root, run_dir, metadata)
    row["source_script"] = (metadata or {}).get("source_script")
    row["output_dir"] = run_dir

    # Deney tanımı
    row["changed_parameter"] = (metadata or {}).get("changed_parameter")
    row["changed_from"] = (metadata or {}).get("changed_from")
    row["changed_to"] = (metadata or {}).get("changed_to")

    overrides = (metadata or {}).get("parameter_overrides")
    if overrides is not None:
        try:
            row["parameter_overrides"] = json.dumps(overrides, ensure_ascii=False, sort_keys=True)
        except Exception:
            row["parameter_overrides"] = str(overrides)

    # Konfig
    row["ticker_file"] = (metadata or {}).get("ticker_file")
    row["universe_name"] = (metadata or {}).get("universe_name")
    row["period"] = (metadata or {}).get("period")
    dr_start, dr_end = _normalize_date_range(metadata)
    row["date_range_start"] = dr_start
    row["date_range_end"] = dr_end

    row["strategy_mode"] = (metadata or {}).get("strategy_mode")
    row["breakout_lookback"] = _safe_int((metadata or {}).get("breakout_lookback"))
    row["volume_spike_multiplier"] = _safe_float((metadata or {}).get("volume_spike_multiplier"))
    row["min_recent_return"] = _safe_float((metadata or {}).get("min_recent_return"))
    row["breakout_buffer"] = _safe_float((metadata or {}).get("breakout_buffer"))
    row["use_sma50_trend_filter"] = _safe_bool((metadata or {}).get("use_sma50_trend_filter"))
    row["breakout_quality_filter"] = (metadata or {}).get("breakout_quality_filter")
    row["market_regime_filter"] = (metadata or {}).get("market_regime_filter")
    row["relative_strength_filter"] = (metadata or {}).get("relative_strength_filter")
    row["trend_quality_filter"] = (metadata or {}).get("trend_quality_filter")
    row["ranking_mode"] = (metadata or {}).get("ranking_mode")
    row["exit_mode"] = (metadata or {}).get("exit_mode")
    row["holding_days"] = _safe_int((metadata or {}).get("holding_days"))
    row["stop_loss"] = _safe_float((metadata or {}).get("stop_loss"))
    row["max_positions"] = _safe_int((metadata or {}).get("max_positions"))
    row["use_portfolio_construction"] = _safe_bool((metadata or {}).get("use_portfolio_construction"))

    # Sonuç (replay tabanlı ise replay_summary.json üzerinden)
    if replay_summary:
        row["total_closed_trades"] = _safe_int(replay_summary.get("total_closed_trades"))
        row["win_rate"] = _safe_float(replay_summary.get("win_rate"))
        row["avg_trade_return"] = _safe_float(replay_summary.get("avg_trade_return"))
        row["cumulative_return"] = _safe_float(replay_summary.get("cumulative_return"))
        row["max_drawdown"] = _safe_float(replay_summary.get("max_drawdown"))
        row["final_portfolio_value"] = _safe_float(replay_summary.get("final_portfolio_value"))

        # Kalite alanları (bazı çıktılarda replay_summary içine yazılıyor)
        row["sample_quality_flag"] = replay_summary.get("sample_quality_flag")
        row["sample_quality_basis"] = replay_summary.get("sample_quality_basis")
        row["sample_trade_count"] = _safe_int(replay_summary.get("sample_trade_count"))

    # Kalite alanları metadata'da varsa (replay_summary yoksa da doldurabilelim)
    if metadata:
        if row["sample_quality_flag"] is None and metadata.get("sample_quality_flag") is not None:
            row["sample_quality_flag"] = metadata.get("sample_quality_flag")
        if row["sample_quality_basis"] is None and metadata.get("sample_quality_basis") is not None:
            row["sample_quality_basis"] = metadata.get("sample_quality_basis")
        if row["sample_trade_count"] is None and metadata.get("sample_trade_count") is not None:
            row["sample_trade_count"] = _safe_int(metadata.get("sample_trade_count"))

        # verdict şimdilik opsiyonel/boş
        if metadata.get("verdict") is not None:
            row["verdict"] = metadata.get("verdict")

    return row


def find_run_dirs(roots: Sequence[str]) -> List[RunFiles]:
    results: List[RunFiles] = []

    seen: set[str] = set()
    for root in roots:
        r = Path(root)
        if not r.exists():
            logger.warning("Root bulunamadı: %s", str(r))
            continue
        if not r.is_dir():
            logger.warning("Root klasör değil: %s", str(r))
            continue

        for dirpath, dirnames, filenames in os.walk(str(r)):
            # çok büyük ağaçlarda yavaşlamayı azaltmak için tipik “state”/cache klasörleri yok
            _ = dirnames

            has_meta = "run_metadata.json" in filenames
            has_summary = "replay_summary.json" in filenames
            if not (has_meta or has_summary):
                continue

            d = str(Path(dirpath))
            if d in seen:
                continue
            seen.add(d)

            results.append(
                RunFiles(
                    run_dir=d,
                    run_metadata_path=str(Path(dirpath) / "run_metadata.json") if has_meta else None,
                    replay_summary_path=str(Path(dirpath) / "replay_summary.json") if has_summary else None,
                )
            )

    return results


def write_unified_csv(rows: List[Dict[str, Any]], csv_path: str) -> None:
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    normalized: List[Dict[str, Any]] = []
    for r in rows:
        row = {k: r.get(k) for k in UNIFIED_COLUMNS}
        normalized.append(row)

    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=UNIFIED_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in normalized:
            w.writerow(r)


def _format_pct(x: Any) -> str:
    v = _safe_float(x)
    if v is None:
        return ""
    return f"{v * 100.0:.2f}%"


def _format_num(x: Any, digits: int = 4) -> str:
    v = _safe_float(x)
    if v is None:
        return ""
    return f"{v:.{digits}f}"


def write_unified_markdown(rows: List[Dict[str, Any]], md_path: str, last_n: int = 12) -> None:
    out = Path(md_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    total = int(len(rows))
    type_counts = Counter([(r.get("experiment_type") or "bilinmiyor") for r in rows])
    flag_counts = Counter([(r.get("sample_quality_flag") or "yok") for r in rows])

    # “son” kayıtları dosya mtime ile yaklaşık sırala
    def _mtime(p: str) -> float:
        try:
            return float(os.path.getmtime(p))
        except Exception:
            return 0.0

    rows2 = list(rows)
    rows2.sort(key=lambda r: _mtime(str(r.get("output_dir") or "")), reverse=True)
    tail = rows2[: int(max(1, last_n))]

    evaluable_count = int(sum(1 for r in rows if r.get("sample_quality_flag") == "EVALUABLE"))

    lines: List[str] = []
    lines.append("# Unified Experiment Summary")
    lines.append("")
    lines.append(f"- Toplam run: **{total}**")
    lines.append(f"- EVALUABLE run sayısı: **{evaluable_count}**")
    lines.append("")

    lines.append("## experiment_type dağılımı")
    lines.append("")
    for k, v in sorted(type_counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0]))):
        lines.append(f"- **{k}**: {int(v)}")
    lines.append("")

    lines.append("## sample_quality_flag dağılımı")
    lines.append("")
    for k, v in sorted(flag_counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0]))):
        lines.append(f"- **{k}**: {int(v)}")
    lines.append("")

    lines.append(f"## Son {len(tail)} run (mtime bazlı yaklaşık)")
    lines.append("")
    # küçük bir tablo formatı (manuel)
    lines.append("| experiment | type | trades | win_rate | avg_return | cum_return | max_dd | sample_flag | output_dir |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for r in tail:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r.get("experiment_name") or ""),
                    str(r.get("experiment_type") or ""),
                    str(_safe_int(r.get("total_closed_trades")) or ""),
                    _format_pct(r.get("win_rate")),
                    _format_pct(r.get("avg_trade_return")),
                    _format_pct(r.get("cumulative_return")),
                    _format_pct(r.get("max_drawdown")),
                    str(r.get("sample_quality_flag") or ""),
                    str(r.get("output_dir") or ""),
                ]
            )
            + " |"
        )
    lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")


def aggregate_unified_summary(roots: Sequence[str]) -> List[Dict[str, Any]]:
    run_dirs = find_run_dirs(roots)
    logger.info("Bulunan run klasörü sayısı: %d", len(run_dirs))

    rows: List[Dict[str, Any]] = []
    for rf in run_dirs:
        meta = load_json_if_exists(rf.run_metadata_path)
        summ = load_json_if_exists(rf.replay_summary_path)

        # “root”u en iyi çabayla üret (experiment_type tahmini için)
        # Not: birden fazla root varsa, satır için en yakın root'u seçmek yerine
        # basitçe run_dir'in kendisini root olarak da verebilirdik; ama kök listesinden
        # ilk eşleşen prefiksi aramak daha tutarlı.
        chosen_root = None
        for r in roots:
            try:
                if str(Path(rf.run_dir)).lower().startswith(str(Path(r)).lower()):
                    chosen_root = r
                    break
            except Exception:
                continue
        if chosen_root is None:
            chosen_root = roots[0] if roots else rf.run_dir

        rows.append(build_unified_row(chosen_root, rf.run_dir, meta, summ))

    # Kolon setini sabitle (eksik kolon olmasın)
    normalized: List[Dict[str, Any]] = []
    for r in rows:
        normalized.append({k: r.get(k) for k in UNIFIED_COLUMNS})
    return normalized


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.unified_experiment_summary",
        description="Mevcut output klasörlerini okuyup unified CSV/MD özet üreten read-only bir aggregator.",
    )
    p.add_argument(
        "--roots",
        nargs="+",
        required=True,
        help="Taranacak output root klasörleri. Örn: outputs/historical_paper_replay outputs/replay_entry_quality",
    )
    p.add_argument(
        "--csv",
        required=True,
        help="Yazılacak unified CSV yolu. Örn: outputs/unified_experiment_summary.csv",
    )
    p.add_argument(
        "--md",
        default=None,
        help="Opsiyonel: yazılacak unified Markdown yolu. Örn: outputs/unified_experiment_summary.md",
    )
    p.add_argument(
        "--last-n",
        type=int,
        default=12,
        help="Markdown özetinde gösterilecek son run sayısı (mtime bazlı yaklaşık).",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        help="Log seviyesi. Örn: INFO, DEBUG, WARNING",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    roots = [str(Path(r)) for r in args.roots]
    rows = aggregate_unified_summary(roots)

    write_unified_csv(rows, str(args.csv))
    logger.info("Unified CSV yazıldı: %s (satır=%d)", str(args.csv), int(len(rows)))

    if args.md:
        write_unified_markdown(rows, str(args.md), last_n=int(args.last_n))
        logger.info("Unified Markdown yazıldı: %s", str(args.md))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

