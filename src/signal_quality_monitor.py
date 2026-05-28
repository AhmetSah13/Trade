from __future__ import annotations

"""
Signal Quality Feedback Loop — ilk versiyon.

Amaç:
- Paper trading sonuçlarından (trade_history + daily_equity_curve) "kalite bozuldu mu?" sorusuna
  tek bakışta cevap veren bir izleme/raporlama katmanı üretmek.
- Eksik veri varsa crash etmeden NOT_AVAILABLE ile rapor üretmek.

Not:
- Bu modül özellikle stdlib (csv/json) ile yazılmıştır; ortamda pandas kurulu olmasa da çalışsın.
"""

import argparse
import csv
import json
import math
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


NA = "NOT_AVAILABLE"

DEFAULT_STATE_DIR = Path("outputs/paper_trading/state")
DEFAULT_RESEARCH_RESULTS_DIR = Path("outputs/research_results")
DEFAULT_REPORT_MD = Path("outputs/signal_quality_report.md")
DEFAULT_REPORT_JSON = Path("outputs/signal_quality_report.json")


@dataclass
class QualityMetrics:
    # Core rolling metrics (trade-based)
    last_20_trade_return: Any = NA
    last_50_trade_return: Any = NA
    rolling_win_rate_20: Any = NA
    rolling_win_rate_50: Any = NA
    rolling_avg_trade_return_20: Any = NA
    rolling_avg_trade_return_50: Any = NA
    profit_factor_50: Any = NA
    expectancy_per_trade_50: Any = NA

    # Equity-based metrics
    current_drawdown: Any = NA
    rolling_max_drawdown_20: Any = NA  # equity curve son ~20 satır

    # Comparison metrics
    paper_vs_backtest_gap: Any = NA  # basit gap metriği (varsa)
    paper_excess_vs_spy_benchmark: Any = NA
    benchmark_return_correlation: Any = NA

    # Status
    quality_status: str = NA
    warning_reasons: List[str] = None  # type: ignore[assignment]
    missing_inputs: List[str] = None  # type: ignore[assignment]


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return [dict(r) for r in reader]
    except Exception:
        return []


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        s = str(x).strip()
        if s == "" or s.upper() == "NAN":
            return None
        return float(s)
    except Exception:
        return None


def _product_1p(rets: List[float]) -> float:
    """(1+r) çarpımı - 1."""
    v = 1.0
    for r in rets:
        v *= (1.0 + r)
    return v - 1.0


def _win_rate(rets: List[float]) -> Optional[float]:
    if not rets:
        return None
    wins = sum(1 for r in rets if r > 0)
    return wins / len(rets)


def _mean(rets: List[float]) -> Optional[float]:
    if not rets:
        return None
    return sum(rets) / len(rets)


def _profit_factor(rets: List[float]) -> Optional[float]:
    if not rets:
        return None
    pos = sum(r for r in rets if r > 0)
    neg = sum(r for r in rets if r < 0)
    if neg == 0:
        return float("inf") if pos > 0 else None
    return pos / abs(neg)


def _current_drawdown_from_equity(equity: List[float]) -> Optional[float]:
    if len(equity) < 2:
        return None
    run_max = -float("inf")
    dd_min = 0.0
    for v in equity:
        run_max = max(run_max, v)
        if run_max > 0:
            dd = (v - run_max) / run_max
            dd_min = min(dd_min, dd)
    return dd_min


def _rolling_max_drawdown(equity: List[float]) -> Optional[float]:
    """Verilen equity serisinin maksimum drawdown'u (negatif)."""
    if len(equity) < 2:
        return None
    run_max = -float("inf")
    dd_min = 0.0
    for v in equity:
        run_max = max(run_max, v)
        if run_max > 0:
            dd = (v - run_max) / run_max
            dd_min = min(dd_min, dd)
    return dd_min


def _extract_trade_returns(trade_rows: List[Dict[str, str]]) -> Tuple[List[float], List[str], Dict[str, Any]]:
    missing: List[str] = []
    meta: Dict[str, Any] = {
        "input_trade_history_columns": [],
        "return_source_used": None,
        "return_sources_used": [],
        "return_count": 0,
        "missing_return_count": 0,
        "fallback_used": False,
    }
    if not trade_rows:
        missing.append("trade_history.csv boş veya yok.")
        return [], missing, meta
    cols = list((trade_rows[0] or {}).keys())
    meta["input_trade_history_columns"] = cols
    # Öncelik: realized_return; yoksa return_pct; yoksa entry/exit fiyatından türet.
    col = "realized_return" if "realized_return" in cols else "return_pct" if "return_pct" in cols else None
    source = ""
    if col is not None:
        source = col
    elif "entry_price" in cols and "exit_price" in cols:
        source = "entry_exit_price"
        meta["fallback_used"] = True
        missing.append("trade_history.csv getirileri entry_price/exit_price fallback ile türetildi.")
    else:
        missing.append("trade_history.csv içinde realized_return/return_pct yok ve entry_price/exit_price fallback uygulanamadı.")
        return [], missing, meta

    meta["return_source_used"] = source
    meta["return_sources_used"] = [source]
    rets: List[float] = []
    missing_count = 0
    for r in trade_rows:
        v: Optional[float]
        if source == "entry_exit_price":
            entry = _safe_float(r.get("entry_price"))
            exit_ = _safe_float(r.get("exit_price"))
            if entry is None or exit_ is None or entry <= 0:
                missing_count += 1
                continue
            v = (exit_ / entry) - 1.0
        else:
            v = _safe_float(r.get(col))
        if v is None:
            missing_count += 1
            continue
        rets.append(v)
    meta["return_count"] = int(len(rets))
    meta["missing_return_count"] = int(missing_count)
    if not rets:
        missing.append("trade_history.csv içinde geçerli getiri değeri bulunamadı.")
    return rets, missing, meta


def _extract_equity_curve(equity_rows: List[Dict[str, str]]) -> Tuple[List[float], List[str]]:
    missing: List[str] = []
    if not equity_rows:
        missing.append("daily_equity_curve.csv boş veya yok.")
        return [], missing
    # equity kolonu bekleniyor
    if "equity" not in equity_rows[0]:
        missing.append("daily_equity_curve.csv içinde equity kolonu yok.")
        return [], missing
    eq: List[float] = []
    for r in equity_rows:
        v = _safe_float(r.get("equity"))
        if v is None:
            continue
        eq.append(v)
    if len(eq) < 2:
        missing.append("daily_equity_curve.csv equity serisi hesaplamak için yetersiz.")
    return eq, missing


def _paper_vs_backtest_gap(
    research_rows: List[Dict[str, str]],
    paper_last_50_return: Optional[float],
) -> Tuple[Any, List[str]]:
    missing: List[str] = []
    if not research_rows:
        missing.append("walk_forward_results.csv bulunamadı veya boş; paper_vs_backtest_gap hesaplanamadı.")
        return NA, missing
    # Basit beklenti: WF excess_vs_spy veya cumulative_return ortalaması
    col = "excess_vs_spy" if "excess_vs_spy" in research_rows[0] else "test_excess_vs_spy" if "test_excess_vs_spy" in research_rows[0] else None
    if col is None:
        col = "cumulative_return" if "cumulative_return" in research_rows[0] else None
    if col is None:
        missing.append("walk_forward_results.csv içinde excess_vs_spy/cumulative_return yok.")
        return NA, missing
    vals: List[float] = []
    for r in research_rows:
        v = _safe_float(r.get(col))
        if v is None:
            continue
        vals.append(v)
    if not vals:
        missing.append("walk_forward_results.csv beklenen metrik değerleri boş.")
        return NA, missing
    expected = sum(vals) / len(vals)
    if paper_last_50_return is None:
        missing.append("paper_last_50_trade_return yok; gap hesaplanamadı.")
        return NA, missing
    # Gap: paper - expected (aynı ölçekte değilse bile yön/bozulma sinyali verir)
    return float(paper_last_50_return - expected), missing


def decide_quality_status(
    trade_returns: List[float],
    current_dd: Optional[float],
    last20: Optional[float],
    last50: Optional[float],
    wr20: Optional[float],
    wr50: Optional[float],
    pf50: Optional[float],
    exp50: Optional[float],
    gap: Optional[float],
) -> Tuple[str, List[str]]:
    reasons: List[str] = []

    # Örneklem yetersizliği
    if len(trade_returns) < 20:
        reasons.append("insufficient_sample_size: trade_count < 20")
        return "WATCH", reasons

    # Sert durdurma koşulları
    if current_dd is not None and current_dd < -0.20:
        reasons.append("current_drawdown_exceeds_threshold: current_drawdown < -0.20")
        return "SUSPEND_REVIEW", reasons
    if last20 is not None and last20 < -0.05:
        reasons.append("last_20_trade_return_negative: last_20_trade_return < -0.05")
        # daha yumuşak: degrade, ek koşullarla suspend
    if last50 is not None and last50 < -0.10:
        reasons.append("last_50_trade_return_negative: last_50_trade_return < -0.10")
        return "SUSPEND_REVIEW", reasons

    # Degrade koşulları
    degraded_flags = 0
    if wr20 is not None and wr20 < 0.40:
        reasons.append("rolling_win_rate_20_below_threshold: < 0.40")
        degraded_flags += 1
    if wr50 is not None and wr50 < 0.42:
        reasons.append("rolling_win_rate_50_below_threshold: < 0.42")
        degraded_flags += 1
    if pf50 is not None and (not math.isinf(pf50)) and pf50 < 0.90:
        reasons.append("profit_factor_50_below_threshold: < 0.90")
        degraded_flags += 1
    if exp50 is not None and exp50 < 0.0:
        reasons.append("expectancy_per_trade_50_negative: < 0")
        degraded_flags += 1
    if gap is not None and gap < -0.05:
        reasons.append("paper_diverging_from_backtest_expectation: gap < -0.05")
        degraded_flags += 1
    if current_dd is not None and current_dd < -0.12:
        reasons.append("drawdown_elevated: current_drawdown < -0.12")
        degraded_flags += 1

    if degraded_flags >= 2:
        return "DEGRADED", reasons
    if degraded_flags == 1 or (last20 is not None and last20 < 0.0):
        if last20 is not None and last20 < 0.0:
            reasons.append("last_20_trade_return_negative: < 0")
        return "WATCH", reasons
    return "HEALTHY", reasons


def compute_quality_metrics(
    state_dir: Path = DEFAULT_STATE_DIR,
    research_results_dir: Path = DEFAULT_RESEARCH_RESULTS_DIR,
) -> QualityMetrics:
    m, _ = compute_quality_metrics_with_meta(
        state_dir=state_dir,
        research_results_dir=research_results_dir,
    )
    return m


def compute_quality_metrics_with_meta(
    state_dir: Path = DEFAULT_STATE_DIR,
    research_results_dir: Path = DEFAULT_RESEARCH_RESULTS_DIR,
) -> Tuple[QualityMetrics, Dict[str, Any]]:
    trade_rows = _read_csv_rows(state_dir / "trade_history.csv")
    equity_rows = _read_csv_rows(state_dir / "daily_equity_curve.csv")
    wf_rows = _read_csv_rows(research_results_dir / "walk_forward_results.csv")

    trade_returns, miss_tr, trade_meta = _extract_trade_returns(trade_rows)
    equity, miss_eq = _extract_equity_curve(equity_rows)

    missing_inputs = miss_tr + miss_eq

    m = QualityMetrics()
    m.warning_reasons = []
    m.missing_inputs = missing_inputs

    # Rolling trade metrics
    if trade_returns:
        last20_rets = trade_returns[-20:]
        last50_rets = trade_returns[-50:]
        m.last_20_trade_return = _product_1p(last20_rets) if len(last20_rets) == 20 else NA
        m.last_50_trade_return = _product_1p(last50_rets) if len(last50_rets) == 50 else NA
        m.rolling_win_rate_20 = _win_rate(last20_rets) if len(last20_rets) == 20 else NA
        m.rolling_win_rate_50 = _win_rate(last50_rets) if len(last50_rets) == 50 else NA
        m.rolling_avg_trade_return_20 = _mean(last20_rets) if len(last20_rets) == 20 else NA
        m.rolling_avg_trade_return_50 = _mean(last50_rets) if len(last50_rets) == 50 else NA
        m.profit_factor_50 = _profit_factor(last50_rets) if len(last50_rets) == 50 else NA
        m.expectancy_per_trade_50 = _mean(last50_rets) if len(last50_rets) == 50 else NA

    # Equity metrics
    current_dd = _current_drawdown_from_equity(equity) if equity else None
    m.current_drawdown = current_dd if current_dd is not None else NA
    if equity and len(equity) >= 20:
        m.rolling_max_drawdown_20 = _rolling_max_drawdown(equity[-20:])
    else:
        m.rolling_max_drawdown_20 = NA

    # Comparison metric (paper vs backtest)
    paper_last_50 = None if m.last_50_trade_return is NA else float(m.last_50_trade_return)
    gap_val, miss_gap = _paper_vs_backtest_gap(wf_rows, paper_last_50)
    m.paper_vs_backtest_gap = gap_val
    m.missing_inputs.extend(miss_gap)

    # Benchmark metric (paper vs SPY benchmark report) — opsiyonel
    bench_path = Path("outputs/paper_benchmark_report.json")
    bench_excess = None
    bench_corr = None
    if bench_path.exists() and bench_path.stat().st_size > 0:
        try:
            bench = json.loads(bench_path.read_text(encoding="utf-8"))
            m.paper_excess_vs_spy_benchmark = bench.get("paper_excess_vs_spy", NA)
            m.benchmark_return_correlation = bench.get("daily_return_correlation", NA)
            if m.paper_excess_vs_spy_benchmark is not NA:
                bench_excess = float(m.paper_excess_vs_spy_benchmark)
            if m.benchmark_return_correlation is not NA:
                bench_corr = float(m.benchmark_return_correlation)
        except Exception:  # pylint: disable=broad-except
            m.missing_inputs.append("paper_benchmark_report.json okunamadı; benchmark metrikleri atlandı.")
    else:
        m.missing_inputs.append("paper_benchmark_report.json yok; benchmark metrikleri atlandı.")

    # Status
    status, reasons = decide_quality_status(
        trade_returns=trade_returns,
        current_dd=current_dd,
        last20=None if m.last_20_trade_return is NA else float(m.last_20_trade_return),
        last50=None if m.last_50_trade_return is NA else float(m.last_50_trade_return),
        wr20=None if m.rolling_win_rate_20 is NA else float(m.rolling_win_rate_20),
        wr50=None if m.rolling_win_rate_50 is NA else float(m.rolling_win_rate_50),
        pf50=None if m.profit_factor_50 is NA else float(m.profit_factor_50),
        exp50=None if m.expectancy_per_trade_50 is NA else float(m.expectancy_per_trade_50),
        gap=None if gap_val is NA else float(gap_val),
    )
    m.quality_status = status
    m.warning_reasons = reasons
    report_meta = {
        "state_dir": str(state_dir),
        "input_trade_history_path": str(state_dir / "trade_history.csv"),
        "input_trade_history_columns": list(trade_meta.get("input_trade_history_columns") or []),
        "return_source_used": trade_meta.get("return_source_used"),
        "return_sources_used": list(trade_meta.get("return_sources_used") or []),
        "return_count": int(trade_meta.get("return_count") or 0),
        "missing_return_count": int(trade_meta.get("missing_return_count") or 0),
        "fallback_used": bool(trade_meta.get("fallback_used", False)),
    }
    return m, report_meta


def write_signal_quality_report(
    state_dir: Path = DEFAULT_STATE_DIR,
    research_results_dir: Path = DEFAULT_RESEARCH_RESULTS_DIR,
    md_path: Path = DEFAULT_REPORT_MD,
    json_path: Path = DEFAULT_REPORT_JSON,
) -> QualityMetrics:
    m, report_meta = compute_quality_metrics_with_meta(
        state_dir=state_dir,
        research_results_dir=research_results_dir,
    )

    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    # Markdown
    lines: List[str] = []
    lines.append("# Signal Quality Report")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"- **Quality Status:** {m.quality_status}")
    if m.warning_reasons:
        lines.append(f"- **Primary Warning(s):** {', '.join(m.warning_reasons[:3])}")
    else:
        lines.append("- **Primary Warning(s):** —")
    lines.append("")

    lines.append("## Core Metrics")
    lines.append("")
    for k in [
        "last_20_trade_return",
        "last_50_trade_return",
        "rolling_win_rate_20",
        "rolling_win_rate_50",
        "rolling_avg_trade_return_20",
        "rolling_avg_trade_return_50",
        "profit_factor_50",
        "expectancy_per_trade_50",
        "current_drawdown",
        "rolling_max_drawdown_20",
        "paper_vs_backtest_gap",
        "paper_excess_vs_spy_benchmark",
        "benchmark_return_correlation",
    ]:
        lines.append(f"- {k}: {getattr(m, k)}")
    lines.append("")

    lines.append("## Warning Reasons")
    lines.append("")
    if m.warning_reasons:
        for r in m.warning_reasons:
            lines.append(f"- {r}")
    else:
        lines.append("- —")
    lines.append("")

    lines.append("## Comparison to Expected Performance")
    lines.append("")
    lines.append("- paper_vs_backtest_gap, walk_forward_results.csv içindeki beklenen excess/return ile paper son 50 trade getirisi arasında basit farktır (ölçek bire bir aynı olmayabilir; yönsel sinyal olarak kullanılır).")
    lines.append("")

    lines.append("## Missing Inputs")
    lines.append("")
    if m.missing_inputs:
        for mi in sorted(set([x for x in m.missing_inputs if x])):
            lines.append(f"- {mi}")
    else:
        lines.append("- —")
    lines.append("")

    lines.append("## Recommended Action")
    lines.append("")
    if m.quality_status == "HEALTHY":
        lines.append("- continue paper (normal güven seviyesi)")
    elif m.quality_status == "WATCH":
        lines.append("- reduce confidence (daha sık izleme; örneklem artır)")
    elif m.quality_status == "DEGRADED":
        lines.append("- pause expansion (riskleri azalt; parametre/edge kontrolü yap)")
    else:
        lines.append("- pause new signals for review (yeni pozisyon açmayı durdur; edge varsayımlarını yeniden doğrula)")
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")

    # JSON
    payload = {
        "timestamp_utc": _now_utc_iso(),
        "state_dir": str(report_meta.get("state_dir") or state_dir),
        "research_results_dir": str(research_results_dir),
        "input_trade_history_path": report_meta.get("input_trade_history_path"),
        "input_trade_history_columns": report_meta.get("input_trade_history_columns") or [],
        "return_source_used": report_meta.get("return_source_used"),
        "return_sources_used": report_meta.get("return_sources_used") or [],
        "return_count": int(report_meta.get("return_count") or 0),
        "missing_return_count": int(report_meta.get("missing_return_count") or 0),
        "fallback_used": bool(report_meta.get("fallback_used", False)),
        "metrics": asdict(m),
        "schema_version": "signal_quality_v1",
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return m


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Signal Quality Monitor (Phase 3 feedback loop).")
    p.add_argument("--state-dir", type=str, default=str(DEFAULT_STATE_DIR))
    p.add_argument("--research-results-dir", type=str, default=str(DEFAULT_RESEARCH_RESULTS_DIR))
    p.add_argument("--out-md", type=str, default=str(DEFAULT_REPORT_MD))
    p.add_argument("--out-json", type=str, default=str(DEFAULT_REPORT_JSON))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    write_signal_quality_report(
        state_dir=Path(args.state_dir),
        research_results_dir=Path(args.research_results_dir),
        md_path=Path(args.out_md),
        json_path=Path(args.out_json),
    )
    print(f"Signal Quality Report yazıldı: {args.out_md}")
    print(f"JSON özet: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

