from __future__ import annotations

"""
Paper vs Benchmark / Excess Tracking (ilk versiyon).

Amaç:
- Paper equity curve ile aynı dönemde SPY benchmark performansını kıyaslayıp
  paper_excess_vs_spy üretmek.
- Graceful degradation: paper equity yoksa veya benchmark verisi çekilemezse crash etmez.

Çıktılar:
- outputs/paper_benchmark_report.md
- outputs/paper_benchmark_report.json
"""

import argparse
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


NA = "NOT_AVAILABLE"

DEFAULT_STATE_DIR = Path("outputs/paper_trading/state")
DEFAULT_EQUITY_CURVE = DEFAULT_STATE_DIR / "daily_equity_curve.csv"
DEFAULT_OUT_MD = Path("outputs/paper_benchmark_report.md")
DEFAULT_OUT_JSON = Path("outputs/paper_benchmark_report.json")


@dataclass
class PaperBenchmarkSummary:
    paper_cumulative_return: Any = NA
    spy_cumulative_return: Any = NA
    paper_excess_vs_spy: Any = NA
    daily_return_correlation: Any = NA
    date_range: Dict[str, Any] = None  # type: ignore[assignment]
    missing_inputs: List[str] = None  # type: ignore[assignment]
    generated_at_utc: str = ""
    comment: str = ""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_paper_equity_curve(path: Path) -> Tuple[Any, Any, Any, Any, List[str]]:
    """
    Döner: (paper_return, start_date, end_date, row_count, missing_inputs)
    """
    missing: List[str] = []
    if not path.exists() or path.stat().st_size == 0:
        missing.append("paper daily_equity_curve.csv yok veya boş.")
        return NA, NA, NA, NA, missing

    # pandas ile okuma
    try:
        df = pd.read_csv(path)
    except Exception:
        missing.append("paper daily_equity_curve.csv okunamadı.")
        return NA, NA, NA, NA, missing
    if df.empty or "equity" not in df.columns:
        missing.append("paper daily_equity_curve.csv içinde equity kolonu yok/boş.")
        return NA, NA, NA, len(df) if df is not None else NA, missing
    date_col = "date" if "date" in df.columns else None
    if date_col is None:
        missing.append("paper daily_equity_curve.csv içinde date kolonu yok.")
        return NA, NA, NA, len(df), missing
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    eq_series = pd.to_numeric(df["equity"], errors="coerce").dropna()
    row_count = int(eq_series.shape[0])
    if df.empty or eq_series.empty or len(eq_series) < 2:
        missing.append("paper equity serisi yetersiz (en az 2 satır gerekli).")
        return NA, NA, NA, row_count, missing
    start_date = str(df[date_col].iloc[0].date())
    end_date = str(df[date_col].iloc[-1].date())
    first = float(eq_series.iloc[0])
    last = float(eq_series.iloc[-1])
    if first <= 0:
        missing.append("paper equity başlangıç değeri geçersiz.")
        return NA, start_date, end_date, row_count, missing
    paper_return = last / first - 1.0
    return paper_return, start_date, end_date, row_count, missing


def _fetch_spy_close_series(period: str = "max") -> Tuple[Any, List[str]]:
    """
    SPY kapanış serisini data store (benchmarks) üzerinden yükler. Başarısızsa (NA, missing_inputs) döndürür.
    """
    missing: List[str] = []
    try:
        from .data_pipeline.market_data_store import load_benchmark_tickers_from_store

        bench = load_benchmark_tickers_from_store(["SPY"], period=period)
        df = bench.get("SPY")
        if df is not None and not df.empty and "Close" in df.columns and len(df) >= 2:
            df = df.sort_index().dropna(subset=["Close"])
            if not df.empty:
                return df["Close"], missing
        missing.append("store_missing_spy: SPY verisi store'da yok veya yetersiz.")
    except Exception as e:  # pylint: disable=broad-except
        missing.append(f"store_failed_for_spy: {e}")
    return NA, missing


def _compute_spy_return_for_range(spy_close: Any, start_date: str, end_date: str) -> Tuple[Any, List[str]]:
    missing: List[str] = []
    if spy_close is NA:
        missing.append("SPY close serisi yok.")
        return NA, missing
    try:
        s = spy_close.copy()
        s.index = pd.to_datetime(s.index, errors="coerce").tz_localize(None)
        s = s.sort_index()
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        s2 = s[(s.index >= start) & (s.index <= end)]
        if s2.empty or len(s2) < 2:
            missing.append("SPY date range içinde yeterli veri yok.")
            return NA, missing
        first = float(s2.iloc[0])
        last = float(s2.iloc[-1])
        if first <= 0:
            missing.append("SPY başlangıç Close geçersiz.")
            return NA, missing
        return last / first - 1.0, missing
    except Exception:
        missing.append("SPY return hesaplanırken hata oluştu.")
        return NA, missing


def _compute_daily_return_correlation(
    paper_equity_path: Path,
    spy_close: Any,
    start_date: str,
    end_date: str,
) -> Tuple[Any, List[str]]:
    missing: List[str] = []
    if spy_close is NA:
        missing.append("SPY close serisi yok; korelasyon hesaplanamadı.")
        return NA, missing
    try:
        paper = pd.read_csv(paper_equity_path)
        if paper.empty or "date" not in paper.columns or "equity" not in paper.columns:
            missing.append("paper daily_equity_curve.csv şeması korelasyon için yetersiz.")
            return NA, missing
        paper["date"] = pd.to_datetime(paper["date"], errors="coerce").dt.normalize()
        paper = paper.dropna(subset=["date"])
        paper = paper.sort_values("date")
        paper = paper[(paper["date"] >= pd.Timestamp(start_date)) & (paper["date"] <= pd.Timestamp(end_date))]
        if len(paper) < 5:
            missing.append("korelasyon için yeterli paper gün sayısı yok (>=5).")
            return NA, missing
        paper_ret = pd.to_numeric(paper["equity"], errors="coerce").pct_change().dropna()
        spy = spy_close.copy()
        spy.index = pd.to_datetime(spy.index, errors="coerce").tz_localize(None)
        spy = spy.sort_index()
        spy = spy[(spy.index >= pd.Timestamp(start_date)) & (spy.index <= pd.Timestamp(end_date))]
        spy_ret = spy.pct_change().dropna()
        merged = pd.merge(
            pd.DataFrame({"date": paper["date"].iloc[1:].values, "paper_ret": paper_ret.values}),
            pd.DataFrame({"date": spy_ret.index.normalize().values, "spy_ret": spy_ret.values}),
            on="date",
            how="inner",
        )
        if len(merged) < 5:
            missing.append("korelasyon için yeterli örtüşen gün yok (>=5).")
            return NA, missing
        corr = merged["paper_ret"].corr(merged["spy_ret"])
        return float(corr) if corr == corr else NA, missing
    except Exception:
        missing.append("korelasyon hesaplanırken hata oluştu.")
        return NA, missing


def run_paper_benchmark_analysis(
    paper_equity_path: Path = DEFAULT_EQUITY_CURVE,
) -> PaperBenchmarkSummary:
    out = PaperBenchmarkSummary(
        date_range={},
        missing_inputs=[],
        generated_at_utc=_now_iso(),
    )

    paper_ret, start_date, end_date, row_count, miss = _load_paper_equity_curve(paper_equity_path)
    out.paper_cumulative_return = paper_ret
    out.date_range = {"start": start_date, "end": end_date}
    out.missing_inputs.extend(miss)

    if start_date is NA or end_date is NA or paper_ret is NA:
        out.comment = "Paper equity verisi yetersiz; benchmark kıyası yapılamadı."
        return out

    if row_count is not NA:
        try:
            if int(row_count) < 5:
                out.missing_inputs.append("uyarı: equity veri sayısı < 5 (benchmark metrikleri kararsız olabilir).")
        except Exception:
            pass

    spy_close, miss2 = _fetch_spy_close_series(period="max")
    out.missing_inputs.extend(miss2)
    spy_ret, miss3 = _compute_spy_return_for_range(spy_close, start_date, end_date)
    out.spy_cumulative_return = spy_ret
    out.missing_inputs.extend(miss3)

    if spy_ret is not NA:
        try:
            out.paper_excess_vs_spy = float(out.paper_cumulative_return) - float(out.spy_cumulative_return)
        except Exception:
            out.paper_excess_vs_spy = NA
    else:
        out.paper_excess_vs_spy = NA

    corr, miss4 = _compute_daily_return_correlation(paper_equity_path, spy_close, start_date, end_date)
    out.daily_return_correlation = corr
    out.missing_inputs.extend(miss4)

    # Yorum
    if out.paper_excess_vs_spy is NA:
        out.comment = "Benchmark verisi eksik veya hesaplanamadı; paper performansı benchmark’a göre ölçülemedi."
    else:
        ex = float(out.paper_excess_vs_spy)
        if ex > 0.0:
            out.comment = "Paper benchmark’ı geçti (pozitif excess)."
        elif ex < 0.0:
            out.comment = "Paper benchmark’ın gerisinde (negatif excess)."
        else:
            out.comment = "Paper benchmark ile başa baş (excess ~ 0)."
    return out


def write_outputs(
    summary: PaperBenchmarkSummary,
    out_md: Path = DEFAULT_OUT_MD,
    out_json: Path = DEFAULT_OUT_JSON,
) -> None:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # JSON
    payload = asdict(summary)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown
    lines: List[str] = []
    lines.append("# Paper Benchmark Report")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"- generated_at_utc: {summary.generated_at_utc}")
    lines.append(f"- date_range: {summary.date_range}")
    lines.append(f"- comment: {summary.comment or '—'}")
    lines.append("")
    lines.append("## Core Metrics")
    lines.append("")
    lines.append(f"- paper_cumulative_return: {summary.paper_cumulative_return}")
    lines.append(f"- spy_cumulative_return: {summary.spy_cumulative_return}")
    lines.append(f"- paper_excess_vs_spy: {summary.paper_excess_vs_spy}")
    lines.append(f"- daily_return_correlation: {summary.daily_return_correlation}")
    lines.append("")
    lines.append("## Missing Inputs")
    lines.append("")
    if summary.missing_inputs:
        for m in sorted(set([x for x in summary.missing_inputs if x])):
            lines.append(f"- {m}")
    else:
        lines.append("- —")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paper vs SPY benchmark analysis")
    p.add_argument("--paper-equity", type=str, default=str(DEFAULT_EQUITY_CURVE))
    p.add_argument("--out-md", type=str, default=str(DEFAULT_OUT_MD))
    p.add_argument("--out-json", type=str, default=str(DEFAULT_OUT_JSON))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_paper_benchmark_analysis(paper_equity_path=Path(args.paper_equity))
    write_outputs(summary, out_md=Path(args.out_md), out_json=Path(args.out_json))
    print(f"paper_benchmark_report.md yazıldı: {args.out_md}")
    print(f"paper_benchmark_report.json yazıldı: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

