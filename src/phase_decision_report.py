from __future__ import annotations

"""
Phase Decision Report.

Faz 1 (Edge Validation) ve Faz 3 (Paper Trading Readiness) için mevcut çıktı dosyalarını
okuyup, tek bir GO / NO-GO / WATCH / WAIT raporu üretir.
Eksik veri durumunda graceful degradation uygular; metrik yoksa NOT_AVAILABLE yazar.
"""

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import yaml

from .validation_framework import _compute_regime_consistency_score
from config.paths import VALIDATION_RULES


DEFAULT_RESEARCH_RESULTS_DIR = Path("outputs/research_results")
DEFAULT_STATE_DIR = Path("outputs/paper_trading/state")
DEFAULT_REPORT_MD = Path("outputs/phase_decision_report.md")
DEFAULT_REPORT_JSON = Path("outputs/phase_decision_report.json")


def _load_validation_rules() -> dict:
    with open(VALIDATION_RULES, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_rules = _load_validation_rules()
_phase = (_rules or {}).get("phase_thresholds") or {}

# Faz 1 eşikleri — kaynak: configs/validation_rules.yaml
MIN_TRADES_PHASE1 = int(_phase["min_trades_phase1"])
MAX_DRAWDOWN_ABS_PHASE1 = float(_phase["max_drawdown_abs_phase1"])  # %30
MIN_OOS_EXCESS_PHASE1 = float(_phase["min_oos_excess_phase1"])
MIN_REGIME_CONSISTENCY = float(_phase["min_regime_consistency"])
MIN_PARAM_ROBUSTNESS = float(_phase["min_param_robustness"])

# Faz 3 eşikleri — kaynak: configs/validation_rules.yaml
MIN_TRADES_PHASE3 = int(_phase["min_trades_phase3"])
MAX_DRAWDOWN_ABS_PHASE3 = float(_phase["max_drawdown_abs_phase3"])
MIN_PAPER_EXCESS = float(_phase["min_paper_excess"])
MIN_PAPER_WF_CORR = float(_phase["min_paper_wf_corr"])
MAX_EXCESS_DIFF = float(_phase["max_excess_diff"])  # backtest vs paper excess farkı


NA = "NOT_AVAILABLE"


@dataclass
class Phase1Metrics:
    oos_excess_vs_spy: Any = NA
    trade_count: Any = NA
    max_drawdown: Any = NA
    regime_consistency_score: Any = NA
    param_robustness_score: Any = NA
    cost_adjusted_return: Any = NA
    loto_worst_excess_vs_spy: Any = NA
    loto_median_excess_vs_spy: Any = NA
    loto_performance_drop_95pct: Any = NA
    loto_failure_rate: Any = NA
    decision: str = NA
    notes: str = ""


@dataclass
class Phase3Metrics:
    paper_cumulative_return: Any = NA
    paper_max_drawdown: Any = NA
    paper_trade_count: Any = NA
    paper_win_rate: Any = NA
    backtest_excess_vs_spy: Any = NA
    paper_excess_vs_spy: Any = NA
    paper_cumulative_return_benchmark: Any = NA
    spy_cumulative_return_benchmark: Any = NA
    paper_excess_vs_spy_benchmark: Any = NA
    daily_return_correlation_benchmark: Any = NA
    backtest_paper_correlation: Any = NA
    excess_diff: Any = NA
    decision: str = NA
    notes: str = ""


@dataclass
class PhaseDecisionSummary:
    phase1: Phase1Metrics
    phase3: Phase3Metrics
    overall_recommendation: str


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # pylint: disable=broad-except
        return pd.DataFrame()


def _max_drawdown_from_equity(df: pd.DataFrame, equity_col: str = "equity") -> Optional[float]:
    if df is None or df.empty or equity_col not in df.columns:
        return None
    eq = pd.to_numeric(df[equity_col], errors="coerce").dropna()
    if eq.empty:
        return None
    run = eq.cummax()
    dd = (eq - run) / run.replace(0, float("nan"))
    return float(dd.min())


def compute_phase1_metrics(research_results_dir: Path = DEFAULT_RESEARCH_RESULTS_DIR) -> Phase1Metrics:
    wf = _safe_read_csv(research_results_dir / "walk_forward_results.csv")
    regime_df = _safe_read_csv(research_results_dir / "regime_analysis.csv")
    param_df = _safe_read_csv(research_results_dir / "parameter_robustness.csv")

    m = Phase1Metrics()
    notes: list[str] = []

    if not wf.empty:
        # OOS excess ve trade_count: test dönemlerinin ortalaması
        excess_col = None
        for c in ("excess_vs_spy", "test_excess_vs_spy"):
            if c in wf.columns:
                excess_col = c
                break
        if excess_col:
            m.oos_excess_vs_spy = float(pd.to_numeric(wf[excess_col], errors="coerce").mean())
        tc_col = None
        for c in ("test_total_trades", "total_trades"):
            if c in wf.columns:
                tc_col = c
                break
        if tc_col:
            m.trade_count = int(pd.to_numeric(wf[tc_col], errors="coerce").sum())
        dd_col = None
        for c in ("test_max_drawdown", "max_drawdown"):
            if c in wf.columns:
                dd_col = c
                break
        if dd_col:
            m.max_drawdown = float(pd.to_numeric(wf[dd_col], errors="coerce").min())
    else:
        notes.append("walk_forward_results.csv bulunamadı veya boş.")

    if not regime_df.empty:
        try:
            m.regime_consistency_score = _compute_regime_consistency_score(regime_df)
        except Exception:  # pylint: disable=broad-except
            notes.append("regime_consistency_score hesaplanamadı.")
    else:
        notes.append("regime_analysis.csv bulunamadı veya boş.")

    if not param_df.empty and "robustness_score" in param_df.columns:
        m.param_robustness_score = float(pd.to_numeric(param_df["robustness_score"], errors="coerce").mean())
    else:
        notes.append("parameter_robustness.csv bulunamadı veya robustness_score kolonu yok.")

    # Transaction cost sonrası performans: varsa after_costs_return kolonu
    if not wf.empty:
        for c in ("after_costs_return", "test_after_costs_return"):
            if c in wf.columns:
                m.cost_adjusted_return = float(pd.to_numeric(wf[c], errors="coerce").mean())
                break
        if m.cost_adjusted_return is NA:
            notes.append("walk_forward_results.csv içinde after_costs_return benzeri kolon bulunamadı.")
    else:
        notes.append("transaction cost sonrası metrikler yok (WF boş).")

    # LOTO metrikleri (leave_one_ticker_out_results.csv varsa)
    loto_path = Path("outputs/leave_one_ticker_out_results.csv")
    if loto_path.exists() and loto_path.stat().st_size > 0:
        try:
            loto_df = pd.read_csv(loto_path)
            if not loto_df.empty and "excess_vs_spy" in loto_df.columns:
                # Baseline satır: excluded_ticker == "NONE"
                base = loto_df[loto_df.get("excluded_ticker", "") == "NONE"]
                others = loto_df[loto_df.get("excluded_ticker", "") != "NONE"]
                if not others.empty:
                    excess_vals = pd.to_numeric(others["excess_vs_spy"], errors="coerce").dropna()
                    if not excess_vals.empty:
                        m.loto_worst_excess_vs_spy = float(excess_vals.min())
                        m.loto_median_excess_vs_spy = float(excess_vals.median())
                        # Failure rate: excess_vs_spy < 0 olan LOTO koşulları oranı
                        m.loto_failure_rate = float((excess_vals < 0).sum() / len(excess_vals))
                if "performance_drop_vs_baseline" in loto_df.columns:
                    drops = pd.to_numeric(loto_df[loto_df.get("excluded_ticker", "") != "NONE"]["performance_drop_vs_baseline"], errors="coerce").dropna()
                    if not drops.empty:
                        m.loto_performance_drop_95pct = float(drops.quantile(0.95))
        except Exception:  # pylint: disable=broad-except
            notes.append("leave_one_ticker_out_results.csv okunamadı; LOTO metrikleri atlandı.")
    else:
        notes.append("leave_one_ticker_out_results.csv yok; LOTO metrikleri atlandı.")

    m.decision = decide_phase1(m)
    m.notes = " ".join(notes)
    return m


def decide_phase1(m: Phase1Metrics) -> str:
    """PASS / WATCH / FAIL kararı, basit ama şeffaf kurallarla."""
    # Eksik temel metrikler → WATCH
    if m.oos_excess_vs_spy is NA or m.trade_count is NA or m.max_drawdown is NA:
        return "WATCH"

    try:
        trades = int(m.trade_count)
        dd = float(m.max_drawdown)
        excess = float(m.oos_excess_vs_spy)
        cost_ret = None if m.cost_adjusted_return is NA else float(m.cost_adjusted_return)
    except Exception:  # pylint: disable=broad-except
        return "WATCH"

    # Çok az trade → WATCH
    if trades < MIN_TRADES_PHASE1:
        return "WATCH"
    # Çok derin drawdown → FAIL
    if dd < -abs(MAX_DRAWDOWN_ABS_PHASE1):
        return "FAIL"
    # OOS excess negatif → FAIL
    if excess < MIN_OOS_EXCESS_PHASE1:
        return "FAIL"
    # Cost sonrası getiri negatif ise → WATCH (henüz FAIL demek için erken)
    if cost_ret is not None and cost_ret < 0:
        return "WATCH"

    # Rejim / parametre sinyali zayıfsa → WATCH, aksi halde PASS
    try:
        reg = None if m.regime_consistency_score is NA else float(m.regime_consistency_score)
        rob = None if m.param_robustness_score is NA else float(m.param_robustness_score)
    except Exception:  # pylint: disable=broad-except
        reg = rob = None

    if (reg is not None and reg < MIN_REGIME_CONSISTENCY) or (rob is not None and rob < MIN_PARAM_ROBUSTNESS):
        return "WATCH"

    # LOTO metrikleri: edge birkaç ticker'a aşırı bağımlı mı?
    try:
        loto_fail = None if m.loto_failure_rate is NA else float(m.loto_failure_rate)
        loto_worst = None if m.loto_worst_excess_vs_spy is NA else float(m.loto_worst_excess_vs_spy)
        loto_drop95 = None if m.loto_performance_drop_95pct is NA else float(m.loto_performance_drop_95pct)
    except Exception:  # pylint: disable=broad-except
        loto_fail = loto_worst = loto_drop95 = None

    # Eğer LOTO failure oranı çok yüksekse veya worst_excess belirgin negatifse → WATCH'a düşür
    if loto_fail is not None and loto_fail > 0.3:
        return "WATCH"
    if loto_worst is not None and loto_worst < -0.05:
        return "WATCH"
    if loto_drop95 is not None and loto_drop95 > 0.10:
        return "WATCH"

    return "PASS"


def compute_phase3_metrics(
    state_dir: Path = DEFAULT_STATE_DIR,
    research_results_dir: Path = DEFAULT_RESEARCH_RESULTS_DIR,
) -> Phase3Metrics:
    equity = _safe_read_csv(state_dir / "daily_equity_curve.csv")
    hist = _safe_read_csv(state_dir / "trade_history.csv")
    wf = _safe_read_csv(research_results_dir / "walk_forward_results.csv")

    m = Phase3Metrics()
    notes: list[str] = []

    # Paper cumulative return ve drawdown
    if not equity.empty and "equity" in equity.columns:
        eq = pd.to_numeric(equity["equity"], errors="coerce").dropna()
        if not eq.empty:
            m.paper_cumulative_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
            m.paper_max_drawdown = _max_drawdown_from_equity(equity, "equity")
    else:
        notes.append("paper_trading daily_equity_curve.csv bulunamadı veya boş.")

    # Paper trade metrikleri
    if not hist.empty:
        if "realized_return" in hist.columns:
            rets = pd.to_numeric(hist["realized_return"], errors="coerce").dropna()
            m.paper_trade_count = int(len(rets))
            m.paper_win_rate = float((rets > 0).sum() / len(rets)) if len(rets) else NA
        else:
            m.paper_trade_count = int(len(hist))
            notes.append("trade_history.csv içinde realized_return kolonu yok; win_rate hesaplanamadı.")
    else:
        notes.append("trade_history.csv bulunamadı veya boş.")

    # Backtest ve paper excess vs SPY (aynı dönem)
    if not wf.empty and "excess_vs_spy" in wf.columns:
        m.backtest_excess_vs_spy = float(pd.to_numeric(wf["excess_vs_spy"], errors="coerce").mean())
    else:
        notes.append("walk_forward_results.csv içinde excess_vs_spy yok; backtest excess hesaplanamadı.")

    # Paper excess: varsa equity'den SPY kıyasına göre; şu anda mevcut veriyle boş bırakıyoruz
    m.paper_excess_vs_spy = NA

    # Backtest vs paper korelasyonu (aynı tarih aralığında)
    if not equity.empty and "date" in equity.columns:
        try:
            eq_df = equity.copy()
            eq_df["date"] = pd.to_datetime(eq_df["date"], errors="coerce").dt.normalize()
            # Eğer research_results_dir altında daily_equity_curve varsa onu referans al
            bt_eq = _safe_read_csv(research_results_dir / "daily_equity_curve.csv")
            if not bt_eq.empty and "equity" in bt_eq.columns:
                bt_eq = bt_eq.copy()
                dt_col = "date" if "date" in bt_eq.columns else bt_eq.columns[0]
                bt_eq["date"] = pd.to_datetime(bt_eq[dt_col], errors="coerce").dt.normalize()
                merged = pd.merge(
                    bt_eq[["date", "equity"]],
                    eq_df[["date", "equity"]],
                    on="date",
                    suffixes=("_bt", "_paper"),
                )
                if not merged.empty:
                    bt_ret = merged["equity_bt"].pct_change().dropna()
                    pp_ret = merged["equity_paper"].pct_change().dropna()
                    joined = pd.concat([bt_ret, pp_ret], axis=1).dropna()
                    if not joined.empty:
                        corr = joined.corr().iloc[0, 1]
                        m.backtest_paper_correlation = float(corr)
        except Exception:  # pylint: disable=broad-except
            notes.append("backtest vs paper korelasyonu hesaplanırken hata oluştu.")

    # Benchmark bazlı paper_excess_vs_spy (paper_benchmark_report.json varsa)
    bench_path = Path("outputs/paper_benchmark_report.json")
    if bench_path.exists() and bench_path.stat().st_size > 0:
        try:
            bench = json.loads(bench_path.read_text(encoding="utf-8"))
            m.paper_cumulative_return_benchmark = bench.get("paper_cumulative_return", NA)
            m.spy_cumulative_return_benchmark = bench.get("spy_cumulative_return", NA)
            m.paper_excess_vs_spy_benchmark = bench.get("paper_excess_vs_spy", NA)
            m.daily_return_correlation_benchmark = bench.get("daily_return_correlation", NA)
        except Exception:  # pylint: disable=broad-except
            notes.append("paper_benchmark_report.json okunamadı; benchmark excess kullanılmadı.")
    else:
        notes.append("paper_benchmark_report.json yok; benchmark excess kullanılmadı.")

    # Excess farkı: sadece backtest_excess_vs_spy biliniyorsa NA bırakılır
    m.excess_diff = NA

    m.decision = decide_phase3(m)
    m.notes = " ".join(notes)
    return m


def decide_phase3(m: Phase3Metrics) -> str:
    """READY / WATCH / NOT_READY kararı."""
    # Temel metrikler eksikse WATCH
    if m.paper_cumulative_return is NA or m.paper_max_drawdown is NA or m.paper_trade_count is NA:
        return "WATCH"
    try:
        trades = int(m.paper_trade_count)
        dd = float(m.paper_max_drawdown)
        ret = float(m.paper_cumulative_return)
    except Exception:  # pylint: disable=broad-except
        return "WATCH"

    if trades < MIN_TRADES_PHASE3:
        return "WATCH"
    if dd < -abs(MAX_DRAWDOWN_ABS_PHASE3):
        return "NOT_READY"
    if ret < MIN_PAPER_EXCESS:
        return "NOT_READY"

    # Korelasyon bilgisi varsa kullan
    try:
        corr = None if m.backtest_paper_correlation is NA else float(m.backtest_paper_correlation)
    except Exception:  # pylint: disable=broad-except
        corr = None

    # Benchmark bazlı excess (destekleyici / zayıflatıcı sinyal)
    try:
        bench_excess = None if m.paper_excess_vs_spy_benchmark is NA else float(m.paper_excess_vs_spy_benchmark)
    except Exception:  # pylint: disable=broad-except
        bench_excess = None

    if corr is not None and corr < MIN_PAPER_WF_CORR:
        return "WATCH"

    if bench_excess is not None and bench_excess < -0.05:
        # Benchmark'a göre anlamlı negatif excess: en azından WATCH
        return "WATCH"

    return "READY"


def overall_recommendation(phase1: Phase1Metrics, phase3: Phase3Metrics) -> str:
    """
    CONTINUE_PAPER / READY_FOR_SMALL_LIVE / NEEDS_MORE_VALIDATION / STOP
    """
    if phase1.decision == "FAIL":
        return "STOP"
    if phase1.decision == "PASS" and phase3.decision == "READY":
        return "READY_FOR_SMALL_LIVE"
    if phase3.decision == "NOT_READY":
        return "NEEDS_MORE_VALIDATION"
    return "CONTINUE_PAPER"


def write_phase_decision_report(
    research_results_dir: Path = DEFAULT_RESEARCH_RESULTS_DIR,
    state_dir: Path = DEFAULT_STATE_DIR,
    md_path: Path = DEFAULT_REPORT_MD,
    json_path: Path = DEFAULT_REPORT_JSON,
) -> PhaseDecisionSummary:
    """Phase Decision Report üretir (Markdown + JSON)."""
    phase1 = compute_phase1_metrics(research_results_dir)
    phase3 = compute_phase3_metrics(state_dir, research_results_dir)
    overall = overall_recommendation(phase1, phase3)
    summary = PhaseDecisionSummary(phase1=phase1, phase3=phase3, overall_recommendation=overall)

    md_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# Phase Decision Report")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"- **Phase 1 Edge Decision:** {phase1.decision}")
    lines.append(f"- **Phase 3 Paper Decision:** {phase3.decision}")
    lines.append(f"- **Overall Recommendation:** {overall}")
    lines.append("")

    lines.append("## Phase 1 — Edge Validation")
    lines.append("")
    lines.append(f"- OOS excess_vs_spy: {phase1.oos_excess_vs_spy}")
    lines.append(f"- Trade count: {phase1.trade_count}")
    lines.append(f"- Max drawdown: {phase1.max_drawdown}")
    lines.append(f"- Regime consistency score: {phase1.regime_consistency_score}")
    lines.append(f"- Parameter robustness score: {phase1.param_robustness_score}")
    lines.append(f"- Cost-adjusted return: {phase1.cost_adjusted_return}")
    lines.append(f"- LOTO worst excess_vs_spy: {phase1.loto_worst_excess_vs_spy}")
    lines.append(f"- LOTO median excess_vs_spy: {phase1.loto_median_excess_vs_spy}")
    lines.append(f"- LOTO 95p performance_drop_vs_baseline: {phase1.loto_performance_drop_95pct}")
    lines.append(f"- LOTO failure_rate (excess_vs_spy < 0): {phase1.loto_failure_rate}")
    lines.append(f"- **Decision:** {phase1.decision}")
    if phase1.notes:
        lines.append(f"- Notes: {phase1.notes}")
    lines.append("")

    lines.append("## Phase 3 — Paper Trading Readiness")
    lines.append("")
    lines.append(f"- Paper cumulative return: {phase3.paper_cumulative_return}")
    lines.append(f"- Paper max drawdown: {phase3.paper_max_drawdown}")
    lines.append(f"- Paper trade count: {phase3.paper_trade_count}")
    lines.append(f"- Paper win rate: {phase3.paper_win_rate}")
    lines.append(f"- Backtest excess_vs_spy (WF): {phase3.backtest_excess_vs_spy}")
    lines.append(f"- Paper excess_vs_spy: {phase3.paper_excess_vs_spy}")
    lines.append(f"- Paper cumulative (benchmark report): {phase3.paper_cumulative_return_benchmark}")
    lines.append(f"- SPY cumulative (benchmark report): {phase3.spy_cumulative_return_benchmark}")
    lines.append(f"- Paper excess_vs_SPY (benchmark report): {phase3.paper_excess_vs_spy_benchmark}")
    lines.append(f"- Daily return correlation (paper vs SPY): {phase3.daily_return_correlation_benchmark}")
    lines.append(f"- Backtest vs paper correlation: {phase3.backtest_paper_correlation}")
    lines.append(f"- Excess diff (backtest - paper): {phase3.excess_diff}")
    lines.append(f"- **Decision:** {phase3.decision}")
    if phase3.notes:
        lines.append(f"- Notes: {phase3.notes}")
    lines.append("")

    lines.append("## Missing / Incomplete Inputs")
    lines.append("")
    if phase1.notes or phase3.notes:
        if phase1.notes:
            lines.append(f"- Phase 1: {phase1.notes}")
        if phase3.notes:
            lines.append(f"- Phase 3: {phase3.notes}")
    else:
        lines.append("- Gerekli tüm metrikler hesaplanabildi.")
    lines.append("")

    lines.append("## Recommended Next Action")
    lines.append("")
    if overall == "STOP":
        lines.append("- Edge Validation sonucu FAIL: Araştırma parametrelerini ve edge varsayımlarını yeniden gözden geçirin; production/paper trading durdurulmalı.")
    elif overall == "READY_FOR_SMALL_LIVE":
        lines.append("- Faz 1 PASS ve Faz 3 READY: Küçük sermayeyle, sıkı risk limitleriyle **sınırlı canlı deneme** düşünülebilir.")
    elif overall == "NEEDS_MORE_VALIDATION":
        lines.append("- Paper performansı henüz tatmin edici değil: Parametreler, edge varsayımları ve execution varsayımlarını yeniden doğrulayın; kağıt dönemi uzatılmalı.")
    else:
        lines.append("- Edge mantıklı görünüyor ancak paper dönemi veya veri bazı yönlerden eksik: Kağıt işlem sürecini sürdürün ve metrikleri izleyin.")

    md_path.write_text("\n".join(lines), encoding="utf-8")

    # JSON özet
    json_payload = {
        "phase1": asdict(phase1),
        "phase3": asdict(phase3),
        "overall_recommendation": overall,
        "generated_at_utc": str(__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()),
    }
    json_path.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary


def main() -> int:
    """Basit CLI: python -m src.phase_decision_report"""
    summary = write_phase_decision_report()
    print(f"Phase Decision Report yazıldı: {DEFAULT_REPORT_MD}")
    print(f"JSON özet: {DEFAULT_REPORT_JSON}")
    print(f"Phase 1: {summary.phase1.decision}, Phase 3: {summary.phase3.decision}, Overall: {summary.overall_recommendation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

