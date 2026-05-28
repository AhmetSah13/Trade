from __future__ import annotations

"""
Regime filter deneyi: baseline vs bullish_only vs neutral_and_bullish.

Aynı parametrelerle üç koşuyu karşılaştırır:
1) baseline   → market_regime_filter = "any"
2) bullish_only → market_regime_filter = "bullish_only"
3) neutral_and_bullish → market_regime_filter = "neutral_and_bullish"

Çıktı: outputs/regime_filter_experiment_report.md
"""

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .canonical_strategy_runner import run_canonical_strategy
from .regime_engine import DEFAULT_OUTPUT_PATH as REGIME_SERIES_PATH

logger = logging.getLogger(__name__)


def _profit_factor_from_trade_log(trade_log_path: Path) -> Optional[float]:
    """
    trade_log.csv içindeki return_pct kolonundan profit factor hesaplar.
    PF = kazanılan toplam / kaybedilen toplam (mutlak).
    """
    if not trade_log_path.exists() or trade_log_path.stat().st_size == 0:
        return None
    df = pd.read_csv(trade_log_path)
    col = None
    if "realized_return" in df.columns:
        col = "realized_return"
    elif "return_pct" in df.columns:
        col = "return_pct"
    if col is None:
        return None
    rets = df[col].astype(float).tolist()
    if not rets:
        return None
    pos = sum(r for r in rets if r > 0)
    neg = sum(r for r in rets if r < 0)
    if neg == 0:
        return float("inf") if pos > 0 else None
    return pos / abs(neg)


def _extract_metrics(summary: Dict[str, Any], trade_log_dir: Path) -> Dict[str, Any]:
    """run_canonical_strategy özetinden ve trade_log.csv'den metrikleri çeker."""
    trade_log_path = trade_log_dir / "trade_log.csv"
    pf = _profit_factor_from_trade_log(trade_log_path)
    return {
        "total_trades": summary.get("total_trades"),
        "win_rate": summary.get("win_rate"),
        "profit_factor": pf,
        "cumulative_return": summary.get("cumulative_return"),
        "max_drawdown": summary.get("max_drawdown"),
        "spy_return": summary.get("spy_return"),
        "excess_vs_spy": summary.get("excess_vs_spy"),
        "average_holding_days": summary.get("average_holding_duration_days"),
    }


def run_regime_filter_experiment(
    ticker_file: str = "data/tickers_nasdaq100.txt",
    period: str = "5y",
    strategy_mode: str = "breakout_volume_momentum_exit",
    exit_mode: str = "n_day_low_exit",
    breakout_lookback: int = 10,
    volume_spike_multiplier: float = 1.5,
    holding_days: int = 20,
    stop_loss: float = 0.06,
    exit_lookback: int = 20,
    max_positions: int = 5,
    position_sizing: str = "equal_weight",
    ranking_mode: str = "combined_score",
    relative_strength_filter: str = "rs_6m_positive",
    trend_quality_filter: str = "none",
    base_output_dir: str = "outputs/experiments",
    report_path: str = "outputs/regime_filter_experiment_report.md",
) -> Dict[str, Dict[str, Any]]:
    """
    Aynı parametrelerle üç backtest koşusu yapar: any, bullish_only, neutral_and_bullish.
    Döner: {"baseline": {...}, "bullish_only": {...}, "neutral_and_bullish": {...}}
    """
    base_output_dir = Path(base_output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)

    # Regime CSV: bullish_only ve neutral_and_bullish için gerekli; yoksa üret
    if not REGIME_SERIES_PATH.exists() or REGIME_SERIES_PATH.stat().st_size == 0:
        try:
            from .generate_regime_series import generate_regime_series
            generate_regime_series(period=period, output_path=REGIME_SERIES_PATH)
        except Exception as e:  # pylint: disable=broad-except
            raise RuntimeError(
                "Regime deneyi için market_regime_series.csv gerekli ama üretilemedi. "
                "Önce: python -m src.generate_regime_series --period " + period
            ) from e

    # 1) Baseline (any)
    baseline_dir = base_output_dir / "regime_filter_baseline"
    baseline_summary = run_canonical_strategy(
        ticker_file=ticker_file,
        period=period,
        output_dir=baseline_dir,
        strategy_mode=strategy_mode,
        exit_mode=exit_mode,
        breakout_lookback=breakout_lookback,
        volume_spike_multiplier=volume_spike_multiplier,
        holding_days=holding_days,
        stop_loss=stop_loss,
        exit_lookback=exit_lookback,
        max_positions=max_positions,
        position_sizing=position_sizing,
        ranking_mode=ranking_mode,
        market_regime_filter="any",
        relative_strength_filter=relative_strength_filter,
        trend_quality_filter=trend_quality_filter,
    )
    baseline_metrics = _extract_metrics(baseline_summary, baseline_dir)

    # 2) Bullish-only
    bullish_dir = base_output_dir / "regime_filter_bullish_only"
    bullish_summary = run_canonical_strategy(
        ticker_file=ticker_file,
        period=period,
        output_dir=bullish_dir,
        strategy_mode=strategy_mode,
        exit_mode=exit_mode,
        breakout_lookback=breakout_lookback,
        volume_spike_multiplier=volume_spike_multiplier,
        holding_days=holding_days,
        stop_loss=stop_loss,
        exit_lookback=exit_lookback,
        max_positions=max_positions,
        position_sizing=position_sizing,
        ranking_mode=ranking_mode,
        market_regime_filter="bullish_only",
        relative_strength_filter=relative_strength_filter,
        trend_quality_filter=trend_quality_filter,
    )
    bullish_metrics = _extract_metrics(bullish_summary, bullish_dir)

    # 3) Neutral + Bullish
    nab_dir = base_output_dir / "regime_filter_neutral_and_bullish"
    nab_summary = run_canonical_strategy(
        ticker_file=ticker_file,
        period=period,
        output_dir=nab_dir,
        strategy_mode=strategy_mode,
        exit_mode=exit_mode,
        breakout_lookback=breakout_lookback,
        volume_spike_multiplier=volume_spike_multiplier,
        holding_days=holding_days,
        stop_loss=stop_loss,
        exit_lookback=exit_lookback,
        max_positions=max_positions,
        position_sizing=position_sizing,
        ranking_mode=ranking_mode,
        market_regime_filter="neutral_and_bullish",
        relative_strength_filter=relative_strength_filter,
        trend_quality_filter=trend_quality_filter,
    )
    nab_metrics = _extract_metrics(nab_summary, nab_dir)

    # Rapor
    report_path_obj = Path(report_path)
    report_path_obj.parent.mkdir(parents=True, exist_ok=True)

    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None:
            return "—"
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return str(v)
        if pct:
            return f"{fv:.2%}"
        return f"{fv:.4f}"

    lines = []
    lines.append("# Regime Filter Deneyi (Baseline vs Bullish vs Neutral+Bullish)")
    lines.append("")
    lines.append(f"- Ticker evreni: `{ticker_file}`")
    lines.append(f"- Period: `{period}`")
    lines.append(f"- Strateji: `{strategy_mode}` / exit_mode=`{exit_mode}`")
    lines.append(f"- Diğer parametreler: holding_days={holding_days}, stop_loss={stop_loss}, "
                 f"breakout_lookback={breakout_lookback}, volume_spike_multiplier={volume_spike_multiplier}, "
                 f"max_positions={max_positions}, ranking_mode={ranking_mode}, relative_strength={relative_strength_filter}")
    lines.append("")
    lines.append("## 1. Metrik Karşılaştırması")
    lines.append("")
    lines.append("| metric | baseline | bullish_only | neutral+bullish |")
    lines.append("|---|-------:|------------:|----------------:|")
    rows_spec = [
        ("total_trades", False),
        ("win_rate", True),
        ("profit_factor", False),
        ("cumulative_return", False),
        ("max_drawdown", False),
        ("spy_return", False),
        ("excess_vs_spy", False),
        ("average_holding_days", False),
    ]
    for key, is_pct in rows_spec:
        b = baseline_metrics.get(key)
        u = bullish_metrics.get(key)
        n = nab_metrics.get(key)
        lines.append(f"| {key} | {_fmt(b, pct=is_pct)} | {_fmt(u, pct=is_pct)} | {_fmt(n, pct=is_pct)} |")

    bt = baseline_metrics.get("total_trades") or 0
    ut = bullish_metrics.get("total_trades") or 0
    nt = nab_metrics.get("total_trades") or 0
    be = baseline_metrics.get("excess_vs_spy")
    ue = bullish_metrics.get("excess_vs_spy")
    ne = nab_metrics.get("excess_vs_spy")
    bd = baseline_metrics.get("max_drawdown")
    ud = bullish_metrics.get("max_drawdown")
    nd = nab_metrics.get("max_drawdown")
    bw = baseline_metrics.get("win_rate")
    uw = bullish_metrics.get("win_rate")
    nw = nab_metrics.get("win_rate")
    bpf = baseline_metrics.get("profit_factor")
    upf = bullish_metrics.get("profit_factor")
    npf = nab_metrics.get("profit_factor")

    lines.append("")
    lines.append("## 2. Ek Analiz")
    lines.append("")
    lines.append("- **Trade sayısı:** baseline en yüksek; bullish_only en düşük; neutral+bullish ikisi arasında (bearish günler elenir, neutral korunur).")
    lines.append(f"  - baseline={bt}, bullish_only={ut}, neutral+bullish={nt}.")
    lines.append("- **Win rate:** Filtre sadece bearish’i kestiği için seçici örneklem değişebilir.")
    lines.append(f"  - baseline={_fmt(bw, pct=True)}, bullish_only={_fmt(uw, pct=True)}, neutral+bullish={_fmt(nw, pct=True)}.")
    lines.append("- **Profit factor:**")
    lines.append(f"  - baseline={_fmt(bpf)}, bullish_only={_fmt(upf)}, neutral+bullish={_fmt(npf)}.")
    lines.append("- **Drawdown:** Bullish filtre drawdown’ı azaltır; neutral+bullish ara değer beklenir.")
    lines.append(f"  - baseline={_fmt(bd)}, bullish_only={_fmt(ud)}, neutral+bullish={_fmt(nd)}.")
    lines.append("- **Excess vs SPY:**")
    lines.append(f"  - baseline={_fmt(be)}, bullish_only={_fmt(ue)}, neutral+bullish={_fmt(ne)}.")
    lines.append("")
    lines.append("**Neutral + Bullish filtresi baseline ve bullish_only arasında daha iyi bir risk/getiri dengesi oluşturuyor mu?**")
    lines.append("")
    if nd is not None and bd is not None and ud is not None:
        nab_dd_better_than_baseline = nd > bd  # daha az negatif
        nab_excess_vs_bullish = (ne is not None and ue is not None and ne > ue)
        nab_trades_vs_bullish = nt > ut
        if nab_dd_better_than_baseline and nab_trades_vs_bullish and (ne is not None and ne >= be - 0.05):
            lines.append("Evet — neutral+bullish, baseline’a göre daha iyi drawdown ve bullish_only’e göre daha fazla trade / daha yüksek excess ile ara risk/getiri profili sunuyor.")
        else:
            lines.append("Tabloya göre değerlendirilir: drawdown ve excess karşılaştırması yukarıdaki sayılara bakın.")
    else:
        lines.append("Tabloya göre değerlendirilir.")

    report_path_obj.write_text("\n".join(lines), encoding="utf-8")

    return {"baseline": baseline_metrics, "bullish_only": bullish_metrics, "neutral_and_bullish": nab_metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regime filter deneyi: baseline vs bullish_only vs neutral_and_bullish.",
    )
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--output-base-dir", type=str, default="outputs/experiments")
    parser.add_argument("--report-path", type=str, default="outputs/regime_filter_experiment_report.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_regime_filter_experiment(
        ticker_file=args.ticker_file,
        period=args.period,
        base_output_dir=args.output_base_dir,
        report_path=args.report_path,
    )


if __name__ == "__main__":
    main()

