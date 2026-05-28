# -*- coding: utf-8 -*-
"""
Volume spike multiplier deneyi (tek değişken).

Mevcut en iyi rejim filtresi (neutral_and_bullish) sabit; sadece volume_spike_multiplier değişir.
A) baseline_best: volume_spike_multiplier = 1.5
B) volume_relaxed: volume_spike_multiplier = 1.3

Çıktı: outputs/volume_filter_experiment_report.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .canonical_strategy_runner import run_canonical_strategy
from .regime_engine import DEFAULT_OUTPUT_PATH as REGIME_SERIES_PATH


def _profit_factor_from_trade_log(trade_log_path: Path) -> Optional[float]:
    """trade_log.csv'den profit factor hesaplar."""
    if not trade_log_path.exists() or trade_log_path.stat().st_size == 0:
        return None
    df = pd.read_csv(trade_log_path)
    col = "realized_return" if "realized_return" in df.columns else "return_pct" if "return_pct" in df.columns else None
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
    """Özet ve trade_log.csv'den metrikleri çeker."""
    pf = _profit_factor_from_trade_log(trade_log_dir / "trade_log.csv")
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


def run_volume_filter_experiment(
    ticker_file: str = "data/tickers_nasdaq100.txt",
    period: str = "5y",
    base_output_dir: str = "outputs/experiments",
    report_path: str = "outputs/volume_filter_experiment_report.md",
) -> Dict[str, Dict[str, Any]]:
    """
    İki koşu: baseline_best (vsm=1.5) vs volume_relaxed (vsm=1.3).
    market_regime_filter = neutral_and_bullish sabit; diğer parametreler mevcut en iyi config.
    Döner: {"baseline_best": {...}, "volume_relaxed": {...}}
    """
    base_output_dir = Path(base_output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)

    if not REGIME_SERIES_PATH.exists() or REGIME_SERIES_PATH.stat().st_size == 0:
        try:
            from .generate_regime_series import generate_regime_series
            generate_regime_series(period=period, output_path=REGIME_SERIES_PATH)
        except Exception as e:  # pylint: disable=broad-except
            raise RuntimeError(
                "Deney için market_regime_series.csv gerekli. Önce: python -m src.generate_regime_series --period " + period
            ) from e

    common = {
        "ticker_file": ticker_file,
        "period": period,
        "strategy_mode": "breakout_volume_momentum_exit",
        "exit_mode": "n_day_low_exit",
        "holding_days": 20,
        "stop_loss": 0.06,
        "breakout_lookback": 10,
        "exit_lookback": 20,
        "max_positions": 5,
        "position_sizing": "equal_weight",
        "ranking_mode": "combined_score",
        "market_regime_filter": "neutral_and_bullish",
        "relative_strength_filter": "rs_6m_positive",
        "trend_quality_filter": "none",
    }

    # A) baseline_best — volume_spike_multiplier = 1.5
    dir_baseline = base_output_dir / "volume_filter_baseline_best"
    summary_baseline = run_canonical_strategy(
        **common,
        output_dir=dir_baseline,
        volume_spike_multiplier=1.5,
    )
    metrics_baseline = _extract_metrics(summary_baseline, dir_baseline)

    # B) volume_relaxed — volume_spike_multiplier = 1.3
    dir_relaxed = base_output_dir / "volume_filter_relaxed"
    summary_relaxed = run_canonical_strategy(
        **common,
        output_dir=dir_relaxed,
        volume_spike_multiplier=1.3,
    )
    metrics_relaxed = _extract_metrics(summary_relaxed, dir_relaxed)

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

    report_path_obj = Path(report_path)
    report_path_obj.parent.mkdir(parents=True, exist_ok=True)

    bt = metrics_baseline.get("total_trades") or 0
    rt = metrics_relaxed.get("total_trades") or 0
    be = metrics_baseline.get("excess_vs_spy")
    re = metrics_relaxed.get("excess_vs_spy")
    bd = metrics_baseline.get("max_drawdown")
    rd = metrics_relaxed.get("max_drawdown")
    bw = metrics_baseline.get("win_rate")
    rw = metrics_relaxed.get("win_rate")
    bpf = metrics_baseline.get("profit_factor")
    rpf = metrics_relaxed.get("profit_factor")

    lines = [
        "# Volume Spike Multiplier Deneyi",
        "",
        "Tek değişken: volume_spike_multiplier. Rejim filtresi sabit: **neutral_and_bullish**.",
        "",
        f"- Ticker evreni: `{ticker_file}`",
        f"- Period: `{period}`",
        "- market_regime_filter: neutral_and_bullish",
        "- strategy_mode: breakout_volume_momentum_exit, exit_mode: n_day_low_exit",
        "- holding_days=20, stop_loss=0.06, breakout_lookback=10, max_positions=5, ranking_mode=combined_score",
        "",
        "## 1. Metrik Karşılaştırması",
        "",
        "| metric | baseline_best | volume_relaxed |",
        "|---|-------:|-------------:|",
        f"| total_trades | {_fmt(metrics_baseline.get('total_trades'))} | {_fmt(metrics_relaxed.get('total_trades'))} |",
        f"| win_rate | {_fmt(bw, pct=True)} | {_fmt(rw, pct=True)} |",
        f"| profit_factor | {_fmt(bpf)} | {_fmt(rpf)} |",
        f"| cumulative_return | {_fmt(metrics_baseline.get('cumulative_return'))} | {_fmt(metrics_relaxed.get('cumulative_return'))} |",
        f"| max_drawdown | {_fmt(bd)} | {_fmt(rd)} |",
        f"| spy_return | {_fmt(metrics_baseline.get('spy_return'))} | {_fmt(metrics_relaxed.get('spy_return'))} |",
        f"| excess_vs_spy | {_fmt(be)} | {_fmt(re)} |",
        f"| average_holding_days | {_fmt(metrics_baseline.get('average_holding_days'))} | {_fmt(metrics_relaxed.get('average_holding_days'))} |",
        "",
        "## 2. Kısa Yorum",
        "",
        f"- **Trade sayısı:** baseline_best={bt}, volume_relaxed={rt}. {'Arttı.' if rt > bt else 'Artanmadı.' if rt <= bt else ''}",
        f"- **Win rate:** baseline_best={_fmt(bw, pct=True)}, volume_relaxed={_fmt(rw, pct=True)}. {'Düştü.' if rw is not None and bw is not None and rw < bw else 'Düşmedi veya arttı.'}",
        f"- **Profit factor:** baseline_best={_fmt(bpf)}, volume_relaxed={_fmt(rpf)}. {'Bozuldu.' if rpf is not None and bpf is not None and rpf < bpf else 'Korundu veya iyileşti.'}",
        f"- **Excess vs SPY:** baseline_best={_fmt(be)}, volume_relaxed={_fmt(re)} (fark = {_fmt(re - be) if (re is not None and be is not None) else '—'}).",
        f"- **Drawdown:** baseline_best={_fmt(bd)}, volume_relaxed={_fmt(rd)}. {'Kabul edilebilir kaldı (baseline\'a yakın).' if rd is not None and bd is not None and rd >= bd - 0.05 else 'Belirgin kötüleşme.' if rd is not None and bd is not None else ''}",
        "",
        "**Hipotez:** Volume 1.3 ile kapasite artışı, alpha (excess_vs_spy) korunuyor veya iyileşiyor mu?",
    ]
    report_path_obj.write_text("\n".join(lines), encoding="utf-8")

    return {"baseline_best": metrics_baseline, "volume_relaxed": metrics_relaxed}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Volume spike multiplier deneyi: 1.5 vs 1.3 (neutral_and_bullish sabit).")
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--output-base-dir", type=str, default="outputs/experiments")
    parser.add_argument("--report-path", type=str, default="outputs/volume_filter_experiment_report.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_volume_filter_experiment(
        ticker_file=args.ticker_file,
        period=args.period,
        base_output_dir=args.output_base_dir,
        report_path=args.report_path,
    )


if __name__ == "__main__":
    main()
