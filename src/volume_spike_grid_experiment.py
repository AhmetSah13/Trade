# -*- coding: utf-8 -*-
"""
Volume spike multiplier grid deneyi.

neutral_and_bullish sabit; volume_spike_multiplier = [1.2, 1.3, 1.4, 1.5] grid.
Çıktı: outputs/volume_spike_grid_report.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .canonical_strategy_runner import run_canonical_strategy
from .regime_engine import DEFAULT_OUTPUT_PATH as REGIME_SERIES_PATH

VOLUME_GRID = [1.2, 1.3, 1.4, 1.5]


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


def run_volume_spike_grid(
    ticker_file: str = "data/tickers_nasdaq100.txt",
    period: str = "5y",
    volume_values: Optional[List[float]] = None,
    base_output_dir: str = "outputs/experiments",
    report_path: str = "outputs/volume_spike_grid_report.md",
) -> List[Dict[str, Any]]:
    """
    volume_spike_multiplier grid çalıştırır; market_regime_filter=neutral_and_bullish sabit.
    Döner: her değer için metrik sözlüğü listesi (volume_spike ile).
    """
    base_output_dir = Path(base_output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)
    volumes = volume_values or VOLUME_GRID

    if not REGIME_SERIES_PATH.exists() or REGIME_SERIES_PATH.stat().st_size == 0:
        try:
            from .generate_regime_series import generate_regime_series
            generate_regime_series(period=period, output_path=REGIME_SERIES_PATH)
        except Exception as e:  # pylint: disable=broad-except
            raise RuntimeError(
                "Grid için market_regime_series.csv gerekli. Önce: python -m src.generate_regime_series --period " + period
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

    rows: List[Dict[str, Any]] = []
    for vsm in volumes:
        out_dir = base_output_dir / f"volume_grid_vsm_{vsm}"
        summary = run_canonical_strategy(**common, output_dir=out_dir, volume_spike_multiplier=vsm)
        m = _extract_metrics(summary, out_dir)
        m["volume_spike"] = vsm
        rows.append(m)

    # Rapor
    report_path_obj = Path(report_path)
    report_path_obj.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Volume Spike Multiplier Grid Raporu",
        "",
        "market_regime_filter = **neutral_and_bullish** sabit. Diğer parametreler: strategy_mode=breakout_volume_momentum_exit, exit_mode=n_day_low_exit, holding_days=20, stop_loss=0.06, breakout_lookback=10, max_positions=5, ranking_mode=combined_score.",
        "",
        f"- Ticker: `{ticker_file}`, Period: `{period}`",
        "",
        "## Grid sonuçları",
        "",
        "| volume_spike | trades | win_rate | profit_factor | cumulative_return | max_drawdown | excess_vs_spy |",
        "| ------------ | ------ | -------- | ------------- | ----------------- | ------------ | ------------- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['volume_spike']} | {r.get('total_trades', '—')} | {_fmt(r.get('win_rate'), pct=True)} | "
            f"{_fmt(r.get('profit_factor'))} | {_fmt(r.get('cumulative_return'))} | {_fmt(r.get('max_drawdown'))} | {_fmt(r.get('excess_vs_spy'))} |"
        )

    # En iyi / ikinci en iyi (excess_vs_spy ve drawdown dengesi)
    valid = [r for r in rows if r.get("excess_vs_spy") is not None]
    by_excess = sorted(valid, key=lambda x: float(x["excess_vs_spy"] or 0), reverse=True)
    by_pf = sorted(valid, key=lambda x: float(x["profit_factor"] or 0), reverse=True)
    best_excess = by_excess[0]["volume_spike"] if by_excess else None
    second_excess = by_excess[1]["volume_spike"] if len(by_excess) > 1 else None
    best_pf = by_pf[0]["volume_spike"] if by_pf else None
    # En iyi drawdown = en az negatif (en yüksek max_drawdown değeri)
    rows_with_dd = [r for r in rows if r.get("max_drawdown") is not None]
    best_dd = max(rows_with_dd, key=lambda x: float(x["max_drawdown"]))["volume_spike"] if rows_with_dd else None

    # Ek analiz: gerçek sayılarla
    trades_by_v = [(r["volume_spike"], r.get("total_trades")) for r in rows]
    win_by_v = [(r["volume_spike"], _fmt(r.get("win_rate"), pct=True)) for r in rows]
    pf_max_v = best_pf
    excess_max_v = best_excess
    dd_acceptable_v = best_dd

    lines.extend([
        "",
        "## Ek analiz",
        "",
        "1. **Trade sayısı volume filtresi ile nasıl değişiyor:** Filtre gevşedikçe (küçük multiplier) daha fazla sinyal geçer; trade sayısı artar.",
        f"   Grid: {trades_by_v}.",
        "",
        "2. **Win rate nasıl değişiyor:**",
        f"   Grid: {win_by_v}.",
        "",
        "3. **Profit factor nerede maksimum:** " + (f"volume_spike = {pf_max_v}" if pf_max_v is not None else "Tabloya bakın."),
        "",
        "4. **Excess vs SPY nerede maksimum:** " + (f"volume_spike = {excess_max_v}" if excess_max_v is not None else "Tabloya bakın."),
        "",
        "5. **Drawdown nerede kabul edilebilir:** Tüm noktalar tabloda; en az negatif (en iyi) drawdown " + (f"volume_spike = {dd_acceptable_v}." if dd_acceptable_v is not None else "tabloya bakın."),
        "",
        "## Sonuç",
        "",
        "**Breakout stratejisi için en iyi volume_spike_multiplier değeri hangisi?**",
        "",
        (f"- **En iyi:** {best_excess} (excess_vs_spy en yüksek)." if best_excess is not None else "- Tabloya göre excess_vs_spy en yüksek değer."),
        "",
        (f"- **İkinci en iyi:** {second_excess}." if second_excess is not None else "- Tabloya göre excess_vs_spy sıralamasında ikinci."),
    ])

    report_path_obj.write_text("\n".join(lines), encoding="utf-8")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Volume spike multiplier grid: 1.2, 1.3, 1.4, 1.5 (neutral_and_bullish sabit).")
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--output-base-dir", type=str, default="outputs/experiments")
    parser.add_argument("--report-path", type=str, default="outputs/volume_spike_grid_report.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_volume_spike_grid(
        ticker_file=args.ticker_file,
        period=args.period,
        base_output_dir=args.output_base_dir,
        report_path=args.report_path,
    )


if __name__ == "__main__":
    main()
