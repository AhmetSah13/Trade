# -*- coding: utf-8 -*-
"""
Walk-Forward Validation deneyi.

Sabit strateji (volume_spike=1.3, neutral_and_bullish) ile 5 fold OOS test.
Train pencereleri sadece tanım için; rapor sadece TEST (OOS) metrikleri.
Çıktı: outputs/walk_forward_validation_report.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .main import compute_spy_return_for_date_range
from .portfolio_backtest_runner import load_strategy_data
from .regime_engine import DEFAULT_OUTPUT_PATH as REGIME_SERIES_PATH
from .structural_filter_research import (
    FilterConfig,
    _build_filter_columns,
    _fetch_benchmarks,
    run_structural_filtered_portfolio,
)

# Fold tanımları: (train_start, train_end, test_year)
WF_FOLDS = [
    (2018, 2020, 2021),
    (2019, 2021, 2022),
    (2020, 2022, 2023),
    (2021, 2023, 2024),
    (2022, 2024, 2025),
]


def _profit_factor_from_trades(enriched_trades: List[Any]) -> Optional[float]:
    """EnrichedTrade listesinden profit factor hesaplar."""
    if not enriched_trades:
        return None
    rets = [float(et.trade.return_pct) for et in enriched_trades]
    pos = sum(r for r in rets if r > 0)
    neg = sum(r for r in rets if r < 0)
    if neg == 0:
        return float("inf") if pos > 0 else None
    return pos / abs(neg)


def run_walk_forward_validation(
    ticker_file: str = "data/tickers_nasdaq100.txt",
    period: str = "10y",
    base_output_dir: str = "outputs/experiments",
    report_path: str = "outputs/walk_forward_validation_report.md",
) -> List[Dict[str, Any]]:
    """
    5 fold walk-forward: her test yılı için OOS metrikleri.
    Strateji: volume_spike_multiplier=1.3, market_regime_filter=neutral_and_bullish.
    """
    base_output_dir = Path(base_output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)

    if not REGIME_SERIES_PATH.exists() or REGIME_SERIES_PATH.stat().st_size == 0:
        try:
            from .generate_regime_series import generate_regime_series
            generate_regime_series(period=period, output_path=REGIME_SERIES_PATH)
        except Exception as e:  # pylint: disable=broad-except
            raise RuntimeError(
                "Walk-forward için market_regime_series.csv gerekli. Önce: python -m src.generate_regime_series --period " + period
            ) from e

    data = load_strategy_data(
        ticker_file,
        period=period,
        strategy_mode="breakout_volume_momentum_exit",
        breakout_lookback=10,
        volume_spike_multiplier=1.3,
    )
    if not data:
        raise ValueError("Veri yüklenemedi.")

    spy_df, qqq_df = _fetch_benchmarks(period)
    data_with_filters = _build_filter_columns(data, spy_df, qqq_df)
    cfg = FilterConfig("neutral_and_bullish", "rs_6m_positive", "none")

    common = {
        "data_with_filters": data_with_filters,
        "cfg": cfg,
        "max_positions": 5,
        "position_sizing": "equal_weight",
        "holding_days": 20,
        "stop_loss": 0.06,
        "strategy_mode": "breakout_volume_momentum_exit",
        "volume_spike_multiplier": 1.3,
        "exit_mode": "n_day_low_exit",
        "exit_lookback": 20,
        "ranking_mode": "combined_score",
        "regime_series_path": REGIME_SERIES_PATH,
    }

    rows: List[Dict[str, Any]] = []
    for train_s, train_e, test_year in WF_FOLDS:
        test_start = pd.Timestamp(year=test_year, month=1, day=1)
        test_end = pd.Timestamp(year=test_year, month=12, day=31)
        res = run_structural_filtered_portfolio(
            **common,
            entry_date_start=test_start,
            entry_date_end=test_end,
        )
        spy_ret = compute_spy_return_for_date_range(spy_df, test_start, test_end) if not spy_df.empty else None
        spy_val = float(spy_ret) if spy_ret is not None else float("nan")
        excess = res.cumulative_return - spy_val if not pd.isna(spy_val) else float("nan")
        pf = _profit_factor_from_trades(res.enriched_trades)

        rows.append({
            "test_year": test_year,
            "total_trades": res.total_trades,
            "win_rate": res.win_rate,
            "profit_factor": pf,
            "cumulative_return": res.cumulative_return,
            "max_drawdown": res.max_drawdown,
            "spy_return": spy_val,
            "excess_vs_spy": excess,
        })

    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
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

    lines = [
        "# Walk-Forward Validation Raporu",
        "",
        "Strateji sabit: volume_spike_multiplier=1.3, market_regime_filter=neutral_and_bullish.",
        f"Universe: `{ticker_file}`, veri period: `{period}`.",
        "Sadece TEST (OOS) sonuçları raporlanır.",
        "",
        "## Sonuç tablosu",
        "",
        "| test_year | trades | win_rate | profit_factor | return | max_dd | excess_vs_spy |",
        "| --------- | ------ | -------- | ------------- | ------ | ------ | ------------- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['test_year']} | {r['total_trades']} | {_fmt(r['win_rate'], pct=True)} | "
            f"{_fmt(r['profit_factor'])} | {_fmt(r['cumulative_return'])} | {_fmt(r['max_drawdown'])} | {_fmt(r['excess_vs_spy'])} |"
        )

    # Ek analiz
    excess_positive = sum(1 for r in rows if r.get("excess_vs_spy") is not None and not pd.isna(r["excess_vs_spy"]) and r["excess_vs_spy"] > 0)
    pf_above_15 = sum(1 for r in rows if r.get("profit_factor") is not None and r["profit_factor"] > 1.5)
    dd_values = [r["max_drawdown"] for r in rows if r.get("max_drawdown") is not None and not pd.isna(r["max_drawdown"])]
    def _excess_val(r: Dict[str, Any]) -> float:
        v = r.get("excess_vs_spy")
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return -999.0
        return float(v)
    worst_row = min(rows, key=_excess_val) if rows else None
    worst_period = worst_row["test_year"] if worst_row else None

    lines.extend([
        "",
        "## Ek analiz",
        "",
        "1. **Her OOS dönemde excess_vs_spy pozitif mi:** " + (f"Evet, {excess_positive}/{len(rows)} dönemde pozitif." if excess_positive == len(rows) else f"Hayır, {excess_positive}/{len(rows)} dönemde pozitif."),
        "",
        "2. **Profit factor çoğu dönemde >1.5 mi:** " + (f"Evet, {pf_above_15}/{len(rows)} dönemde >1.5." if pf_above_15 >= (len(rows) // 2 + 1) else f"Hayır, {pf_above_15}/{len(rows)} dönemde >1.5."),
        "",
        "3. **Drawdown stabil mi:** " + (f"max_drawdown değerleri: {[round(float(d), 4) for d in dd_values]}." if dd_values else "Veri yok."),
        "",
        "4. **En kötü dönem hangisi:** " + (f"test_year = {worst_period} (en düşük excess_vs_spy)." if worst_period is not None else "—"),
        "",
        "## Sonuç",
        "",
        "**Strateji WALK-FORWARD testinde edge koruyor mu?**",
        "",
    ])
    if excess_positive >= 4 and pf_above_15 >= 3:
        lines.append("Evet. OOS dönemlerin çoğunda excess_vs_spy pozitif ve profit factor makul; edge korunuyor.")
    elif excess_positive >= 3:
        lines.append("Kısmen. Bazı OOS dönemlerde edge görülüyor; dikkatli yorum gerekir.")
    else:
        lines.append("Hayır veya belirsiz. OOS performans tutarsız; overfit veya rejim bağımlılığı olabilir.")

    lines.extend([
        "",
        "**Strateji production candidate mı?**",
        "",
    ])
    if excess_positive >= 4 and pf_above_15 >= 3 and dd_values and max(dd_values) >= -0.20:
        lines.append("Evet. Walk-forward sonuçları makul; production adayı olarak değerlendirilebilir. Canlıya geçmeden önce işlem maliyeti ve slippage ile stres testi önerilir.")
    else:
        lines.append("Dikkatli olunmalı. OOS sonuçlar ve drawdown profili production için yeterli görünüyorsa evet; değilse daha fazla doğrulama gerekir.")

    report_path_obj.write_text("\n".join(lines), encoding="utf-8")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Walk-forward validation: 5 fold OOS test (neutral_and_bullish, vsm=1.3).")
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="10y")
    parser.add_argument("--output-base-dir", type=str, default="outputs/experiments")
    parser.add_argument("--report-path", type=str, default="outputs/walk_forward_validation_report.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_walk_forward_validation(
        ticker_file=args.ticker_file,
        period=args.period,
        base_output_dir=args.output_base_dir,
        report_path=args.report_path,
    )


if __name__ == "__main__":
    main()
