# -*- coding: utf-8 -*-
"""
Universe robustness deneyi.

Aynı strateji (volume_spike=1.3, neutral_and_bullish) üç evrende test edilir:
- NASDAQ100, SP500, Russell1000.

Çıktı: outputs/universe_robustness_report.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .canonical_strategy_runner import run_canonical_strategy
from .regime_engine import DEFAULT_OUTPUT_PATH as REGIME_SERIES_PATH

DEFAULT_UNIVERSES = [
    "data/tickers_nasdaq100.txt",
    "data/tickers_sp500.txt",
    "data/tickers_russell1000.txt",
]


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
    }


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


def run_universe_robustness(
    universes: Optional[List[str]] = None,
    period: str = "5y",
    base_output_dir: str = "outputs/experiments",
    report_path: str = "outputs/universe_robustness_report.md",
) -> List[Dict[str, Any]]:
    """
    Her evren için aynı stratejiyi çalıştırır (volume_spike=1.3, neutral_and_bullish).
    Döner: evren adı ve metrikler listesi.
    """
    base_output_dir = Path(base_output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)
    universes = universes or DEFAULT_UNIVERSES

    if not REGIME_SERIES_PATH.exists() or REGIME_SERIES_PATH.stat().st_size == 0:
        try:
            from .generate_regime_series import generate_regime_series
            generate_regime_series(period=period, output_path=REGIME_SERIES_PATH)
        except Exception as e:  # pylint: disable=broad-except
            raise RuntimeError(
                "Universe robustness için market_regime_series.csv gerekli. Önce: python -m src.generate_regime_series --period " + period
            ) from e

    common = {
        "period": period,
        "strategy_mode": "breakout_volume_momentum_exit",
        "exit_mode": "n_day_low_exit",
        "holding_days": 20,
        "stop_loss": 0.06,
        "breakout_lookback": 10,
        "volume_spike_multiplier": 1.3,
        "exit_lookback": 20,
        "max_positions": 5,
        "position_sizing": "equal_weight",
        "ranking_mode": "combined_score",
        "market_regime_filter": "neutral_and_bullish",
        "relative_strength_filter": "rs_6m_positive",
        "trend_quality_filter": "none",
    }

    rows: List[Dict[str, Any]] = []
    for ticker_file in universes:
        path = Path(ticker_file)
        label = path.stem.replace("tickers_", "")  # nasdaq100, sp500, russell1000
        out_dir = base_output_dir / f"universe_{label}"
        try:
            summary = run_canonical_strategy(**common, ticker_file=ticker_file, output_dir=out_dir)
            m = _extract_metrics(summary, out_dir)
            m["universe"] = label
            rows.append(m)
        except Exception as e:  # pylint: disable=broad-except
            rows.append({
                "universe": label,
                "total_trades": None,
                "win_rate": None,
                "profit_factor": None,
                "cumulative_return": None,
                "max_drawdown": None,
                "spy_return": None,
                "excess_vs_spy": None,
                "_error": str(e),
            })

    report_path_obj = Path(report_path)
    report_path_obj.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Universe Robustness Raporu",
        "",
        "Strateji sabit: volume_spike_multiplier=1.3, market_regime_filter=neutral_and_bullish.",
        f"Period: `{period}`.",
        "",
        "## Sonuç tablosu",
        "",
        "| universe | trades | win_rate | profit_factor | return | max_dd | excess_vs_spy |",
        "| --------- | ------ | -------- | ------------- | ------ | ------ | ------------- |",
    ]
    for r in rows:
        if r.get("_error"):
            lines.append(f"| {r['universe']} | hata | — | — | — | — | — |")
            continue
        lines.append(
            f"| {r['universe']} | {r.get('total_trades', '—')} | {_fmt(r.get('win_rate'), pct=True)} | "
            f"{_fmt(r.get('profit_factor'))} | {_fmt(r.get('cumulative_return'))} | {_fmt(r.get('max_drawdown'))} | {_fmt(r.get('excess_vs_spy'))} |"
        )

    valid = [r for r in rows if not r.get("_error") and r.get("excess_vs_spy") is not None]
    best = max(valid, key=lambda x: float(x["excess_vs_spy"])) if valid else None
    all_positive = valid and all(float(r.get("excess_vs_spy", 0)) > 0 for r in valid)
    pf_above_15 = sum(1 for r in valid if r.get("profit_factor") is not None and float(r["profit_factor"]) > 1.5)
    dd_vals = [r["max_drawdown"] for r in valid if r.get("max_drawdown") is not None]

    lines.extend([
        "",
        "## Analiz",
        "",
        "1. **Hangi universe en iyi performansı veriyor:** " + (f"{best['universe']} (excess_vs_spy en yüksek)." if best else "Yeterli veri yok."),
        "",
        "2. **Edge tüm universe'lerde korunuyor mu:** " + ("Evet, tüm evrenlerde excess_vs_spy pozitif." if all_positive and len(valid) == len(universes) else f"Kısmen veya hayır. Pozitif excess: {sum(1 for r in valid if r.get('excess_vs_spy') and float(r['excess_vs_spy']) > 0)}/{len(valid)} evren."),
        "",
        "3. **Profit factor nerelerde >1.5:** " + (f"{pf_above_15}/{len(valid)} evrende >1.5." if valid else "—"),
        "",
        "4. **Drawdown stabil mi:** " + (f"max_drawdown değerleri: {[round(float(d), 4) for d in dd_vals]}." if dd_vals else "—"),
        "",
        "## Sonuç",
        "",
    ])
    if all_positive and len(valid) >= 2 and pf_above_15 >= (len(valid) // 2 + 1):
        lines.append("**Edge portable.** Strateji farklı evrenlerde de çalışıyor; edge taşınabilir.")
    else:
        lines.append("**Universe specific edge.** Edge büyük ölçüde belirli evrene özgü veya tüm evrenlerde güçlü değil.")

    report_path_obj.write_text("\n".join(lines), encoding="utf-8")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Universe robustness: NASDAQ100, SP500, Russell1000 (neutral_and_bullish, vsm=1.3).")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--universes", type=str, nargs="*", default=None, help="Ticker dosya yolları (varsayılan: nasdaq100, sp500, russell1000)")
    parser.add_argument("--output-base-dir", type=str, default="outputs/experiments")
    parser.add_argument("--report-path", type=str, default="outputs/universe_robustness_report.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    universes = args.universes or DEFAULT_UNIVERSES
    run_universe_robustness(
        universes=universes,
        period=args.period,
        base_output_dir=args.output_base_dir,
        report_path=args.report_path,
    )


if __name__ == "__main__":
    main()
