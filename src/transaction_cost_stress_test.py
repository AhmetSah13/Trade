# -*- coding: utf-8 -*-
"""
Transaction cost / slippage stress test.

Aynı strateji (volume_spike=1.3, neutral_and_bullish) tek evrende çalıştırılır;
maliyet senaryoları (0, 0.1%, 0.2%, 0.3% işlem başına, entry+exit) trade log üzerinde
uygulanarak metrikler yeniden hesaplanır.

Çıktı: outputs/transaction_cost_stress_test.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .canonical_strategy_runner import run_canonical_strategy
from .regime_engine import DEFAULT_OUTPUT_PATH as REGIME_SERIES_PATH

TICKER_FILE = "data/tickers_nasdaq100.txt"
PERIOD = "5y"
COST_SCENARIOS_PCT = [0.0, 0.1, 0.2, 0.3]  # yüzde; her biri entry+exit için uygulanır (round-trip = 2x)


def _round_trip_cost_decimal(cost_pct: float) -> float:
    """Yüzde (örn 0.1) -> round-trip ondalık maliyet (entry+exit). 0.1% -> 0.001 * 2 = 0.002."""
    return 2.0 * (float(cost_pct) / 100.0)


def _metrics_from_adjusted_returns(
    df: pd.DataFrame,
    cost_pct: float,
    spy_return: float,
) -> Dict[str, Any]:
    """
    trade_log DataFrame'de return_pct ve position_weight ile maliyet düşülmüş
    getirilerden metrikleri hesaplar.
    """
    ret_col = "return_pct"
    weight_col = "position_weight"
    if ret_col not in df.columns or df.empty:
        return {
            "total_trades": 0,
            "win_rate": None,
            "profit_factor": None,
            "cumulative_return": None,
            "max_drawdown": None,
            "excess_vs_spy": None,
        }
    gross = df[ret_col].astype(float)
    cost_decimal = _round_trip_cost_decimal(cost_pct)
    net = gross - cost_decimal
    weights = df[weight_col].astype(float) if weight_col in df.columns else pd.Series(1.0 / len(df), index=df.index)

    total_trades = len(net)
    win_rate = float((net > 0).sum() / total_trades) if total_trades else None
    pos_sum = float(net[net > 0].sum())
    neg_sum = float(net[net < 0].sum())
    if neg_sum == 0:
        profit_factor = float("inf") if pos_sum > 0 else None
    else:
        profit_factor = pos_sum / abs(neg_sum)

    # Portföy equity: her trade'de equity *= (1 + weight * net_return)
    equity = 1.0
    curve = [equity]
    for i in range(len(net)):
        equity *= 1.0 + weights.iloc[i] * net.iloc[i]
        curve.append(equity)
    cumulative_return = float(curve[-1] - 1.0) if curve else None
    eq_series = pd.Series(curve)
    running_max = eq_series.cummax()
    dd = (eq_series - running_max) / running_max
    max_drawdown = float(dd.min()) if len(dd) else None
    excess_vs_spy = (cumulative_return - spy_return) if cumulative_return is not None and spy_return is not None else None

    return {
        "total_trades": total_trades,
        "win_rate": win_rate,
        "profit_factor": profit_factor if profit_factor != float("inf") else None,
        "cumulative_return": cumulative_return,
        "max_drawdown": max_drawdown,
        "excess_vs_spy": excess_vs_spy,
    }


def _fmt(v: Any, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and (pd.isna(v) or v == float("inf"))):
        return "—"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if pct:
        return f"{fv:.2%}"
    return f"{fv:.4f}"


def run_transaction_cost_stress_test(
    ticker_file: str = TICKER_FILE,
    period: str = PERIOD,
    cost_scenarios_pct: Optional[List[float]] = None,
    base_output_dir: str = "outputs/experiments",
    report_path: str = "outputs/transaction_cost_stress_test.md",
) -> List[Dict[str, Any]]:
    """
    Önce 0 maliyetle baseline çalıştırır, trade log'u yükler; her maliyet senaryosu
    için metrikleri hesaplayıp rapor yazar.
    """
    base_output_dir = Path(base_output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)
    cost_scenarios_pct = cost_scenarios_pct or COST_SCENARIOS_PCT

    if not REGIME_SERIES_PATH.exists() or REGIME_SERIES_PATH.stat().st_size == 0:
        try:
            from .generate_regime_series import generate_regime_series
            generate_regime_series(period=period, output_path=REGIME_SERIES_PATH)
        except Exception as e:  # pylint: disable=broad-except
            raise RuntimeError(
                "Transaction cost test için market_regime_series.csv gerekli. Önce: python -m src.generate_regime_series --period " + period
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

    baseline_dir = base_output_dir / "transaction_cost_baseline"
    run_canonical_strategy(**common, ticker_file=ticker_file, output_dir=baseline_dir)
    trade_log_path = baseline_dir / "trade_log.csv"
    summary_path = baseline_dir / "summary.json"

    if not trade_log_path.exists():
        raise FileNotFoundError(f"Baseline trade log bulunamadı: {trade_log_path}")

    df = pd.read_csv(trade_log_path)
    import json
    spy_return = None
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
        spy_return = summary.get("spy_return")

    rows: List[Dict[str, Any]] = []
    for cost_pct in cost_scenarios_pct:
        m = _metrics_from_adjusted_returns(df, cost_pct, spy_return or 0.0)
        m["cost"] = cost_pct
        rows.append(m)

    report_path_obj = Path(report_path)
    report_path_obj.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Transaction Cost / Slippage Stress Test",
        "",
        "Strateji sabit: volume_spike_multiplier=1.3, market_regime_filter=neutral_and_bullish.",
        f"Evren: `{ticker_file}`, period: `{period}`.",
        "Maliyet her işlemde entry + exit uygulanmış (round-trip = 2 × cost).",
        "",
        "## Sonuç tablosu",
        "",
        "| cost | trades | win_rate | profit_factor | return | max_dd | excess_vs_spy |",
        "| ---- | ------ | -------- | -------------- | ------ | ------ | ------------- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['cost']}% | {r['total_trades']} | {_fmt(r.get('win_rate'), pct=True)} | "
            f"{_fmt(r.get('profit_factor'))} | {_fmt(r.get('cumulative_return'))} | {_fmt(r.get('max_drawdown'))} | {_fmt(r.get('excess_vs_spy'))} |"
        )

    # Analiz (veriye dayalı)
    lines.extend(["", "## Analiz", ""])
    lines.append("1. **Profit factor maliyetle nasıl değişiyor:** Maliyet arttıkça net getiri düşer; kârlı işlemler azalır, zararlar sabit kaldığı için PF azalır. Tablodaki PF sütunu bu düşüşü gösterir.")
    lines.append("")
    excess_vals = [(r["cost"], r.get("excess_vs_spy")) for r in rows if r.get("excess_vs_spy") is not None]
    neg_excess = [(c, e) for c, e in excess_vals if e is not None and float(e) < 0]
    if neg_excess:
        first_neg = min(neg_excess, key=lambda x: x[0])
        lines.append(f"2. **Excess_vs_spy hangi noktada negatif oluyor:** İlk negatif excess **{first_neg[0]}%** maliyet seviyesinde (excess ≈ {_fmt(first_neg[1])}).")
    else:
        lines.append("2. **Excess_vs_spy hangi noktada negatif oluyor:** Test edilen aralıkta (0–0.3%) excess_vs_spy negatife düşmüyor.")
    lines.append("")
    pf_above_15 = [(r["cost"], r.get("profit_factor")) for r in rows if r.get("profit_factor") is not None and float(r["profit_factor"]) > 1.5]
    if pf_above_15:
        max_cost_15 = max(c for c, _ in pf_above_15)
        lines.append(f"3. **PF hangi cost seviyesine kadar >1.5 kalıyor:** **{max_cost_15}%** maliyete kadar PF > 1.5.")
    else:
        lines.append("3. **PF hangi cost seviyesine kadar >1.5 kalıyor:** Test edilen senaryolarda PF hiçbirinde 1.5 üzerinde değil.")
    lines.append("")

    lines.append("## Sonuç")
    lines.append("")
    # Gerçekçi maliyet: genelde 0.05–0.15% per side (round-trip 0.1–0.3%). 0.2% per side = 0.4% round-trip.
    # Kullanıcı 0.1, 0.2, 0.3% "per trade" dedi — entry+exit'e uygulanıyor, yani 0.1% = her tarafta 0.1%, round-trip 0.2%.
    realistic = [r for r in rows if r["cost"] in (0.1, 0.2) and r.get("excess_vs_spy") is not None]
    survives = realistic and all(float(r["excess_vs_spy"]) > 0 for r in realistic)
    if survives and any(r.get("profit_factor") and float(r["profit_factor"]) > 1.5 for r in rows if r["cost"] in (0.1, 0.2)):
        lines.append("**Strateji gerçekçi işlem maliyetleri altında yaşayabilir.** 0.1–0.2% per-trade (entry+exit) seviyesinde excess_vs_spy pozitif ve PF > 1.5 korunuyorsa canlıda uygulanabilir.")
    elif survives:
        lines.append("**Strateji sınırda.** Gerçekçi maliyetlerde excess pozitif kalıyor ancak PF zayıflayabilir; düşük maliyetli broker ve dikkatli execution önerilir.")
    else:
        lines.append("**Strateji gerçekçi işlem maliyetleri altında edge’i korumuyor.** Excess negatife dönüyorsa veya PF < 1.5 ise canlıda kullanılmadan önce maliyet düşürme veya strateji sadeleştirme gerekir.")
    report_path_obj.write_text("\n".join(lines), encoding="utf-8")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transaction cost / slippage stress test (0, 0.1, 0.2, 0.3% per trade, entry+exit).")
    parser.add_argument("--period", type=str, default=PERIOD)
    parser.add_argument("--ticker-file", type=str, default=TICKER_FILE)
    parser.add_argument("--output-base-dir", type=str, default="outputs/experiments")
    parser.add_argument("--report-path", type=str, default="outputs/transaction_cost_stress_test.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_transaction_cost_stress_test(
        ticker_file=args.ticker_file,
        period=args.period,
        base_output_dir=args.output_base_dir,
        report_path=args.report_path,
    )


if __name__ == "__main__":
    main()
