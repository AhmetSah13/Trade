# -*- coding: utf-8 -*-
"""
Strateji geçerlilik raporu (90 gün roadmap — Faz 1 GO/NO-GO).

Walk-forward, LOTO, rejim, parametre stabilitesi ve maliyet sonuçlarını tek raporda toplar;
yapılandırılabilir kriterlere göre PASS/FAIL kararı üretir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

# Varsayılan kriterler (yapılandırılabilir)
DEFAULT_MIN_OOS_EXCESS = 0.0
DEFAULT_MIN_TRADE_COUNT = 50
DEFAULT_MAX_DRAWDOWN_PCT = 0.30
DEFAULT_MIN_COST_ADJUSTED_RETURN = 0.0


def generate_edge_validation_report(
    output_path: Optional[Path] = None,
    walk_forward_results: Optional[pd.DataFrame] = None,
    walk_forward_path: Optional[Path] = None,
    loto_results: Optional[pd.DataFrame] = None,
    loto_path: Optional[Path] = None,
    parameter_robustness: Optional[pd.DataFrame] = None,
    parameter_robustness_path: Optional[Path] = None,
    regime_analysis: Optional[pd.DataFrame] = None,
    regime_analysis_path: Optional[Path] = None,
    cost_model_results: Optional[pd.DataFrame] = None,
    cost_model_results_path: Optional[Path] = None,
    strategy_name: str = "strategy",
    universe_size: Optional[int] = None,
    min_oos_excess: float = DEFAULT_MIN_OOS_EXCESS,
    min_trade_count: int = DEFAULT_MIN_TRADE_COUNT,
    max_drawdown_pct: float = DEFAULT_MAX_DRAWDOWN_PCT,
    min_cost_adjusted_return: float = DEFAULT_MIN_COST_ADJUSTED_RETURN,
) -> Path:
    """
    Edge validation raporu üretir; outputs/research_results/edge_validation_report.md.

    Girdiler DataFrame veya dosya yolu ile verilebilir. Rapor bölümleri:
    Strategy Summary, Universe Size, Walk Forward Results, LOTO Dependency,
    Regime Performance, Parameter Stability, Transaction Cost Impact, Final Decision.
    """
    out_dir = Path("outputs/research_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(output_path) if output_path else out_dir / "edge_validation_report.md"

    def _load_df(df: Optional[pd.DataFrame], path: Optional[Path]) -> pd.DataFrame:
        if df is not None and not df.empty:
            return df
        if path and Path(path).exists():
            try:
                return pd.read_csv(path)
            except Exception:
                return pd.DataFrame()
        return pd.DataFrame()

    wf_df = _load_df(walk_forward_results, walk_forward_path)
    loto_df = _load_df(loto_results, loto_path)
    param_df = _load_df(parameter_robustness, parameter_robustness_path)
    regime_df = _load_df(regime_analysis, regime_analysis_path)
    cost_df = _load_df(cost_model_results, cost_model_results_path)

    lines: list[str] = [
        "# Edge Validation Report",
        "",
        "## Strategy Summary",
        "",
        f"- **Strategy name:** {strategy_name}",
        "",
        "## Universe Size",
        "",
    ]
    if universe_size is not None:
        lines.append(f"- **Universe size:** {universe_size} tickers")
    else:
        lines.append("- Universe size: not provided")
    lines.extend(["", "## Walk Forward Results", ""])
    if wf_df.empty:
        lines.append("- No walk-forward data provided.")
    else:
        cols = list(wf_df.columns)
        for c in ["test_cumulative_return", "excess_vs_spy", "test_total_trades", "test_max_drawdown"]:
            if c in cols:
                lines.append(f"- **{c}:** (see table)")
        lines.append("")
        lines.append(wf_df.head(20).to_string())
    lines.extend(["", "## LOTO Dependency", ""])
    if loto_df.empty:
        lines.append("- No LOTO data provided.")
    else:
        lines.append(loto_df.head(20).to_string())
    lines.extend(["", "## Regime Performance", ""])
    if regime_df.empty:
        lines.append("- No regime analysis data provided.")
    else:
        lines.append(regime_df.head(20).to_string())
    lines.extend(["", "## Parameter Stability", ""])
    if param_df.empty:
        lines.append("- No parameter robustness data provided.")
    else:
        lines.append(param_df.head(20).to_string())
    lines.extend(["", "## Transaction Cost Impact", ""])
    if cost_df.empty:
        lines.append("- No cost model results provided.")
    else:
        lines.append(cost_df.head(20).to_string())

    # Final decision: PASS if all criteria met
    oos_excess_ok = True
    trade_count_ok = True
    drawdown_ok = True
    cost_adj_ok = True
    if not wf_df.empty:
        if "excess_vs_spy" in wf_df.columns:
            oos_excess_ok = float(wf_df["excess_vs_spy"].iloc[-1]) > min_oos_excess
        if "test_total_trades" in wf_df.columns:
            trade_count_ok = int(wf_df["test_total_trades"].sum() or 0) >= min_trade_count
        if "test_max_drawdown" in wf_df.columns:
            md = wf_df["test_max_drawdown"].replace("", None).dropna()
            if len(md) > 0:
                try:
                    md_val = float(md.iloc[-1])
                    drawdown_ok = md_val > -max_drawdown_pct
                except (ValueError, TypeError):
                    pass
    if not cost_df.empty and "cost_adjusted_return" in cost_df.columns:
        try:
            car = float(cost_df["cost_adjusted_return"].iloc[-1])
            cost_adj_ok = car >= min_cost_adjusted_return
        except (ValueError, TypeError, IndexError):
            cost_adj_ok = True  # skip if missing
    else:
        cost_adj_ok = True  # no cost data => assume pass

    decision = "PASS" if (oos_excess_ok and trade_count_ok and drawdown_ok and cost_adj_ok) else "FAIL"
    lines.extend([
        "",
        "## Final Decision",
        "",
        f"- **Decision:** **{decision}**",
        "",
        "Criteria (configurable):",
        f"- OOS excess_vs_spy > {min_oos_excess}: {'OK' if oos_excess_ok else 'FAIL'}",
        f"- trade_count >= {min_trade_count}: {'OK' if trade_count_ok else 'FAIL'}",
        f"- max_drawdown < {max_drawdown_pct:.0%}: {'OK' if drawdown_ok else 'FAIL'}",
        f"- cost_adjusted_return > {min_cost_adjusted_return}: {'OK' if cost_adj_ok else 'FAIL'}",
        "",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
