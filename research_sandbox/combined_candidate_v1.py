from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from research_sandbox.benchmark_metrics import compute_benchmark_relative_metrics
from research_sandbox.data_loader import load_ohlcv_csv
from research_sandbox.portfolio_mtm_simulation import (
    _apply_capacity,
    _daily_mtm,
    _find_benchmark_path,
    _load_trades_and_closes,
)

COMPONENTS = [
    "benchmark_relative_strength_pullback",
    "gap_down_reversal",
    "pead_positive_surprise_reaction",
]


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "INF" if value > 0 else "-INF"
    return value


def _profit_factor(returns: pd.Series) -> float | None:
    values = pd.to_numeric(returns, errors="coerce").dropna()
    if values.empty:
        return None
    gross_profit = float(values[values > 0].sum())
    gross_loss = float(abs(values[values < 0].sum()))
    if gross_loss > 0:
        return gross_profit / gross_loss
    if gross_profit > 0:
        return float("inf")
    return None


def _scores_comparable(trades: pd.DataFrame) -> bool:
    if trades.empty or "source_idea" not in trades.columns:
        return False
    by_source = (
        trades.groupby("source_idea")["score"]
        .apply(lambda s: pd.to_numeric(s, errors="coerce").dropna().shape[0] > 0)
        .to_dict()
    )
    return all(bool(by_source.get(name, False)) for name in COMPONENTS)


def _combined_pool(
    data_dir: Path,
    hold_days: int,
    cost_bps: float,
    benchmark_ohlcv: pd.DataFrame,
    benchmark_name: str,
    earnings_file: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    closes_ref: pd.DataFrame | None = None
    for idea in COMPONENTS:
        trades, closes = _load_trades_and_closes(
            data_dir=data_dir,
            hold_days=hold_days,
            cost_bps=cost_bps,
            idea=idea,
            benchmark_ohlcv=benchmark_ohlcv if idea.startswith("benchmark_") else None,
            benchmark_name=benchmark_name if idea.startswith("benchmark_") else None,
            earnings_file=earnings_file,
        )
        if closes_ref is None:
            closes_ref = closes
        if trades.empty:
            continue
        trades = trades.copy()
        trades["source_idea"] = idea
        frames.append(trades)
    combined = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    if not combined.empty:
        combined = combined.sort_values(["entry_date", "source_idea", "ticker"]).reset_index(drop=True)
    return combined, (closes_ref if closes_ref is not None else pd.DataFrame())


def _component_stats(capacity_trades: pd.DataFrame) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for source, group in capacity_trades.groupby("source_idea"):
        taken = group[group["status"] == "TAKEN"].copy()
        skipped = group[group["status"] == "SKIPPED_CAPACITY"].copy()
        net_returns = pd.to_numeric(taken.get("net_return", pd.Series(dtype=float)), errors="coerce").dropna()
        contribution = (
            float(pd.to_numeric(taken.get("position_weight"), errors="coerce").fillna(0.0).mul(net_returns, fill_value=0.0).sum())
            if not taken.empty
            else 0.0
        )
        out.append(
            {
                "source_idea": source,
                "trades_taken": int(len(taken)),
                "trades_skipped_capacity": int(len(skipped)),
                "pf": _profit_factor(net_returns),
                "avg_return": float(net_returns.mean()) if not net_returns.empty else None,
                "total_contribution_est": contribution,
            }
        )
    return sorted(out, key=lambda x: x["source_idea"])


def _individual_gate_comparison(results_root: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idea in COMPONENTS:
        path = results_root / f"{idea}_portfolio_mtm" / "portfolio_mtm_summary.json"
        if not path.exists():
            out.append({"idea": idea, "benchmark_gate_status": "NOT_RUN", "baseline10_excess_cagr": "NOT_RUN"})
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        baseline10 = next(
            (
                r
                for r in payload.get("simulations", [])
                if r.get("scenario") == "baseline" and int(r.get("max_positions", 0)) == 10
            ),
            None,
        )
        bench = (baseline10 or {}).get("benchmark_relative", {})
        out.append(
            {
                "idea": idea,
                "benchmark_gate_status": payload.get("benchmark_gate_verdict", "NOT_RUN"),
                "baseline10_excess_cagr": bench.get("excess_CAGR", "NOT_RUN"),
                "baseline10_portfolio_sharpe": bench.get("portfolio_sharpe", "NOT_RUN"),
                "baseline10_benchmark_sharpe": bench.get("benchmark_sharpe", "NOT_RUN"),
            }
        )
    return out


def _gate_verdict(metrics: dict[str, Any] | None) -> tuple[str, str]:
    if not metrics:
        return "INCONCLUSIVE", "benchmark-relative metrics unavailable"
    required = ["excess_CAGR", "portfolio_sharpe", "benchmark_sharpe", "portfolio_max_drawdown", "benchmark_max_drawdown"]
    if any(metrics.get(k) is None for k in required):
        return "INCONCLUSIVE", f"missing required fields: {required}"
    excess = float(metrics["excess_CAGR"])
    ps = float(metrics["portfolio_sharpe"])
    bs = float(metrics["benchmark_sharpe"])
    pdd = float(metrics["portfolio_max_drawdown"])
    bdd = float(metrics["benchmark_max_drawdown"])
    if excess > 0 and ps >= bs and pdd >= bdd - 0.05:
        return "PASS_BENCHMARK_GATE", "positive excess CAGR with Sharpe >= benchmark and acceptable drawdown delta"
    return "FAIL_BENCHMARK_GATE", "fails one or more gate checks (excess CAGR, Sharpe, drawdown)"


def _table_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    cols = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def run(
    data_dir: str | Path,
    benchmark: str = "SPY",
    earnings_file: str | Path = "data/earnings.csv",
    hold_days: int = 5,
    cost_bps: float = 10.0,
    max_positions: int = 10,
    output_dir: str | Path = "research_sandbox/results/combined_candidate_v1",
) -> dict[str, Any]:
    root = Path(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_root = Path("research_sandbox/results")

    benchmark_path = _find_benchmark_path(root, benchmark)
    benchmark_ohlcv = load_ohlcv_csv(benchmark_path) if benchmark_path is not None else pd.DataFrame()
    if benchmark_ohlcv.empty:
        raise ValueError(f"Benchmark CSV not found or empty for {benchmark}")

    combined, closes = _combined_pool(
        data_dir=root,
        hold_days=hold_days,
        cost_bps=cost_bps,
        benchmark_ohlcv=benchmark_ohlcv,
        benchmark_name=benchmark,
        earnings_file=Path(earnings_file),
    )

    if combined.empty:
        summary = {
            "verdict": "INCONCLUSIVE",
            "reason": "no trades generated from component ideas",
            "components": COMPONENTS,
        }
        (out_dir / "combined_summary.json").write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
        pd.DataFrame().to_csv(out_dir / "combined_equity.csv", index=False)
        pd.DataFrame().to_csv(out_dir / "combined_trades.csv", index=False)
        (out_dir / "combined_report.md").write_text("# Combined Candidate V1\n\nNo trades generated.\n", encoding="utf-8")
        return summary

    score_mode = "SCORE_DESC" if _scores_comparable(combined) else "DETERMINISTIC_SOURCE_TICKER"
    capacity = _apply_capacity(combined, max_positions=max_positions, scenario="baseline")
    if score_mode == "DETERMINISTIC_SOURCE_TICKER":
        capacity = capacity.sort_values(["entry_date", "source_idea", "ticker"]).reset_index(drop=True)

    summary_mtm, equity, trades = _daily_mtm(capacity, closes=closes, max_positions=max_positions, scenario="baseline")
    benchmark_metrics, _ = compute_benchmark_relative_metrics(
        portfolio_equity=equity[["date", "equity"]].copy(),
        benchmark_ohlcv=benchmark_ohlcv,
        benchmark_name=benchmark,
    )
    gate_status, gate_reason = _gate_verdict(benchmark_metrics)
    component_contrib = _component_stats(capacity)
    individual_compare = _individual_gate_comparison(results_root)

    combined_summary = {
        "name": "combined_candidate_v1",
        "components": COMPONENTS,
        "data_dir": str(root),
        "benchmark": benchmark,
        "benchmark_path": str(benchmark_path) if benchmark_path is not None else None,
        "earnings_file": str(earnings_file),
        "hold_days": int(hold_days),
        "cost_bps": float(cost_bps),
        "max_positions": int(max_positions),
        "score_selection_mode": score_mode,
        "score_comparability_limitation": (
            "scores are not naturally comparable across ideas; deterministic source_idea/ticker tie-break order applied"
            if score_mode == "DETERMINISTIC_SOURCE_TICKER"
            else "scores were available across all components and used for selection"
        ),
        "combined_portfolio": {
            **summary_mtm,
            "portfolio_CAGR": benchmark_metrics.get("portfolio_CAGR"),
            "benchmark_CAGR": benchmark_metrics.get("benchmark_CAGR"),
            "excess_CAGR": benchmark_metrics.get("excess_CAGR"),
            "portfolio_sharpe": benchmark_metrics.get("portfolio_sharpe"),
            "benchmark_sharpe": benchmark_metrics.get("benchmark_sharpe"),
            "portfolio_max_drawdown": benchmark_metrics.get("portfolio_max_drawdown"),
            "benchmark_max_drawdown": benchmark_metrics.get("benchmark_max_drawdown"),
            "beta": benchmark_metrics.get("beta"),
            "correlation": benchmark_metrics.get("correlation"),
            "benchmark_gate_status": gate_status,
            "benchmark_gate_reason": gate_reason,
        },
        "per_component_contribution": component_contrib,
        "individual_component_benchmark_gate_comparison": individual_compare,
        "final_verdict": gate_status,
    }

    (out_dir / "combined_summary.json").write_text(
        json.dumps(_json_safe(combined_summary), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    equity.to_csv(out_dir / "combined_equity.csv", index=False)
    trades.to_csv(out_dir / "combined_trades.csv", index=False)

    lines = [
        "# Combined Candidate V1",
        "",
        f"- components: {', '.join(COMPONENTS)}",
        f"- max_positions: {max_positions}",
        f"- benchmark: {benchmark}",
        f"- score_selection_mode: {score_mode}",
        f"- benchmark_gate_status: **{gate_status}**",
        "",
        "## Combined Benchmark-Relative",
        "",
        f"- portfolio CAGR: {benchmark_metrics.get('portfolio_CAGR')}",
        f"- SPY CAGR: {benchmark_metrics.get('benchmark_CAGR')}",
        f"- excess CAGR: {benchmark_metrics.get('excess_CAGR')}",
        f"- portfolio Sharpe: {benchmark_metrics.get('portfolio_sharpe')}",
        f"- SPY Sharpe: {benchmark_metrics.get('benchmark_sharpe')}",
        f"- max drawdown: {benchmark_metrics.get('portfolio_max_drawdown')}",
        f"- beta: {benchmark_metrics.get('beta')}",
        f"- correlation: {benchmark_metrics.get('correlation')}",
        "",
        "## Per-Component Contribution",
        "",
        _table_md(pd.DataFrame(component_contrib)),
        "",
        "## Individual Component Benchmark Gate",
        "",
        _table_md(pd.DataFrame(individual_compare)),
        "",
        "## Limitation",
        "",
        combined_summary["score_comparability_limitation"],
        "",
    ]
    (out_dir / "combined_report.md").write_text("\n".join(lines), encoding="utf-8")
    return combined_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sandbox-only combined candidate v1 portfolio test.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--benchmark", default="SPY", choices=["SPY", "QQQ"])
    parser.add_argument("--earnings-file", default="data/earnings.csv")
    parser.add_argument("--hold-days", type=int, default=5)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--max-positions", type=int, default=10)
    parser.add_argument("--output-dir", default="research_sandbox/results/combined_candidate_v1")
    args = parser.parse_args()
    summary = run(
        data_dir=args.data_dir,
        benchmark=args.benchmark,
        earnings_file=args.earnings_file,
        hold_days=args.hold_days,
        cost_bps=args.cost_bps,
        max_positions=args.max_positions,
        output_dir=args.output_dir,
    )
    print(json.dumps(_json_safe(summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
