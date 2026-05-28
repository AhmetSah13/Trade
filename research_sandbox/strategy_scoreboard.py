from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


IDEAS = [
    "benchmark_aware_gap_up_continuation",
    "pead_positive_surprise_reaction",
    "pead_positive_surprise",
    "example_breakout_20d",
    "gap_down_reversal",
    "relative_strength_pullback",
    "benchmark_relative_strength_pullback",
    "benchmark_relative_momentum_acceleration",
]

SUMMARY_CANDIDATES = {
    "benchmark_aware_gap_up_continuation": ["benchmark_aware_gap_up_continuation"],
    "pead_positive_surprise": ["pead_positive_surprise"],
    "pead_positive_surprise_reaction": ["pead_positive_surprise_reaction"],
    "example_breakout_20d": ["breakout_20d_all", "example_breakout_20d"],
    "gap_down_reversal": ["gap_down_reversal_all", "gap_down_reversal"],
    "relative_strength_pullback": ["relative_strength_pullback_all", "relative_strength_pullback"],
    "benchmark_relative_strength_pullback": ["benchmark_relative_strength_pullback"],
    "benchmark_relative_momentum_acceleration": ["benchmark_relative_momentum_acceleration"],
}

MTM_CANDIDATES = {
    "benchmark_aware_gap_up_continuation": "benchmark_aware_gap_up_continuation_portfolio_mtm",
    "pead_positive_surprise": "pead_positive_surprise_portfolio_mtm",
    "pead_positive_surprise_reaction": "pead_positive_surprise_reaction_portfolio_mtm",
    "gap_down_reversal": "gap_down_reversal_portfolio_mtm",
    "relative_strength_pullback": "relative_strength_pullback_portfolio_mtm",
    "benchmark_relative_strength_pullback": "benchmark_relative_strength_pullback_portfolio_mtm",
}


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


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists() or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _first_existing_summary(results_dir: Path, idea: str) -> tuple[dict[str, Any] | None, str]:
    for dirname in SUMMARY_CANDIDATES[idea]:
        path = results_dir / dirname / "summary.json"
        data = _read_json(path)
        if data is not None:
            return data, str(path)
    return None, "NOT_RUN"


def _baseline_mtm(results_dir: Path, idea: str) -> tuple[dict[str, Any] | None, str]:
    dirname = MTM_CANDIDATES.get(idea)
    if dirname is None:
        return None, "NOT_RUN"
    path = results_dir / dirname / "portfolio_mtm_summary.json"
    data = _read_json(path)
    if data is None:
        return None, "NOT_RUN"
    baseline10 = next(
        (
            row
            for row in data.get("simulations", [])
            if row.get("scenario") == "baseline" and row.get("max_positions") == 10
        ),
        None,
    )
    if baseline10 is None:
        return None, str(path)
    out = dict(baseline10)
    out["benchmark_gate_status"] = data.get("benchmark_gate_verdict", "NOT_RUN")
    return out, str(path)


def _number_or_not_run(value: Any) -> Any:
    return value if value is not None else "NOT_RUN"


def suggested_status(row: dict[str, Any]) -> str:
    trade_pf = row.get("trade_pf")
    test_pf = row.get("test_pf")
    excess_cagr = row.get("excess_cagr")
    portfolio_sharpe = row.get("portfolio_sharpe")
    benchmark_sharpe = row.get("benchmark_sharpe")
    beta = row.get("beta")
    mtm_dd = row.get("mtm_max_dd")
    benchmark_dd = row.get("benchmark_max_dd")

    if isinstance(trade_pf, (int, float)) and trade_pf < 1.0:
        return "REJECT"
    if isinstance(test_pf, (int, float)) and test_pf < 1.0:
        return "REJECT"
    if excess_cagr == "NOT_RUN" or portfolio_sharpe == "NOT_RUN" or benchmark_sharpe == "NOT_RUN":
        if isinstance(trade_pf, (int, float)) and trade_pf > 1.0:
            return "WATCH"
        return "NOT_RUN"
    if (
        isinstance(excess_cagr, (int, float))
        and isinstance(portfolio_sharpe, (int, float))
        and isinstance(benchmark_sharpe, (int, float))
        and excess_cagr > 0
        and portfolio_sharpe >= benchmark_sharpe
    ):
        return "PROMOTE_TO_NEXT_RESEARCH"
    if (
        isinstance(excess_cagr, (int, float))
        and isinstance(portfolio_sharpe, (int, float))
        and isinstance(benchmark_sharpe, (int, float))
        and excess_cagr < 0
        and portfolio_sharpe < benchmark_sharpe
    ):
        return "FAIL_BENCHMARK_GATE"
    if (
        isinstance(excess_cagr, (int, float))
        and isinstance(beta, (int, float))
        and isinstance(mtm_dd, (int, float))
        and isinstance(benchmark_dd, (int, float))
        and excess_cagr < 0
        and beta < 0.5
        and mtm_dd >= benchmark_dd + 0.05
    ):
        return "DIVERSIFIER_CANDIDATE"
    return "WATCH"


def status_detail(row: dict[str, Any]) -> str:
    idea = str(row.get("idea", ""))
    if idea == "pead_positive_surprise_reaction":
        return "EVENT_COMPONENT_CANDIDATE"
    if idea == "pead_positive_surprise":
        return "NONE"
    return "NONE"


def build_scoreboard(results_dir: str | Path = "research_sandbox/results") -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    root = Path(results_dir)
    rows: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []

    for idea in IDEAS:
        summary, summary_source = _first_existing_summary(root, idea)
        mtm, mtm_source = _baseline_mtm(root, idea)
        benchmark = (mtm or {}).get("benchmark_relative", {})
        row = {
            "idea": idea,
            "trade_count": _number_or_not_run((summary or {}).get("trade_count")),
            "trade_pf": _number_or_not_run((summary or {}).get("profit_factor")),
            "train_pf": _number_or_not_run(((summary or {}).get("train") or {}).get("profit_factor")),
            "test_pf": _number_or_not_run(((summary or {}).get("test") or {}).get("profit_factor")),
            "mtm_cagr": _number_or_not_run((mtm or {}).get("cagr")),
            "mtm_max_dd": _number_or_not_run((mtm or {}).get("max_drawdown")),
            "mtm_pf": _number_or_not_run((mtm or {}).get("profit_factor")),
            "benchmark_cagr": _number_or_not_run(benchmark.get("benchmark_CAGR")),
            "excess_cagr": _number_or_not_run(benchmark.get("excess_CAGR")),
            "portfolio_sharpe": _number_or_not_run(benchmark.get("portfolio_sharpe")),
            "benchmark_sharpe": _number_or_not_run(benchmark.get("benchmark_sharpe")),
            "benchmark_gate_status": (mtm or {}).get("benchmark_gate_status", "NOT_RUN"),
        }
        row["suggested_status"] = suggested_status(
            {
                **row,
                "beta": benchmark.get("beta", "NOT_RUN"),
                "benchmark_max_dd": benchmark.get("benchmark_max_drawdown", "NOT_RUN"),
            }
        )
        row["status_detail"] = status_detail(row)
        rows.append(row)
        metadata.append(
            {
                "idea": idea,
                "trade_summary_source": summary_source,
                "mtm_source": mtm_source,
                "robustness_source": _robustness_source(root, idea),
                "benchmark_alignment": benchmark.get("benchmark_alignment", "NOT_RUN"),
                "benchmark_aligned_observation_count": benchmark.get("aligned_observation_count", "NOT_RUN"),
                "benchmark_dropped_portfolio_dates": benchmark.get("dropped_portfolio_dates_without_benchmark", "NOT_RUN"),
                "beta": benchmark.get("beta", "NOT_RUN"),
                "benchmark_max_dd": benchmark.get("benchmark_max_drawdown", "NOT_RUN"),
            }
        )
    return pd.DataFrame(rows), metadata


def _robustness_source(results_dir: Path, idea: str) -> str:
    if idea != "relative_strength_pullback":
        return "NOT_RUN"
    path = results_dir / "relative_strength_pullback_robustness" / "robustness_summary.json"
    return str(path) if path.exists() else "NOT_RUN"


def _table_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"

    def _fmt(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    lines = [
        "| " + " | ".join(str(c) for c in df.columns) + " |",
        "| " + " | ".join("---" for _ in df.columns) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def _ranking(scoreboard: pd.DataFrame) -> pd.DataFrame:
    status_order = {
        "PROMOTE_TO_NEXT_RESEARCH": 0,
        "DIVERSIFIER_CANDIDATE": 1,
        "WATCH": 2,
        "FAIL_BENCHMARK_GATE": 3,
        "REJECT": 4,
        "NOT_RUN": 5,
    }
    ranked = scoreboard.copy()
    ranked["_status_rank"] = ranked["suggested_status"].map(status_order).fillna(99)
    ranked["_excess_sort"] = pd.to_numeric(ranked["excess_cagr"], errors="coerce").fillna(float("-inf"))
    ranked = ranked.sort_values(["_status_rank", "_excess_sort", "trade_pf"], ascending=[True, False, False]).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked[
        [
            "rank",
            "idea",
            "suggested_status",
            "excess_cagr",
            "trade_pf",
            "test_pf",
            "benchmark_gate_status",
            "status_detail",
        ]
    ]


def write_scoreboard(
    output_dir: str | Path = "research_sandbox/results/strategy_scoreboard",
    results_dir: str | Path = "research_sandbox/results",
) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scoreboard, metadata = build_scoreboard(results_dir)
    ranking = _ranking(scoreboard)

    csv_path = out_dir / "strategy_scoreboard.csv"
    json_path = out_dir / "strategy_scoreboard.json"
    md_path = out_dir / "strategy_scoreboard.md"
    scoreboard.to_csv(csv_path, index=False)

    payload = {
        "scoreboard": scoreboard.to_dict(orient="records"),
        "ranking": ranking.to_dict(orient="records"),
        "metadata": metadata,
        "status_rules": [
            "REJECT if trade PF < 1 or test PF < 1",
            "WATCH if trade PF > 1 but benchmark gate missing",
            "FAIL_BENCHMARK_GATE if excess CAGR < 0 and Sharpe < benchmark Sharpe",
            "PROMOTE_TO_NEXT_RESEARCH if excess CAGR > 0 and Sharpe >= benchmark Sharpe",
            "DIVERSIFIER_CANDIDATE if excess CAGR < 0 but beta < 0.5 and drawdown materially lower than benchmark",
        ],
    }
    json_path.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False), encoding="utf-8")

    lines = [
        "# Strategy Candidate Scoreboard",
        "",
        "Sandbox-only scoreboard. Missing reports are marked `NOT_RUN`; no strategy logic or parameters are modified.",
        "",
        "## Scoreboard",
        "",
        _table_md(scoreboard),
        "",
        "## Ranking",
        "",
        "Ranking uses suggested_status first, then excess_cagr where available.",
        "",
        _table_md(ranking),
        "",
        "## Evidence Sources",
        "",
        _table_md(pd.DataFrame(metadata)),
        "",
        "## Recommended Next Research Idea Class",
        "",
        (
            "Focus next on low-beta, benchmark-aware diversifier candidates with explicit portfolio accounting and benchmark-relative "
            "gates from day one. The current relative_strength_pullback candidate has useful absolute sandbox behavior but fails "
            "the SPY benchmark gate; the other candidates need MTM and benchmark runs before promotion."
        ),
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sandbox-only strategy candidate scoreboard.")
    parser.add_argument("--results-dir", default="research_sandbox/results")
    parser.add_argument("--output-dir", default="research_sandbox/results/strategy_scoreboard")
    args = parser.parse_args()
    payload = write_scoreboard(output_dir=args.output_dir, results_dir=args.results_dir)
    print(json.dumps(_json_safe(payload), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
