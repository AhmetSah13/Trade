from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd


def render_shadow_report(
    config: dict[str, Any],
    summary: dict[str, Any],
    latest_candidates: pd.DataFrame,
    rebalance_plan: pd.DataFrame,
    positions: pd.DataFrame,
    equity: pd.DataFrame,
    rebalance_log: pd.DataFrame,
    benchmark_comparison: dict[str, Any],
) -> str:
    now = datetime.now(timezone.utc).isoformat()
    selected = summary.get("selected_tickers", []) or []
    missing = summary.get("missing_data_counts", {}) or {}
    overlay_active = bool(summary.get("overlay_active", False))
    signal_date = summary.get("signal_date")

    lines = [
        "# Cross-Sectional Shadow Report",
        "",
        f"- run_timestamp_utc: {now}",
        f"- universe: {config.get('universe')}",
        f"- benchmark_primary: {config.get('benchmark_primary')}",
        f"- top_n: {config.get('top_n')}",
        f"- rebalance: {config.get('rebalance')}",
        f"- overlay: {config.get('overlay')}",
        f"- overlay_active: {overlay_active}",
        f"- latest_signal_date: {summary.get('latest_signal_date', signal_date)}",
        f"- latest_plan_signal_date: {summary.get('latest_plan_signal_date')}",
        f"- latest_applied_signal_date: {summary.get('latest_applied_signal_date')}",
        f"- latest_equity_date: {summary.get('latest_equity_date')}",
        "",
        "## Timing Semantics",
        "",
        "- latest_candidates ve weekly_rebalance_plan latest_signal_date snapshot'una gore uretilir.",
        "- shadow_equity ve shadow_rebalance_log satirlari applied_signal_date (onceki signal_date) ile guncel date uzerinde hesaplanir.",
        "- Rebalance olmayan gunlerde aday listesi mevcut pozisyonlardan farkli olabilir.",
        "- holding_count alani priced_holding_count semantigindedir (o satirda getiriye katkisi hesaplanabilen pozisyon adedi).",
        "",
        "## Data Freshness",
        "",
        f"- universe_latest_date: {summary.get('universe_latest_date')}",
        f"- universe_common_latest_date: {summary.get('universe_common_latest_date')}",
        f"- benchmark_latest_date: {summary.get('benchmark_latest_date')}",
        f"- expected_latest_signal_date: {summary.get('expected_latest_signal_date')}",
        f"- latest_signal_date: {summary.get('latest_signal_date', signal_date)}",
        f"- latest_equity_date: {summary.get('latest_equity_date')}",
        f"- data_freshness_status: {summary.get('data_freshness_status')}",
        f"- stale_ticker_count: {summary.get('stale_ticker_count', 0)}",
        f"- stale_ticker_examples: {summary.get('stale_ticker_examples', [])}",
        "",
        "## Selected Tickers",
        "",
        ", ".join(selected) if selected else "secim yok",
        "",
        "## Score Components (latest_candidates)",
        "",
        latest_candidates.to_csv(index=False) if not latest_candidates.empty else "aday yok",
        "",
        "## Weekly Rebalance Plan (Latest Signal Snapshot)",
        "",
        rebalance_plan.to_csv(index=False) if not rebalance_plan.empty else "plan yok",
        "",
        "## Shadow Pozisyonlar",
        "",
        positions.to_csv(index=False) if not positions.empty else "pozisyon yok",
        "",
        "## Shadow Equity",
        "",
        equity.to_csv(index=False) if not equity.empty else "equity yok",
        "",
        "## Shadow Rebalance Log",
        "",
        rebalance_log.to_csv(index=False) if not rebalance_log.empty else "rebalance log yok",
        "",
        "## Benchmark Karsilastirma",
        "",
        f"- {benchmark_comparison}",
        "",
        "## Missing Data Counts",
        "",
        f"- {missing}",
        f"- mtm_warnings: {summary.get('mtm_warnings', {})}",
        "",
        "## Safety Boundaries",
        "",
        "- SHADOW_ONLY",
        "- NO_ORDERS",
        "- NO_BROKER",
        "- NO_EXECUTION_SIMULATOR",
        "- NO_LIVE_GATE_IMPACT",
        "- REPORT_ONLY",
        "",
    ]
    if str(summary.get("data_freshness_status")) != "FRESH":
        lines[lines.index("## Selected Tickers")] = (
            "## WARNING: Data freshness durumunda uyumsuzluk var (data_freshness_status != FRESH)."
        )
        lines.insert(lines.index("## WARNING: Data freshness durumunda uyumsuzluk var (data_freshness_status != FRESH).") + 1, "")
        lines.insert(lines.index("## WARNING: Data freshness durumunda uyumsuzluk var (data_freshness_status != FRESH).") + 2, "## Selected Tickers")
    return "\n".join(lines)
