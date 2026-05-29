from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .config import ManualDryRunDesignConfig, ScoringConfig
from .data_expansion_review import (
    contains_forbidden_action_language,
    run_data_expansion_review,
    update_data_expansion_review,
    write_pit_requirements_report,
    write_sector_mapping_report,
)
from .paper_readiness_review import resolve_candidate_specs
from .ranking_robustness import load_sector_map
from .ranking_strategy_validation import add_ranking_scores, compute_ranking_score
from .score_return_validation import FORBIDDEN_LANGUAGE, INTERPRETATION_GUARDRAILS, _sanitize_report

SNAPSHOT_COLUMNS = [
    "generated_at",
    "run_date",
    "candidate_name",
    "ranking_model",
    "risk_control_rule",
    "horizon_days",
    "top_n",
    "cost_bps",
    "ticker",
    "rank_by_candidate_model",
    "ranking_score",
    "production_final_score",
    "production_label",
    "sector",
    "sector_mapping_status",
    "data_quality_status",
    "warning_count",
    "selected_for_observation",
    "observation_reason",
    "blocking_warnings",
    "read_only_scope",
]

GATE_COLUMNS = [
    "generated_at",
    "gate_name",
    "gate_status",
    "required_condition",
    "current_evidence",
    "blocking_reason",
    "next_action",
]

OBSERVATION_COLUMNS = [
    "observation_date",
    "candidate_name",
    "ticker",
    "rank_by_candidate_model",
    "ranking_score",
    "sector",
    "initial_close",
    "benchmark_close",
    "observation_horizon_days",
    "planned_review_date",
    "status",
    "followup_close",
    "benchmark_followup_close",
    "forward_return",
    "benchmark_forward_return",
    "excess_forward_return",
    "notes",
]

READ_ONLY_SCOPE = "NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE"

BLOCKED_SECONDARY_MODELS = frozenset({"liquidity_heavy"})

DO_NOT_DO = [
    "Do not start paper trading or live execution from manual dry-run outputs.",
    "Do not connect brokers or allocate capital from observation baskets.",
    "Do not change production final_score or label thresholds based on dry-run design.",
    "Do not treat selected_for_observation as an authorization to allocate capital.",
    "Do not infer predictive superiority from observation tracking.",
]

INTERPRETATION_GUARDRAILS_EXTENDED = list(INTERPRETATION_GUARDRAILS) + [
    "Manual dry-run design is read-only observation planning; not paper-ready and not live-ready.",
    "selected_for_observation marks tracking basket membership only.",
]


def update_manual_dry_run_design(config: ScoringConfig, generated_at: str) -> dict[str, Path]:
    design = config.manual_dry_run_design
    if not design.enabled:
        return {}

    output_dir = config.output_dir
    paths: dict[str, Path] = {}

    try:
        inputs = load_manual_dry_run_inputs(output_dir)
        sector_map = load_sector_map(config.ticker_categories_file)
        snapshot_df, run_date = build_candidate_snapshot(
            config=config,
            design=design,
            inputs=inputs,
            sector_map=sector_map,
            generated_at=generated_at,
        )
        observation_df = build_observation_template(
            snapshot_df=snapshot_df,
            design=design,
            inputs=inputs,
            generated_at=generated_at,
            run_date=run_date,
        )
        gate_df = build_manual_dry_run_gate_status(
            config=config,
            design=design,
            inputs=inputs,
            snapshot_df=snapshot_df,
            generated_at=generated_at,
        )
        expansion = {}
        if config.data_expansion_review.enabled:
            expansion = run_data_expansion_review(
                config=config,
                review_config=config.data_expansion_review,
                inputs=inputs,
                candidate_snapshot=snapshot_df,
                generated_at=generated_at,
            )
        plan = build_manual_dry_run_plan(
            config=config,
            design=design,
            inputs=inputs,
            snapshot_df=snapshot_df,
            gate_df=gate_df,
            expansion=expansion,
            generated_at=generated_at,
        )
        readiness = build_manual_dry_run_readiness_report(
            config=config,
            design=design,
            inputs=inputs,
            snapshot_df=snapshot_df,
            gate_df=gate_df,
            expansion=expansion,
            plan=plan,
            generated_at=generated_at,
        )

        paths["manual_dry_run_plan"] = _write_json(
            output_dir / design.output_plan_file, plan
        )
        paths["manual_dry_run_candidate_snapshot"] = _write_csv(
            output_dir / design.output_candidate_snapshot_file, snapshot_df
        )
        paths["manual_dry_run_gate_status"] = _write_csv(
            output_dir / design.output_gate_status_file, gate_df
        )
        paths["manual_dry_run_observation_template"] = _write_csv(
            output_dir / design.output_observation_template_file, observation_df
        )
        paths["manual_dry_run_readiness_report"] = _write_json(
            output_dir / design.output_readiness_report_file, readiness
        )

        if config.data_expansion_review.enabled and expansion:
            review = config.data_expansion_review
            paths["sector_mapping_expansion_report"] = write_sector_mapping_report(
                output_dir / review.output_sector_mapping_report_file,
                expansion["sector_mapping_expansion_report"],
            )
            paths["pit_data_requirements_report"] = write_pit_requirements_report(
                output_dir / review.output_pit_requirements_report_file,
                expansion["pit_data_requirements_report"],
            )
    except Exception as exc:
        empty_plan = {
            "generated_at": generated_at,
            "overall_status": "MANUAL_DRY_RUN_DESIGN_BLOCKED",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
        paths["manual_dry_run_plan"] = _write_json(
            output_dir / design.output_plan_file, empty_plan
        )
        paths["manual_dry_run_candidate_snapshot"] = _write_csv(
            output_dir / design.output_candidate_snapshot_file,
            pd.DataFrame(columns=SNAPSHOT_COLUMNS),
        )
        paths["manual_dry_run_gate_status"] = _write_csv(
            output_dir / design.output_gate_status_file,
            pd.DataFrame(columns=GATE_COLUMNS),
        )
        paths["manual_dry_run_observation_template"] = _write_csv(
            output_dir / design.output_observation_template_file,
            pd.DataFrame(columns=OBSERVATION_COLUMNS),
        )
        paths["manual_dry_run_readiness_report"] = _write_json(
            output_dir / design.output_readiness_report_file,
            {
                "generated_at": generated_at,
                "overall_verdict": "CANDIDATE_REVIEW_ONLY_NOT_READY",
                "error_message": str(exc),
            },
        )
        if config.data_expansion_review.enabled:
            paths.update(update_data_expansion_review(config, generated_at, pd.DataFrame()))

    return paths


def load_manual_dry_run_inputs(output_dir: Path) -> dict[str, object]:
    files = {
        "stock_scores_latest": "stock_scores_latest.csv",
        "paper_readiness_gate": "paper_readiness_gate.csv",
        "paper_readiness_report": "paper_readiness_report.json",
        "paper_readiness_summary": "paper_readiness_summary.csv",
        "extended_oos_readiness_report": "extended_oos_readiness_report.json",
        "data_expansion_quality_report": "data_expansion_quality_report.json",
        "decision_gate_report": "decision_gate_report.json",
        "point_in_time_report": "point_in_time_report.json",
        "universe_snapshot": "universe_snapshot.json",
    }
    loaded: dict[str, object] = {}
    for key, name in files.items():
        path = output_dir / name
        if not path.exists():
            loaded[key] = pd.DataFrame() if name.endswith(".csv") else {}
            continue
        if name.endswith(".csv"):
            loaded[key] = pd.read_csv(path)
        else:
            loaded[key] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def build_candidate_snapshot(
    *,
    config: ScoringConfig,
    design: ManualDryRunDesignConfig,
    inputs: dict[str, object],
    sector_map: dict[str, str],
    generated_at: str,
) -> tuple[pd.DataFrame, str]:
    scores = inputs.get("stock_scores_latest")
    if not isinstance(scores, pd.DataFrame) or scores.empty:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS), ""

    run_date = str(scores["run_date"].iloc[0]) if "run_date" in scores.columns else ""
    primary_name = design.primary_candidate_configuration
    secondary_names = list(design.secondary_candidate_configurations)
    all_names = [primary_name, *secondary_names]

    paper_summary = inputs.get("paper_readiness_summary")
    blocked_candidates: set[str] = set()
    if isinstance(paper_summary, pd.DataFrame) and not paper_summary.empty:
        blocked = paper_summary[paper_summary["readiness_status"] == "BLOCKED_BY_RISK"]
        blocked_candidates = {str(name) for name in blocked["candidate_name"].dropna()}

    rows: list[dict[str, object]] = []
    primary_top_tickers: set[str] = set()

    for config_name in all_names:
        resolved = resolve_candidate_specs((config_name,))
        if not resolved:
            continue
        spec = resolved[0]
        model = str(spec["ranking_model"])
        ranked = add_ranking_scores(scores.copy(), model)
        if ranked.empty:
            continue
        ranked = ranked.sort_values("rank_by_model")
        top_n = int(spec.get("top_n", design.top_n))
        is_primary = config_name == primary_name
        top_tickers = set(ranked.head(top_n)["ticker"].astype(str))
        if is_primary:
            primary_top_tickers = top_tickers

        for _, row in ranked.iterrows():
            ticker = str(row["ticker"])
            sector = sector_map.get(ticker, "unknown")
            sector_status = "UNKNOWN" if _is_unknown_sector(sector) else "MAPPED"
            rank_value = int(row["rank_by_model"])
            selected = bool(is_primary and ticker in top_tickers)
            reason = _observation_reason(
                selected=selected,
                is_primary=is_primary,
                config_name=config_name,
                model=model,
                blocked=config_name in blocked_candidates or model in BLOCKED_SECONDARY_MODELS,
                rank=rank_value,
                top_n=top_n,
            )
            blocking = _blocking_warnings(
                sector_status=sector_status,
                data_quality=str(row.get("data_quality_status", "")),
                warning_count=int(row.get("warning_count", 0) or 0),
                blocked=config_name in blocked_candidates,
            )
            rows.append(
                {
                    "generated_at": generated_at,
                    "run_date": run_date,
                    "candidate_name": config_name,
                    "ranking_model": model,
                    "risk_control_rule": str(spec["risk_control_rule"]),
                    "horizon_days": int(spec.get("horizon_days", design.horizon_days)),
                    "top_n": top_n,
                    "cost_bps": int(spec.get("cost_bps", design.cost_bps)),
                    "ticker": ticker,
                    "rank_by_candidate_model": rank_value,
                    "ranking_score": round(float(row["ranking_score"]), 6),
                    "production_final_score": row.get("production_final_score"),
                    "production_label": row.get("label"),
                    "sector": sector,
                    "sector_mapping_status": sector_status,
                    "data_quality_status": row.get("data_quality_status"),
                    "warning_count": row.get("warning_count", 0),
                    "selected_for_observation": selected,
                    "observation_reason": reason,
                    "blocking_warnings": blocking,
                    "read_only_scope": READ_ONLY_SCOPE,
                }
            )

    return pd.DataFrame(rows, columns=SNAPSHOT_COLUMNS), run_date


def build_observation_template(
    *,
    snapshot_df: pd.DataFrame,
    design: ManualDryRunDesignConfig,
    inputs: dict[str, object],
    generated_at: str,
    run_date: str,
) -> pd.DataFrame:
    if snapshot_df.empty:
        return pd.DataFrame(columns=OBSERVATION_COLUMNS)

    primary = design.primary_candidate_configuration
    selected = snapshot_df[
        (snapshot_df["candidate_name"] == primary) & (snapshot_df["selected_for_observation"] == True)  # noqa: E712
    ].copy()
    if selected.empty:
        return pd.DataFrame(columns=OBSERVATION_COLUMNS)

    closes = _load_latest_closes(inputs, run_date)
    benchmark_close = closes.get("benchmark")
    horizon = int(design.horizon_days)
    review_date = ""
    if run_date:
        try:
            review_date = (datetime.fromisoformat(run_date) + timedelta(days=horizon)).date().isoformat()
        except ValueError:
            review_date = ""

    rows: list[dict[str, object]] = []
    for _, row in selected.iterrows():
        ticker = str(row["ticker"])
        rows.append(
            {
                "observation_date": run_date,
                "candidate_name": primary,
                "ticker": ticker,
                "rank_by_candidate_model": row["rank_by_candidate_model"],
                "ranking_score": row["ranking_score"],
                "sector": row["sector"],
                "initial_close": closes.get(ticker),
                "benchmark_close": benchmark_close,
                "observation_horizon_days": horizon,
                "planned_review_date": review_date,
                "status": "PLANNED",
                "followup_close": None,
                "benchmark_followup_close": None,
                "forward_return": None,
                "benchmark_forward_return": None,
                "excess_forward_return": None,
                "notes": "",
            }
        )
    return pd.DataFrame(rows, columns=OBSERVATION_COLUMNS)


def build_manual_dry_run_gate_status(
    *,
    config: ScoringConfig,
    design: ManualDryRunDesignConfig,
    inputs: dict[str, object],
    snapshot_df: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    paper_gate = inputs.get("paper_readiness_gate")
    paper_gate_map: dict[str, str] = {}
    if isinstance(paper_gate, pd.DataFrame) and not paper_gate.empty:
        for _, row in paper_gate.iterrows():
            paper_gate_map[str(row["gate_name"])] = str(row["gate_status"])

    extended = inputs.get("extended_oos_readiness_report")
    if not isinstance(extended, dict):
        extended = {}
    data_quality = inputs.get("data_expansion_quality_report")
    if not isinstance(data_quality, dict):
        data_quality = {}

    selected_count = 0
    if not snapshot_df.empty:
        selected_count = int(snapshot_df["selected_for_observation"].sum())
    snapshot_ready = selected_count >= design.top_n

    sector_coverage = float(data_quality.get("sector_coverage_rate", 0) or 0)
    if sector_coverage == 0 and not snapshot_df.empty:
        mapped = snapshot_df[snapshot_df["sector_mapping_status"] == "MAPPED"]
        sector_coverage = mapped["ticker"].nunique() / max(snapshot_df["ticker"].nunique(), 1)

    design_gate = "PASS" if snapshot_ready else "WATCH"
    paper_status = paper_gate_map.get("paper_trading_gate", "BLOCKED")
    if paper_status == "PASS":
        paper_status = "WATCH"
    sector_gate = "WATCH" if sector_coverage >= 0.40 else "BLOCKED"

    rows = [
        _gate_row(
            generated_at,
            "manual_dry_run_design_gate",
            design_gate,
            "Latest scoring outputs produce a read-only Top-N observation basket.",
            f"selected_for_observation_count={selected_count}; primary={design.primary_candidate_configuration}.",
            "" if snapshot_ready else "Observation basket incomplete; review scoring inputs.",
            "Proceed with manual observation logging only if basket is complete.",
        ),
        _gate_row(
            generated_at,
            "paper_trading_gate",
            paper_status if paper_status in {"WATCH", "BLOCKED"} else "BLOCKED",
            ">= 24 completed OOS rebalance baskets and drawdown governance.",
            str(extended.get("paper_readiness_status", paper_gate_map.get("paper_trading_gate", "NOT_PAPER_READY"))),
            "Paper stage remains blocked; manual dry-run is not paper trading.",
            "Do not start paper trading from dry-run design outputs.",
        ),
        _gate_row(
            generated_at,
            "live_trading_gate",
            "BLOCKED",
            "Paper-stage monitoring with sustained evidence and execution realism.",
            "No live-ready evidence; broker integration not supported.",
            "Live/broker execution is blocked at this stage.",
            "Do not pursue live integration.",
        ),
        _gate_row(
            generated_at,
            "production_score_change_gate",
            "BLOCKED",
            "Expanded OOS and governance approval before production formula changes.",
            str(extended.get("overall_verdict", "EVIDENCE_IMPROVED_NOT_PAPER_READY")),
            "Production final_score change remains blocked.",
            "Continue observation-only validation; do not change production scoring.",
        ),
        _gate_row(
            generated_at,
            "oos_sufficiency_gate",
            paper_gate_map.get("oos_sufficiency_gate", "BLOCKED"),
            ">= 24 completed OOS rebalance baskets.",
            str(extended.get("oos_evidence_summary", "OOS sample below paper minimum.")),
            "Out-of-sample evidence improved but not sufficient for paper readiness.",
            "Continue extended OOS monitoring alongside manual dry-run.",
        ),
        _gate_row(
            generated_at,
            "sector_mapping_gate",
            sector_gate,
            "Sector mapping coverage sufficient for concentration diagnostics.",
            f"sector_coverage_rate={sector_coverage:.2f}; unknown_share={data_quality.get('unknown_sector_share', 'n/a')}.",
            "Unknown sector share weakens sector-governance interpretation.",
            "Expand ticker_categories.csv with manually verified mappings.",
        ),
        _gate_row(
            generated_at,
            "pit_survivorship_gate",
            "BLOCKED",
            "Point-in-time universe membership with survivorship controls.",
            str(data_quality.get("pit_survivorship_status", "LOCAL_SNAPSHOT_ONLY / NOT_CONTROLLED")),
            "Historical membership unavailable; survivorship bias not controlled.",
            "Implement historical membership schema before relying on backtest evidence.",
        ),
        _gate_row(
            generated_at,
            "execution_friction_gate",
            "BLOCKED",
            "Realistic slippage, liquidity, and partial-fill friction model.",
            "Validation uses fixed bps cost sensitivity only.",
            "Execution friction model is not observation-realistic for deployment.",
            "Treat cost_bps as sensitivity parameter only during manual dry-run.",
        ),
        _gate_row(
            generated_at,
            "risk_governance_gate",
            paper_gate_map.get("risk_governance_gate", "WATCH"),
            "Explicit drawdown, exposure, and turnover governance thresholds.",
            str(extended.get("strongest_candidate", design.primary_candidate_configuration)),
            "Drawdown governance thresholds not fully enforced for paper stage.",
            "Log observation outcomes; do not auto-adjust risk controls.",
        ),
        _gate_row(
            generated_at,
            "data_quality_gate",
            paper_gate_map.get("data_quality_gate", "WATCH"),
            "Complete sector mapping and validation input coverage.",
            str(data_quality.get("data_quality_status", "PARTIAL_MAPPING")),
            "Data quality gaps remain in sector mapping and PIT coverage.",
            "Address data expansion blockers before paper-readiness review.",
        ),
    ]
    return pd.DataFrame(rows, columns=GATE_COLUMNS)


def build_manual_dry_run_plan(
    *,
    config: ScoringConfig,
    design: ManualDryRunDesignConfig,
    inputs: dict[str, object],
    snapshot_df: pd.DataFrame,
    gate_df: pd.DataFrame,
    expansion: dict[str, object],
    generated_at: str,
) -> dict[str, object]:
    selected_count = int(snapshot_df["selected_for_observation"].sum()) if not snapshot_df.empty else 0
    sector_report = expansion.get("sector_mapping_expansion_report", {})
    pit_report = expansion.get("pit_data_requirements_report", {})

    if selected_count >= design.top_n:
        overall_status = "MANUAL_DRY_RUN_DESIGN_READY"
    elif snapshot_df.empty:
        overall_status = "NEEDS_DATA_EXPANSION_FIRST"
    else:
        overall_status = "MANUAL_DRY_RUN_DESIGN_BLOCKED"

    if isinstance(sector_report, dict) and not sector_report.get("can_proceed_with_manual_dry_run", True):
        if overall_status == "MANUAL_DRY_RUN_DESIGN_READY":
            overall_status = "NEEDS_DATA_EXPANSION_FIRST"

    return {
        "generated_at": generated_at,
        "overall_status": overall_status,
        "primary_candidate_configuration": design.primary_candidate_configuration,
        "secondary_candidate_configurations": list(design.secondary_candidate_configurations),
        "dry_run_scope": "READ_ONLY_MANUAL_OBSERVATION",
        "read_only_scope": READ_ONLY_SCOPE,
        "run_frequency": "After each scoring export when enabled",
        "observation_horizon_days": design.horizon_days,
        "selection_count": design.top_n,
        "risk_control_rule": _primary_risk_control(design),
        "required_inputs": [
            "outputs/scoring/stock_scores_latest.csv",
            "outputs/scoring/paper_readiness_gate.csv",
            "outputs/scoring/extended_oos_readiness_report.json",
            "data/ticker_categories.csv",
        ],
        "generated_outputs": [
            design.output_plan_file,
            design.output_candidate_snapshot_file,
            design.output_gate_status_file,
            design.output_observation_template_file,
            design.output_readiness_report_file,
        ],
        "manual_review_steps": [
            "Review manual_dry_run_candidate_snapshot.csv for primary Top-N observation basket.",
            "Log each observation row in manual_dry_run_observation_template.csv after horizon elapses.",
            "Compare primary vs secondary candidate ranks without treating secondary as primary basket.",
            "Record sector unknown and data-quality warnings alongside each observation.",
            "Re-run scoring export to refresh snapshot; do not auto-submit any broker action.",
        ],
        "gate_rules": _gate_rules_summary(gate_df),
        "stop_conditions": [
            "paper_trading_gate would require PASS (never satisfied in this stage).",
            "live_trading_gate remains BLOCKED.",
            "Critical scoring inputs missing for two consecutive export runs.",
            "Uncontrolled data quality regressions in stock_scores_latest.csv.",
        ],
        "continuation_conditions": [
            "manual_dry_run_design_gate is PASS or WATCH.",
            "Latest candidate snapshot produces primary Top-N selected_for_observation rows.",
            "No undocumented production scoring formula changes.",
        ],
        "data_quality_requirements": [
            "stock_scores_latest.csv available with factor columns for ranking models.",
            "data_quality_status and warning_count populated per ticker.",
            "Sector mapping file present; unknown sectors documented in snapshot.",
        ],
        "pit_survivorship_requirements": list(pit_report.get("required_fields", []))
        if isinstance(pit_report, dict)
        else [],
        "execution_friction_requirements": [
            "Treat cost_bps as sensitivity-only; no broker fill simulation.",
            "Do not infer executable size or liquidity from ranking score alone.",
        ],
        "interpretation_guardrails": INTERPRETATION_GUARDRAILS_EXTENDED,
        "do_not_do": DO_NOT_DO,
    }


def build_manual_dry_run_readiness_report(
    *,
    config: ScoringConfig,
    design: ManualDryRunDesignConfig,
    inputs: dict[str, object],
    snapshot_df: pd.DataFrame,
    gate_df: pd.DataFrame,
    expansion: dict[str, object],
    plan: dict[str, object],
    generated_at: str,
) -> dict[str, object]:
    extended = inputs.get("extended_oos_readiness_report")
    if not isinstance(extended, dict):
        extended = {}
    paper_report = inputs.get("paper_readiness_report")
    if not isinstance(paper_report, dict):
        paper_report = {}

    selected_count = int(snapshot_df["selected_for_observation"].sum()) if not snapshot_df.empty else 0
    sector_report = expansion.get("sector_mapping_expansion_report", {})
    pit_report = expansion.get("pit_data_requirements_report", {})

    if selected_count >= design.top_n and plan.get("overall_status") == "MANUAL_DRY_RUN_DESIGN_READY":
        verdict = "MANUAL_DRY_RUN_DESIGN_READY_NOT_PAPER_READY"
    elif snapshot_df.empty:
        verdict = "NEEDS_DATA_EXPANSION_BEFORE_DRY_RUN"
    else:
        verdict = "CANDIDATE_REVIEW_ONLY_NOT_READY"

    gate_summary = {}
    if not gate_df.empty:
        gate_summary = {
            str(row["gate_name"]): str(row["gate_status"]) for _, row in gate_df.iterrows()
        }

    return {
        "generated_at": generated_at,
        "overall_verdict": verdict,
        "strongest_candidate": str(
            extended.get("strongest_candidate", design.primary_candidate_configuration)
        ),
        "candidate_snapshot_count": len(snapshot_df),
        "selected_observation_count": selected_count,
        "gate_summary": gate_summary,
        "data_quality_summary": {
            "status": str(
                (inputs.get("data_expansion_quality_report") or {}).get(
                    "data_quality_status", "PARTIAL"
                )
                if isinstance(inputs.get("data_expansion_quality_report"), dict)
                else "PARTIAL"
            ),
        },
        "sector_mapping_summary": sector_report if isinstance(sector_report, dict) else {},
        "pit_survivorship_summary": pit_report if isinstance(pit_report, dict) else {},
        "manual_dry_run_status": plan.get("overall_status"),
        "paper_readiness_status": "NOT_PAPER_READY",
        "live_readiness_status": "NOT_LIVE_READY",
        "required_before_manual_dry_run": [
            "Latest stock_scores_latest.csv with complete factor columns.",
            "Primary candidate configuration resolvable from paper-readiness specs.",
        ],
        "required_before_paper": list(
            paper_report.get(
                "minimum_requirements_before_paper",
                [
                    "Expand OOS to >= 24 completed rebalance baskets.",
                    "Improve sector mapping coverage.",
                    "Resolve PIT/survivorship limitations or document accepted risk.",
                    "Define drawdown governance thresholds.",
                ],
            )
        ),
        "recommended_next_big_step": str(
            extended.get(
                "recommended_next_big_step",
                "Continue manual dry-run observation while expanding PIT and sector mapping data.",
            )
        ),
        "do_not_do_next": DO_NOT_DO,
        "interpretation_guardrails": INTERPRETATION_GUARDRAILS_EXTENDED,
        "limitations": [
            "Manual dry-run is observation-only; no broker integration and no paper pipeline.",
            "selected_for_observation is not a capital allocation signal.",
            "Paper and live gates remain blocked regardless of dry-run design readiness.",
        ],
    }


def _is_unknown_sector(sector: object) -> bool:
    if sector is None:
        return True
    normalized = str(sector).strip().lower()
    return normalized in {"", "unknown", "nan", "none"}


def _observation_reason(
    *,
    selected: bool,
    is_primary: bool,
    config_name: str,
    model: str,
    blocked: bool,
    rank: int,
    top_n: int,
) -> str:
    if selected:
        return f"Primary observation basket rank {rank} of Top-{top_n} by {model}."
    if blocked and not is_primary:
        return f"Comparative monitoring only; configuration blocked_by_risk or secondary-only."
    if not is_primary:
        return f"Secondary comparative rank {rank}; not in primary observation basket."
    return f"Rank {rank}; outside Top-{top_n} for primary candidate."


def _blocking_warnings(
    *,
    sector_status: str,
    data_quality: str,
    warning_count: int,
    blocked: bool,
) -> str:
    warnings: list[str] = []
    if sector_status == "UNKNOWN":
        warnings.append("UNKNOWN_SECTOR")
    if data_quality and data_quality != "OK":
        warnings.append(f"DATA_QUALITY_{data_quality}")
    if warning_count > 0:
        warnings.append(f"WARNINGS_{warning_count}")
    if blocked:
        warnings.append("BLOCKED_BY_RISK")
    return ";".join(warnings)


def _primary_risk_control(design: ManualDryRunDesignConfig) -> str:
    specs = resolve_candidate_specs((design.primary_candidate_configuration,))
    if specs:
        return str(specs[0]["risk_control_rule"])
    return "skip_negative_benchmark_60d"


def _gate_rules_summary(gate_df: pd.DataFrame) -> dict[str, str]:
    if gate_df.empty:
        return {}
    return {str(row["gate_name"]): str(row["gate_status"]) for _, row in gate_df.iterrows()}


def _gate_row(
    generated_at: str,
    gate_name: str,
    gate_status: str,
    required_condition: str,
    current_evidence: str,
    blocking_reason: str,
    next_action: str,
) -> dict[str, str]:
    return {
        "generated_at": generated_at,
        "gate_name": gate_name,
        "gate_status": gate_status,
        "required_condition": required_condition,
        "current_evidence": current_evidence,
        "blocking_reason": blocking_reason,
        "next_action": next_action,
    }


def _load_latest_closes(inputs: dict[str, object], run_date: str) -> dict[str, float | None]:
    return {"benchmark": None}


def _write_json(path: Path, payload: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report(payload), indent=2), encoding="utf-8")
    return path


def _write_csv(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def check_forbidden_language(text: str) -> bool:
    if contains_forbidden_action_language(text):
        return True
    lowered = text.lower()
    for term in FORBIDDEN_LANGUAGE:
        if term == "investment advice":
            if "not investment advice" in lowered or "no investment advice" in lowered:
                continue
        if " " in term:
            if term in lowered:
                return True
        elif re.search(rf"\b{re.escape(term)}\b", lowered):
            return True
    return False
