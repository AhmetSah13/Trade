from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import ScoreDiagnosticsConfig, ScoringConfig
from .label_forward_summary import _sample_note
from .score_return_validation import FORBIDDEN_LANGUAGE, VALIDATION_COMPLETED, _safe_corr, _sanitize_report

FACTOR_NAMES = [
    "final_score",
    "relative_momentum_score",
    "trend_quality_score",
    "risk_volatility_score",
    "liquidity_score",
    "pullback_extension_score",
    "rank",
]

FACTOR_RETURN_COLUMNS = [
    "factor_name",
    "horizon_days",
    "observation_count",
    "pearson_forward_return",
    "spearman_forward_return",
    "pearson_excess_return",
    "spearman_excess_return",
    "top_quintile_avg_excess",
    "bottom_quintile_avg_excess",
    "top_minus_bottom_excess",
    "sample_note",
]

LABEL_FAILURE_COLUMNS = [
    "horizon_days",
    "label",
    "completed_count",
    "average_excess_forward_return",
    "median_excess_forward_return",
    "positive_excess_rate",
    "average_final_score",
    "average_relative_momentum_score",
    "average_trend_quality_score",
    "average_risk_volatility_score",
    "average_liquidity_score",
    "average_pullback_extension_score",
    "diagnostic_note",
]

HORIZON_DIAGNOSTIC_COLUMNS = [
    "horizon_days",
    "topn_best_group",
    "topn_average_excess",
    "score_correlation",
    "factor_best_signal",
    "label_separation_quality",
    "diagnostic_summary",
]

DIAGNOSTIC_LIMITATIONS = [
    "Diagnostics describe historical replay evidence; they do not change scoring or label logic.",
    "Factor-return relationships may vary by regime and remain sample-dependent.",
    "Label diagnostics compare realized outcomes, not intended classification quality at entry.",
    "Suggested follow-ups are exploratory and should not be treated as validated model changes.",
]

DO_NOT_CHANGE_YET = [
    "Do not change factor weights until follow-up experiments confirm horizon-specific signal stability.",
    "Do not tune label thresholds without reviewing rank-percentile interaction effects.",
    "Do not remove risk/volatility penalty before comparing subset rankings across horizons.",
    "Do not treat Top-N replay results as proof that the full label system is aligned.",
]


def build_merged_diagnostics_frame(
    replay_scores_df: pd.DataFrame,
    detail_df: pd.DataFrame,
) -> pd.DataFrame:
    if replay_scores_df is None or replay_scores_df.empty or detail_df is None or detail_df.empty:
        return pd.DataFrame()

    scores = replay_scores_df.copy()
    if "replay_date" in scores.columns:
        scores["run_date"] = scores["replay_date"]

    factor_cols = [col for col in FACTOR_NAMES if col in scores.columns]
    detail = detail_df.copy()
    detail["run_date"] = detail["run_date"].astype(str)
    scores["run_date"] = scores["run_date"].astype(str)
    scores["ticker"] = scores["ticker"].astype(str)
    detail["ticker"] = detail["ticker"].astype(str)

    merged = detail.merge(
        scores[["run_date", "ticker", *factor_cols]],
        on=["run_date", "ticker"],
        how="left",
        suffixes=("", "_replay"),
    )
    for factor in FACTOR_NAMES:
        replay_col = f"{factor}_replay"
        if replay_col in merged.columns:
            merged[factor] = merged[replay_col].combine_first(merged.get(factor))
            merged = merged.drop(columns=[replay_col])

    merged["validation_status"] = merged["validation_status"].astype(str)
    merged = merged[merged["validation_status"] == VALIDATION_COMPLETED].copy()
    merged["horizon_days"] = pd.to_numeric(merged["horizon_days"], errors="coerce").astype("Int64")
    merged["forward_return"] = pd.to_numeric(merged["forward_return"], errors="coerce")
    merged["excess_forward_return"] = pd.to_numeric(merged["excess_forward_return"], errors="coerce")
    for factor in FACTOR_NAMES:
        if factor in merged.columns:
            merged[factor] = pd.to_numeric(merged[factor], errors="coerce")
    return merged.reset_index(drop=True)


def _factor_values(frame: pd.DataFrame, factor_name: str) -> pd.Series:
    if factor_name == "rank":
        return -pd.to_numeric(frame["rank"], errors="coerce")
    return pd.to_numeric(frame[factor_name], errors="coerce")


def _quintile_excess_spread(frame: pd.DataFrame, factor_name: str) -> tuple[float | None, float | None, float | None]:
    values = _factor_values(frame, factor_name)
    subset = frame.assign(_factor=values).dropna(subset=["_factor", "excess_forward_return"])
    if len(subset) < 10:
        return None, None, None
    try:
        subset = subset.assign(_quintile=pd.qcut(subset["_factor"], 5, duplicates="drop"))
    except ValueError:
        return None, None, None
    grouped = subset.groupby("_quintile", observed=False)["excess_forward_return"].mean().sort_index()
    if grouped.empty:
        return None, None, None
    bottom = float(grouped.iloc[0])
    top = float(grouped.iloc[-1])
    return top, bottom, top - bottom


def build_factor_return_diagnostics(merged_df: pd.DataFrame) -> pd.DataFrame:
    if merged_df is None or merged_df.empty:
        return _empty_factor_return_frame()

    rows: list[dict[str, object]] = []
    for horizon in sorted(merged_df["horizon_days"].dropna().unique()):
        horizon_df = merged_df[merged_df["horizon_days"] == horizon]
        for factor_name in FACTOR_NAMES:
            if factor_name not in horizon_df.columns:
                continue
            factor_series = _factor_values(horizon_df, factor_name)
            aligned = horizon_df.assign(_factor=factor_series).dropna(
                subset=["_factor", "forward_return", "excess_forward_return"]
            )
            if aligned.empty:
                continue
            top_quintile, bottom_quintile, spread = _quintile_excess_spread(horizon_df, factor_name)
            rows.append(
                {
                    "factor_name": factor_name,
                    "horizon_days": int(horizon),
                    "observation_count": int(len(aligned)),
                    "pearson_forward_return": _safe_corr(
                        aligned["_factor"], aligned["forward_return"], method="pearson"
                    ),
                    "spearman_forward_return": _safe_corr(
                        aligned["_factor"], aligned["forward_return"], method="spearman"
                    ),
                    "pearson_excess_return": _safe_corr(
                        aligned["_factor"], aligned["excess_forward_return"], method="pearson"
                    ),
                    "spearman_excess_return": _safe_corr(
                        aligned["_factor"], aligned["excess_forward_return"], method="spearman"
                    ),
                    "top_quintile_avg_excess": top_quintile,
                    "bottom_quintile_avg_excess": bottom_quintile,
                    "top_minus_bottom_excess": spread,
                    "sample_note": _sample_note(len(aligned)),
                }
            )
    if not rows:
        return _empty_factor_return_frame()
    return pd.DataFrame(rows, columns=FACTOR_RETURN_COLUMNS).sort_values(
        ["horizon_days", "factor_name"], kind="mergesort"
    ).reset_index(drop=True)


def _label_diagnostic_note(
    *,
    label: str,
    average_excess: float | None,
    avoid_excess: float | None,
    watchlist_excess: float | None,
    candidate_excess: float | None,
) -> str:
    if average_excess is None or pd.isna(average_excess):
        return "No completed excess-return observations for this label and horizon."

    if label == "Candidate":
        if avoid_excess is not None and average_excess < avoid_excess:
            return (
                "Candidate average excess trails Avoid; threshold or rank gate may be misaligned "
                "with forward outcomes at this horizon."
            )
        if watchlist_excess is not None and average_excess < watchlist_excess:
            return "Candidate underperforms Watchlist on average excess return."
        if candidate_excess is not None and average_excess >= watchlist_excess if watchlist_excess else False:
            return "Candidate shows acceptable separation versus Watchlist at this horizon."
        return "Candidate excess return is mixed relative to other labels."

    if label == "Avoid" and watchlist_excess is not None and average_excess > watchlist_excess:
        return "Avoid average excess exceeds Watchlist; low-score bucket may not map cleanly to weak forward outcomes."

    if label == "Watchlist" and candidate_excess is not None and average_excess > candidate_excess:
        return "Watchlist outperforms Candidate; label thresholding may be filtering stronger forward profiles."

    return "Label outcome profile appears broadly in line with cross-sectional ranking at this horizon."


def build_label_failure_diagnostics(merged_df: pd.DataFrame) -> pd.DataFrame:
    if merged_df is None or merged_df.empty:
        return _empty_label_failure_frame()

    rows: list[dict[str, object]] = []
    for horizon in sorted(merged_df["horizon_days"].dropna().unique()):
        horizon_df = merged_df[merged_df["horizon_days"] == horizon]
        label_means = (
            horizon_df.groupby("label", dropna=False)["excess_forward_return"]
            .mean()
            .to_dict()
        )
        candidate_excess = label_means.get("Candidate")
        watchlist_excess = label_means.get("Watchlist")
        avoid_excess = label_means.get("Avoid")

        for label, group in horizon_df.groupby("label", dropna=False, sort=True):
            excess = pd.to_numeric(group["excess_forward_return"], errors="coerce").dropna()
            rows.append(
                {
                    "horizon_days": int(horizon),
                    "label": str(label),
                    "completed_count": int(len(group)),
                    "average_excess_forward_return": float(excess.mean()) if not excess.empty else pd.NA,
                    "median_excess_forward_return": float(excess.median()) if not excess.empty else pd.NA,
                    "positive_excess_rate": float((excess > 0).mean()) if not excess.empty else pd.NA,
                    "average_final_score": _safe_mean(group.get("final_score")),
                    "average_relative_momentum_score": _safe_mean(group.get("relative_momentum_score")),
                    "average_trend_quality_score": _safe_mean(group.get("trend_quality_score")),
                    "average_risk_volatility_score": _safe_mean(group.get("risk_volatility_score")),
                    "average_liquidity_score": _safe_mean(group.get("liquidity_score")),
                    "average_pullback_extension_score": _safe_mean(group.get("pullback_extension_score")),
                    "diagnostic_note": _label_diagnostic_note(
                        label=str(label),
                        average_excess=float(excess.mean()) if not excess.empty else None,
                        avoid_excess=_nullable_float(avoid_excess),
                        watchlist_excess=_nullable_float(watchlist_excess),
                        candidate_excess=_nullable_float(candidate_excess),
                    ),
                }
            )
    if not rows:
        return _empty_label_failure_frame()
    return pd.DataFrame(rows, columns=LABEL_FAILURE_COLUMNS).sort_values(
        ["horizon_days", "label"], kind="mergesort"
    ).reset_index(drop=True)


def build_horizon_diagnostics(
    merged_df: pd.DataFrame,
    factor_df: pd.DataFrame,
    topn_df: pd.DataFrame | None,
) -> pd.DataFrame:
    if merged_df is None or merged_df.empty:
        return _empty_horizon_frame()

    rows: list[dict[str, object]] = []
    for horizon in sorted(merged_df["horizon_days"].dropna().unique()):
        horizon_df = merged_df[merged_df["horizon_days"] == horizon]
        factor_horizon = factor_df[factor_df["horizon_days"] == horizon] if not factor_df.empty else factor_df
        score_corr = _lookup_factor_metric(factor_horizon, "final_score", "pearson_excess_return")
        best_factor = _best_factor_signal(factor_horizon)
        topn_group, topn_excess = _best_topn_group(topn_df, int(horizon))
        label_quality = _label_separation_quality(horizon_df)
        rows.append(
            {
                "horizon_days": int(horizon),
                "topn_best_group": topn_group,
                "topn_average_excess": topn_excess,
                "score_correlation": score_corr,
                "factor_best_signal": best_factor,
                "label_separation_quality": label_quality,
                "diagnostic_summary": _horizon_summary(
                    horizon=int(horizon),
                    score_corr=score_corr,
                    best_factor=best_factor,
                    topn_group=topn_group,
                    topn_excess=topn_excess,
                    label_quality=label_quality,
                ),
            }
        )
    if not rows:
        return _empty_horizon_frame()
    return pd.DataFrame(rows, columns=HORIZON_DIAGNOSTIC_COLUMNS).sort_values(
        ["horizon_days"], kind="mergesort"
    ).reset_index(drop=True)


def build_score_diagnostics_report(
    *,
    generated_at: str,
    factor_df: pd.DataFrame,
    label_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    replay_report: dict[str, object] | None,
) -> dict[str, object]:
    factor_rankings = _factor_rankings_by_horizon(factor_df)
    label_findings = _label_failure_findings(label_df)
    horizon_recommendation = _horizon_recommendation(horizon_df, factor_df)
    recommendations = _model_change_recommendations(factor_df, label_df, horizon_df)
    key_findings = _key_findings(factor_df, label_df, horizon_df, replay_report)

    return {
        "generated_at": generated_at,
        "status": "SUCCESS",
        "key_findings": key_findings,
        "factor_rankings_by_horizon": factor_rankings,
        "label_failure_findings": label_findings,
        "horizon_recommendation": horizon_recommendation,
        "model_change_recommendations": recommendations,
        "do_not_change_yet": list(DO_NOT_CHANGE_YET),
        "limitations": list(DIAGNOSTIC_LIMITATIONS),
    }


def run_score_diagnostics(
    *,
    replay_scores_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    topn_df: pd.DataFrame | None = None,
    replay_report: dict[str, object] | None = None,
    generated_at: str | None = None,
) -> dict[str, object]:
    generated = generated_at or datetime.now(timezone.utc).isoformat()
    merged = build_merged_diagnostics_frame(replay_scores_df, detail_df)
    factor_df = build_factor_return_diagnostics(merged)
    label_df = build_label_failure_diagnostics(merged)
    horizon_df = build_horizon_diagnostics(merged, factor_df, topn_df)
    report = build_score_diagnostics_report(
        generated_at=generated,
        factor_df=factor_df,
        label_df=label_df,
        horizon_df=horizon_df,
        replay_report=replay_report,
    )
    return {
        "factor_return_diagnostics": factor_df,
        "label_failure_diagnostics": label_df,
        "horizon_diagnostics": horizon_df,
        "score_diagnostics_report": report,
    }


def update_score_diagnostics(config: ScoringConfig, generated_at: str) -> dict[str, Path]:
    diagnostics = config.score_diagnostics
    if not diagnostics.enabled:
        return {}

    output_dir = config.output_dir
    factor_path = output_dir / diagnostics.output_factor_file
    label_path = output_dir / diagnostics.output_label_file
    horizon_path = output_dir / diagnostics.output_horizon_file
    report_path = output_dir / diagnostics.output_report_file

    replay_scores_path = output_dir / diagnostics.replay_scores_file
    detail_path = output_dir / diagnostics.detail_file
    topn_path = output_dir / diagnostics.topn_file
    replay_report_path = output_dir / diagnostics.replay_report_file

    try:
        replay_scores = pd.read_csv(replay_scores_path) if replay_scores_path.exists() else pd.DataFrame()
        detail = pd.read_csv(detail_path) if detail_path.exists() else pd.DataFrame()
        topn = pd.read_csv(topn_path) if topn_path.exists() else pd.DataFrame()
        replay_report = (
            json.loads(replay_report_path.read_text(encoding="utf-8"))
            if replay_report_path.exists()
            else None
        )
        results = run_score_diagnostics(
            replay_scores_df=replay_scores,
            detail_df=detail,
            topn_df=topn,
            replay_report=replay_report,
            generated_at=generated_at,
        )
        write_factor_return_diagnostics(factor_path, results["factor_return_diagnostics"])
        write_label_failure_diagnostics(label_path, results["label_failure_diagnostics"])
        write_horizon_diagnostics(horizon_path, results["horizon_diagnostics"])
        write_score_diagnostics_report(report_path, results["score_diagnostics_report"])
        return {
            "factor_return_diagnostics": factor_path,
            "label_failure_diagnostics": label_path,
            "horizon_diagnostics": horizon_path,
            "score_diagnostics_report": report_path,
        }
    except Exception as exc:
        error_report = {
            "generated_at": generated_at,
            "status": "ERROR",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "key_findings": [],
            "factor_rankings_by_horizon": {},
            "label_failure_findings": [],
            "horizon_recommendation": "",
            "model_change_recommendations": [],
            "do_not_change_yet": list(DO_NOT_CHANGE_YET),
            "limitations": list(DIAGNOSTIC_LIMITATIONS),
        }
        write_factor_return_diagnostics(factor_path, _empty_factor_return_frame())
        write_label_failure_diagnostics(label_path, _empty_label_failure_frame())
        write_horizon_diagnostics(horizon_path, _empty_horizon_frame())
        write_score_diagnostics_report(report_path, error_report)
        return {
            "factor_return_diagnostics": factor_path,
            "label_failure_diagnostics": label_path,
            "horizon_diagnostics": horizon_path,
            "score_diagnostics_report": report_path,
        }


def write_factor_return_diagnostics(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy() if frame is not None else _empty_factor_return_frame()
    out.to_csv(path, index=False)
    return path


def write_label_failure_diagnostics(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy() if frame is not None else _empty_label_failure_frame()
    out.to_csv(path, index=False)
    return path


def write_horizon_diagnostics(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy() if frame is not None else _empty_horizon_frame()
    out.to_csv(path, index=False)
    return path


def write_score_diagnostics_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report(report), indent=2), encoding="utf-8")
    return path


def _empty_factor_return_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=FACTOR_RETURN_COLUMNS)


def _empty_label_failure_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=LABEL_FAILURE_COLUMNS)


def _empty_horizon_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=HORIZON_DIAGNOSTIC_COLUMNS)


def _safe_mean(series: pd.Series | None) -> float | None:
    if series is None:
        return None
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.mean())


def _nullable_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _lookup_factor_metric(factor_df: pd.DataFrame, factor_name: str, column: str) -> float | None:
    if factor_df is None or factor_df.empty:
        return None
    row = factor_df[factor_df["factor_name"] == factor_name]
    if row.empty:
        return None
    value = row.iloc[0].get(column)
    return None if value is None or pd.isna(value) else float(value)


def _best_factor_signal(factor_df: pd.DataFrame) -> str | None:
    if factor_df is None or factor_df.empty:
        return None
    subset = factor_df[factor_df["factor_name"] != "final_score"].copy()
    if subset.empty:
        return None
    subset["signal_strength"] = pd.to_numeric(subset["top_minus_bottom_excess"], errors="coerce").abs()
    subset = subset.dropna(subset=["signal_strength"])
    if subset.empty:
        return None
    best = subset.sort_values("signal_strength", ascending=False).iloc[0]
    return str(best["factor_name"])


def _best_topn_group(topn_df: pd.DataFrame | None, horizon: int) -> tuple[str | None, float | None]:
    if topn_df is None or topn_df.empty:
        return None, None
    frame = topn_df.copy()
    frame["horizon_days"] = pd.to_numeric(frame["horizon_days"], errors="coerce")
    frame["cost_bps"] = pd.to_numeric(frame["cost_bps"], errors="coerce")
    frame["top_n"] = pd.to_numeric(frame["top_n"], errors="coerce")
    subset = frame[
        (frame["horizon_days"] == horizon)
        & (frame["cost_bps"] == 0)
        & (frame["validation_status"].astype(str) == VALIDATION_COMPLETED)
    ]
    if subset.empty:
        subset = frame[(frame["horizon_days"] == horizon) & (frame["cost_bps"] == 0)]
    if subset.empty:
        return None, None
    grouped = (
        subset.groupby("top_n", dropna=False)["basket_excess_forward_return"]
        .mean()
        .dropna()
        .sort_values(ascending=False)
    )
    if grouped.empty:
        return None, None
    top_n = int(grouped.index[0])
    return f"Top-{top_n}", float(grouped.iloc[0])


def _label_separation_quality(horizon_df: pd.DataFrame) -> str:
    means = (
        horizon_df.groupby("label", dropna=False)["excess_forward_return"]
        .mean()
        .to_dict()
    )
    candidate = _nullable_float(means.get("Candidate"))
    watchlist = _nullable_float(means.get("Watchlist"))
    avoid = _nullable_float(means.get("Avoid"))
    if candidate is None or avoid is None:
        return "INSUFFICIENT_LABEL_SAMPLE"
    if candidate < avoid:
        return "WEAK_CANDIDATE_SEPARATION"
    if watchlist is not None and candidate < watchlist:
        return "MIXED_LABEL_ORDERING"
    if candidate >= watchlist if watchlist is not None else True and candidate >= avoid:
        return "ACCEPTABLE_CANDIDATE_SEPARATION"
    return "MIXED_LABEL_ORDERING"


def _horizon_summary(
    *,
    horizon: int,
    score_corr: float | None,
    best_factor: str | None,
    topn_group: str | None,
    topn_excess: float | None,
    label_quality: str,
) -> str:
    parts = [f"Horizon {horizon}d diagnostic profile."]
    if best_factor:
        parts.append(f"Strongest factor spread signal: {best_factor}.")
    if score_corr is not None:
        parts.append(f"Final score excess correlation: {score_corr:.3f}.")
    if topn_group and topn_excess is not None:
        parts.append(f"{topn_group} average excess: {topn_excess:.4f}.")
    parts.append(f"Label separation quality: {label_quality}.")
    return " ".join(parts)


def _factor_rankings_by_horizon(factor_df: pd.DataFrame) -> dict[str, list[dict[str, object]]]:
    if factor_df is None or factor_df.empty:
        return {}
    rankings: dict[str, list[dict[str, object]]] = {}
    for horizon in sorted(factor_df["horizon_days"].dropna().unique()):
        subset = factor_df[factor_df["horizon_days"] == horizon].copy()
        subset["rank_score"] = pd.to_numeric(subset["top_minus_bottom_excess"], errors="coerce").abs()
        subset = subset.sort_values("rank_score", ascending=False, kind="mergesort")
        rankings[str(int(horizon))] = subset[
            ["factor_name", "pearson_excess_return", "top_minus_bottom_excess", "sample_note"]
        ].to_dict(orient="records")
    return rankings


def _label_failure_findings(label_df: pd.DataFrame) -> list[str]:
    if label_df is None or label_df.empty:
        return ["Insufficient completed label diagnostics."]
    findings: list[str] = []
    for _, row in label_df.iterrows():
        note = str(row.get("diagnostic_note", ""))
        if "trails Avoid" in note or "underperforms Watchlist" in note:
            findings.append(f"Horizon {int(row['horizon_days'])}d {row['label']}: {note}")
    if not findings:
        findings.append("No major label-ordering failures detected in completed sample.")
    return findings


def _horizon_recommendation(horizon_df: pd.DataFrame, factor_df: pd.DataFrame) -> str:
    if horizon_df is None or horizon_df.empty:
        return "Insufficient horizon diagnostics to recommend a preferred scoring horizon."

    scored = horizon_df.copy()
    scored["topn_excess"] = pd.to_numeric(scored["topn_average_excess"], errors="coerce")
    scored["score_corr"] = pd.to_numeric(scored["score_correlation"], errors="coerce").abs()
    scored["quality_rank"] = scored["topn_excess"].fillna(-999) + scored["score_corr"].fillna(0) * 0.01
    best = scored.sort_values("quality_rank", ascending=False).iloc[0]
    horizon = int(best["horizon_days"])
    if horizon >= 60:
        return "60-day horizon appears more compatible with current score construction and Top-N outcomes."
    if horizon >= 20:
        return "20-day horizon shows mixed label behavior; longer horizons may fit the current factor mix better."
    return "5-day horizon shows the weakest monotonic score relationship; longer horizons appear more natural for this model."


def _model_change_recommendations(
    factor_df: pd.DataFrame,
    label_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
) -> list[str]:
    recommendations: list[str] = []

    if label_df is not None and not label_df.empty:
        weak_candidate = label_df[
            label_df["label"].astype(str).eq("Candidate")
            & label_df["diagnostic_note"].astype(str).str.contains("trails Avoid|underperforms Watchlist", regex=True)
        ]
        if not weak_candidate.empty:
            recommendations.append(
                "Candidate threshold may be too strict or misaligned with forward outcome at medium horizons."
            )
            recommendations.append(
                "Label rules may underperform ranking-based Top-N selection."
            )

    if horizon_df is not None and not horizon_df.empty:
        scored = horizon_df.copy()
        scored["_topn_sort"] = pd.to_numeric(scored["topn_average_excess"], errors="coerce")
        best_row = scored.sort_values("_topn_sort", ascending=False).iloc[0]
        if pd.notna(best_row.get("topn_average_excess")) and float(best_row["topn_average_excess"]) > 0:
            recommendations.append(
                f"{best_row['topn_best_group']} at {int(best_row['horizon_days'])}d shows the strongest replay basket spread; analyze before changing weights."
            )

    if factor_df is not None and not factor_df.empty:
        risk_rows = factor_df[factor_df["factor_name"] == "risk_volatility_score"]
        for _, row in risk_rows.iterrows():
            spread = _nullable_float(row.get("top_minus_bottom_excess"))
            if spread is not None and spread < 0:
                recommendations.append(
                    "Risk/volatility penalty should be analyzed before changing weights; higher scores trail lower scores on excess return."
                )
                break
        pullback_rows = factor_df[factor_df["factor_name"] == "pullback_extension_score"]
        for _, row in pullback_rows.iterrows():
            pearson = _nullable_float(row.get("pearson_excess_return"))
            if pearson is not None and pearson < -0.03:
                recommendations.append(
                    "Pullback/extension factor may be adding noise to score-return alignment at some horizons."
                )
                break

    if not recommendations:
        recommendations.append(
            "Continue diagnostic review before proposing any scoring-weight or label-threshold changes."
        )
    return recommendations


def _key_findings(
    factor_df: pd.DataFrame,
    label_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    replay_report: dict[str, object] | None,
) -> list[str]:
    findings: list[str] = []
    if replay_report:
        completed = replay_report.get("completed_observation_count")
        if completed:
            findings.append(f"Historical replay completed observations: {completed}.")

    if factor_df is not None and not factor_df.empty:
        for horizon in sorted(factor_df["horizon_days"].dropna().unique()):
            subset = factor_df[factor_df["horizon_days"] == horizon]
            final = subset[subset["factor_name"] == "final_score"]
            if not final.empty:
                pearson = _nullable_float(final.iloc[0].get("pearson_excess_return"))
                if pearson is not None:
                    findings.append(f"Horizon {int(horizon)}d final_score excess Pearson: {pearson:.3f}.")

    if label_df is not None and not label_df.empty:
        for horizon in sorted(label_df["horizon_days"].dropna().unique()):
            subset = label_df[label_df["horizon_days"] == horizon]
            candidate = subset[subset["label"] == "Candidate"]
            avoid = subset[subset["label"] == "Avoid"]
            if not candidate.empty and not avoid.empty:
                cand_excess = _nullable_float(candidate.iloc[0]["average_excess_forward_return"])
                avoid_excess = _nullable_float(avoid.iloc[0]["average_excess_forward_return"])
                if cand_excess is not None and avoid_excess is not None and cand_excess < avoid_excess:
                    findings.append(
                        f"Horizon {int(horizon)}d Candidate excess ({cand_excess:.4f}) trails Avoid ({avoid_excess:.4f})."
                    )

    if horizon_df is not None and not horizon_df.empty:
        for _, row in horizon_df.iterrows():
            if row.get("topn_average_excess") is not None and pd.notna(row["topn_average_excess"]):
                findings.append(
                    f"Horizon {int(row['horizon_days'])}d {row['topn_best_group']} average excess: {float(row['topn_average_excess']):.4f}."
                )
    if not findings:
        findings.append("Diagnostic inputs were empty or insufficient for summary findings.")
    return findings
