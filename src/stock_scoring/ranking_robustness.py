from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import RankingRobustnessConfig, ScoringConfig
from .label_forward_summary import _sample_note
from .score_return_validation import INTERPRETATION_GUARDRAILS, VALIDATION_COMPLETED, _sanitize_report

DEFAULT_PRIORITY_MODELS = (
    "liquidity_heavy",
    "no_risk_no_pullback",
    "momentum_trend_liquidity_equal",
    "production_final_score",
)

YEARLY_COLUMNS = [
    "generated_at",
    "ranking_model",
    "year",
    "horizon_days",
    "top_n",
    "cost_bps",
    "replay_count",
    "completed_basket_count",
    "average_excess_return",
    "median_excess_return",
    "average_excess_return_after_cost",
    "median_excess_return_after_cost",
    "positive_excess_basket_rate",
    "sample_note",
]

OOS_COLUMNS = [
    "generated_at",
    "ranking_model",
    "split_name",
    "split_start",
    "split_end",
    "horizon_days",
    "top_n",
    "cost_bps",
    "replay_count",
    "completed_basket_count",
    "average_excess_return",
    "median_excess_return",
    "average_excess_return_after_cost",
    "median_excess_return_after_cost",
    "positive_excess_basket_rate",
    "sample_note",
]

REGIME_COLUMNS = [
    "generated_at",
    "ranking_model",
    "regime_name",
    "horizon_days",
    "top_n",
    "cost_bps",
    "replay_count",
    "completed_basket_count",
    "average_excess_return",
    "median_excess_return",
    "average_excess_return_after_cost",
    "positive_excess_basket_rate",
    "sample_note",
]

SECTOR_COLUMNS = [
    "generated_at",
    "ranking_model",
    "horizon_days",
    "top_n",
    "sector",
    "selected_count",
    "selection_share",
    "average_excess_return",
    "sample_note",
]

ROBUSTNESS_LIMITATIONS = [
    "Robustness checks use historical replay baskets; they do not change production scoring or labels.",
    "Out-of-sample splits depend on available replay dates and may have limited sample size.",
    "Regime labels are simplified benchmark context buckets, not full macro classifications.",
    "Sector concentration uses local category mappings and may not reflect full industry exposure.",
]

DO_NOT_CHANGE_YET = [
    "Do not replace production final_score until yearly and out-of-sample consistency are reviewed together.",
    "Do not promote a ranking model based on a single strong year or regime slice.",
    "Do not ignore sector concentration risk when interpreting Top-N validation spreads.",
    "Do not deploy ranking-first selection without separate execution and risk review.",
]


def load_sector_map(categories_path: Path) -> dict[str, str]:
    if not categories_path.exists():
        return {}
    frame = pd.read_csv(categories_path)
    if "ticker" not in frame.columns:
        return {}
    sector_col = "sector" if "sector" in frame.columns else "category"
    if sector_col not in frame.columns:
        return {}
    mapping: dict[str, str] = {}
    for _, row in frame.iterrows():
        ticker = str(row["ticker"]).strip()
        if not ticker or ticker.startswith("#"):
            continue
        sector = str(row[sector_col]).strip()
        if sector and not sector.startswith("#"):
            mapping[ticker.upper()] = sector
    return mapping


def build_benchmark_regime_lookup(benchmark_df: pd.DataFrame) -> pd.DataFrame:
    if benchmark_df is None or benchmark_df.empty or "Close" not in benchmark_df.columns:
        return pd.DataFrame(columns=["run_date", "benchmark_return_60d", "benchmark_volatility_20d"])

    prices = benchmark_df.copy()
    prices["Date"] = pd.to_datetime(prices["Date"]).dt.normalize()
    prices = prices.sort_values("Date").drop_duplicates("Date")
    close = prices.set_index("Date")["Close"].astype(float)
    returns = close.pct_change()

    rows: list[dict[str, object]] = []
    for date in close.index:
        history = close.loc[:date]
        hist_returns = returns.loc[:date].dropna()
        if len(history) < 61:
            continue
        bm_return_60d = float(history.iloc[-1] / history.iloc[-61] - 1.0)
        bm_vol_20d = float(hist_returns.tail(20).std()) if len(hist_returns) >= 20 else float("nan")
        rows.append(
            {
                "run_date": date.date().isoformat(),
                "benchmark_return_60d": bm_return_60d,
                "benchmark_volatility_20d": bm_vol_20d,
            }
        )
    if not rows:
        return pd.DataFrame(columns=["run_date", "benchmark_return_60d", "benchmark_volatility_20d"])

    lookup = pd.DataFrame(rows)
    vol_median = pd.to_numeric(lookup["benchmark_volatility_20d"], errors="coerce").median()
    lookup["regime_benchmark_60d_return"] = lookup["benchmark_return_60d"].apply(
        lambda value: "benchmark_60d_return_positive" if float(value) > 0 else "benchmark_60d_return_negative"
    )
    lookup["regime_volatility"] = lookup["benchmark_volatility_20d"].apply(
        lambda value: (
            "high_volatility"
            if pd.notna(value) and vol_median is not None and not pd.isna(vol_median) and float(value) >= float(vol_median)
            else "low_volatility"
        )
    )
    return lookup


def assign_regime_to_topn(topn_df: pd.DataFrame, regime_lookup: pd.DataFrame) -> pd.DataFrame:
    if topn_df.empty or regime_lookup.empty:
        return topn_df.copy()
    frame = topn_df.copy()
    frame["run_date"] = frame["run_date"].astype(str)
    lookup = regime_lookup.copy()
    lookup["run_date"] = lookup["run_date"].astype(str)
    return frame.merge(lookup, on="run_date", how="left")


def filter_topn_frame(topn_df: pd.DataFrame, config: RankingRobustnessConfig) -> pd.DataFrame:
    if topn_df is None or topn_df.empty:
        return pd.DataFrame()
    frame = topn_df.copy()
    if config.priority_models:
        frame = frame[frame["ranking_model"].isin(list(config.priority_models))]
    if config.horizons:
        frame = frame[frame["horizon_days"].isin(list(config.horizons))]
    if config.top_n_values:
        frame = frame[frame["top_n"].isin(list(config.top_n_values))]
    if config.cost_bps_values:
        frame = frame[frame["cost_bps"].isin(list(config.cost_bps_values))]
    return frame.reset_index(drop=True)


def build_yearly_robustness(topn_df: pd.DataFrame, generated_at: str) -> pd.DataFrame:
    if topn_df is None or topn_df.empty:
        return _empty_yearly_frame()

    frame = topn_df.copy()
    frame["year"] = pd.to_datetime(frame["run_date"], errors="coerce").dt.year
    rows: list[dict[str, object]] = []
    for keys, group in frame.groupby(
        ["ranking_model", "year", "horizon_days", "top_n", "cost_bps"], dropna=False, sort=True
    ):
        ranking_model, year, horizon_days, top_n, cost_bps = keys
        if pd.isna(year):
            continue
        metrics = _aggregate_basket_group(group)
        rows.append(
            {
                "generated_at": generated_at,
                "ranking_model": str(ranking_model),
                "year": int(year),
                "horizon_days": int(horizon_days),
                "top_n": int(top_n),
                "cost_bps": int(cost_bps),
                **metrics,
            }
        )
    if not rows:
        return _empty_yearly_frame()
    return pd.DataFrame(rows, columns=YEARLY_COLUMNS).sort_values(
        ["ranking_model", "year", "horizon_days", "top_n", "cost_bps"], kind="mergesort"
    ).reset_index(drop=True)


def build_oos_robustness(
    topn_df: pd.DataFrame,
    generated_at: str,
    oos_split_date: str,
) -> pd.DataFrame:
    if topn_df is None or topn_df.empty:
        return _empty_oos_frame()

    split = pd.Timestamp(oos_split_date).normalize()
    frame = topn_df.copy()
    frame["_run_ts"] = pd.to_datetime(frame["run_date"], errors="coerce")
    splits = [
        ("train_dev", frame["_run_ts"] < split, "2022-01-01", (split - pd.Timedelta(days=1)).date().isoformat()),
        ("out_of_sample", frame["_run_ts"] >= split, oos_split_date, frame["_run_ts"].max().date().isoformat()),
    ]
    rows: list[dict[str, object]] = []
    for split_name, mask, split_start, split_end in splits:
        subset = frame[mask.fillna(False)]
        if subset.empty:
            continue
        for keys, group in subset.groupby(
            ["ranking_model", "horizon_days", "top_n", "cost_bps"], dropna=False, sort=True
        ):
            ranking_model, horizon_days, top_n, cost_bps = keys
            metrics = _aggregate_basket_group(group)
            rows.append(
                {
                    "generated_at": generated_at,
                    "ranking_model": str(ranking_model),
                    "split_name": split_name,
                    "split_start": split_start,
                    "split_end": split_end,
                    "horizon_days": int(horizon_days),
                    "top_n": int(top_n),
                    "cost_bps": int(cost_bps),
                    **metrics,
                }
            )
    if not rows:
        return _empty_oos_frame()
    return pd.DataFrame(rows, columns=OOS_COLUMNS).sort_values(
        ["ranking_model", "split_name", "horizon_days", "top_n", "cost_bps"], kind="mergesort"
    ).reset_index(drop=True)


def build_regime_robustness(
    topn_df: pd.DataFrame,
    regime_lookup: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    if topn_df is None or topn_df.empty:
        return _empty_regime_frame()

    enriched = assign_regime_to_topn(topn_df, regime_lookup)
    regime_cols = ["regime_benchmark_60d_return", "regime_volatility"]
    rows: list[dict[str, object]] = []
    for regime_col in regime_cols:
        if regime_col not in enriched.columns:
            continue
        for keys, group in enriched.groupby(
            ["ranking_model", regime_col, "horizon_days", "top_n", "cost_bps"], dropna=False, sort=True
        ):
            ranking_model, regime_name, horizon_days, top_n, cost_bps = keys
            if pd.isna(regime_name):
                continue
            metrics = _aggregate_basket_group(group)
            rows.append(
                {
                    "generated_at": generated_at,
                    "ranking_model": str(ranking_model),
                    "regime_name": str(regime_name),
                    "horizon_days": int(horizon_days),
                    "top_n": int(top_n),
                    "cost_bps": int(cost_bps),
                    **metrics,
                }
            )
    if not rows:
        return _empty_regime_frame()
    return pd.DataFrame(rows, columns=REGIME_COLUMNS).sort_values(
        ["ranking_model", "regime_name", "horizon_days", "top_n", "cost_bps"], kind="mergesort"
    ).reset_index(drop=True)


def build_sector_robustness(
    topn_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    sector_map: dict[str, str],
    generated_at: str,
) -> pd.DataFrame:
    if topn_df is None or topn_df.empty or not sector_map:
        return _empty_sector_frame()

    detail = _prepare_detail_for_sector(detail_df)
    rows: list[dict[str, object]] = []
    for keys, group in topn_df.groupby(["ranking_model", "horizon_days", "top_n"], dropna=False, sort=True):
        ranking_model, horizon_days, top_n = keys
        selections: list[dict[str, object]] = []
        for _, basket in group.iterrows():
            tickers = [ticker.strip().upper() for ticker in str(basket["selected_tickers"]).split(",") if ticker.strip()]
            for ticker in tickers:
                sector = sector_map.get(ticker, "unknown")
                excess = _lookup_ticker_excess(
                    detail,
                    ranking_model=str(ranking_model),
                    run_date=str(basket["run_date"]),
                    horizon_days=int(horizon_days),
                    ticker=ticker,
                )
                selections.append({"sector": sector, "excess_forward_return": excess})

        if not selections:
            continue
        selection_df = pd.DataFrame(selections)
        total = int(len(selection_df))
        for sector, sector_group in selection_df.groupby("sector", sort=True):
            excess = pd.to_numeric(sector_group["excess_forward_return"], errors="coerce").dropna()
            rows.append(
                {
                    "generated_at": generated_at,
                    "ranking_model": str(ranking_model),
                    "horizon_days": int(horizon_days),
                    "top_n": int(top_n),
                    "sector": str(sector),
                    "selected_count": int(len(sector_group)),
                    "selection_share": float(len(sector_group) / total),
                    "average_excess_return": float(excess.mean()) if not excess.empty else pd.NA,
                    "sample_note": _sample_note(int(len(excess))),
                }
            )
    if not rows:
        return _empty_sector_frame()
    return pd.DataFrame(rows, columns=SECTOR_COLUMNS).sort_values(
        ["ranking_model", "horizon_days", "top_n", "sector"], kind="mergesort"
    ).reset_index(drop=True)


def compute_robustness_score_by_model(
    *,
    yearly_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    sector_df: pd.DataFrame,
    models: tuple[str, ...],
    baseline: str = "production_final_score",
) -> list[dict[str, object]]:
    scores: list[dict[str, object]] = []
    for model in models:
        score = _robustness_score_for_model(
            model=model,
            yearly_df=yearly_df,
            oos_df=oos_df,
            regime_df=regime_df,
            sector_df=sector_df,
            baseline=baseline,
        )
        scores.append(score)
    scores.sort(key=lambda row: float(row["robustness_score"]), reverse=True)
    return scores


def build_robustness_report(
    *,
    generated_at: str,
    config: RankingRobustnessConfig,
    yearly_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    sector_df: pd.DataFrame,
) -> dict[str, object]:
    models = tuple(config.priority_models)
    robustness_scores = compute_robustness_score_by_model(
        yearly_df=yearly_df,
        oos_df=oos_df,
        regime_df=regime_df,
        sector_df=sector_df,
        models=models,
    )
    recommended = robustness_scores[0]["ranking_model"] if robustness_scores else None
    return {
        "generated_at": generated_at,
        "status": "SUCCESS" if not yearly_df.empty else "INSUFFICIENT_INPUT",
        "tested_models": list(models),
        "priority_models": list(config.priority_models),
        "horizons": list(config.horizons),
        "top_n_values": list(config.top_n_values),
        "cost_bps_values": list(config.cost_bps_values),
        "yearly_findings": _yearly_findings(yearly_df, models),
        "out_of_sample_findings": _oos_findings(oos_df, models),
        "regime_findings": _regime_findings(regime_df, models),
        "sector_concentration_findings": _sector_findings(sector_df, models),
        "robustness_score_by_model": robustness_scores,
        "recommended_candidate_model": recommended,
        "weak_findings": _weak_findings(yearly_df, oos_df, regime_df, sector_df, models),
        "limitations": list(ROBUSTNESS_LIMITATIONS),
        "interpretation_guardrails": list(INTERPRETATION_GUARDRAILS) + [
            "Robustness evidence remains validation-only and is not a deployment approval.",
        ],
        "do_not_change_yet": list(DO_NOT_CHANGE_YET),
        "production_ready_for_scoring_change": False,
    }


def run_ranking_robustness(
    *,
    topn_df: pd.DataFrame,
    detail_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    sector_map: dict[str, str],
    generated_at: str | None,
    config: RankingRobustnessConfig,
) -> dict[str, object]:
    generated = generated_at or datetime.now(timezone.utc).isoformat()
    filtered = filter_topn_frame(topn_df, config)
    if filtered.empty:
        report = build_robustness_report(
            generated_at=generated,
            config=config,
            yearly_df=_empty_yearly_frame(),
            oos_df=_empty_oos_frame(),
            regime_df=_empty_regime_frame(),
            sector_df=_empty_sector_frame(),
        )
        report["status"] = "INSUFFICIENT_INPUT"
        return {
            "ranking_robustness_yearly": _empty_yearly_frame(),
            "ranking_robustness_oos": _empty_oos_frame(),
            "ranking_robustness_regime": _empty_regime_frame(),
            "ranking_robustness_sector": _empty_sector_frame(),
            "ranking_robustness_report": report,
        }

    yearly = build_yearly_robustness(filtered, generated)
    oos = build_oos_robustness(filtered, generated, config.oos_split_date)
    regime_lookup = build_benchmark_regime_lookup(benchmark_df)
    regime = build_regime_robustness(filtered, regime_lookup, generated)
    sector = build_sector_robustness(filtered, detail_df, sector_map, generated)
    report = build_robustness_report(
        generated_at=generated,
        config=config,
        yearly_df=yearly,
        oos_df=oos,
        regime_df=regime,
        sector_df=sector,
    )
    return {
        "ranking_robustness_yearly": yearly,
        "ranking_robustness_oos": oos,
        "ranking_robustness_regime": regime,
        "ranking_robustness_sector": sector,
        "ranking_robustness_report": report,
    }


def update_ranking_robustness(config: ScoringConfig, generated_at: str) -> dict[str, Path]:
    robustness = config.ranking_robustness
    if not robustness.enabled:
        return {}

    output_dir = config.output_dir
    yearly_path = output_dir / robustness.output_yearly_file
    oos_path = output_dir / robustness.output_oos_file
    regime_path = output_dir / robustness.output_regime_file
    sector_path = output_dir / robustness.output_sector_file
    report_path = output_dir / robustness.output_report_file

    topn_path = output_dir / robustness.ranking_topn_file
    detail_path = output_dir / robustness.ranking_detail_file
    benchmark_path = config.benchmark_dir / f"{config.benchmark}.csv"

    try:
        topn_df = pd.read_csv(topn_path) if topn_path.exists() else pd.DataFrame()
        detail_df = pd.read_csv(detail_path) if detail_path.exists() else pd.DataFrame()
        benchmark_df = pd.read_csv(benchmark_path, parse_dates=["Date"]) if benchmark_path.exists() else pd.DataFrame()
        sector_map = load_sector_map(config.ticker_categories_file)
        results = run_ranking_robustness(
            topn_df=topn_df,
            detail_df=detail_df,
            benchmark_df=benchmark_df,
            sector_map=sector_map,
            generated_at=generated_at,
            config=robustness,
        )
        write_yearly_robustness(yearly_path, results["ranking_robustness_yearly"])
        write_oos_robustness(oos_path, results["ranking_robustness_oos"])
        write_regime_robustness(regime_path, results["ranking_robustness_regime"])
        write_sector_robustness(sector_path, results["ranking_robustness_sector"])
        write_robustness_report(report_path, results["ranking_robustness_report"])
        return {
            "ranking_robustness_yearly": yearly_path,
            "ranking_robustness_oos": oos_path,
            "ranking_robustness_regime": regime_path,
            "ranking_robustness_sector": sector_path,
            "ranking_robustness_report": report_path,
        }
    except Exception as exc:
        error_report = build_robustness_report(
            generated_at=generated_at,
            config=robustness,
            yearly_df=_empty_yearly_frame(),
            oos_df=_empty_oos_frame(),
            regime_df=_empty_regime_frame(),
            sector_df=_empty_sector_frame(),
        )
        error_report["status"] = "ERROR"
        error_report["error_type"] = type(exc).__name__
        error_report["error_message"] = str(exc)
        write_yearly_robustness(yearly_path, _empty_yearly_frame())
        write_oos_robustness(oos_path, _empty_oos_frame())
        write_regime_robustness(regime_path, _empty_regime_frame())
        write_sector_robustness(sector_path, _empty_sector_frame())
        write_robustness_report(report_path, error_report)
        return {
            "ranking_robustness_yearly": yearly_path,
            "ranking_robustness_oos": oos_path,
            "ranking_robustness_regime": regime_path,
            "ranking_robustness_sector": sector_path,
            "ranking_robustness_report": report_path,
        }


def write_yearly_robustness(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_yearly_frame()).to_csv(path, index=False)
    return path


def write_oos_robustness(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_oos_frame()).to_csv(path, index=False)
    return path


def write_regime_robustness(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_regime_frame()).to_csv(path, index=False)
    return path


def write_sector_robustness(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    (frame if frame is not None else _empty_sector_frame()).to_csv(path, index=False)
    return path


def write_robustness_report(path: Path, report: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_report(report), indent=2), encoding="utf-8")
    return path


def _aggregate_basket_group(group: pd.DataFrame) -> dict[str, object]:
    completed = group[group["validation_status"].astype(str) == VALIDATION_COMPLETED]
    excess = pd.to_numeric(completed["basket_excess_forward_return"], errors="coerce").dropna()
    excess_after = pd.to_numeric(completed["basket_excess_return_after_cost"], errors="coerce").dropna()
    return {
        "replay_count": int(group["run_date"].nunique()),
        "completed_basket_count": int(len(completed)),
        "average_excess_return": float(excess.mean()) if not excess.empty else pd.NA,
        "median_excess_return": float(excess.median()) if not excess.empty else pd.NA,
        "average_excess_return_after_cost": float(excess_after.mean()) if not excess_after.empty else pd.NA,
        "median_excess_return_after_cost": float(excess_after.median()) if not excess_after.empty else pd.NA,
        "positive_excess_basket_rate": float((excess > 0).mean()) if not excess.empty else pd.NA,
        "sample_note": _sample_note(int(len(completed))),
    }


def _robustness_score_for_model(
    *,
    model: str,
    yearly_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    sector_df: pd.DataFrame,
    baseline: str,
) -> dict[str, object]:
    focus = yearly_df[
        (yearly_df["ranking_model"] == model) & (yearly_df["horizon_days"] == 60) & (yearly_df["top_n"] == 5)
    ]
    cost_focus = focus[focus["cost_bps"] == 50] if not focus.empty else focus
    if cost_focus.empty and not focus.empty:
        cost_focus = focus[focus["cost_bps"] == 0]
    avg_after_cost = _nullable_float(cost_focus["average_excess_return_after_cost"].mean()) or 0.0
    positive_rate = _nullable_float(cost_focus["positive_excess_basket_rate"].mean()) or 0.0
    yearly_consistency = _yearly_positive_rate(yearly_df, model)
    oos_consistency = _oos_consistency(oos_df, model, baseline)
    regime_consistency = _regime_consistency(regime_df, model)
    sector_risk = _sector_concentration_risk(sector_df, model)
    sample_factor = min((_nullable_float(cost_focus["completed_basket_count"].sum()) or 0.0) / 40.0, 1.0)

    score = (
        avg_after_cost * 0.30
        + positive_rate * 0.15
        + yearly_consistency * 0.20
        + oos_consistency * 0.15
        + regime_consistency * 0.10
        + sample_factor * 0.10
        - sector_risk * 0.10
    )
    return {
        "ranking_model": model,
        "robustness_score": round(float(score), 6),
        "average_excess_after_cost_60d_top5": avg_after_cost,
        "positive_excess_basket_rate": positive_rate,
        "yearly_consistency": yearly_consistency,
        "out_of_sample_consistency": oos_consistency,
        "regime_consistency": regime_consistency,
        "sector_concentration_risk": sector_risk,
        "completed_basket_count": int((_nullable_float(cost_focus["completed_basket_count"].sum()) or 0)),
    }


def _yearly_positive_rate(yearly_df: pd.DataFrame, model: str) -> float:
    subset = yearly_df[(yearly_df["ranking_model"] == model) & (yearly_df["cost_bps"] == 0)]
    if subset.empty:
        return 0.0
    flags = pd.to_numeric(subset["average_excess_return"], errors="coerce") > 0
    return float(flags.mean())


def _oos_consistency(oos_df: pd.DataFrame, model: str, baseline: str) -> float:
    if oos_df.empty:
        return 0.0
    train = oos_df[
        (oos_df["ranking_model"] == model)
        & (oos_df["split_name"] == "train_dev")
        & (oos_df["horizon_days"] == 60)
        & (oos_df["top_n"] == 5)
        & (oos_df["cost_bps"] == 50)
    ]
    test = oos_df[
        (oos_df["ranking_model"] == model)
        & (oos_df["split_name"] == "out_of_sample")
        & (oos_df["horizon_days"] == 60)
        & (oos_df["top_n"] == 5)
        & (oos_df["cost_bps"] == 50)
    ]
    if train.empty or test.empty:
        return 0.0
    model_oos = _nullable_float(test["average_excess_return_after_cost"].mean()) or 0.0
    base_oos = _nullable_float(
        oos_df[
            (oos_df["ranking_model"] == baseline)
            & (oos_df["split_name"] == "out_of_sample")
            & (oos_df["horizon_days"] == 60)
            & (oos_df["top_n"] == 5)
            & (oos_df["cost_bps"] == 50)
        ]["average_excess_return_after_cost"].mean()
    ) or 0.0
    if model_oos <= 0:
        return 0.0
    if model_oos >= base_oos:
        return 1.0
    return max(model_oos / max(abs(base_oos), 1e-6), 0.0)


def _regime_consistency(regime_df: pd.DataFrame, model: str) -> float:
    subset = regime_df[
        (regime_df["ranking_model"] == model) & (regime_df["horizon_days"] == 60) & (regime_df["cost_bps"] == 0)
    ]
    if subset.empty:
        return 0.0
    values = pd.to_numeric(subset["average_excess_return"], errors="coerce").dropna()
    if values.empty:
        return 0.0
    return float((values > 0).mean())


def _sector_concentration_risk(sector_df: pd.DataFrame, model: str) -> float:
    subset = sector_df[(sector_df["ranking_model"] == model) & (sector_df["horizon_days"] == 60) & (sector_df["top_n"] == 5)]
    if subset.empty:
        return 0.0
    max_share = pd.to_numeric(subset["selection_share"], errors="coerce").max()
    if pd.isna(max_share):
        return 0.0
    return float(max(max_share - 0.35, 0.0))


def _yearly_findings(yearly_df: pd.DataFrame, models: tuple[str, ...]) -> list[str]:
    findings: list[str] = []
    if yearly_df.empty:
        return ["Insufficient yearly robustness sample."]
    for model in models:
        subset = yearly_df[(yearly_df["ranking_model"] == model) & (yearly_df["horizon_days"] == 60) & (yearly_df["top_n"] == 5) & (yearly_df["cost_bps"] == 0)]
        if subset.empty:
            continue
        positive_years = subset[pd.to_numeric(subset["average_excess_return"], errors="coerce") > 0]
        if len(positive_years) == len(subset):
            findings.append(f"{model} shows positive 60d Top-5 excess in all available years.")
        elif len(positive_years) == 1:
            findings.append(f"{model} appears fragile: positive 60d Top-5 excess in only one year.")
        elif len(positive_years) == 0:
            findings.append(f"{model} shows no positive 60d Top-5 yearly excess slices.")
    return findings or ["No decisive yearly robustness pattern identified."]


def _oos_findings(oos_df: pd.DataFrame, models: tuple[str, ...]) -> list[str]:
    findings: list[str] = []
    if oos_df.empty:
        return ["Insufficient out-of-sample robustness sample."]
    baseline = "production_final_score"
    for model in models:
        test = oos_df[
            (oos_df["ranking_model"] == model)
            & (oos_df["split_name"] == "out_of_sample")
            & (oos_df["horizon_days"] == 60)
            & (oos_df["top_n"] == 5)
            & (oos_df["cost_bps"] == 50)
        ]
        base = oos_df[
            (oos_df["ranking_model"] == baseline)
            & (oos_df["split_name"] == "out_of_sample")
            & (oos_df["horizon_days"] == 60)
            & (oos_df["top_n"] == 5)
            & (oos_df["cost_bps"] == 50)
        ]
        if test.empty or base.empty:
            continue
        model_excess = _nullable_float(test["average_excess_return_after_cost"].iloc[0])
        base_excess = _nullable_float(base["average_excess_return_after_cost"].iloc[0])
        if model_excess is not None and base_excess is not None:
            if model_excess < 0:
                findings.append(f"{model} out-of-sample 60d Top-5 excess after cost is negative.")
            elif model_excess > base_excess:
                findings.append(
                    f"{model} retains higher out-of-sample 60d Top-5 excess after cost than production baseline."
                )
            else:
                findings.append(f"{model} out-of-sample 60d Top-5 excess after cost trails production baseline.")
    return findings or ["Out-of-sample evidence is mixed across priority models."]


def _regime_findings(regime_df: pd.DataFrame, models: tuple[str, ...]) -> list[str]:
    findings: list[str] = []
    if regime_df.empty:
        return ["Insufficient regime robustness sample."]
    for model in models:
        negative = regime_df[
            (regime_df["ranking_model"] == model)
            & (regime_df["regime_name"] == "benchmark_60d_return_negative")
            & (regime_df["horizon_days"] == 60)
            & (regime_df["top_n"] == 5)
            & (regime_df["cost_bps"] == 0)
        ]
        if not negative.empty:
            excess = _nullable_float(negative["average_excess_return"].iloc[0])
            if excess is not None and excess < 0:
                findings.append(f"{model} is weak in benchmark_60d_return_negative regime at 60d Top-5.")
    return findings or ["No major regime-specific failure identified for priority models."]


def _sector_findings(sector_df: pd.DataFrame, models: tuple[str, ...]) -> list[str]:
    findings: list[str] = []
    if sector_df.empty:
        return ["Sector concentration could not be evaluated from available inputs."]
    for model in models:
        subset = sector_df[(sector_df["ranking_model"] == model) & (sector_df["horizon_days"] == 60) & (sector_df["top_n"] == 5)]
        if subset.empty:
            continue
        top = subset.sort_values("selection_share", ascending=False).iloc[0]
        if float(top["selection_share"]) >= 0.40:
            findings.append(
                f"{model} shows sector concentration risk: {top['sector']} share {float(top['selection_share']):.2f}."
            )
    return findings or ["Sector concentration appears broadly dispersed across priority models."]


def _weak_findings(
    yearly_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    sector_df: pd.DataFrame,
    models: tuple[str, ...],
) -> list[str]:
    findings = []
    findings.extend([item for item in _yearly_findings(yearly_df, models) if "fragile" in item or "no positive" in item])
    findings.extend([item for item in _oos_findings(oos_df, models) if "negative" in item or "trails production" in item])
    findings.extend([item for item in _regime_findings(regime_df, models) if "weak" in item])
    findings.extend([item for item in _sector_findings(sector_df, models) if "concentration risk" in item])
    return findings or ["No major robustness weakness flagged across priority models."]


def _prepare_detail_for_sector(detail_df: pd.DataFrame) -> pd.DataFrame:
    if detail_df is None or detail_df.empty:
        return pd.DataFrame()
    frame = detail_df.copy()
    frame["run_date"] = frame["run_date"].astype(str)
    frame["ticker"] = frame["ticker"].astype(str).str.upper()
    frame["horizon_days"] = pd.to_numeric(frame["horizon_days"], errors="coerce").astype("Int64")
    return frame


def _lookup_ticker_excess(
    detail_df: pd.DataFrame,
    *,
    ranking_model: str,
    run_date: str,
    horizon_days: int,
    ticker: str,
) -> float | None:
    if detail_df.empty:
        return None
    subset = detail_df[
        (detail_df["ranking_model"] == ranking_model)
        & (detail_df["run_date"] == run_date)
        & (detail_df["horizon_days"] == horizon_days)
        & (detail_df["ticker"] == ticker.upper())
    ]
    if subset.empty:
        return None
    value = pd.to_numeric(subset.iloc[0]["excess_forward_return"], errors="coerce")
    return None if pd.isna(value) else float(value)


def _nullable_float(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _empty_yearly_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=YEARLY_COLUMNS)


def _empty_oos_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=OOS_COLUMNS)


def _empty_regime_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=REGIME_COLUMNS)


def _empty_sector_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=SECTOR_COLUMNS)
