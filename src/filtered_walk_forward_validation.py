# -*- coding: utf-8 -*-
"""
Filtered Walk-Forward Validation.

Seçilmiş yapısal filtre konfigürasyonları (market regime + RS + trend quality)
üzerinde walk-forward çalıştırarak, filtresiz baz stratejiye göre OOS
robustluklarını karşılaştırır.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .data_pipeline.market_data_store import load_benchmark_tickers_from_store
from .main import compute_spy_return_for_date_range
from .portfolio_backtest_runner import load_strategy_data
from .structural_filter_research import (
    DEFAULT_TICKER_FILE,
    DEFAULT_PERIOD,
    EXIT_LOOKBACK,
    EXIT_MODE,
    FilterConfig,
    HOLDING_DAYS,
    MAX_POSITIONS,
    POSITION_SIZING,
    RANKING_MODE,
    STOP_LOSS,
    STRATEGY_MODE,
    _build_filter_columns,
    _fetch_benchmarks,
    run_structural_filtered_portfolio,
)
from .utils import setup_logging
from .walk_forward_validation import DEFAULT_STEP_YEARS, DEFAULT_TEST_YEARS, DEFAULT_TRAIN_YEARS, build_walk_forward_folds

logger = logging.getLogger(__name__)


@dataclass
class NamedFilterConfig:
    name: str
    cfg: FilterConfig


def build_filter_configs(names: Optional[List[str]] = None) -> List[NamedFilterConfig]:
    """İsimlendirilmiş filtre konfigürasyonlarını hazırlar."""
    default_names = ["base_unfiltered", "qqq_rs3m", "rs3m_only", "qqq_rs6m"]
    use_names = names or default_names
    mapping: Dict[str, FilterConfig] = {
        "base_unfiltered": FilterConfig("none", "none", "none"),
        "qqq_rs3m": FilterConfig("qqq_above_sma200", "rs_3m_positive", "none"),
        "rs3m_only": FilterConfig("none", "rs_3m_positive", "none"),
        "qqq_rs6m": FilterConfig("qqq_above_sma200", "rs_6m_positive", "none"),
    }
    out: List[NamedFilterConfig] = []
    for name in use_names:
        cfg = mapping.get(name)
        if cfg is not None:
            out.append(NamedFilterConfig(name=name, cfg=cfg))
    return out


def run_single_filtered_fold(
    fold_id: int,
    cfg_name: str,
    cfg: FilterConfig,
    data_with_filters: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    max_positions: int,
    position_sizing: str,
    ranking_mode: str,
    strategy_mode: str,
    exit_mode: str,
    holding_days: int,
    stop_loss: float,
    exit_lookback: int,
    volume_spike_multiplier: float,
) -> Dict[str, Any]:
    """Tek fold ve tek filtre konfigürasyonu için train+test metriklerini hesaplar."""
    spy_train = compute_spy_return_for_date_range(spy_df, train_start, train_end) if not spy_df.empty else None
    spy_train_val = float(spy_train) if spy_train is not None else float("nan")
    spy_test = compute_spy_return_for_date_range(spy_df, test_start, test_end) if not spy_df.empty else None
    spy_test_val = float(spy_test) if spy_test is not None else float("nan")

    # Train penceresi
    res_train = run_structural_filtered_portfolio(
        data_with_filters=data_with_filters,
        cfg=cfg,
        max_positions=max_positions,
        position_sizing=position_sizing,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        exit_mode=exit_mode,
        exit_lookback=exit_lookback,
        ranking_mode=ranking_mode,
        entry_date_start=train_start,
        entry_date_end=train_end,
    )
    train_excess = res_train.cumulative_return - spy_train_val if not pd.isna(spy_train_val) else float("nan")
    train_dd_adj = train_excess - 0.5 * abs(res_train.max_drawdown) if not pd.isna(train_excess) else float("nan")

    # Test penceresi
    res_test = run_structural_filtered_portfolio(
        data_with_filters=data_with_filters,
        cfg=cfg,
        max_positions=max_positions,
        position_sizing=position_sizing,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        exit_mode=exit_mode,
        exit_lookback=exit_lookback,
        ranking_mode=ranking_mode,
        entry_date_start=test_start,
        entry_date_end=test_end,
    )
    test_excess = res_test.cumulative_return - spy_test_val if not pd.isna(spy_test_val) else float("nan")
    test_dd_adj = test_excess - 0.5 * abs(res_test.max_drawdown) if not pd.isna(test_excess) else float("nan")

    row: Dict[str, Any] = {
        "filter_config_name": cfg_name,
        "market_regime_filter": cfg.market_regime,
        "relative_strength_filter": cfg.relative_strength,
        "trend_quality_filter": cfg.trend_quality,
        "fold_id": fold_id,
        "train_start": train_start,
        "train_end": train_end,
        "test_start": test_start,
        "test_end": test_end,
        "train_total_trades": res_train.total_trades,
        "train_win_rate": res_train.win_rate,
        "train_cumulative_return": res_train.cumulative_return,
        "train_max_drawdown": res_train.max_drawdown,
        "train_spy_return": spy_train_val,
        "train_excess_vs_spy": train_excess,
        "train_dd_adjusted_score": train_dd_adj,
        "test_total_trades": res_test.total_trades,
        "test_win_rate": res_test.win_rate,
        "test_cumulative_return": res_test.cumulative_return,
        "test_max_drawdown": res_test.max_drawdown,
        "test_spy_return": spy_test_val,
        "test_excess_vs_spy": test_excess,
        "test_average_return_per_trade": res_test.average_return_per_trade,
        "test_average_holding_duration_days": res_test.average_holding_duration_days,
        "test_average_concurrent_positions": res_test.average_concurrent_positions,
        "test_utilization_ratio": res_test.utilization_ratio,
        "test_dd_adjusted_score": test_dd_adj,
    }
    return row


def run_filtered_walk_forward_validation(
    ticker_file: str | Path = DEFAULT_TICKER_FILE,
    period: str = DEFAULT_PERIOD,
    train_years: float = DEFAULT_TRAIN_YEARS,
    test_years: float = DEFAULT_TEST_YEARS,
    step_years: float = DEFAULT_STEP_YEARS,
    max_positions: int = MAX_POSITIONS,
    position_sizing: str = POSITION_SIZING,
    ranking_mode: str = RANKING_MODE,
    strategy_mode: str = STRATEGY_MODE,
    exit_mode: str = EXIT_MODE,
    holding_days: int = HOLDING_DAYS,
    stop_loss: float = STOP_LOSS,
    exit_lookback: int = EXIT_LOOKBACK,
    breakout_lookback: int = 10,
    volume_spike_multiplier: float = 1.5,
    filter_names: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Tüm fold ve filtre konfigürasyonları için walk-forward metriklerini hesaplar."""
    ticker_file = str(ticker_file)

    # Temel veri + indikatörler (breakout_lookback sabit) — data store'dan
    data = load_strategy_data(
        ticker_file,
        period=period,
        strategy_mode=strategy_mode,
        breakout_lookback=breakout_lookback,
        volume_spike_multiplier=volume_spike_multiplier,
    )
    if not data:
        logger.warning("Filtered walk-forward: veri yüklenemedi.")
        return pd.DataFrame(), pd.DataFrame()

    spy_df, qqq_df = _fetch_benchmarks(period)
    data_with_filters = _build_filter_columns(data, spy_df, qqq_df)

    # Tarih aralığı → fold'lar
    # Burada, tüm ticker'lerin ortak tarih aralığını yaklaşık kullanmak için birinci ticker'ın tarihlerini alıyoruz.
    any_df = next(iter(data_with_filters.values()))
    global_start = any_df.index.min()
    global_end = any_df.index.max()
    folds = build_walk_forward_folds(global_start, global_end, train_years=train_years, test_years=test_years, step_years=step_years)
    if not folds:
        logger.warning("Filtered walk-forward: yeterli fold oluşturulamadı.")
        return pd.DataFrame(), pd.DataFrame()

    # SPY verisi (train/test SPY getirileri için) — data store benchmarks
    bench = load_benchmark_tickers_from_store(["SPY"], period=period)
    spy_prices = bench.get("SPY", pd.DataFrame())

    named_cfgs = build_filter_configs(filter_names)
    rows: List[Dict[str, Any]] = []

    for fold_id, fold in enumerate(folds):
        train_start = fold["train_start"]
        train_end = fold["train_end"]
        test_start = fold["test_start"]
        test_end = fold["test_end"]
        logger.info(
            "Filtered WF fold %s: train %s..%s test %s..%s",
            fold_id,
            train_start.date(),
            train_end.date(),
            test_start.date(),
            test_end.date(),
        )
        for nc in named_cfgs:
            row = run_single_filtered_fold(
                fold_id=fold_id,
                cfg_name=nc.name,
                cfg=nc.cfg,
                data_with_filters=data_with_filters,
                spy_df=spy_prices,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                max_positions=max_positions,
                position_sizing=position_sizing,
                ranking_mode=ranking_mode,
                strategy_mode=strategy_mode,
                exit_mode=exit_mode,
                holding_days=holding_days,
                stop_loss=stop_loss,
                exit_lookback=exit_lookback,
                volume_spike_multiplier=volume_spike_multiplier,
            )
            rows.append(row)

    summary_df = pd.DataFrame(rows)
    aggregate_df = aggregate_filtered_oos_results(summary_df) if not summary_df.empty else pd.DataFrame()
    return summary_df, aggregate_df


def aggregate_filtered_oos_results(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Filtre konfigürasyonu bazında OOS özet istatistikler üretir."""
    if summary_df.empty:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []
    for cfg_name, grp in summary_df.groupby("filter_config_name"):
        n = len(grp)
        excess = grp["test_excess_vs_spy"].dropna()
        dd_scores = grp["test_dd_adjusted_score"].dropna()
        cumrets = grp["test_cumulative_return"].dropna()
        dds = grp["test_max_drawdown"].dropna()
        trades = grp["test_total_trades"].dropna()

        positive_ratio = float((excess > 0).mean()) if not excess.empty else float("nan")
        rows.append(
            {
                "filter_config_name": cfg_name,
                "market_regime_filter": grp["market_regime_filter"].iloc[0],
                "relative_strength_filter": grp["relative_strength_filter"].iloc[0],
                "trend_quality_filter": grp["trend_quality_filter"].iloc[0],
                "number_of_folds": n,
                "mean_test_excess_vs_spy": float(excess.mean()) if not excess.empty else float("nan"),
                "median_test_excess_vs_spy": float(excess.median()) if not excess.empty else float("nan"),
                "positive_oos_excess_ratio": positive_ratio,
                "mean_test_dd_adjusted_score": float(dd_scores.mean()) if not dd_scores.empty else float("nan"),
                "median_test_dd_adjusted_score": float(dd_scores.median()) if not dd_scores.empty else float("nan"),
                "mean_test_cumulative_return": float(cumrets.mean()) if not cumrets.empty else float("nan"),
                "worst_test_drawdown": float(dds.min()) if not dds.empty else float("nan"),
                "mean_test_total_trades": float(trades.mean()) if not trades.empty else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def generate_report(
    summary_df: pd.DataFrame,
    aggregate_df: pd.DataFrame,
    output_path: Path,
    ticker_file: str,
    period: str,
    train_years: float,
    test_years: float,
    step_years: float,
    breakout_lookback: int,
    volume_spike_multiplier: float,
    max_positions: int,
    position_sizing: str,
    ranking_mode: str,
) -> None:
    """Markdown raporu üretir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _v(v: Any, pct: bool = False) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        if pct:
            return f"{float(v):.2%}"
        return f"{float(v):.4f}"

    lines: List[str] = [
        "# Filtered Walk-Forward Validation Raporu",
        "",
        "## 1. Strateji bağlamı",
        "",
        f"- **Evren:** {ticker_file}",
        f"- **Periyot:** {period}",
        f"- **strategy_mode:** {STRATEGY_MODE}",
        f"- **exit_mode:** {EXIT_MODE}",
        f"- **breakout_lookback:** {breakout_lookback}",
        f"- **volume_spike_multiplier:** {volume_spike_multiplier}",
        f"- **max_positions:** {max_positions}",
        f"- **position_sizing:** {position_sizing}",
        f"- **ranking_mode:** {ranking_mode}",
        f"- **Train penceresi:** {train_years} yıl",
        f"- **Test penceresi:** {test_years} yıl",
        f"- **Adım:** {step_years} yıl",
        "",
        "Test edilen filtre konfigürasyonları (varsayılanlar):",
        "- base_unfiltered: mr=none, rs=none, tq=none",
        "- qqq_rs3m: mr=qqq_above_sma200, rs=rs_3m_positive, tq=none",
        "- rs3m_only: mr=none, rs=rs_3m_positive, tq=none",
        "- qqq_rs6m: mr=qqq_above_sma200, rs=rs_6m_positive, tq=none",
        "",
        "## 2. Fold bazlı sonuçlar",
        "",
    ]

    if summary_df.empty:
        lines.append("*Sonuç yok.*")
    else:
        cols = [
            "filter_config_name",
            "fold_id",
            "train_excess_vs_spy",
            "test_excess_vs_spy",
            "train_dd_adjusted_score",
            "test_dd_adjusted_score",
            "test_cumulative_return",
            "test_max_drawdown",
            "test_total_trades",
        ]
        cols = [c for c in cols if c in summary_df.columns]
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines.append(header)
        lines.append(sep)
        for _, r in summary_df.iterrows():
            vals = []
            for c in cols:
                if "excess" in c or "score" in c or "return" in c or "drawdown" in c:
                    vals.append(_v(r[c]))
                else:
                    vals.append(str(r[c]))
            lines.append("| " + " | ".join(vals) + " |")
    lines.append("")

    lines.append("## 3. OOS aggregate karşılaştırma")
    lines.append("")
    if aggregate_df.empty:
        lines.append("*Aggregate veri yok.*")
    else:
        cols = [
            "filter_config_name",
            "mean_test_excess_vs_spy",
            "median_test_excess_vs_spy",
            "positive_oos_excess_ratio",
            "mean_test_dd_adjusted_score",
            "mean_test_cumulative_return",
            "worst_test_drawdown",
            "mean_test_total_trades",
        ]
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines.append(header)
        lines.append(sep)
        for _, r in aggregate_df.iterrows():
            vals = [
                str(r["filter_config_name"]),
                _v(r["mean_test_excess_vs_spy"]),
                _v(r["median_test_excess_vs_spy"]),
                _v(r["positive_oos_excess_ratio"], pct=True),
                _v(r["mean_test_dd_adjusted_score"]),
                _v(r["mean_test_cumulative_return"]),
                _v(r["worst_test_drawdown"]),
                _v(r["mean_test_total_trades"]),
            ]
            lines.append("| " + " | ".join(vals) + " |")
    lines.append("")

    lines.append("## 4. En iyi filtre konfigürasyonları")
    lines.append("")
    if not aggregate_df.empty:
        best_dd = aggregate_df.dropna(subset=["mean_test_dd_adjusted_score"]).sort_values(
            "mean_test_dd_adjusted_score", ascending=False
        ).head(3)
        lines.append("### mean_test_dd_adjusted_score'a göre")
        for _, r in best_dd.iterrows():
            lines.append(
                f"- {r['filter_config_name']}: dd={_v(r['mean_test_dd_adjusted_score'])}, excess={_v(r['mean_test_excess_vs_spy'])}"
            )
        lines.append("")
        best_ex = aggregate_df.dropna(subset=["mean_test_excess_vs_spy"]).sort_values(
            "mean_test_excess_vs_spy", ascending=False
        ).head(3)
        lines.append("### mean_test_excess_vs_spy'a göre")
        for _, r in best_ex.iterrows():
            lines.append(
                f"- {r['filter_config_name']}: excess={_v(r['mean_test_excess_vs_spy'])}, dd={_v(r['mean_test_dd_adjusted_score'])}"
            )
    else:
        lines.append("*Veri yok.*")
    lines.append("")

    lines.append("## 5. Yorum")
    lines.append("")
    lines.append(
        "- Bu bölüm, filtresiz baz strateji ile yapısal filtre uygulanmış varyantların OOS excess_vs_spy ve "
        "dd_adjusted_score metriklerini doğrudan karşılaştırır."
    )
    lines.append(
        "- Filtreler hem mean_test_excess_vs_spy hem de mean_test_dd_adjusted_score alanlarında bazdan daha iyi "
        "ise, yapısal filtrelemenin OOS robustluğu artırdığı düşünülebilir."
    )
    lines.append("")

    lines.append("## 6. Verdict")
    lines.append("")
    lines.append(_verdict_logic(aggregate_df))
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Filtered walk-forward raporu yazıldı: %s", output_path)


def _verdict_logic(agg: pd.DataFrame) -> str:
    """Hafif heuristic verdict."""
    if agg.empty:
        return "Filtered walk-forward sonuçları yok; verdict verilemiyor."
    parts: List[str] = []
    base = agg[agg["filter_config_name"] == "base_unfiltered"]
    if base.empty:
        parts.append("Filtresiz baz konfig bulunamadı; filtrelerin göreli etkisini ölçmek zor.")
        return " ".join(parts)
    base_row = base.iloc[0]
    base_ex = float(base_row.get("mean_test_excess_vs_spy", float("nan")))
    base_dd = float(base_row.get("mean_test_dd_adjusted_score", float("nan")))

    best = agg.sort_values("mean_test_dd_adjusted_score", ascending=False).iloc[0]
    best_name = best["filter_config_name"]
    best_ex = float(best.get("mean_test_excess_vs_spy", float("nan")))
    best_dd = float(best.get("mean_test_dd_adjusted_score", float("nan")))

    if not pd.isna(base_ex) and not pd.isna(best_ex) and not pd.isna(base_dd) and not pd.isna(best_dd):
        if best_name != "base_unfiltered" and best_ex > base_ex and best_dd > base_dd:
            parts.append(
                f"**Yapısal filtreleme OOS robustluğunu iyileştiriyor.** {best_name} hem ortalama OOS excess_vs_spy "
                f"hem de mean_test_dd_adjusted_score metriklerinde filtresiz bazdan daha iyi görünüyor."
            )
        elif best_ex > base_ex or best_dd > base_dd:
            parts.append(
                "Filtreler OOS performansı kısmen iyileştiriyor; ancak baz stratejiye göre fark sınırlı, edge hâlâ zayıf olabilir."
            )
        else:
            parts.append(
                "Full-sample'da görülen yapısal filtre iyileştirmeleri OOS'a açık biçimde taşınmıyor; strateji ailesi hâlâ zayıf görünüyor."
            )
    else:
        parts.append("Baz veya filtreli konfigler için OOS metrikleri eksik/NaN; net bir karşılaştırma yapılamıyor.")
    return " ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seçilmiş yapısal filtre konfigürasyonları için filtered walk-forward validation.",
    )
    parser.add_argument("--ticker-file", type=str, default=DEFAULT_TICKER_FILE)
    parser.add_argument("--period", type=str, default=DEFAULT_PERIOD)
    parser.add_argument("--train-years", type=float, default=DEFAULT_TRAIN_YEARS)
    parser.add_argument("--test-years", type=float, default=DEFAULT_TEST_YEARS)
    parser.add_argument("--step-years", type=float, default=DEFAULT_STEP_YEARS)
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS)
    parser.add_argument("--position-sizing", type=str, default=POSITION_SIZING)
    parser.add_argument("--ranking-mode", type=str, default=RANKING_MODE)
    parser.add_argument("--holding-days", type=int, default=HOLDING_DAYS)
    parser.add_argument("--stop-loss", type=float, default=STOP_LOSS)
    parser.add_argument("--exit-lookback", type=int, default=EXIT_LOOKBACK)
    parser.add_argument("--breakout-lookback", type=int, default=10)
    parser.add_argument("--volume-spike-multiplier", type=float, default=1.5)
    parser.add_argument(
        "--output-summary-csv",
        type=str,
        default="outputs/filtered_walk_forward_validation_summary.csv",
    )
    parser.add_argument(
        "--output-aggregate-csv",
        type=str,
        default="outputs/filtered_walk_forward_validation_aggregate.csv",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="outputs/reports/filtered_walk_forward_validation_report.md",
    )
    parser.add_argument(
        "--filter-configs",
        type=str,
        nargs="+",
        default=None,
        help="Kullanılacak filtre konfig isimleri (örn. base_unfiltered qqq_rs3m rs3m_only qqq_rs6m).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    summary_df, aggregate_df = run_filtered_walk_forward_validation(
        ticker_file=args.ticker_file,
        period=args.period,
        train_years=args.train_years,
        test_years=args.test_years,
        step_years=args.step_years,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        ranking_mode=args.ranking_mode,
        strategy_mode=STRATEGY_MODE,
        exit_mode=EXIT_MODE,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        exit_lookback=args.exit_lookback,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        filter_names=args.filter_configs,
    )

    out_summary = Path(args.output_summary_csv)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    if not summary_df.empty:
        summary_df.to_csv(out_summary, index=False)
        logger.info("Filtered walk-forward summary CSV yazıldı: %s", out_summary)

    out_agg = Path(args.output_aggregate_csv)
    out_agg.parent.mkdir(parents=True, exist_ok=True)
    if not aggregate_df.empty:
        aggregate_df.to_csv(out_agg, index=False)
        logger.info("Filtered walk-forward aggregate CSV yazıldı: %s", out_agg)

    generate_report(
        summary_df=summary_df,
        aggregate_df=aggregate_df,
        output_path=Path(args.output_report),
        ticker_file=args.ticker_file,
        period=args.period,
        train_years=args.train_years,
        test_years=args.test_years,
        step_years=args.step_years,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        ranking_mode=args.ranking_mode,
    )


if __name__ == "__main__":
    main()

