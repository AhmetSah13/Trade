# -*- coding: utf-8 -*-
"""
Walk-Forward Failure Analysis.

Walk-forward doğrulama sonuçlarındaki OOS zayıflığını katmanlara ayırarak
teşhis etmeye çalışır: fold bazında bozulma, parametre istikrarsızlığı,
ticker katkıları, exit reason dağılımı, holding bucket'ları, kazanan/kaybeden
profili ve benchmark (SPY) rejimi.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .utils import setup_logging

logger = logging.getLogger(__name__)


def load_walk_forward_outputs(
    summary_path: Path,
    train_grid_path: Path,
    oos_trades_path: Optional[Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Walk-forward özet, train-grid ve OOS trade CSV'lerini yükler."""
    summary_df = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
    train_grid_df = pd.read_csv(train_grid_path) if train_grid_path.exists() else pd.DataFrame()
    oos_df = pd.read_csv(oos_trades_path) if (oos_trades_path and oos_trades_path.exists()) else pd.DataFrame()
    # Tarih kolonlarını datetime'a çevir
    for col in ("train_start", "train_end", "test_start", "test_end"):
        if col in summary_df.columns:
            summary_df[col] = pd.to_datetime(summary_df[col])
    for col in ("entry_date", "exit_date"):
        if col in oos_df.columns:
            oos_df[col] = pd.to_datetime(oos_df[col])
    return summary_df, train_grid_df, oos_df


def analyze_fold_degradation(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Fold bazında train -> test bozulmasını hesaplar."""
    if summary_df.empty:
        return pd.DataFrame()
    df = summary_df.copy()
    df["transfer_gap_excess"] = df["test_excess_vs_spy"] - df["train_excess_vs_spy"]
    df["transfer_gap_dd_adjusted"] = df["test_dd_adjusted_score"] - df["train_dd_adjusted_score"]
    cols = [
        "fold_id",
        "selected_config_label",
        "train_excess_vs_spy",
        "train_dd_adjusted_score",
        "test_excess_vs_spy",
        "test_dd_adjusted_score",
        "transfer_gap_excess",
        "transfer_gap_dd_adjusted",
        "test_total_trades",
        "test_win_rate",
        "test_cumulative_return",
        "test_max_drawdown",
        "test_utilization_ratio",
    ]
    cols = [c for c in cols if c in df.columns]
    return df[cols]


def analyze_parameter_instability(train_grid_df: pd.DataFrame) -> pd.DataFrame:
    """Her fold için seçim margin'i (best - second_best) ve seçim sıklığını analiz eder."""
    if train_grid_df.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for fold_id, grp in train_grid_df.groupby("fold_id"):
        if "train_dd_adjusted_score" not in grp.columns:
            continue
        g = grp.copy()
        g = g.assign(score=g["train_dd_adjusted_score"])
        g = g.sort_values("score", ascending=False)
        best = g.iloc[0]
        best_score = float(best["score"])
        second_score = float(g["score"].iloc[1]) if len(g) > 1 else float("nan")
        margin = best_score - second_score if len(g) > 1 else float("nan")
        rows.append(
            {
                "fold_id": fold_id,
                "best_breakout_lookback": int(best["breakout_lookback"]),
                "best_volume_spike_multiplier": float(best["volume_spike_multiplier"]),
                "best_train_dd_adjusted_score": best_score,
                "second_best_train_dd_adjusted_score": second_score,
                "selection_margin": margin,
            }
        )
    return pd.DataFrame(rows)


def analyze_oos_ticker_contributions(oos_df: pd.DataFrame) -> pd.DataFrame:
    """OOS trade'lerini fold × ticker bazında özetler."""
    if oos_df.empty or "ticker" not in oos_df.columns:
        return pd.DataFrame()
    grp = oos_df.groupby(["fold_id", "ticker"])
    out = grp.agg(
        total_trades=("return_pct", "count"),
        win_rate=("return_pct", lambda x: float((x > 0).mean())),
        cumulative_return=("return_pct", lambda x: float((1 + x).prod() - 1.0)),
        mean_return=("return_pct", "mean"),
        average_holding_days=("holding_days", "mean"),
    ).reset_index()
    return out


def analyze_oos_exit_reasons(oos_df: pd.DataFrame) -> pd.DataFrame:
    """OOS trade'lerini fold × exit_reason bazında özetler."""
    if oos_df.empty or "exit_reason" not in oos_df.columns:
        return pd.DataFrame()
    grp = oos_df.groupby(["fold_id", "exit_reason"])
    out = grp.agg(
        total_trades=("return_pct", "count"),
        win_rate=("return_pct", lambda x: float((x > 0).mean())),
        cumulative_return=("return_pct", lambda x: float((1 + x).prod() - 1.0)),
        mean_return=("return_pct", "mean"),
        average_holding_days=("holding_days", "mean"),
    ).reset_index()
    return out


def _bucket_holding_days(d: float) -> str:
    if d <= 5:
        return "1-5"
    if d <= 10:
        return "6-10"
    if d <= 15:
        return "11-15"
    if d <= 20:
        return "16-20"
    if d <= 30:
        return "21-30"
    return "31+"


def analyze_oos_holding_buckets(oos_df: pd.DataFrame) -> pd.DataFrame:
    """OOS trade'lerini fold × holding bucket bazında özetler."""
    if oos_df.empty or "holding_days" not in oos_df.columns:
        return pd.DataFrame()
    df = oos_df.copy()
    df["holding_bucket"] = df["holding_days"].astype(float).map(_bucket_holding_days)
    grp = df.groupby(["fold_id", "holding_bucket"])
    out = grp.agg(
        total_trades=("return_pct", "count"),
        win_rate=("return_pct", lambda x: float((x > 0).mean())),
        cumulative_return=("return_pct", lambda x: float((1 + x).prod() - 1.0)),
        mean_return=("return_pct", "mean"),
    ).reset_index()
    return out


def analyze_winner_loser_shift(oos_df: pd.DataFrame) -> pd.DataFrame:
    """OOS kazanan/kaybeden profillerini özetler."""
    if oos_df.empty or "return_pct" not in oos_df.columns:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for fold_id, grp in oos_df.groupby("fold_id"):
        wins = grp[grp["return_pct"] > 0]
        losses = grp[grp["return_pct"] <= 0]
        rows.append(
            {
                "fold_id": fold_id,
                "winners_count": len(wins),
                "losers_count": len(losses),
                "mean_winner_return": float(wins["return_pct"].mean()) if not wins.empty else float("nan"),
                "mean_loser_return": float(losses["return_pct"].mean()) if not losses.empty else float("nan"),
                "avg_winner_holding_days": float(wins["holding_days"].mean()) if not wins.empty else float("nan"),
                "avg_loser_holding_days": float(losses["holding_days"].mean()) if not losses.empty else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def analyze_benchmark_context(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Her fold için SPY rejimini sınıflandırır."""
    if summary_df.empty or "test_spy_return" not in summary_df.columns:
        return pd.DataFrame()
    df = summary_df[["fold_id", "test_spy_return"]].copy()
    def _regime(x: float) -> str:
        if pd.isna(x):
            return "unknown"
        if x > 0.15:
            return "strong_spy"
        if x < -0.05:
            return "weak_spy"
        return "neutral_spy"
    df["spy_regime"] = df["test_spy_return"].astype(float).map(_regime)
    return df


def build_diagnostic_csv(
    summary_df: pd.DataFrame,
    fold_deg: pd.DataFrame,
    param_instab: pd.DataFrame,
    ticker_oos: pd.DataFrame,
    exit_oos: pd.DataFrame,
    holding_oos: pd.DataFrame,
    wl_shift: pd.DataFrame,
    bench_ctx: pd.DataFrame,
) -> pd.DataFrame:
    """analysis_group / segment / metric formatında tidy CSV hazırlar."""
    rows: List[Dict[str, Any]] = []

    # Fold summary (degradation)
    for _, r in fold_deg.iterrows():
        fid = int(r["fold_id"])
        for col in fold_deg.columns:
            if col == "fold_id":
                continue
            rows.append(
                {
                    "analysis_group": "fold_summary",
                    "fold_id": fid,
                    "segment": f"fold_{fid}",
                    "metric_name": col,
                    "metric_value": r[col],
                    "notes": "",
                }
            )

    # Parametre istikrarsızlığı
    for _, r in param_instab.iterrows():
        fid = int(r["fold_id"])
        rows.append(
            {
                "analysis_group": "param_instability",
                "fold_id": fid,
                "segment": f"fold_{fid}",
                "metric_name": "selection_margin",
                "metric_value": r.get("selection_margin"),
                "notes": f"best bl={r.get('best_breakout_lookback')}, vm={r.get('best_volume_spike_multiplier')}",
            }
        )

    # Ticker katkıları
    for _, r in ticker_oos.iterrows():
        fid = int(r["fold_id"])
        seg = str(r["ticker"])
        for col in ("total_trades", "win_rate", "cumulative_return", "mean_return", "average_holding_days"):
            rows.append(
                {
                    "analysis_group": "ticker_oos",
                    "fold_id": fid,
                    "segment": seg,
                    "metric_name": col,
                    "metric_value": r[col],
                    "notes": "",
                }
            )

    # Exit reason
    for _, r in exit_oos.iterrows():
        fid = int(r["fold_id"])
        seg = str(r["exit_reason"])
        for col in ("total_trades", "win_rate", "cumulative_return", "mean_return", "average_holding_days"):
            rows.append(
                {
                    "analysis_group": "exit_reason_oos",
                    "fold_id": fid,
                    "segment": seg,
                    "metric_name": col,
                    "metric_value": r[col],
                    "notes": "",
                }
            )

    # Holding bucket
    for _, r in holding_oos.iterrows():
        fid = int(r["fold_id"])
        seg = str(r["holding_bucket"])
        for col in ("total_trades", "win_rate", "cumulative_return", "mean_return"):
            rows.append(
                {
                    "analysis_group": "holding_bucket_oos",
                    "fold_id": fid,
                    "segment": seg,
                    "metric_name": col,
                    "metric_value": r[col],
                    "notes": "",
                }
            )

    # Winner/loser shift
    for _, r in wl_shift.iterrows():
        fid = int(r["fold_id"])
        for col in (
            "winners_count",
            "losers_count",
            "mean_winner_return",
            "mean_loser_return",
            "avg_winner_holding_days",
            "avg_loser_holding_days",
        ):
            rows.append(
                {
                    "analysis_group": "winner_loser_oos",
                    "fold_id": fid,
                    "segment": f"fold_{fid}",
                    "metric_name": col,
                    "metric_value": r[col],
                    "notes": "",
                }
            )

    # Benchmark context
    for _, r in bench_ctx.iterrows():
        fid = int(r["fold_id"])
        rows.append(
            {
                "analysis_group": "benchmark_context",
                "fold_id": fid,
                "segment": f"fold_{fid}",
                "metric_name": "test_spy_return",
                "metric_value": r.get("test_spy_return"),
                "notes": r.get("spy_regime", ""),
            }
        )

    return pd.DataFrame(rows)


def _verdict_logic(summary_df: pd.DataFrame, fold_deg: pd.DataFrame, param_instab: pd.DataFrame, ticker_oos: pd.DataFrame) -> str:
    """Heuristik final değerlendirme metni."""
    if summary_df.empty:
        return "Walk-forward sonuçları bulunamadı; failure analizi yapılamıyor."
    parts: List[str] = []

    # Geniş tabanlı mı, yoğunlaşmış mı?
    if "transfer_gap_excess" in fold_deg.columns:
        neg_gaps = (fold_deg["transfer_gap_excess"] < 0).mean()
        if neg_gaps >= 0.5:
            parts.append("**Train->test bozulması yaygın.** Çoğu fold'da excess_vs_spy eğitimden teste düşmüş.")

    if not ticker_oos.empty:
        # En kötü ticker'ların payı
        by_fold = ticker_oos.groupby("fold_id")
        concentrated = False
        for _, grp in by_fold:
            worst = grp.sort_values("cumulative_return").head(3)
            total = grp["cumulative_return"].sum()
            worst_sum = worst["cumulative_return"].sum()
            if total < 0 and abs(worst_sum) / (abs(total) + 1e-12) > 0.7:
                concentrated = True
        if concentrated:
            parts.append("**Kayıplar birkaç ticker etrafında yoğunlaşıyor.** OOS zayıflığı geniş tabanlı değil, bazı isimlerde toplanmış görünüyor.")
        else:
            parts.append("**Kayıplar görece yaygın.** OOS zayıflığı birçok ticker'a yayılmış; sistematik zayıflık olasılığı yüksek.")

    # Parametre istikrarsızlığı
    if not param_instab.empty and "selection_margin" in param_instab.columns:
        if (param_instab["selection_margin"].abs() < 0.02).mean() > 0.5:
            parts.append("**Parametre seçimi gürültülü.** Eğitim pencerelerinde en iyi ve ikinci en iyi konfigürasyonlar arasında küçük farklar var; seçim sinyali zayıf olabilir.")

    # Genel OOS seviyesi
    if "test_excess_vs_spy" in summary_df.columns:
        mean_oos_excess = float(summary_df["test_excess_vs_spy"].mean())
        if mean_oos_excess < -0.05:
            parts.append("**OOS getiriler benchmark'ın gerisinde.** Walk-forward pencerelerinde strateji ortalamada SPY'dan zayıf kalmış.")

    if not parts:
        parts.append("Failure analizi karışık sinyaller veriyor; bazı fold'lar ve segmentler zayıf, bazıları daha nötr. Strateji tamamen reddedilmeden önce yapısal filtreler ve rejim duyarlılığı araştırılmalı.")
    return " ".join(parts)


def generate_report(
    summary_df: pd.DataFrame,
    fold_deg: pd.DataFrame,
    param_instab: pd.DataFrame,
    ticker_oos: pd.DataFrame,
    exit_oos: pd.DataFrame,
    holding_oos: pd.DataFrame,
    wl_shift: pd.DataFrame,
    bench_ctx: pd.DataFrame,
    output_path: Path,
    ticker_file: str,
    period: str,
) -> None:
    """Markdown failure analizi raporu üretir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _v(v: Any, pct: bool = False) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        if pct:
            return f"{float(v):.2%}"
        return f"{float(v):.4f}"

    lines: List[str] = [
        "# Walk-Forward Failure Analysis Raporu",
        "",
        "## 1. Walk-forward bağlamı",
        "",
        f"- **Evren:** {ticker_file}",
        f"- **Periyot:** {period}",
    ]
    if not summary_df.empty:
        lines.append(f"- **Fold sayısı:** {int(summary_df['fold_id'].nunique())}")
        if "selected_config_label" in summary_df.columns:
            cfgs = ", ".join(sorted(summary_df["selected_config_label"].unique()))
            lines.append(f"- **Seçilen konfigler:** {cfgs}")
    lines.append("")

    lines.append("## 2. Fold bozulma özeti (train → test)")
    lines.append("")
    if not fold_deg.empty:
        cols = [
            "fold_id",
            "selected_config_label",
            "train_excess_vs_spy",
            "test_excess_vs_spy",
            "transfer_gap_excess",
            "train_dd_adjusted_score",
            "test_dd_adjusted_score",
            "transfer_gap_dd_adjusted",
        ]
        cols = [c for c in cols if c in fold_deg.columns]
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines.append(header)
        lines.append(sep)
        for _, r in fold_deg.iterrows():
            vals = []
            for c in cols:
                if "excess" in c or "score" in c:
                    vals.append(_v(r[c]))
                else:
                    vals.append(str(r[c]))
            lines.append("| " + " | ".join(vals) + " |")
    else:
        lines.append("*Veri yok.*")
    lines.append("")

    lines.append("## 3. Parametre istikrarsızlığı notları")
    lines.append("")
    if not param_instab.empty:
        for _, r in param_instab.iterrows():
            lines.append(
                f"- **Fold {int(r['fold_id'])}**: best bl={int(r['best_breakout_lookback'])}, vm={float(r['best_volume_spike_multiplier'])}, "
                f"margin={_v(r.get('selection_margin'))}"
            )
    else:
        lines.append("- Train-grid sonuçları bulunamadı.")
    lines.append("")

    lines.append("## 4. OOS ticker bozulma ayrıştırması")
    lines.append("")
    if not ticker_oos.empty:
        for fid, grp in ticker_oos.groupby("fold_id"):
            lines.append(f"### Fold {int(fid)}")
            lines.append("")
            worst = grp.sort_values("cumulative_return").head(3)
            best = grp.sort_values("cumulative_return", ascending=False).head(3)
            lines.append("**En kötü ticker'lar (cumulative_return):**")
            for _, r in worst.iterrows():
                lines.append(
                    f"- {r['ticker']}: cum={_v(r['cumulative_return'])}, trades={int(r['total_trades'])}, win_rate={_v(r['win_rate'], pct=True)}"
                )
            lines.append("")
            lines.append("**En iyi ticker'lar (cumulative_return):**")
            for _, r in best.iterrows():
                lines.append(
                    f"- {r['ticker']}: cum={_v(r['cumulative_return'])}, trades={int(r['total_trades'])}, win_rate={_v(r['win_rate'], pct=True)}"
                )
            lines.append("")
    else:
        lines.append("- OOS ticker bazlı trade verisi bulunamadı.")
    lines.append("")

    lines.append("## 5. OOS exit reason ayrıştırması")
    lines.append("")
    if not exit_oos.empty:
        for fid, grp in exit_oos.groupby("fold_id"):
            lines.append(f"### Fold {int(fid)}")
            lines.append("")
            for _, r in grp.iterrows():
                lines.append(
                    f"- {r['exit_reason']}: trades={int(r['total_trades'])}, win_rate={_v(r['win_rate'], pct=True)}, "
                    f"cum={_v(r['cumulative_return'])}, mean={_v(r['mean_return'])}"
                )
            lines.append("")
    else:
        lines.append("- OOS exit_reason verisi bulunamadı.")
    lines.append("")

    lines.append("## 6. OOS holding pattern ayrıştırması")
    lines.append("")
    if not holding_oos.empty:
        for fid, grp in holding_oos.groupby("fold_id"):
            lines.append(f"### Fold {int(fid)}")
            lines.append("")
            for _, r in grp.sort_values("holding_bucket").iterrows():
                lines.append(
                    f"- Gün aralığı {r['holding_bucket']}: trades={int(r['total_trades'])}, win_rate={_v(r['win_rate'], pct=True)}, "
                    f"cum={_v(r['cumulative_return'])}"
                )
            lines.append("")
    else:
        lines.append("- OOS holding_days bazlı veri bulunamadı.")
    lines.append("")

    lines.append("## 7. Winner vs loser profil kayması")
    lines.append("")
    if not wl_shift.empty:
        for _, r in wl_shift.iterrows():
            fid = int(r["fold_id"])
            lines.append(
                f"- **Fold {fid}:** winners={int(r['winners_count'])}, losers={int(r['losers_count'])}, "
                f"mean_winner={_v(r['mean_winner_return'])}, mean_loser={_v(r['mean_loser_return'])}, "
                f"avg_winner_days={_v(r['avg_winner_holding_days'])}, avg_loser_days={_v(r['avg_loser_holding_days'])}"
            )
    else:
        lines.append("- Winner/loser ayrıştırması için veri yok.")
    lines.append("")

    lines.append("## 8. Benchmark rejim bağlamı")
    lines.append("")
    if not bench_ctx.empty:
        for _, r in bench_ctx.iterrows():
            lines.append(
                f"- Fold {int(r['fold_id'])}: test_spy_return={_v(r.get('test_spy_return'))}, regime={r.get('spy_regime', 'unknown')}"
            )
    else:
        lines.append("- Test dönemleri için SPY rejimi hesaplanamadı.")
    lines.append("")

    lines.append("## 9. Nihai failure verdict")
    lines.append("")
    lines.append(_verdict_logic(summary_df, fold_deg, param_instab, ticker_oos))
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Walk-forward failure analizi raporu yazıldı: %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Walk-forward failure analizi: OOS zayıflığının kaynağını katmanlara ayırır.",
    )
    parser.add_argument(
        "--walk-forward-summary",
        type=str,
        default="outputs/walk_forward_validation_summary.csv",
    )
    parser.add_argument(
        "--walk-forward-train-grid",
        type=str,
        default="outputs/walk_forward_validation_train_grid.csv",
    )
    parser.add_argument(
        "--walk-forward-oos-trades",
        type=str,
        default="outputs/walk_forward_validation_oos_trades.csv",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="outputs/walk_forward_failure_analysis.csv",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="outputs/reports/walk_forward_failure_analysis_report.md",
    )
    parser.add_argument(
        "--ticker-file",
        type=str,
        default="data/tickers_nasdaq100.txt",
    )
    parser.add_argument(
        "--period",
        type=str,
        default="5y",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    summary_path = Path(args.walk_forward_summary)
    train_grid_path = Path(args.walk_forward_train_grid)
    oos_trades_path = Path(args.walk_forward_oos_trades)

    summary_df, train_grid_df, oos_df = load_walk_forward_outputs(summary_path, train_grid_path, oos_trades_path)
    if summary_df.empty:
        logger.error("Walk-forward summary boş veya bulunamadı: %s", summary_path)
        return

    fold_deg = analyze_fold_degradation(summary_df)
    param_instab = analyze_parameter_instability(train_grid_df)
    ticker_oos = analyze_oos_ticker_contributions(oos_df)
    exit_oos = analyze_oos_exit_reasons(oos_df)
    holding_oos = analyze_oos_holding_buckets(oos_df)
    wl_shift = analyze_winner_loser_shift(oos_df)
    bench_ctx = analyze_benchmark_context(summary_df)

    diag_df = build_diagnostic_csv(summary_df, fold_deg, param_instab, ticker_oos, exit_oos, holding_oos, wl_shift, bench_ctx)
    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    diag_df.to_csv(out_csv, index=False)
    logger.info("Walk-forward failure analizi CSV yazıldı: %s", out_csv)

    generate_report(
        summary_df,
        fold_deg,
        param_instab,
        ticker_oos,
        exit_oos,
        holding_oos,
        wl_shift,
        bench_ctx,
        Path(args.output_report),
        ticker_file=args.ticker_file,
        period=args.period,
    )


if __name__ == "__main__":
    main()

