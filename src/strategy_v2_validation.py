# -*- coding: utf-8 -*-
"""
Strategy v2 Validation Wrapper.

Kanonik strateji v2 için kompakt bir doğrulama paketi çalıştırır:
- Full-sample kanonik backtest
- Seçilmiş filtre konfigiyle filtered walk-forward (qqq_above_sma200 + rs_6m_positive)
- Özet CSV ve rapor üretimi
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from .canonical_strategy_runner import run_canonical_strategy
from .filtered_walk_forward_validation import run_filtered_walk_forward_validation
from .utils import setup_logging

logger = logging.getLogger(__name__)


def run_strategy_v2_validation(
    ticker_file: str | Path = "data/tickers_nasdaq100.txt",
    period: str = "5y",
    output_dir: str | Path = "outputs/experiments/canonical_strategy_v2",
    train_years: int = 2,
    test_years: int = 1,
    step_years: int = 1,
) -> tuple[Dict[str, Any], pd.DataFrame]:
    """
    v2 stratejisi için full-sample + filtered walk-forward doğrulama çalıştırır.

    Döndürür:
    - canonical_summary: full-sample metrikleri
    - wf_agg_df: filtered walk-forward aggregate DataFrame
    """
    canonical_summary = run_canonical_strategy(
        ticker_file=ticker_file,
        period=period,
        output_dir=output_dir,
    )

    # Filtered WF: sadece qqq_rs6m (canonical filtre kombinasyonu)
    wf_summary_df, wf_agg_df = run_filtered_walk_forward_validation(
        ticker_file=ticker_file,
        period=period,
        train_years=train_years,
        test_years=test_years,
        step_years=step_years,
        filter_names=["qqq_rs6m"],
    )

    # İsteğe bağlı olarak fold-level WF özetini de kaydetmek istersek çağıran taraf dosya yazar.
    return canonical_summary, wf_agg_df


def generate_validation_outputs(
    canonical_summary: Dict[str, Any],
    wf_agg_df: pd.DataFrame,
    summary_csv: Path,
    wf_summary_csv: Path,
    report_path: Path,
) -> None:
    """v2 validation için CSV ve Markdown rapor üretir."""
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Tek satırlık kombinasyon özeti
    if wf_agg_df is not None and not wf_agg_df.empty:
        wf_row = wf_agg_df.iloc[0].to_dict()
    else:
        wf_row = {}

    combined: Dict[str, Any] = {}
    # Full-sample metrikleri canonical_ prefix'iyle
    for k, v in canonical_summary.items():
        combined[f"canonical_{k}"] = v
    # WF aggregate metrikleri oos_ prefix'iyle
    for k, v in wf_row.items():
        combined[f"oos_{k}"] = v

    pd.DataFrame([combined]).to_csv(summary_csv, index=False)

    if wf_agg_df is not None and not wf_agg_df.empty:
        wf_agg_df.to_csv(wf_summary_csv, index=False)

    # Rapor
    def _v(val: Any, pct: bool = False) -> str:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return "—"
        if pct:
            return f"{float(val):.2%}"
        return f"{float(val):.4f}"

    lines: list[str] = [
        "# Strategy v2 Validation Raporu",
        "",
        "## 1. Strategy v2 bağlamı",
        "",
    ]
    lines.append(f"- **canonical_strategy_version:** {canonical_summary.get('canonical_strategy_version', 'v2')}")
    lines.append(f"- **Evren:** {canonical_summary.get('ticker_file')}")
    lines.append(f"- **Periyot:** {canonical_summary.get('period')}")
    lines.append(
        "- **Çekirdek strateji:** breakout_volume_momentum_exit + n_day_low_exit + "
        "breakout_lookback=10 + volume_spike_multiplier=1.5 + equal_weight + combined_score"
    )
    lines.append(
        "- **Yapısal filtreler:** market_regime=qqq_above_sma200, relative_strength=rs_6m_positive, trend_quality=none"
    )
    lines.append("")

    lines.append("## 2. Full-sample sonuçları (kanonik v2)")
    lines.append("")
    lines.append(
        f"- **total_trades:** {canonical_summary.get('total_trades', 0)}  "
        f"**win_rate:** {_v(canonical_summary.get('win_rate'), pct=True)}  "
        f"**cumulative_return:** {_v(canonical_summary.get('cumulative_return'))}"
    )
    lines.append(
        f"- **max_drawdown:** {_v(canonical_summary.get('max_drawdown'))}  "
        f"**spy_return:** {_v(canonical_summary.get('spy_return'))}  "
        f"**excess_vs_spy:** {_v(canonical_summary.get('excess_vs_spy'))}"
    )
    lines.append(
        f"- **dd_adjusted_score:** {_v(canonical_summary.get('dd_adjusted_score'))}  "
        f"**utilization_ratio:** {_v(canonical_summary.get('utilization_ratio'))}"
    )
    lines.append("")

    lines.append("## 3. Walk-forward OOS sonuçları (qqq_rs6m)")
    lines.append("")
    if wf_agg_df is None or wf_agg_df.empty:
        lines.append("*Walk-forward aggregate sonuçları yok.*")
    else:
        r = wf_agg_df.iloc[0]
        lines.append(f"- **Fold sayısı:** {int(r.get('number_of_folds', 0))}")
        lines.append(f"- **mean_test_excess_vs_spy:** {_v(r.get('mean_test_excess_vs_spy'))}")
        lines.append(f"- **median_test_excess_vs_spy:** {_v(r.get('median_test_excess_vs_spy'))}")
        lines.append(
            f"- **positive_oos_excess_ratio:** {_v(r.get('positive_oos_excess_ratio'), pct=True)}"
        )
        lines.append(f"- **mean_test_dd_adjusted_score:** {_v(r.get('mean_test_dd_adjusted_score'))}")
        lines.append(f"- **mean_test_cumulative_return:** {_v(r.get('mean_test_cumulative_return'))}")
        lines.append(f"- **worst_test_drawdown:** {_v(r.get('worst_test_drawdown'))}")
    lines.append("")

    lines.append("## 4. Yorum")
    lines.append("")
    lines.append(
        "- Bu bölüm, full-sample kanonik v2 performansını, aynı filtre setiyle yürütülen "
        "walk-forward OOS sonuçlarıyla birlikte gösterir."
    )
    lines.append(
        "- Eğer OOS excess_vs_spy ve dd_adjusted_score metrikleri full-sample ile uyumlu ve "
        "pozitif seyrediyorsa, v2 stratejisi bir sonraki proje fazına (daha derin stres testleri, "
        "farklı evrenler, belki paper/live simülasyon) aday kabul edilebilir."
    )
    lines.append("")

    lines.append("## 5. Verdict")
    lines.append("")
    lines.append(_verdict_logic(canonical_summary, wf_agg_df))
    lines.append("")

    with report_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Strategy v2 validation raporu yazıldı: %s", report_path)


def _verdict_logic(canon: Dict[str, Any], wf_agg_df: pd.DataFrame) -> str:
    """Heuristik v2 verdict."""
    if wf_agg_df is None or wf_agg_df.empty:
        return "Walk-forward aggregate sonuçları yok; v2 stratejisi hâlâ erken araştırma aşamasında, ek doğrulama gerekiyor."
    r = wf_agg_df.iloc[0]
    mean_ex = float(r.get("mean_test_excess_vs_spy", float("nan")))
    mean_dd = float(r.get("mean_test_dd_adjusted_score", float("nan")))
    pos_ratio = float(r.get("positive_oos_excess_ratio", float("nan")))

    parts: list[str] = []
    if not pd.isna(mean_ex) and not pd.isna(mean_dd):
        if mean_ex > 0 and mean_dd > 0 and pos_ratio >= 0.5:
            parts.append(
                "Canonical v2 şu anki test evreninde cesaret verici OOS sonuçlar üretiyor; "
                "bu yapı bir sonraki proje fazına taşınabilecek en güçlü araştırma adayı."
            )
        elif mean_ex > -0.02 and mean_dd > -0.05:
            parts.append(
                "Canonical v2'nin OOS sonuçları karışık ama tamamen zayıf değil; ek stres testleri "
                "ve farklı evren/dönem doğrulamaları yapılmadan paper/live aşamasına geçilmemeli."
            )
        else:
            parts.append(
                "Satın alma-satma filtresi ve yapısal filtrelere rağmen OOS metrikler zayıf; "
                "v2 stratejisi hâlâ araştırma aşamasında ve daha güçlü edge'ler keşfedilene kadar "
                "temkinli yaklaşılmalı."
            )
    else:
        parts.append(
            "OOS metrikleri eksik veya NaN; v2 için net bir verdict vermek mümkün değil, ek doğrulama "
            "gerekiyor."
        )
    return " ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kanonik strateji v2 için kompakt doğrulama paketi.",
    )
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/experiments/canonical_strategy_v2",
        help="Full-sample kanonik run için deney klasörü.",
    )
    parser.add_argument("--train-years", type=int, default=2)
    parser.add_argument("--test-years", type=int, default=1)
    parser.add_argument("--step-years", type=int, default=1)
    parser.add_argument(
        "--output-summary-csv",
        type=str,
        default="outputs/strategy_v2_validation_summary.csv",
    )
    parser.add_argument(
        "--output-wf-summary-csv",
        type=str,
        default="outputs/strategy_v2_walk_forward_summary.csv",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="outputs/reports/strategy_v2_validation_report.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    canonical_summary, wf_agg_df = run_strategy_v2_validation(
        ticker_file=args.ticker_file,
        period=args.period,
        output_dir=args.output_dir,
        train_years=args.train_years,
        test_years=args.test_years,
        step_years=args.step_years,
    )

    generate_validation_outputs(
        canonical_summary=canonical_summary,
        wf_agg_df=wf_agg_df,
        summary_csv=Path(args.output_summary_csv),
        wf_summary_csv=Path(args.output_wf_summary_csv),
        report_path=Path(args.output_report),
    )


if __name__ == "__main__":
    main()

