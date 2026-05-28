from __future__ import annotations

"""
Signal Frequency / Funnel Profile Diagnostic (v1).

Amaç:
- Son N işlem günü için, aynı pipeline mantığıyla:
  candidate_trades → yapısal filtre → kalite → portföy → risk → final
  hunisinde günlük kaç adet kaldığını ölçmek.

Not:
- Bu modül deterministik ve hafiftir; strateji mantığını fork etmez.
- Risk/drawdown aşaması tarihsel olarak stateful olabilir; v1'de varsayılan olarak "ALLOW" kabul edilir
  ve raporda bu aşamanın "tarihsel simülasyon değil" olduğu açıkça belirtilir.
"""

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .daily_signal_generator import (
    _assert_required_columns,
    compute_candidate_trades_for_signals,
    filter_valid_signals_for_date,
    rank_signals,
    resolve_effective_signal_date,
)
from .liquidity_filter import filter_data_by_liquidity
from .portfolio_backtest_runner import load_strategy_data
from .portfolio_construction_engine import (
    ALLOCATION_EQUAL_WEIGHT,
    ALLOCATION_SCORE_WEIGHTED,
    PortfolioConstructionConfig,
    construct_portfolio,
)
from .signal_quality_engine import evaluate_signal_quality
from .structural_filter_research import FilterConfig, _build_filter_columns, _fetch_benchmarks
from .utils import setup_logging

logger = logging.getLogger(__name__)


@dataclass
class SignalFrequencyConfig:
    ticker_file: str = "data/tickers_nasdaq100.txt"
    period: str = "1y"
    as_of_date: Optional[str] = None
    window_days: int = 20

    # Strategy params (paper ile uyumlu varsayılanlar)
    strategy_mode: str = "breakout_volume_momentum_exit"
    exit_mode: str = "n_day_low_exit"
    holding_days: int = 20
    stop_loss: float = 0.06
    breakout_lookback: int = 10
    exit_lookback: int = 20
    volume_spike_multiplier: float = 1.2
    ranking_mode: str = "combined_score"

    # Structural filters
    market_regime_filter: str = "neutral_and_bullish"
    # RS artık varsayılan olarak skorlayıcı; sert filtre devre dışı
    relative_strength_filter: str = "none"
    trend_quality_filter: str = "none"

    # Signal quality
    use_signal_quality_filter: bool = False
    min_quality_score: float = 0.5

    # Portfolio construction
    use_portfolio_construction: bool = False
    portfolio_construction_mode: str = "equal_weight"  # equal_weight | score_weighted
    max_positions: int = 5
    max_per_sector: int = 2

    # Output
    output_dir: str = "outputs/diagnostics"


def _last_n_dates(dates: pd.Index, end: pd.Timestamp, n: int) -> List[pd.Timestamp]:
    ds = pd.to_datetime(pd.Index(dates)).sort_values().unique()
    ds = ds[ds <= end]
    if len(ds) == 0:
        return []
    n = max(1, int(n))
    return [pd.Timestamp(x) for x in ds[-n:]]


def _allocation_mode(mode: str) -> str:
    m = (mode or "").strip().lower()
    if m == ALLOCATION_SCORE_WEIGHTED:
        return ALLOCATION_SCORE_WEIGHTED
    return ALLOCATION_EQUAL_WEIGHT


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:  # noqa: BLE001
        return default


def compute_signal_frequency_profile(cfg: SignalFrequencyConfig) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Son N işlem günü için gün gün huni sayımlarını döndürür.
    """
    # 1) Veri yükle + likidite + indikatör kolon doğrulama
    data = load_strategy_data(
        cfg.ticker_file,
        period=cfg.period,
        strategy_mode=cfg.strategy_mode,
        breakout_lookback=cfg.breakout_lookback,
        volume_spike_multiplier=cfg.volume_spike_multiplier,
    )
    if not data:
        raise RuntimeError("Signal frequency diag: veri yüklenemedi (store boş olabilir).")
    data = filter_data_by_liquidity(data)
    if not data:
        raise RuntimeError("Signal frequency diag: likidite filtresi sonrası evren boş.")
    _assert_required_columns(data)

    # 2) Yapısal filtre kolonları (benchmarks + rs + sma200 vb.)
    spy_df, qqq_df = _fetch_benchmarks(cfg.period)
    data_with_filters = _build_filter_columns(data, spy_df, qqq_df)

    # 3) Efektif tarih ve pencere tarihleri
    effective_date = resolve_effective_signal_date(data_with_filters, cfg.as_of_date)
    any_df = next(iter(data_with_filters.values()))
    window_dates = _last_n_dates(any_df.index, effective_date, cfg.window_days)
    if not window_dates:
        raise RuntimeError("Signal frequency diag: tarih penceresi bulunamadı.")

    # 4) Candidate trades (tüm tarih) — tek kez üret, sonra gün bazında say
    trades = compute_candidate_trades_for_signals(
        data_by_ticker=data_with_filters,
        strategy_mode=cfg.strategy_mode,
        holding_days=cfg.holding_days,
        stop_loss=cfg.stop_loss,
        volume_spike_multiplier=cfg.volume_spike_multiplier,
        exit_mode=cfg.exit_mode,
        exit_lookback=cfg.exit_lookback,
        ranking_mode=cfg.ranking_mode,
    )

    # 5) Gün gün huni
    filter_cfg = FilterConfig(
        market_regime=cfg.market_regime_filter,
        relative_strength=cfg.relative_strength_filter,
        trend_quality=cfg.trend_quality_filter,
    )
    alloc_cfg = PortfolioConstructionConfig(
        use_portfolio_construction=cfg.use_portfolio_construction,
        max_positions=int(cfg.max_positions),
        available_capital=1.0,
        allocation_mode=_allocation_mode(cfg.portfolio_construction_mode),
        max_per_sector=int(cfg.max_per_sector),
        min_quality_score=float(cfg.min_quality_score) if cfg.use_signal_quality_filter else 0.0,
    )

    rows: List[Dict[str, Any]] = []
    for d in window_dates:
        # candidate trades on date
        cand_on_date = [t for t in trades if getattr(t, "entry_date", None) == d]
        cand_n = len(cand_on_date)

        raw_signals = filter_valid_signals_for_date(
            data_with_filters=data_with_filters,
            trades=trades,
            cfg=filter_cfg,
            signal_date=d,
            ranking_mode=cfg.ranking_mode,
            volume_spike_multiplier=cfg.volume_spike_multiplier,
        )
        raw_n = len(raw_signals)
        ranked = rank_signals(raw_signals)
        ranked_n = len(ranked)

        # Kalite filtresi
        ranked_df = pd.DataFrame(ranked)
        if not ranked_df.empty:
            accepted_df, rejected_df, q_stats = evaluate_signal_quality(
                ranked_df,
                use_filter=cfg.use_signal_quality_filter,
                min_quality_score=cfg.min_quality_score,
            )
        else:
            accepted_df = ranked_df
            rejected_df = ranked_df
            q_stats = {"total_signals": 0, "accepted_signals": 0, "rejected_signals": 0}
        quality_after_n = len(accepted_df)

        # Portföy inşası
        if accepted_df.empty:
            constructed_df = accepted_df
            selected_n = 0
            dropped_capacity = 0
            dropped_div = 0
        else:
            constructed_df, p_stats = construct_portfolio(accepted_df, alloc_cfg)
            # Seçim aktif değilse: tümünü "selected" kabul ederek final kapasite etkisini ölçmeyelim
            if cfg.use_portfolio_construction:
                selected_df = constructed_df[constructed_df.get("selected_flag", False) == True]
                selected_n = len(selected_df)
                dropped_capacity = _safe_int(p_stats.get("dropped_by_capacity", 0))
                dropped_div = _safe_int(p_stats.get("dropped_by_diversification", 0))
            else:
                selected_n = len(constructed_df)
                dropped_capacity = 0
                dropped_div = 0

        # Risk kontrolleri (v1 diagnostic): tarihsel state simülasyonu yok → ALLOW varsayılır
        risk_allowed_n = selected_n
        risk_blocked_n = 0
        final_n = risk_allowed_n

        rows.append(
            {
                "date": d.strftime("%Y-%m-%d"),
                "candidate_trades_on_date": cand_n,
                "raw_signals_after_structural_filters": raw_n,
                "ranked_signals": ranked_n,
                "after_quality_filter": quality_after_n,
                "quality_rejected": len(rejected_df) if ranked_n > 0 else 0,
                "after_portfolio_construction": selected_n,
                "portfolio_rejected_capacity": dropped_capacity,
                "portfolio_rejected_diversification": dropped_div,
                "after_risk_controls": risk_allowed_n,
                "risk_blocked": risk_blocked_n,
                "final_signals_today": final_n,
                "quality_filter_active": bool(cfg.use_signal_quality_filter),
                "portfolio_construction_active": bool(cfg.use_portfolio_construction),
                "risk_controls_active": False,
                "notes": "risk_v1_tarihsel_simulasyon_yok_allow_varsayildi",
            }
        )

    df = pd.DataFrame(rows)

    # 6) Summary istatistikler
    total_days = int(len(df))
    days_cand = int((df["candidate_trades_on_date"] > 0).sum())
    days_raw = int((df["raw_signals_after_structural_filters"] > 0).sum())
    days_final = int((df["final_signals_today"] > 0).sum())
    summary = {
        "window_days_requested": int(cfg.window_days),
        "trading_days_analyzed": total_days,
        "effective_end_date": effective_date.strftime("%Y-%m-%d"),
        "days_with_candidate_trades": days_cand,
        "days_with_raw_signals": days_raw,
        "days_with_final_signals": days_final,
        "zero_candidate_days": int((df["candidate_trades_on_date"] == 0).sum()),
        "zero_final_signal_days": int((df["final_signals_today"] == 0).sum()),
        "avg_candidates_per_day": float(df["candidate_trades_on_date"].mean()) if total_days else 0.0,
        "avg_final_signals_per_day": float(df["final_signals_today"].mean()) if total_days else 0.0,
        "max_candidates_on_a_day": int(df["candidate_trades_on_date"].max()) if total_days else 0,
        "max_final_signals_on_a_day": int(df["final_signals_today"].max()) if total_days else 0,
        "config": asdict(cfg),
    }

    # Bottleneck: en sık sıfıra düşüren aşama (basit)
    # Öncelik: candidate=0 mı? candidate>0 iken raw=0 mı? raw>0 iken final=0 mı?
    candidate_zero = int((df["candidate_trades_on_date"] == 0).sum())
    raw_zero_given_candidate = int(((df["candidate_trades_on_date"] > 0) & (df["raw_signals_after_structural_filters"] == 0)).sum())
    final_zero_given_raw = int(((df["raw_signals_after_structural_filters"] > 0) & (df["final_signals_today"] == 0)).sum())
    summary["bottleneck_counts"] = {
        "candidate_zero_days": candidate_zero,
        "raw_zero_given_candidate_days": raw_zero_given_candidate,
        "final_zero_given_raw_days": final_zero_given_raw,
    }

    if raw_zero_given_candidate >= max(candidate_zero, final_zero_given_raw):
        summary["dominant_bottleneck_stage"] = "structural_filters_or_entry_conditions"
    elif candidate_zero >= max(raw_zero_given_candidate, final_zero_given_raw):
        summary["dominant_bottleneck_stage"] = "candidate_generation_on_date"
    else:
        summary["dominant_bottleneck_stage"] = "later_filters_quality_portfolio_or_risk"

    # Plain language classification (heuristic)
    final_ratio = (days_final / total_days) if total_days else 0.0
    if final_ratio >= 0.6:
        label = "healthy_selective"
    elif final_ratio >= 0.3:
        label = "moderately_selective"
    elif final_ratio >= 0.1:
        label = "overly_sparse"
    else:
        label = "nearly_inactive"
    summary["selectivity_classification"] = label

    return df, summary


def _write_outputs(df: pd.DataFrame, summary: Dict[str, Any], cfg: SignalFrequencyConfig) -> Dict[str, str]:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "signal_frequency_report.md"
    csv_path = out_dir / "signal_frequency_daily_breakdown.csv"
    json_path = out_dir / "signal_frequency_report.json"

    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines: List[str] = [
        "# Signal Frequency / Funnel Profile Report (v1)",
        "",
        "## 1. Özet",
        "",
        f"- **Trading days analyzed:** {summary.get('trading_days_analyzed')}",
        f"- **Window requested:** {summary.get('window_days_requested')}",
        f"- **Effective end date:** {summary.get('effective_end_date')}",
        f"- **Days with candidate trades:** {summary.get('days_with_candidate_trades')}",
        f"- **Days with raw signals:** {summary.get('days_with_raw_signals')}",
        f"- **Days with final signals:** {summary.get('days_with_final_signals')}",
        f"- **Zero-candidate days:** {summary.get('zero_candidate_days')}",
        f"- **Zero-final-signal days:** {summary.get('zero_final_signal_days')}",
        f"- **Avg candidates/day:** {summary.get('avg_candidates_per_day'):.2f}",
        f"- **Avg final/day:** {summary.get('avg_final_signals_per_day'):.2f}",
        f"- **Max candidates/day:** {summary.get('max_candidates_on_a_day')}",
        f"- **Max final/day:** {summary.get('max_final_signals_on_a_day')}",
        "",
        f"- **Dominant bottleneck stage:** {summary.get('dominant_bottleneck_stage')}",
        f"- **Selectivity classification:** {summary.get('selectivity_classification')}",
        "",
        "## 2. Konfigürasyon (aktif aşamalar)",
        "",
        f"- quality_filter_active: {bool(cfg.use_signal_quality_filter)} (min_quality_score={cfg.min_quality_score})",
        f"- portfolio_construction_active: {bool(cfg.use_portfolio_construction)} (mode={cfg.portfolio_construction_mode}, max_positions={cfg.max_positions})",
        "- risk_controls_active: False (v1: tarihsel state simülasyonu yok; ALLOW varsayıldı)",
        "",
        "## 3. Günlük kırılım (son N gün)",
        "",
        f"- CSV: `{csv_path}`",
        "",
        "Özet tablo (son 10 gün):",
        "",
        "| date | cand | raw | final |",
        "|---|---:|---:|---:|",
    ]

    tail = df.tail(10)
    for _, r in tail.iterrows():
        lines.append(
            f"| {r['date']} | {int(r['candidate_trades_on_date'])} | {int(r['raw_signals_after_structural_filters'])} | {int(r['final_signals_today'])} |"
        )

    lines.extend(
        [
            "",
            "## 4. Yorumlama",
            "",
            "- Eğer `candidate_trades_on_date` sık sık 0 ise: strateji koşulları (breakout/volume) o günlerde tetiklenmiyor demektir.",
            "- Eğer `candidate_trades_on_date > 0` iken `raw_signals_after_structural_filters` sık 0 ise: yapısal filtreler (rejim/RS/trend) aşırı dar olabilir.",
            "- Eğer `raw > 0` iken `final = 0` oluyorsa: kalite/portföy/risk aşamaları fazla kısıtlıyor olabilir (bu raporda risk aşaması tarihsel simüle edilmez).",
            "",
        ]
    )

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"md": str(md_path), "csv": str(csv_path), "json": str(json_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Signal frequency diagnostic (v1).")
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="1y")
    parser.add_argument("--as-of-date", type=str, default=None)
    parser.add_argument("--window-days", type=int, default=20)

    # Strateji parametreleri (kalibrasyon için override imkanı)
    parser.add_argument("--breakout-lookback", type=int, default=10)
    parser.add_argument("--volume-spike-multiplier", type=float, default=1.3)

    parser.add_argument("--market-regime-filter", type=str, default="neutral_and_bullish")
    parser.add_argument("--relative-strength-filter", type=str, default="rs_6m_positive")
    parser.add_argument("--trend-quality-filter", type=str, default="none")

    parser.add_argument("--use-signal-quality-filter", action="store_true")
    parser.add_argument("--min-quality-score", type=float, default=0.5)

    parser.add_argument("--use-portfolio-construction", action="store_true")
    parser.add_argument("--portfolio-construction-mode", type=str, default="equal_weight")
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default="outputs/diagnostics")
    args = parser.parse_args()

    setup_logging()

    cfg = SignalFrequencyConfig(
        ticker_file=args.ticker_file,
        period=args.period,
        as_of_date=args.as_of_date,
        window_days=int(args.window_days),
        breakout_lookback=int(args.breakout_lookback),
        volume_spike_multiplier=float(args.volume_spike_multiplier),
        market_regime_filter=args.market_regime_filter,
        relative_strength_filter=args.relative_strength_filter,
        trend_quality_filter=args.trend_quality_filter,
        use_signal_quality_filter=bool(args.use_signal_quality_filter),
        min_quality_score=float(args.min_quality_score),
        use_portfolio_construction=bool(args.use_portfolio_construction),
        portfolio_construction_mode=args.portfolio_construction_mode,
        max_positions=int(args.max_positions),
        output_dir=args.output_dir,
    )

    df, summary = compute_signal_frequency_profile(cfg)
    paths = _write_outputs(df, summary, cfg)

    logger.info("Signal frequency raporu yazıldı: %s", paths["md"])
    logger.info("CSV breakdown: %s", paths["csv"])
    print(f"Selectivity classification: {summary.get('selectivity_classification')}")


if __name__ == "__main__":
    main()

