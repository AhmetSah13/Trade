from __future__ import annotations

"""
Multi-day Fast Signal Scan (v1).

Amaç:
- Replay / paper pipeline çalıştırmadan, bir tarih aralığı boyunca her işlem günü için:
  - ham/yapısal filtre sonrası sinyal üret
  - sinyalleri sırala
  - min_recent_return entry filtresini farklı eşiklerde uygula
  - günlük kırılım + eşik bazında agregasyon metrikleri üret

Kısıtlar:
- Trade simülasyonu yok
- Portföy / equity yok
- Exit yok
- Sadece sinyal seviyesi analiz
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .daily_signal_generator import (
    _assert_required_columns,
    compute_candidate_trades_for_signals,
    resolve_effective_signal_date,
)
from .liquidity_filter import filter_data_by_liquidity
from .portfolio_backtest_runner import load_strategy_data
from .scoring import compute_ranking_score
from .structural_filter_research import FilterConfig, _build_entry_mask_for_config, _build_filter_columns, _fetch_benchmarks
from .experiment_metadata import write_run_metadata
from .utils import setup_logging


@dataclass
class MultiDayScanConfig:
    ticker_file: str = "data/tickers_nasdaq100.txt"
    period: str = "6mo"
    start_date: Optional[str] = None
    end_date: Optional[str] = None

    # Sinyal üretimini etkileyen entry parametreleri
    strategy_mode: str = "breakout_volume_momentum_exit"
    exit_mode: str = "n_day_low_exit"
    holding_days: int = 20
    stop_loss: float = 0.06
    breakout_lookback: int = 5
    volume_spike_multiplier: float = 1.2
    exit_lookback: int = 20
    ranking_mode: str = "combined_score"

    # Yapısal filtreler
    market_regime_filter: str = "neutral_and_bullish"
    relative_strength_filter: str = "none"
    trend_quality_filter: str = "none"

    # Entry filter sweep
    min_recent_return_values: Tuple[float, ...] = (0.0, 0.01, 0.02, 0.03, 0.05)
    recent_return_lookback: int = 20

    # Output
    output_dir: str = "outputs/diagnostics/multi_day_fast_signal_scan"


DEFAULT_GRID_BREAKOUT_LOOKBACK: Tuple[int, ...] = (5, 10, 15)
DEFAULT_GRID_VOLUME_MULT: Tuple[float, ...] = (1.0, 1.2)
DEFAULT_FIXED_MIN_RECENT_RETURN: float = 0.01


def _recent_return_ok(
    df: pd.DataFrame,
    effective_date: pd.Timestamp,
    lookback: int,
    threshold: float,
) -> bool:
    if df is None or df.empty or effective_date not in df.index:
        return False
    try:
        idx = df.index.get_loc(effective_date)
        if isinstance(idx, slice):
            idx = idx.start
        if idx is None or idx < int(lookback):
            return False
        c0 = float(df.iloc[int(idx) - int(lookback)]["Close"])
        c1 = float(df.iloc[int(idx)]["Close"])
        if c0 <= 0:
            return False
        r = (c1 / c0) - 1.0
        return bool(r >= float(threshold))
    except Exception:  # noqa: BLE001
        return False


def _apply_min_recent_return_filter(
    ranked_signals: List[Dict[str, Any]],
    data_by_ticker: Dict[str, pd.DataFrame],
    signal_date: pd.Timestamp,
    lookback: int,
    threshold: float,
) -> int:
    """Sadece count döndür: threshold'u geçen ticker sayısı."""
    kept = 0
    for s in ranked_signals:
        t = s.get("ticker")
        if not t:
            continue
        df = data_by_ticker.get(str(t))
        if _recent_return_ok(df, signal_date, lookback=lookback, threshold=threshold):
            kept += 1
    return kept


def _list_trading_days_in_range(
    any_index: pd.DatetimeIndex,
    start_date: Optional[str],
    end_date: Optional[str],
) -> List[pd.Timestamp]:
    dates = pd.to_datetime(pd.Index(any_index)).sort_values().unique()
    if end_date is not None:
        end_ts = pd.Timestamp(end_date)
        dates = dates[dates <= end_ts]
    if start_date is not None:
        start_ts = pd.Timestamp(start_date)
        dates = dates[dates >= start_ts]
    return [pd.Timestamp(d) for d in dates]


def _build_ranked_signals_for_day(
    trades_by_date: Dict[pd.Timestamp, List[Any]],
    entry_masks: Dict[str, pd.Series],
    data_with_filters: Dict[str, pd.DataFrame],
    cfg: FilterConfig,
    d: pd.Timestamp,
    ranking_mode: str,
) -> List[Dict[str, Any]]:
    """
    daily_signal_generator.filter_valid_signals_for_date ile aynı mantık,
    ama entry_masks ve trades_by_date önbellekli olduğu için çok daha hızlıdır.
    """
    signals: List[Dict[str, Any]] = []
    day_trades = trades_by_date.get(d, [])
    if not day_trades:
        return []

    for t in day_trades:
        df = data_with_filters.get(t.ticker)
        if df is None or d not in df.index:
            continue
        mask = entry_masks.get(t.ticker)
        if mask is None or not bool(mask.get(d, False)):
            continue
        row = df.loc[d]
        breakout_strength = row.get("breakout_strength")
        volume_ratio = row.get("volume_ratio")
        trend_strength = row.get("trend_strength")
        rs_score = row.get("rs_score", 0.5)

        ranking_score = compute_ranking_score(
            ranking_mode,
            breakout_strength,
            volume_ratio,
            trend_strength,
            t.score_at_entry,
        )

        signals.append(
            {
                "signal_date": d,
                "ticker": t.ticker,
                "ranking_score": ranking_score,
                "breakout_strength": breakout_strength,
                "volume_ratio": volume_ratio,
                "trend_strength": trend_strength,
                "rs_score": rs_score,
                "market_regime_pass": bool(row.get(cfg.market_regime, True)) if cfg.market_regime != "none" else True,
                "relative_strength_pass": bool(row.get(cfg.relative_strength, True))
                if cfg.relative_strength != "none"
                else True,
                "trend_quality_pass": True,
            }
        )

    # rank_signals ile aynı sıralama (ranking_score + rs_score kombinasyonu) için
    # daily_signal_generator.rank_signals çağırmak yerine burada deterministik sıralıyoruz.
    # rank_signals ayrıca suggested_priority_rank atıyor; burada count için gerek yok ama tutarlılık için ekleyelim.
    from .daily_signal_generator import rank_signals  # lokal import: döngüsel import riskini azalt

    return rank_signals(signals)


def run_multi_day_fast_signal_scan(cfg: MultiDayScanConfig) -> Dict[str, Any]:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Veri yükle + likidite + indikatör şeması
    data = load_strategy_data(
        cfg.ticker_file,
        period=cfg.period,
        strategy_mode=cfg.strategy_mode,
        breakout_lookback=cfg.breakout_lookback,
        volume_spike_multiplier=cfg.volume_spike_multiplier,
    )
    if not data:
        raise RuntimeError("Multi-day fast scan: veri yüklenemedi (store boş olabilir).")
    data = filter_data_by_liquidity(data)
    if not data:
        raise RuntimeError("Multi-day fast scan: likidite filtresi sonrası evren boş.")
    _assert_required_columns(data)

    # 2) Yapısal kolonlar
    spy_df, qqq_df = _fetch_benchmarks(cfg.period)
    data_with_filters = _build_filter_columns(data, spy_df, qqq_df)

    # 3) Tarih aralığı → işlem günleri listesi
    any_df = next(iter(data_with_filters.values()))
    if not isinstance(any_df.index, pd.DatetimeIndex):
        raise RuntimeError("Multi-day fast scan: tarih indeksi bekleniyordu.")
    effective_end = resolve_effective_signal_date(data_with_filters, cfg.end_date)
    days = _list_trading_days_in_range(any_df.index, cfg.start_date, effective_end.strftime("%Y-%m-%d"))
    if not days:
        raise RuntimeError("Multi-day fast scan: tarih aralığında işlem günü bulunamadı.")

    # 4) Candidate trades (tek kez) + date indeksleme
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
    trades_by_date: Dict[pd.Timestamp, List[Any]] = {}
    for t in trades:
        d = pd.Timestamp(getattr(t, "entry_date", None))
        trades_by_date.setdefault(d, []).append(t)

    # 5) Yapısal filtre maskeleri (tek kez)
    filter_cfg = FilterConfig(
        market_regime=cfg.market_regime_filter,
        relative_strength=cfg.relative_strength_filter,
        trend_quality=cfg.trend_quality_filter,
    )
    entry_masks: Dict[str, pd.Series] = {}
    for ticker, df in data_with_filters.items():
        entry_masks[ticker] = _build_entry_mask_for_config(df, filter_cfg)

    # 6) Günlük kırılım
    thresholds = list(cfg.min_recent_return_values)
    daily_rows: List[Dict[str, Any]] = []
    total_before = 0
    total_after_by_thr = {thr: 0 for thr in thresholds}
    days_with_signals_by_thr = {thr: 0 for thr in thresholds}

    for d in days:
        ranked = _build_ranked_signals_for_day(
            trades_by_date=trades_by_date,
            entry_masks=entry_masks,
            data_with_filters=data_with_filters,
            cfg=filter_cfg,
            d=d,
            ranking_mode=cfg.ranking_mode,
        )
        before_n = len(ranked)
        total_before += before_n

        row: Dict[str, Any] = {"date": d.strftime("%Y-%m-%d"), "signals_before": before_n}
        for thr in thresholds:
            if float(thr) <= 0.0:
                after_n = before_n
            else:
                after_n = _apply_min_recent_return_filter(
                    ranked_signals=ranked,
                    data_by_ticker=data_with_filters,
                    signal_date=d,
                    lookback=cfg.recent_return_lookback,
                    threshold=float(thr),
                )
            row[f"after_{float(thr):.2f}"] = int(after_n)
            total_after_by_thr[thr] += int(after_n)
            if after_n > 0:
                days_with_signals_by_thr[thr] += 1

        daily_rows.append(row)

    daily_df = pd.DataFrame(daily_rows)

    # 7) Agregasyon tablosu
    agg_rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        after_total = int(total_after_by_thr[thr])
        removed_total = int(total_before - after_total)
        days_with_signals = int(days_with_signals_by_thr[thr])
        avg_per_signal_day = float(after_total / days_with_signals) if days_with_signals > 0 else 0.0
        agg_rows.append(
            {
                "min_recent_return": float(thr),
                "total_signals_before": int(total_before),
                "total_signals_after": after_total,
                "total_removed": removed_total,
                "number_of_days_with_signals": days_with_signals,
                "average_signals_after_per_signal_day": round(avg_per_signal_day, 4),
            }
        )
    agg_df = pd.DataFrame(agg_rows).sort_values("min_recent_return")

    # 8) Çıktılar
    daily_path = out_dir / "daily_breakdown.csv"
    agg_path = out_dir / "aggregated_thresholds.csv"
    daily_df.to_csv(daily_path, index=False)
    agg_df.to_csv(agg_path, index=False)

    # Metadata
    meta: Dict[str, Any] = {
        "experiment_name": Path(cfg.output_dir).name,
        "experiment_type": "multi_day_fast_signal_scan",
        "strategy_mode": cfg.strategy_mode,
        "ticker_file": cfg.ticker_file,
        "period": cfg.period,
        "date_range": {
            "start": cfg.start_date,
            "end": cfg.end_date,
        },
        "parameter_overrides": {
            "breakout_lookback": cfg.breakout_lookback,
            "volume_spike_multiplier": cfg.volume_spike_multiplier,
            "min_recent_return_values": list(cfg.min_recent_return_values),
        },
        "market_regime_filter": cfg.market_regime_filter,
        "relative_strength_filter": cfg.relative_strength_filter,
        "trend_quality_filter": cfg.trend_quality_filter,
        "breakout_lookback": cfg.breakout_lookback,
        "volume_spike_multiplier": cfg.volume_spike_multiplier,
        "min_recent_return": None,
        "breakout_buffer": None,
        "use_sma50_trend_filter": None,
        "breakout_quality_filter": "close_gt_sma20",
        "ranking_mode": cfg.ranking_mode,
        "exit_mode": cfg.exit_mode,
        "holding_days": cfg.holding_days,
        "stop_loss": cfg.stop_loss,
        "max_positions": None,
        "use_portfolio_construction": False,
        "metadata_version": 1,
        "source_script": "multi_day_fast_signal_scan.py",
        "baseline_doc_ref": "docs/BASELINE_STRATEGY.md",
        "output_dir": str(out_dir),
        "changed_parameter": None,
        "changed_from": None,
        "changed_to": None,
        "notes": None,
    }
    write_run_metadata(out_dir, meta)

    return {
        "output_dir": str(out_dir),
        "daily_breakdown_csv": str(daily_path),
        "aggregated_csv": str(agg_path),
        "days_scanned": int(len(days)),
        "total_signals_before": int(total_before),
    }


def run_entry_frequency_grid_scan(
    ticker_file: str,
    period: str,
    start_date: str,
    end_date: str,
    breakout_lookbacks: Sequence[int] = DEFAULT_GRID_BREAKOUT_LOOKBACK,
    volume_spike_multipliers: Sequence[float] = DEFAULT_GRID_VOLUME_MULT,
    fixed_min_recent_return: float = DEFAULT_FIXED_MIN_RECENT_RETURN,
    output_dir: str = "outputs/diagnostics/multi_day_fast_signal_scan/grid_compare",
) -> pd.DataFrame:
    """
    Çok-günlü hızlı scan'i, farklı (breakout_lookback, volume_spike_multiplier) kombinasyonlarıyla çalıştırır.
    Sabit: min_recent_return = fixed_min_recent_return

    Çıktı:
    - grid_results.csv
    - grid_results.md
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for bl in breakout_lookbacks:
        for vm in volume_spike_multipliers:
            cfg = MultiDayScanConfig(
                ticker_file=ticker_file,
                period=period,
                start_date=start_date,
                end_date=end_date,
                breakout_lookback=int(bl),
                volume_spike_multiplier=float(vm),
                # Bu grid'de sadece 0.00 ve fixed threshold'u hesaplayalım (before/after kıyası için yeterli)
                min_recent_return_values=(0.0, float(fixed_min_recent_return)),
                output_dir=str(out_dir / f"b{int(bl)}_v{float(vm):.1f}"),
            )
            out = run_multi_day_fast_signal_scan(cfg)

            agg_df = pd.read_csv(out["aggregated_csv"])
            # thr=0.00 ve thr=fixed satırlarını çek
            fixed_row = agg_df[agg_df["min_recent_return"].astype(float) == float(fixed_min_recent_return)]
            base_row = agg_df[agg_df["min_recent_return"].astype(float) == 0.0]
            if fixed_row.empty:
                continue
            fr = fixed_row.iloc[0].to_dict()
            br = base_row.iloc[0].to_dict() if not base_row.empty else {}

            before_total = int(br.get("total_signals_after", fr.get("total_signals_before", 0)))
            after_total = int(fr.get("total_signals_after", 0))
            removed_total = int(before_total - after_total)
            removal_ratio = float(removed_total / before_total) if before_total > 0 else 0.0

            days_with_signals = int(fr.get("number_of_days_with_signals", 0))
            avg_after_per_signal_day = float(fr.get("average_signals_after_per_signal_day", 0.0))

            rows.append(
                {
                    "breakout_lookback": int(bl),
                    "volume_spike_multiplier": float(vm),
                    "min_recent_return": float(fixed_min_recent_return),
                    "total_signals_after": int(after_total),
                    "number_of_days_with_signals": int(days_with_signals),
                    "average_signals_after_per_signal_day": float(avg_after_per_signal_day),
                    "total_removed": int(removed_total),
                    "removal_ratio": round(removal_ratio, 4),
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["total_signals_after", "number_of_days_with_signals"], ascending=[False, False])

    csv_path = out_dir / "grid_results.csv"
    df.to_csv(csv_path, index=False)

    md_path = out_dir / "grid_results.md"
    lines: List[str] = []
    lines.append("# Entry Frekansı Grid Karşılaştırması (multi-day fast scan)")
    lines.append("")
    lines.append(f"- **ticker_file:** {ticker_file}")
    lines.append(f"- **period:** {period}")
    lines.append(f"- **tarih aralığı:** {start_date} → {end_date}")
    lines.append(f"- **min_recent_return (sabit):** {float(fixed_min_recent_return):.2f}")
    lines.append("")
    lines.append("## Karşılaştırma tablosu")
    lines.append("")
    lines.append(
        "| breakout_lookback | volume_mult | total_after | days_with_signals | avg_after_per_signal_day | removed | removal_ratio |"
    )
    lines.append(
        "| ---------------: | ---------: | ----------: | ----------------: | -----------------------: | ------: | ------------: |"
    )
    for _, r in df.iterrows():
        lines.append(
            f"| {int(r['breakout_lookback'])} | {float(r['volume_spike_multiplier']):.1f} | "
            f"{int(r['total_signals_after'])} | {int(r['number_of_days_with_signals'])} | "
            f"{float(r['average_signals_after_per_signal_day']):.4f} | {int(r['total_removed'])} | "
            f"{float(r['removal_ratio']):.4f} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    return df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-day fast signal scan (min_recent_return sweep).")
    p.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    p.add_argument("--period", type=str, default="6mo")
    p.add_argument("--start-date", type=str, required=True)
    p.add_argument("--end-date", type=str, required=True)
    p.add_argument("--breakout-lookback", type=int, default=5)
    p.add_argument("--volume-spike-multiplier", type=float, default=1.2)
    p.add_argument("--output-dir", type=str, default="outputs/diagnostics/multi_day_fast_signal_scan")
    p.add_argument(
        "--mode",
        type=str,
        default="single",
        choices=("single", "grid"),
        help="single: tek konfig + eşik sweep; grid: breakout_lookback x volume_mult karşılaştırması",
    )
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    if args.mode == "grid":
        df = run_entry_frequency_grid_scan(
            ticker_file=args.ticker_file,
            period=args.period,
            start_date=args.start_date,
            end_date=args.end_date,
            breakout_lookbacks=DEFAULT_GRID_BREAKOUT_LOOKBACK,
            volume_spike_multipliers=DEFAULT_GRID_VOLUME_MULT,
            fixed_min_recent_return=DEFAULT_FIXED_MIN_RECENT_RETURN,
            output_dir=str(Path(args.output_dir) / "grid_compare"),
        )
        print("Grid scan tamamlandı.")
        print(f"- rows: {len(df)}")
        print(f"- output_dir: {str(Path(args.output_dir) / 'grid_compare')}")
        return

    cfg = MultiDayScanConfig(
        ticker_file=args.ticker_file,
        period=args.period,
        start_date=args.start_date,
        end_date=args.end_date,
        breakout_lookback=int(args.breakout_lookback),
        volume_spike_multiplier=float(args.volume_spike_multiplier),
        output_dir=args.output_dir,
    )
    out = run_multi_day_fast_signal_scan(cfg)
    print("Multi-day fast signal scan tamamlandı.")
    print(f"- output_dir: {out['output_dir']}")
    print(f"- daily_breakdown_csv: {out['daily_breakdown_csv']}")
    print(f"- aggregated_csv: {out['aggregated_csv']}")
    print(f"- days_scanned: {out['days_scanned']}")
    print(f"- total_signals_before: {out['total_signals_before']}")


if __name__ == "__main__":
    main()

