from __future__ import annotations

# -*- coding: utf-8 -*-
"""
Signal Decay Analysis — sinyal ömrü ve horizon profili.
Gerçek giriş sinyallerinin farklı forward horizon'lardaki performansını ölçer.
Exit kurallarını kullanmaz; sadece giriş barı kapanışına göre ileri kapanışları inceler.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import BACKTEST_SETTINGS, VALID_STRATEGY_MODES
from .backtest import Trade, _generate_trades_for_ticker
from .portfolio_simulation_runner import _load_and_enrich_data
from .utils import setup_logging

logger = logging.getLogger(__name__)


def _collect_trades_for_strategy(
    data_by_ticker: Dict[str, pd.DataFrame],
    strategy_mode: str,
) -> Dict[str, List[Trade]]:
    """Mevcut strateji mantığıyla tüm ticker'lar için trade listesini üretir."""
    holding_days = BACKTEST_SETTINGS.holding_days
    stop_loss = BACKTEST_SETTINGS.stop_loss
    commission = BACKTEST_SETTINGS.commission_per_trade
    slippage_pct = BACKTEST_SETTINGS.slippage_pct

    mode = (strategy_mode or BACKTEST_SETTINGS.strategy_mode).strip().lower()
    if mode not in VALID_STRATEGY_MODES:
        mode = BACKTEST_SETTINGS.strategy_mode

    by_ticker: Dict[str, List[Trade]] = {}
    for ticker, df in data_by_ticker.items():
        trades = _generate_trades_for_ticker(
            ticker=ticker,
            df=df,
            holding_days=holding_days,
            stop_loss=stop_loss,
            commission=commission,
            slippage_pct=slippage_pct,
            strategy_mode=mode,
        )
        if trades:
            by_ticker[ticker] = trades
    return by_ticker


def _forward_returns_for_ticker(
    df: pd.DataFrame,
    trades: List[Trade],
    horizons: List[int],
) -> Tuple[Dict[int, List[float]], Dict[int, List[float]]]:
    """
    Tek bir ticker için, her giriş sinyali ve horizon için forward return hesaplar.
    Ayrıca skor bucket analizi için score_at_entry değerlerini döndürür.
    """
    horizon_to_rets: Dict[int, List[float]] = {h: [] for h in horizons}
    entry_scores: List[float] = []

    if df.empty or "Close" not in df.columns:
        return horizon_to_rets, {}

    for t in trades:
        if t.entry_date not in df.index:
            # Yakın tarihe eşleştirebiliriz ama sinyal tam tutarlılık için atlanır.
            continue
        try:
            entry_idx = df.index.get_loc(t.entry_date)
        except KeyError:
            continue
        entry_price = float(df["Close"].iloc[entry_idx])
        if entry_price <= 0:
            continue

        entry_scores.append(float(t.score_at_entry))

        for h in horizons:
            f_idx = entry_idx + h
            if f_idx >= len(df):
                continue
            future_price = float(df["Close"].iloc[f_idx])
            if future_price <= 0:
                continue
            ret = (future_price / entry_price) - 1.0
            horizon_to_rets[h].append(ret)

    # Bucket analizi için skor geri döndürülür; horizon bazlı değil, giriş bazlıdır.
    bucket_scores = {i: entry_scores for i in horizons} if entry_scores else {}
    return horizon_to_rets, bucket_scores


def _compute_score_buckets(scores: List[float]) -> Tuple[float, float]:
    """score_at_entry listesi için low/med/high sınırlarını döndürür."""
    if not scores:
        return 0.0, 0.0
    arr = np.array(scores, dtype=float)
    q33 = float(np.percentile(arr, 33))
    q66 = float(np.percentile(arr, 66))
    return q33, q66


def _assign_bucket(score: float, q33: float, q66: float) -> str:
    if score <= q33:
        return "low"
    if score >= q66:
        return "high"
    return "medium"


def _aggregate_metrics(
    horizon_to_rets: Dict[int, List[float]],
) -> List[Dict[str, object]]:
    """Horizon -> getiriler listesinden metrik tablosu üretir."""
    rows: List[Dict[str, object]] = []
    for h, rets in sorted(horizon_to_rets.items()):
        arr = np.array(rets, dtype=float)
        n = int(len(arr))
        if n == 0:
            rows.append(
                {
                    "horizon_days": h,
                    "sample_count": 0,
                    "mean_forward_return": 0.0,
                    "median_forward_return": 0.0,
                    "std_forward_return": 0.0,
                    "win_rate": 0.0,
                    "p25_forward_return": 0.0,
                    "p75_forward_return": 0.0,
                    "sharpe_like": 0.0,
                    "downside_freq": 0.0,
                    "bucket_label": "",
                }
            )
            continue
        mean = float(arr.mean())
        median = float(np.median(arr))
        std = float(arr.std(ddof=0))
        win_rate = float(np.mean(arr > 0))
        p25 = float(np.percentile(arr, 25))
        p75 = float(np.percentile(arr, 75))
        downside = float(np.mean(arr < 0))
        sharpe_like = float(mean / std) if std > 0 else 0.0
        rows.append(
            {
                "horizon_days": h,
                "sample_count": n,
                "mean_forward_return": mean,
                "median_forward_return": median,
                "std_forward_return": std,
                "win_rate": win_rate,
                "p25_forward_return": p25,
                "p75_forward_return": p75,
                "sharpe_like": sharpe_like,
                "downside_freq": downside,
                "bucket_label": "",
            }
        )
    return rows


def _aggregate_bucket_metrics(
    trades_by_ticker: Dict[str, List[Trade]],
    data_by_ticker: Dict[str, pd.DataFrame],
    horizons: List[int],
) -> List[Dict[str, object]]:
    """
    score_at_entry'e göre low/medium/high bucket'larında horizon başına metrikler.
    Basit bir grouped view sağlar.
    """
    all_scores: List[float] = []
    for trades in trades_by_ticker.values():
        all_scores.extend(float(t.score_at_entry) for t in trades)
    if len(all_scores) < 10:
        return []

    q33, q66 = _compute_score_buckets(all_scores)

    bucket_to_horizon_rets: Dict[str, Dict[int, List[float]]] = {
        "low": {h: [] for h in horizons},
        "medium": {h: [] for h in horizons},
        "high": {h: [] for h in horizons},
    }

    for ticker, trades in trades_by_ticker.items():
        df = data_by_ticker.get(ticker)
        if df is None:
            continue
        for t in trades:
            if t.entry_date not in df.index:
                continue
            try:
                entry_idx = df.index.get_loc(t.entry_date)
            except KeyError:
                continue
            entry_price = float(df["Close"].iloc[entry_idx])
            if entry_price <= 0:
                continue
            score = float(t.score_at_entry)
            bucket = _assign_bucket(score, q33, q66)
            for h in horizons:
                f_idx = entry_idx + h
                if f_idx >= len(df):
                    continue
                future_price = float(df["Close"].iloc[f_idx])
                if future_price <= 0:
                    continue
                ret = (future_price / entry_price) - 1.0
                bucket_to_horizon_rets[bucket][h].append(ret)

    rows: List[Dict[str, object]] = []
    for bucket, hmap in bucket_to_horizon_rets.items():
        metrics = _aggregate_metrics(hmap)
        for m in metrics:
            m["bucket_label"] = bucket
            rows.append(m)
    return rows


def _compute_summary_row(
    detail_df: pd.DataFrame,
    strategy_mode: str,
    ticker_file: str | Path,
    period: str,
    holding_days: int,
) -> Dict[str, object]:
    """
    Tek koşu için (bucket_label boş olan satırlardan) özet satır üretir.
    """
    base = detail_df[detail_df["bucket_label"] == ""]
    if base.empty:
        return {}

    horizons = base["horizon_days"].values.astype(int)
    means = base["mean_forward_return"].values.astype(float)
    medians = base["median_forward_return"].values.astype(float)

    # peak mean / median
    peak_mean_idx = int(np.argmax(means))
    peak_mean_h = int(horizons[peak_mean_idx])
    peak_mean_val = float(means[peak_mean_idx])

    peak_med_idx = int(np.argmax(medians))
    peak_med_h = int(horizons[peak_med_idx])
    peak_med_val = float(medians[peak_med_idx])

    # half-life (mean'e göre)
    half_life = None
    if peak_mean_val > 0:
        target = peak_mean_val / 2.0
        later = list(range(peak_mean_idx + 1, len(horizons)))
        for j in later:
            if means[j] <= target:
                half_life = int(horizons[j])
                break

    # current holding horizon
    diffs = np.abs(horizons - holding_days)
    idx_current = int(np.argmin(diffs))
    current_h = int(horizons[idx_current])
    current_mean = float(means[idx_current])
    current_median = float(medians[idx_current])

    diff_mean = current_mean - peak_mean_val
    diff_median = current_median - peak_med_val

    # decay shape label (basit kurallar)
    label = "noisy_flat"
    if len(horizons) >= 3:
        first_h = horizons[0]
        last_h = horizons[-1]
        first_mean = means[0]
        last_mean = means[-1]
        thr_small = 0.005
        if peak_mean_idx == 0 and peak_mean_val > thr_small and last_mean < peak_mean_val * 0.5:
            label = "front_loaded"
        elif np.all(means > 0) and (means.max() - means.min()) < thr_small:
            label = "persistent"
        elif last_mean < -thr_small and last_mean < -0.5 * abs(peak_mean_val):
            label = "reversal_prone"
        elif peak_mean_idx > 0 and last_mean < peak_mean_val and last_mean > 0:
            label = "gradual_decay"

    summary = {
        "strategy_name": f"{strategy_mode}",
        "ticker_file": str(ticker_file),
        "period": period,
        "signal_count": int(base["sample_count"].sum()),
        "current_holding_days": holding_days,
        "peak_mean_horizon": peak_mean_h,
        "peak_mean_return": peak_mean_val,
        "peak_median_horizon": peak_med_h,
        "peak_median_return": peak_med_val,
        "half_life_estimate": half_life if half_life is not None else "",
        "decay_shape_label": label,
        "current_holding_mean_return": current_mean,
        "current_holding_median_return": current_median,
        "difference_current_vs_peak_mean": diff_mean,
        "difference_current_vs_peak_median": diff_median,
    }
    return summary


def run_signal_decay_analysis(
    ticker_file: str | Path,
    period: str,
    strategy_mode: str,
    holding_days: int,
    horizons: List[int],
    breakout_lookback: int = 20,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Veriyi yükler, gerçek strateji sinyallerini çıkarır ve horizon başına forward return analizi yapar.
    """
    data_by_ticker = _load_and_enrich_data(ticker_file, period, breakout_lookback, strategy_mode)
    if not data_by_ticker:
        logger.warning("Veri yüklenemedi veya boş.")
        return pd.DataFrame(), {}

    trades_by_ticker = _collect_trades_for_strategy(data_by_ticker, strategy_mode)
    if not trades_by_ticker:
        logger.warning("Hiç trade / sinyal bulunamadı.")
        return pd.DataFrame(), {}

    global_horizon_rets: Dict[int, List[float]] = {h: [] for h in horizons}

    for ticker, trades in trades_by_ticker.items():
        df = data_by_ticker.get(ticker)
        if df is None:
            continue
        hmap, _ = _forward_returns_for_ticker(df, trades, horizons)
        for h in horizons:
            global_horizon_rets[h].extend(hmap[h])

    base_rows = _aggregate_metrics(global_horizon_rets)
    detail_rows: List[Dict[str, object]] = base_rows[:]

    # bucket bazlı ek satırlar (low/med/high)
    bucket_rows = _aggregate_bucket_metrics(trades_by_ticker, data_by_ticker, horizons)
    detail_rows.extend(bucket_rows)

    detail_df = pd.DataFrame(detail_rows)
    detail_df["strategy_mode"] = strategy_mode
    detail_df["ticker_file"] = str(ticker_file)
    detail_df["period"] = period

    summary = _compute_summary_row(detail_df, strategy_mode, ticker_file, period, holding_days)
    return detail_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Signal Decay Analysis: gerçek giriş sinyalleri için horizon bazlı forward return analizi."
    )
    parser.add_argument("--ticker-file", type=str, required=True)
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--strategy-mode", type=str, default=BACKTEST_SETTINGS.strategy_mode)
    parser.add_argument("--holding-days", type=int, default=BACKTEST_SETTINGS.holding_days)
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[1, 2, 3, 5, 7, 10, 15, 20, 30],
        help="Forward return horizon günleri listesi",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/signal_decay/signal_decay_results.csv",
        help="Detay sonuç CSV yolu",
    )
    parser.add_argument(
        "--summary-output",
        type=str,
        default=None,
        help="Özet tek satır CSV yolu",
    )
    parser.add_argument("--breakout-lookback", type=int, default=20)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    detail_df, summary = run_signal_decay_analysis(
        ticker_file=args.ticker_file,
        period=args.period,
        strategy_mode=args.strategy_mode,
        holding_days=args.holding_days,
        horizons=sorted(set(args.horizons)),
        breakout_lookback=args.breakout_lookback,
    )

    if detail_df.empty:
        logger.error("Signal decay analizi için sonuç üretilemedi.")
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    detail_df.to_csv(out_path, index=False)
    logger.info("Signal decay detay sonuçları: %s", out_path)

    if args.summary_output and summary:
        summary_path = Path(args.summary_output)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([summary]).to_csv(summary_path, index=False)
        logger.info("Signal decay özet satırı: %s", summary_path)


if __name__ == "__main__":
    main()

