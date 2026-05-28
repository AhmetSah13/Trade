# -*- coding: utf-8 -*-
"""
Walk-Forward Validation.

Zaman tabanlı train/test pencereleriyle stratejiyi doğrular; her eğitim penceresinde
küçük bir parametre grid'inde en iyi konfigürasyonu seçip hemen ardından gelen
out-of-sample test penceresinde değerlendirir. Aşırı uydurma (overfitting) kontrolü
için kritik araştırma aracıdır.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml
from pandas.tseries.offsets import BDay

from .main import compute_spy_return_for_date_range
from .portfolio_backtest_runner import load_strategy_data
from .portfolio_construction import PortfolioResult, run_portfolio_simulation
from .research.metrics import sharpe as sharpe_islem
from .utils import setup_logging
from .data_pipeline.market_data_store import load_benchmark_tickers_from_store
from config.paths import (
    BASELINE_CONFIG,
    RESEARCH_OUTPUT,
    TICKER_FILE,
)

logger = logging.getLogger(__name__)

def _load_baseline() -> dict:
    with open(BASELINE_CONFIG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_cfg = _load_baseline()

# Strategy parameters — kaynak: configs/baseline.yaml
STRATEGY_MODE = _cfg["strategy"]["strategy_mode"]
EXIT_MODE = _cfg["strategy"]["exit_mode"]
HOLDING_DAYS = _cfg["position"]["holding_days"]
STOP_LOSS = _cfg["risk"]["stop_loss"]
MAX_POSITIONS = _cfg["position"]["max_positions"]
HOLDOUT_FRACTION: float = _cfg["backtest"]["holdout_fraction"]

# Paths — kaynak: config/paths.py
DEFAULT_TICKER_FILE = TICKER_FILE
DEFAULT_OUTPUT_DIR = RESEARCH_OUTPUT

EXIT_LOOKBACK = 20
POSITION_SIZING = "equal_weight"
RANKING_MODE = "combined_score"
# Son %15'lik zaman dilimi holdout olarak ayrılır.
# Walk-forward fold'ları bu dönemi kullanmaz.
# Promotion kararı yalnızca bu dönem üzerinden verilir.
DEFAULT_BREAKOUT_LOOKBACKS = [10, 15, 20]
DEFAULT_VOLUME_SPIKE_MULTIPLIERS = [1.2, 1.5, 2.0]
# Daha çok fold için kısa test/adım penceresi (istatistiksel güvenilirlik)
DEFAULT_TRAIN_YEARS = 2.0
DEFAULT_TEST_YEARS = 0.5
DEFAULT_STEP_YEARS = 0.5
SELECTION_METRIC_DEFAULT = "dd_adjusted_score"
DEFAULT_WF_JSON_DIR = Path("outputs/walk_forward")
# Fold başına OOS işlem sayısı — altında uyarı (istatistik anlamlılığı)
MIN_OOS_TRADES_PER_FOLD = 30


def _date_offset_from_years(years: float) -> pd.DateOffset:
    """Kesirli yıl değerini ay bazlı offsete çevirir (ör. 0,5 yıl ≈ 6 ay)."""
    months = max(1, int(round(float(years) * 12)))
    return pd.DateOffset(months=months)


def _slice_data_dict_until(
    data_by_bl: Dict[int, Dict[str, pd.DataFrame]],
    cutoff: pd.Timestamp,
) -> Dict[int, Dict[str, pd.DataFrame]]:
    """
    Her ticker için index <= cutoff (dâhil) barların kopyası.
    Eğitim: cutoff=train_end. OOS test_view: cutoff=test_end (test_end sonrası bar yok, sızıntı azalır).
    """
    out: Dict[int, Dict[str, pd.DataFrame]] = {}
    cut = pd.Timestamp(cutoff).normalize()
    for bl, tickers in data_by_bl.items():
        out[bl] = {}
        for t, df in tickers.items():
            out[bl][t] = df[df.index <= cut].copy()
    return out


def _max_bar_date_nested(data_by_bl: Dict[int, Dict[str, pd.DataFrame]]) -> Optional[pd.Timestamp]:
    """Tüm breakout seviyelerindeki ticker DataFrame'lerinde en geç bar tarihi."""
    mx: Optional[pd.Timestamp] = None
    for _, tickers in data_by_bl.items():
        for _, df in tickers.items():
            if df is None or df.empty:
                continue
            d = pd.Timestamp(df.index.max()).normalize()
            mx = d if mx is None else max(mx, d)
    return mx


def _assert_nested_bar_max_le(
    data_by_bl: Dict[int, Dict[str, pd.DataFrame]],
    bound: pd.Timestamp,
    etiket: str,
) -> None:
    """En son bar tarihi üst sınırı aşmamalı (fold veri bütünlüğü)."""
    mx = _max_bar_date_nested(data_by_bl)
    if mx is None:
        return
    b = pd.Timestamp(bound).normalize()
    if mx > b:
        raise AssertionError(
            f"Walk-forward {etiket}: max bar tarihi ({mx.date()}) > üst sınır ({b.date()})"
        )


def _sharpe_trades(result: Optional[PortfolioResult]) -> float:
    if result is None or not result.enriched_trades:
        return float("nan")
    rets = [float(et.trade.return_pct) for et in result.enriched_trades]
    if len(rets) < 2:
        return float("nan")
    return float(sharpe_islem(rets))


def _assert_train_entries_strict(
    result: Optional[PortfolioResult],
    train_start: pd.Timestamp,
    test_start: pd.Timestamp,
) -> None:
    """Eğitim simülasyonunda girişler [train_start, test_start) aralığında olmalı."""
    if result is None or not result.enriched_trades:
        return
    ts = pd.Timestamp(train_start).normalize()
    te = pd.Timestamp(test_start).normalize()
    for et in result.enriched_trades:
        e = pd.Timestamp(et.trade.entry_date).normalize()
        if e < ts:
            raise AssertionError(f"WF strict train: entry_date {e} < train_start {ts}")
        if e >= te:
            raise AssertionError(f"WF strict train: entry_date {e} >= test_start {te}")


def _assert_test_entries_window(
    result: Optional[PortfolioResult],
    oos_start: pd.Timestamp,
    test_end: pd.Timestamp,
) -> None:
    """OOS girişleri [oos_start, test_end] içinde olmalı."""
    if result is None or not result.enriched_trades:
        return
    a = pd.Timestamp(oos_start).normalize()
    b = pd.Timestamp(test_end).normalize()
    for et in result.enriched_trades:
        e = pd.Timestamp(et.trade.entry_date).normalize()
        if e < a or e > b:
            raise AssertionError(f"WF OOS: entry_date {e} oos penceresi dışında [{a}, {b}]")


def load_base_data(
    ticker_file: str | Path,
    period: str,
    breakout_lookbacks: List[int],
    strategy_mode: str = STRATEGY_MODE,
) -> Dict[int, Dict[str, pd.DataFrame]]:
    """
    Her breakout_lookback için strateji verisini yükler.
    Döndürür: {breakout_lookback: data_by_ticker}.
    """
    result: Dict[int, Dict[str, pd.DataFrame]] = {}
    for bl in breakout_lookbacks:
        data = load_strategy_data(
            ticker_file,
            period=period,
            strategy_mode=strategy_mode,
            breakout_lookback=bl,
            volume_spike_multiplier=2.0,
        )
        if data:
            result[bl] = data
    return result


def get_global_date_range(data_by_ticker: Dict[str, pd.DataFrame]) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Tüm ticker verilerinden küresel tarih aralığını döndürür."""
    all_min = []
    all_max = []
    for df in data_by_ticker.values():
        if df is not None and not df.empty and hasattr(df.index, "min"):
            all_min.append(df.index.min())
            all_max.append(df.index.max())
    if not all_min or not all_max:
        return pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31")
    return min(all_min), max(all_max)


def build_walk_forward_folds(
    data_global_start: pd.Timestamp,
    data_global_end: pd.Timestamp,
    train_years: float = DEFAULT_TRAIN_YEARS,
    test_years: float = DEFAULT_TEST_YEARS,
    step_years: float = DEFAULT_STEP_YEARS,
) -> List[Dict[str, pd.Timestamp]]:
    """
    Ardışık train/test pencereleri üretir.
    Her fold: train_start, train_end, test_start, test_end.
    train_years / test_years / step_years kesirli olabilir (ör. 0,5 yıl ≈ 6 ay).
    """
    # Holdout ayrımı: veri aralığının son HOLDOUT_FRACTION'ını ayır
    total_days = (data_global_end - data_global_start).days
    holdout_days = int(total_days * HOLDOUT_FRACTION)
    holdout_start = data_global_end - pd.Timedelta(days=holdout_days)
    # Walk-forward fold'ları holdout_start'tan önce biter
    effective_end = holdout_start
    logger.info(
        "Holdout ayrıldı: holdout_start=%s, effective_end=%s "
        "(son %.0f%% veri fold'lardan dışlandı)",
        holdout_start.date(),
        effective_end.date(),
        HOLDOUT_FRACTION * 100,
    )

    folds = []
    train_start = data_global_start
    off_train = _date_offset_from_years(train_years)
    off_test = _date_offset_from_years(test_years)
    off_step = _date_offset_from_years(step_years)
    while True:
        train_end = train_start + off_train
        test_start = train_end
        test_end = test_start + off_test
        if test_end > effective_end:
            break
        if train_end > effective_end:
            break
        folds.append({
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
        })
        train_start = train_start + off_step
    return folds


def run_training_grid(
    data_by_bl: Dict[int, Dict[str, pd.DataFrame]],
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    test_start: pd.Timestamp,
    breakout_lookbacks: List[int],
    volume_spike_multipliers: List[float],
    spy_train_return: float,
    max_positions: int,
    position_sizing: str,
    ranking_mode: str,
    strategy_mode: str,
    exit_mode: str,
    holding_days: int,
    stop_loss: float,
    exit_lookback: int,
    strict_mode: bool = False,
) -> List[Dict[str, Any]]:
    """
    Eğitim penceresinde parametre grid'ini çalıştırır; her kombinasyon için
    cumulative_return, max_drawdown, excess_vs_spy, dd_adjusted_score döndürür.
    strict_mode: girişler test_start'tan önce (train verisi yalnızca <= train_end barları).
    """
    rows = []
    for bl in breakout_lookbacks:
        data = data_by_bl.get(bl)
        if not data:
            continue
        if strict_mode:
            entry_end = pd.Timestamp(test_start).normalize()
            entry_end_exclusive = True
        else:
            entry_end = pd.Timestamp(train_end).normalize()
            entry_end_exclusive = False
        for vm in volume_spike_multipliers:
            result = run_portfolio_simulation(
                data_by_ticker=data,
                max_positions=max_positions,
                position_sizing=position_sizing,
                holding_days=holding_days,
                stop_loss=stop_loss,
                strategy_mode=strategy_mode,
                volume_spike_multiplier=vm,
                exit_mode=exit_mode,
                exit_lookback=exit_lookback,
                ranking_mode=ranking_mode,
                entry_date_start=train_start,
                entry_date_end=entry_end,
                entry_date_end_exclusive=entry_end_exclusive,
            )
            excess = result.cumulative_return - spy_train_return if not pd.isna(spy_train_return) else float("nan")
            dd_adj = excess - 0.5 * abs(result.max_drawdown) if not pd.isna(excess) else float("nan")
            rows.append({
                "breakout_lookback": bl,
                "volume_spike_multiplier": vm,
                "train_cumulative_return": result.cumulative_return,
                "train_max_drawdown": result.max_drawdown,
                "train_excess_vs_spy": excess,
                "train_dd_adjusted_score": dd_adj,
                "train_total_trades": result.total_trades,
            })
    return rows


def select_best_config(
    grid_results: List[Dict[str, Any]],
    selection_metric: str = SELECTION_METRIC_DEFAULT,
) -> Optional[Tuple[int, float]]:
    """Seçim metrikine göre en iyi (breakout_lookback, volume_spike_multiplier) döndürür."""
    if not grid_results:
        return None
    valid = [r for r in grid_results if r.get(selection_metric) is not None and not (isinstance(r.get(selection_metric), float) and pd.isna(r.get(selection_metric)))]
    if not valid:
        # SPY veya excess NaN olunca dd_adjusted_score NaN olabilir; yedek olarak train_cumulative_return kullan
        fallback = "train_cumulative_return"
        valid = [r for r in grid_results if r.get(fallback) is not None and not (isinstance(r.get(fallback), float) and pd.isna(r.get(fallback)))]
        if not valid:
            return None
        best = max(valid, key=lambda x: float(x[fallback]))
        return (int(best["breakout_lookback"]), float(best["volume_spike_multiplier"]))
    best = max(valid, key=lambda x: float(x[selection_metric]))
    return (int(best["breakout_lookback"]), float(best["volume_spike_multiplier"]))


def run_oos_test(
    data_by_bl: Dict[int, Dict[str, pd.DataFrame]],
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    selected_bl: int,
    selected_vm: float,
    spy_test_return: float,
    max_positions: int,
    position_sizing: str,
    ranking_mode: str,
    strategy_mode: str,
    exit_mode: str,
    holding_days: int,
    stop_loss: float,
    exit_lookback: int,
    embargo_bdays: int = 0,
) -> Tuple[Dict[str, Any], Optional[PortfolioResult]]:
    """
    Seçilen konfigürasyonla test penceresinde OOS çalıştırır.
    data_by_bl: çağıranın sağladığı veri (tercihen index <= test_end ile kesilmiş test_view).
    Giriş tarihleri OOS penceresi + embargo ile filtrelenir.
    embargo_bdays: test_start sonrası ilk N iş günü giriş yok (overlap sızıntısını azaltır).
    Döndürür: (metrik sözlüğü, PortfolioResult veya None).
    """
    data = data_by_bl.get(selected_bl)
    if not data:
        return _empty_oos_metrics(spy_test_return, selected_bl, selected_vm), None

    oos_start = pd.Timestamp(test_start).normalize()
    if embargo_bdays and embargo_bdays > 0:
        oos_start = pd.Timestamp(test_start).normalize() + BDay(int(embargo_bdays))
    te = pd.Timestamp(test_end).normalize()
    if oos_start > te:
        logger.warning(
            "OOS penceresi embargo sonrası boş: oos_start=%s test_end=%s",
            oos_start.date(),
            te.date(),
        )
        return _empty_oos_metrics(spy_test_return, selected_bl, selected_vm), None

    result = run_portfolio_simulation(
        data_by_ticker=data,
        max_positions=max_positions,
        position_sizing=position_sizing,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        volume_spike_multiplier=selected_vm,
        exit_mode=exit_mode,
        exit_lookback=exit_lookback,
        ranking_mode=ranking_mode,
        entry_date_start=oos_start,
        entry_date_end=te,
    )
    excess = result.cumulative_return - spy_test_return if not pd.isna(spy_test_return) else float("nan")
    dd_adj = excess - 0.5 * abs(result.max_drawdown) if not pd.isna(excess) else float("nan")
    st_sh = _sharpe_trades(result)
    metrics = {
        "oos_entry_start": oos_start,
        "embargo_bdays_applied": int(embargo_bdays),
        "test_total_trades": result.total_trades,
        "test_win_rate": result.win_rate,
        "test_cumulative_return": result.cumulative_return,
        "test_max_drawdown": result.max_drawdown,
        "test_spy_return": spy_test_return,
        "test_excess_vs_spy": excess,
        "test_average_return_per_trade": result.average_return_per_trade,
        "test_average_holding_duration_days": result.average_holding_duration_days,
        "test_average_concurrent_positions": result.average_concurrent_positions,
        "test_utilization_ratio": result.utilization_ratio,
        "test_dd_adjusted_score": dd_adj,
        "test_sharpe_trades": st_sh,
    }
    return metrics, result


def _empty_oos_metrics(spy_return: float, bl: int, vm: float) -> Dict[str, Any]:
    return {
        "oos_entry_start": None,
        "embargo_bdays_applied": 0,
        "test_total_trades": 0,
        "test_win_rate": 0.0,
        "test_cumulative_return": 0.0,
        "test_max_drawdown": 0.0,
        "test_spy_return": spy_return,
        "test_excess_vs_spy": float("nan"),
        "test_average_return_per_trade": 0.0,
        "test_average_holding_duration_days": 0.0,
        "test_average_concurrent_positions": 0.0,
        "test_utilization_ratio": 0.0,
        "test_dd_adjusted_score": float("nan"),
        "test_sharpe_trades": float("nan"),
    }


def _run_train_best_snapshot(
    data_train_by_bl: Dict[int, Dict[str, pd.DataFrame]],
    selected_bl: int,
    selected_vm: float,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    test_start: pd.Timestamp,
    strict_mode: bool,
    max_positions: int,
    position_sizing: str,
    ranking_mode: str,
    strategy_mode: str,
    exit_mode: str,
    holding_days: int,
    stop_loss: float,
    exit_lookback: int,
) -> Optional[PortfolioResult]:
    """Seçilen konfig ile eğitim penceresi tekrar simüle edilir (Sharpe + sanity için)."""
    data = data_train_by_bl.get(selected_bl)
    if not data:
        return None
    if strict_mode:
        entry_end = pd.Timestamp(test_start).normalize()
        exc = True
    else:
        entry_end = pd.Timestamp(train_end).normalize()
        exc = False
    return run_portfolio_simulation(
        data_by_ticker=data,
        max_positions=max_positions,
        position_sizing=position_sizing,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        volume_spike_multiplier=selected_vm,
        exit_mode=exit_mode,
        exit_lookback=exit_lookback,
        ranking_mode=ranking_mode,
        entry_date_start=train_start,
        entry_date_end=entry_end,
        entry_date_end_exclusive=exc,
    )


def _json_safe_key(k: Any) -> Any:
    if isinstance(k, (str, int, float, bool)):
        return k
    return str(k)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {_json_safe_key(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if hasattr(obj, "item"):
        try:
            return float(obj.item())
        except Exception:  # noqa: BLE001
            pass
    if isinstance(obj, float) and pd.isna(obj):
        return None
    return obj


def _fold_summary_table_rows(summary_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fold başına OOS: işlem sayısı, getiri, Sharpe (aggregate JSON ve tablo çıktısı)."""
    out: List[Dict[str, Any]] = []
    for r in summary_rows:
        out.append({
            "fold_id": r.get("fold_id"),
            "trades": r.get("test_total_trades"),
            "return": r.get("test_cumulative_return"),
            "sharpe": r.get("test_sharpe_trades"),
        })
    return out


def _format_fold_table_markdown(summary_rows: List[Dict[str, Any]]) -> str:
    """Basit özet tablo: fold_id | trades | return | sharpe."""

    def _cell(v: Any) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    lines = [
        "| fold_id | trades | return | sharpe |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        lines.append(
            "| "
            + " | ".join(
                _cell(r.get(k))
                for k in ("fold_id", "test_total_trades", "test_cumulative_return", "test_sharpe_trades")
            )
            + " |"
        )
    return "\n".join(lines)


def run_walk_forward_validation(
    ticker_file: str | Path = DEFAULT_TICKER_FILE,
    period: str = "5y",
    train_years: float = DEFAULT_TRAIN_YEARS,
    test_years: float = DEFAULT_TEST_YEARS,
    step_years: float = DEFAULT_STEP_YEARS,
    breakout_lookbacks: Optional[List[int]] = None,
    volume_spike_multipliers: Optional[List[float]] = None,
    max_positions: int = MAX_POSITIONS,
    position_sizing: str = POSITION_SIZING,
    ranking_mode: str = RANKING_MODE,
    strategy_mode: str = STRATEGY_MODE,
    exit_mode: str = EXIT_MODE,
    holding_days: int = HOLDING_DAYS,
    stop_loss: float = STOP_LOSS,
    exit_lookback: Optional[int] = None,
    selection_metric: str = SELECTION_METRIC_DEFAULT,
    provider=None,
    strict_mode: bool = False,
    embargo_bdays: int = 0,
    wf_output_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """
    Tüm fold'ları çalıştırır; fold özeti CSV satırları, train grid CSV satırları
    ve aggregate özeti döndürür. Veri data store'dan yüklenir; provider kullanılmaz.
    strict_mode: eğitim yalnızca <= train_end barları; girişler [train_start, test_start).
    embargo_bdays: OOS girişleri test_start + N iş günü sonrasına kaydırılır.
    wf_output_dir: fold_N_summary.json ve aggregate_summary.json yazılır (None ise DEFAULT_WF_JSON_DIR).
    """
    breakout_lookbacks = breakout_lookbacks or DEFAULT_BREAKOUT_LOOKBACKS
    volume_spike_multipliers = volume_spike_multipliers or DEFAULT_VOLUME_SPIKE_MULTIPLIERS
    exit_lb = exit_lookback or EXIT_LOOKBACK
    embargo_bdays = max(0, int(embargo_bdays))
    json_dir = Path(wf_output_dir) if wf_output_dir is not None else DEFAULT_WF_JSON_DIR
    json_dir.mkdir(parents=True, exist_ok=True)

    ticker_file = str(ticker_file)

    logger.info("Veri yükleniyor (breakout_lookback grid)...")
    data_by_bl = load_base_data(ticker_file, period, breakout_lookbacks, strategy_mode)
    if not data_by_bl:
        logger.warning("Hiç veri yüklenemedi.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), []

    first_bl = next(iter(data_by_bl))
    data_global_start, data_global_end = get_global_date_range(data_by_bl[first_bl])
    folds = build_walk_forward_folds(
        data_global_start, data_global_end,
        train_years=train_years, test_years=test_years, step_years=step_years,
    )
    if not folds:
        logger.warning("Veri aralığında yeterli fold oluşturulamadı.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), []

    logger.info(
        "Walk-forward fold sayısı: %s (train=%s yıl, test=%s yıl, adım=%s yıl)",
        len(folds),
        train_years,
        test_years,
        step_years,
    )

    bench = load_benchmark_tickers_from_store(["SPY"], period=period)
    spy_df = bench.get("SPY", pd.DataFrame())

    summary_rows: List[Dict[str, Any]] = []
    train_grid_rows: List[Dict[str, Any]] = []
    oos_trade_rows: List[Dict[str, Any]] = []

    logger.info(
        "Walk-forward: strict_mode=%s embargo_bdays=%s json_dir=%s",
        strict_mode,
        embargo_bdays,
        json_dir,
    )

    for fold_id, fold in enumerate(folds):
        train_start = fold["train_start"]
        train_end = fold["train_end"]
        test_start = fold["test_start"]
        test_end = fold["test_end"]
        logger.info(
            "Fold %s: train %s..%s test %s..%s | strict=%s embargo=%s",
            fold_id,
            train_start.date(),
            train_end.date(),
            test_start.date(),
            test_end.date(),
            strict_mode,
            embargo_bdays,
        )

        spy_train = compute_spy_return_for_date_range(spy_df, train_start, train_end) if not spy_df.empty else None
        spy_train_val = float(spy_train) if spy_train is not None else float("nan")
        spy_test = compute_spy_return_for_date_range(spy_df, test_start, test_end) if not spy_df.empty else None
        spy_test_val = float(spy_test) if spy_test is not None else float("nan")

        data_train = _slice_data_dict_until(data_by_bl, train_end) if strict_mode else data_by_bl
        if strict_mode:
            _assert_nested_bar_max_le(data_train, train_end, "train_data")
        train_bar_max = _max_bar_date_nested(data_train)

        grid_results = run_training_grid(
            data_train,
            train_start,
            train_end,
            test_start,
            breakout_lookbacks,
            volume_spike_multipliers,
            spy_train_val,
            max_positions,
            position_sizing,
            ranking_mode,
            strategy_mode,
            exit_mode,
            holding_days,
            stop_loss,
            exit_lb,
            strict_mode=strict_mode,
        )
        if not grid_results:
            logger.warning("Fold %s: eğitim grid sonucu yok, atlanıyor.", fold_id)
            continue

        best = select_best_config(grid_results, selection_metric)
        if best is None:
            logger.warning("Fold %s: en iyi konfig seçilemedi, atlanıyor.", fold_id)
            continue
        selected_bl, selected_vm = best

        for r in grid_results:
            r["fold_id"] = fold_id
            r["train_start"] = train_start
            r["train_end"] = train_end
            r["is_selected"] = (r["breakout_lookback"] == selected_bl and r["volume_spike_multiplier"] == selected_vm)
            train_grid_rows.append(r)

        train_snap = _run_train_best_snapshot(
            data_train,
            selected_bl,
            selected_vm,
            train_start,
            train_end,
            test_start,
            strict_mode,
            max_positions,
            position_sizing,
            ranking_mode,
            strategy_mode,
            exit_mode,
            holding_days,
            stop_loss,
            exit_lb,
        )
        train_sharpe = _sharpe_trades(train_snap)
        if strict_mode:
            try:
                _assert_train_entries_strict(train_snap, train_start, test_start)
            except AssertionError as err:
                logger.error("Fold %s train sanity: %s", fold_id, err)
                raise

        test_view = _slice_data_dict_until(data_by_bl, test_end)
        _assert_nested_bar_max_le(test_view, test_end, "test_view")
        test_bar_max = _max_bar_date_nested(test_view)
        logger.info(
            "WF fold %s bar üst sınırları: max_train_bar=%s train_end=%s | max_test_bar=%s test_end=%s",
            fold_id,
            train_bar_max.date() if train_bar_max is not None else None,
            pd.Timestamp(train_end).date(),
            test_bar_max.date() if test_bar_max is not None else None,
            pd.Timestamp(test_end).date(),
        )
        if not strict_mode and train_bar_max is not None:
            te_tr = pd.Timestamp(train_end).normalize()
            if train_bar_max > te_tr:
                logger.warning(
                    "WF fold %s: strict_mode kapalı — eğitim verisinde train_end sonrası bar var (max=%s > train_end=%s)",
                    fold_id,
                    train_bar_max.date(),
                    te_tr.date(),
                )

        oos_metrics, oos_result = run_oos_test(
            test_view,
            test_start,
            test_end,
            selected_bl,
            selected_vm,
            spy_test_val,
            max_positions,
            position_sizing,
            ranking_mode,
            strategy_mode,
            exit_mode,
            holding_days,
            stop_loss,
            exit_lb,
            embargo_bdays=embargo_bdays,
        )
        _nt_oos = int(oos_metrics.get("test_total_trades") or 0)
        if _nt_oos < MIN_OOS_TRADES_PER_FOLD:
            logger.warning(
                "WF fold %s: OOS işlem sayısı düşük (%s < %s); bu fold için istatistik güvenilirliği sınırlı olabilir.",
                fold_id,
                _nt_oos,
                MIN_OOS_TRADES_PER_FOLD,
            )
        try:
            _assert_test_entries_window(
                oos_result,
                oos_metrics.get("oos_entry_start") or test_start,
                test_end,
            )
        except AssertionError as err:
            logger.error("Fold %s OOS sanity: %s", fold_id, err)
            raise

        train_best = next(r for r in grid_results if r["breakout_lookback"] == selected_bl and r["volume_spike_multiplier"] == selected_vm)
        summary_row = {
            "fold_id": fold_id,
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "max_train_bar_date": train_bar_max,
            "max_test_bar_date": test_bar_max,
            "strict_mode": strict_mode,
            "selection_metric": selection_metric,
            "selected_breakout_lookback": selected_bl,
            "selected_volume_spike_multiplier": selected_vm,
            "selected_config_label": f"bl={selected_bl}_vm={selected_vm}",
            "train_total_trades": train_best["train_total_trades"],
            "train_cumulative_return": train_best["train_cumulative_return"],
            "train_max_drawdown": train_best["train_max_drawdown"],
            "train_spy_return": spy_train_val,
            "train_excess_vs_spy": train_best["train_excess_vs_spy"],
            "train_dd_adjusted_score": train_best["train_dd_adjusted_score"],
            "train_sharpe_trades": train_sharpe,
            "train_win_rate": train_snap.win_rate if train_snap else float("nan"),
            **oos_metrics,
        }
        summary_rows.append(summary_row)

        fold_json = {
            "fold_id": fold_id,
            "train_start": str(train_start.date()),
            "train_end": str(train_end.date()),
            "test_start": str(test_start.date()),
            "test_end": str(test_end.date()),
            "max_train_bar_date": str(train_bar_max.date()) if train_bar_max is not None else None,
            "max_test_bar_date": str(test_bar_max.date()) if test_bar_max is not None else None,
            "strict_mode": strict_mode,
            "embargo_bdays": embargo_bdays,
            "selected_breakout_lookback": selected_bl,
            "selected_volume_spike_multiplier": selected_vm,
            "train_total_trades": train_best["train_total_trades"],
            "train_cumulative_return": float(train_best["train_cumulative_return"]),
            "train_win_rate": float(train_snap.win_rate) if train_snap else None,
            "train_sharpe_trades": None if pd.isna(train_sharpe) else float(train_sharpe),
            "test_total_trades": oos_metrics.get("test_total_trades"),
            "test_cumulative_return": oos_metrics.get("test_cumulative_return"),
            "test_win_rate": oos_metrics.get("test_win_rate"),
            "test_sharpe_trades": oos_metrics.get("test_sharpe_trades"),
            "oos_entry_start": str(oos_metrics.get("oos_entry_start").date())
            if oos_metrics.get("oos_entry_start") is not None
            else None,
            "sanity_checks_passed": True,
        }
        fj = json_dir / f"fold_{fold_id + 1}_summary.json"
        with open(fj, "w", encoding="utf-8") as f:
            json.dump(_json_safe(fold_json), f, ensure_ascii=False, indent=2)
        ts_log = oos_metrics.get("test_sharpe_trades", float("nan"))
        logger.info(
            "Fold %s özet: seçilen bl=%s vm=%s | train işlem=%s test işlem=%s | train_sharpe=%s test_sharpe=%s",
            fold_id,
            selected_bl,
            selected_vm,
            train_best["train_total_trades"],
            oos_metrics.get("test_total_trades"),
            f"{train_sharpe:.4f}" if not pd.isna(train_sharpe) else "nan",
            f"{float(ts_log):.4f}" if ts_log == ts_log and not (isinstance(ts_log, float) and pd.isna(ts_log)) else "nan",
        )
        # OOS trade detaylarını satır bazında ekle
        if oos_result is not None and getattr(oos_result, "enriched_trades", None):
            for et in oos_result.enriched_trades:
                t = et.trade
                oos_trade_rows.append({
                    "fold_id": fold_id,
                    "breakout_lookback": selected_bl,
                    "volume_spike_multiplier": selected_vm,
                    "ticker": t.ticker,
                    "entry_date": t.entry_date,
                    "exit_date": t.exit_date,
                    "return_pct": t.return_pct,
                    "holding_days": et.holding_days,
                    "exit_reason": t.exit_reason,
                    "position_weight": et.position_weight,
                    "allocated_capital_at_entry": et.allocated_capital_at_entry,
                    "portfolio_equity_at_entry": et.portfolio_equity_at_entry,
                    "portfolio_equity_at_exit": et.portfolio_equity_at_exit,
                    "portfolio_slot": et.slot,
                })

    summary_df = pd.DataFrame(summary_rows)
    train_grid_df = pd.DataFrame(train_grid_rows)
    oos_trades_df = pd.DataFrame(oos_trade_rows)
    aggregate = aggregate_oos_results(summary_rows) if summary_rows else []
    fold_table_rows = _fold_summary_table_rows(summary_rows)
    fold_table_md = _format_fold_table_markdown(summary_rows)
    agg_json_path = json_dir / "aggregate_summary.json"
    agg_payload = {
        "strict_mode": strict_mode,
        "embargo_bdays": embargo_bdays,
        "number_of_folds": len(summary_rows),
        "aggregate": aggregate[0] if aggregate else {},
        "fold_summary_table": fold_table_rows,
    }
    with open(agg_json_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(agg_payload), f, ensure_ascii=False, indent=2)
    logger.info("Walk-forward aggregate JSON: %s", agg_json_path)
    if summary_rows:
        fold_table_path = json_dir / "walk_forward_fold_table.md"
        fold_table_path.write_text(
            "# Walk-forward fold özeti (OOS)\n\n" + fold_table_md + "\n",
            encoding="utf-8",
        )
        logger.info("Walk-forward fold tablosu: %s", fold_table_path)
        logger.info("Walk-forward özet tablo (OOS):\n%s", fold_table_md)
    return summary_df, train_grid_df, oos_trades_df, aggregate


def aggregate_oos_results(fold_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """OOS sonuçlarından özet istatistikler üretir."""
    if not fold_rows:
        return []
    n = len(fold_rows)
    excesses = [r["test_excess_vs_spy"] for r in fold_rows if r.get("test_excess_vs_spy") is not None and not (isinstance(r.get("test_excess_vs_spy"), float) and pd.isna(r["test_excess_vs_spy"]))]
    dd_scores = [r["test_dd_adjusted_score"] for r in fold_rows if r.get("test_dd_adjusted_score") is not None and not (isinstance(r.get("test_dd_adjusted_score"), float) and pd.isna(r["test_dd_adjusted_score"]))]
    cum_returns = [r["test_cumulative_return"] for r in fold_rows if r.get("test_cumulative_return") is not None]
    drawdowns = [r["test_max_drawdown"] for r in fold_rows if r.get("test_max_drawdown") is not None]

    positive_excess = sum(1 for e in excesses if e > 0) / n if n else 0.0
    mean_excess = float(pd.Series(excesses).mean()) if excesses else float("nan")
    median_excess = float(pd.Series(excesses).median()) if excesses else float("nan")
    mean_dd_score = float(pd.Series(dd_scores).mean()) if dd_scores else float("nan")
    median_dd_score = float(pd.Series(dd_scores).median()) if dd_scores else float("nan")
    mean_cum = float(pd.Series(cum_returns).mean()) if cum_returns else float("nan")
    worst_dd = min(drawdowns) if drawdowns else float("nan")

    config_counts: Dict[Tuple[int, float], int] = {}
    for r in fold_rows:
        key = (int(r.get("selected_breakout_lookback", 0)), float(r.get("selected_volume_spike_multiplier", 0)))
        config_counts[key] = config_counts.get(key, 0) + 1

    positive_ret_folds = 0
    negative_ret_folds = 0
    for r in fold_rows:
        cr = r.get("test_cumulative_return")
        if cr is None or (isinstance(cr, float) and pd.isna(cr)):
            continue
        if cr > 0:
            positive_ret_folds += 1
        elif cr < 0:
            negative_ret_folds += 1
    oos_positive_ratio = positive_ret_folds / n if n else 0.0
    oos_negative_ratio = negative_ret_folds / n if n else 0.0
    oos_returns_series = [r["test_cumulative_return"] for r in fold_rows if r.get("test_cumulative_return") is not None and not (isinstance(r.get("test_cumulative_return"), float) and pd.isna(r["test_cumulative_return"]))]
    if len(oos_returns_series) >= 2:
        std_oos_return = float(pd.Series(oos_returns_series).std(ddof=1))
    else:
        std_oos_return = float("nan")
    consistency_score = oos_positive_ratio

    return [{
        "number_of_folds": n,
        "oos_positive_excess_ratio": positive_excess,
        "oos_positive_ratio": oos_positive_ratio,
        "oos_negative_ratio": oos_negative_ratio,
        "std_oos_return": std_oos_return,
        "consistency_score": consistency_score,
        "mean_oos_excess_vs_spy": mean_excess,
        "median_oos_excess_vs_spy": median_excess,
        "mean_oos_dd_adjusted_score": mean_dd_score,
        "median_oos_dd_adjusted_score": median_dd_score,
        "mean_oos_cumulative_return": mean_cum,
        "worst_oos_drawdown": worst_dd,
        "parameter_selection_frequency": config_counts,
    }]


def generate_report(
    summary_df: pd.DataFrame,
    aggregate: List[Dict[str, Any]],
    output_path: Path,
    ticker_file: str,
    period: str,
    train_years: float,
    test_years: float,
    step_years: float,
    max_positions: int,
    position_sizing: str,
    ranking_mode: str,
    breakout_lookbacks: List[int],
    volume_spike_multipliers: List[float],
    selection_metric: str,
) -> None:
    """Markdown rapor yazar."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _v(v: Any) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    lines = [
        "# Walk-Forward Validation Raporu",
        "",
        "## 1. Strateji bağlamı",
        "",
        f"- **Evren:** {ticker_file}",
        f"- **Periyot:** {period}",
        f"- **max_positions:** {max_positions}",
        f"- **position_sizing:** {position_sizing}",
        f"- **ranking_mode:** {ranking_mode}",
        f"- **Train penceresi:** {train_years} yıl",
        f"- **Test penceresi:** {test_years} yıl",
        f"- **Adım:** {step_years} yıl",
        f"- **Parametre grid:** breakout_lookback={breakout_lookbacks}, volume_spike_multiplier={volume_spike_multipliers}",
        f"- **Seçim metrik:** {selection_metric}",
        "",
        "## 2. Fold bazlı sonuçlar",
        "",
    ]
    if summary_df.empty:
        lines.append("*Sonuç yok.*")
    else:
        cols = ["fold_id", "train_start", "train_end", "test_start", "test_end", "selected_config_label",
                "train_dd_adjusted_score", "test_excess_vs_spy", "test_dd_adjusted_score", "test_cumulative_return", "test_max_drawdown"]
        cols = [c for c in cols if c in summary_df.columns]
        header = "| " + " | ".join(str(c) for c in cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines.append(header)
        lines.append(sep)
        for _, r in summary_df.iterrows():
            cells = [_v(r.get(c)) for c in cols]
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 2a. OOS özet tablo (fold_id | trades | return | sharpe)")
    lines.append("")
    if not summary_df.empty:
        lines.append(_format_fold_table_markdown(summary_df.to_dict("records")))
    else:
        lines.append("*Sonuç yok.*")
    lines.append("")
    lines.append("## 3. Seçilen parametre geçmişi")
    lines.append("")
    if not summary_df.empty and "selected_config_label" in summary_df.columns:
        for _, r in summary_df.iterrows():
            lines.append(f"- **Fold {int(r['fold_id'])}:** {r['selected_config_label']}")
    else:
        lines.append("*Veri yok.*")
    lines.append("")
    lines.append("## 4. Out-of-sample performans özeti")
    lines.append("")
    if aggregate:
        agg = aggregate[0]
        lines.append(f"- **Fold sayısı:** {agg.get('number_of_folds', '—')}")
        lines.append(f"- **OOS pozitif excess oranı (SPY üstü):** {_v(agg.get('oos_positive_excess_ratio'))}")
        lines.append(f"- **OOS pozitif getiri oranı (fold):** {_v(agg.get('oos_positive_ratio'))}")
        lines.append(f"- **OOS negatif getiri oranı (fold):** {_v(agg.get('oos_negative_ratio'))}")
        lines.append(f"- **OOS getiri std (fold):** {_v(agg.get('std_oos_return'))}")
        lines.append(f"- **Tutarlılık (pozitif getirili fold oranı):** {_v(agg.get('consistency_score'))}")
        lines.append(f"- **Ortalama OOS excess vs SPY:** {_v(agg.get('mean_oos_excess_vs_spy'))}")
        lines.append(f"- **Medyan OOS excess vs SPY:** {_v(agg.get('median_oos_excess_vs_spy'))}")
        lines.append(f"- **Ortalama OOS dd_adjusted_score:** {_v(agg.get('mean_oos_dd_adjusted_score'))}")
        lines.append(f"- **Medyan OOS dd_adjusted_score:** {_v(agg.get('median_oos_dd_adjusted_score'))}")
        lines.append(f"- **Ortalama OOS kümülatif getiri:** {_v(agg.get('mean_oos_cumulative_return'))}")
        lines.append(f"- **En kötü OOS drawdown:** {_v(agg.get('worst_oos_drawdown'))}")
        if "parameter_selection_frequency" in agg and agg["parameter_selection_frequency"]:
            lines.append("- **Parametre seçim sıklığı:**")
            for (bl, vm), count in sorted(agg["parameter_selection_frequency"].items(), key=lambda x: -x[1]):
                lines.append(f"  - bl={bl}, vm={vm}: {count} fold")
    else:
        lines.append("*Özet yok.*")
    lines.append("")
    lines.append("## 5. Yorum")
    lines.append("")
    lines.append("- Eğitim penceresinde **dd_adjusted_score** ile seçilen konfigürasyon, hemen ardındaki test penceresinde OOS değerlendirildi.")
    lines.append("- OOS excess vs SPY ve dd_adjusted_score pozitifse strateji test penceresinde benchmark'ı geçmiş demektir.")
    lines.append("- Seçilen parametreler fold’dan fold’a çok değişiyorsa parametre kararsızlığı; eğitimde güçlü testte zayıf sonuç varsa overfitting riski düşünülür.")
    lines.append("")
    lines.append("## 6. Verdict")
    lines.append("")
    lines.append(_verdict_logic(summary_df, aggregate))
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Walk-forward raporu yazıldı: %s", output_path)


def _verdict_logic(summary_df: pd.DataFrame, aggregate: List[Dict[str, Any]]) -> str:
    """Hafif heuristic verdict metni."""
    if summary_df.empty or not aggregate:
        return "Yeterli fold sonucu yok; verdict verilemiyor."
    agg = aggregate[0]
    n = agg.get("number_of_folds", 0)
    pos_ratio = agg.get("oos_positive_excess_ratio")
    mean_excess = agg.get("mean_oos_excess_vs_spy")
    mean_dd = agg.get("mean_oos_dd_adjusted_score")
    param_freq = agg.get("parameter_selection_frequency") or {}

    parts = []
    if pos_ratio is not None and mean_dd is not None:
        if pos_ratio >= 0.5 and (pd.isna(mean_dd) or mean_dd > 0):
            parts.append("**Walk-forward sonuçları cesaret verici.** Çoğu fold’da OOS excess pozitif ve ortalama dd_adjusted_score pozitif.")
        elif pos_ratio < 0.3 and mean_excess is not None and mean_excess < -0.05:
            parts.append("**In-sample başarı OOS’a taşınmıyor.** Eğitim pencereleri güçlü görünse de test pencereleri çoğunlukla zayıf/negatif.")
    if len(param_freq) > 1:
        top_two = sorted(param_freq.items(), key=lambda x: -x[1])[:2]
        if top_two and top_two[0][1] <= n // 2:
            parts.append("**Parametre seçimi zamanla değişken.** Farklı konfigürasyonlar sık seçiliyor; kararlı bir tek konfig yok.")
    if mean_excess is not None and mean_excess < -0.1 and n >= 2:
        parts.append("**OOS getirisi benchmark’ın gerisinde.** Strateji test pencerelerinde ortalama olarak SPY’dan zayıf kalmış.")
    if not parts:
        parts.append("Sonuçlar karışık; stratejide kısmi geçerlilik olabilir ancak tutarlı bir OOS üstünlüğü net değil.")
    return " ".join(parts)


def evaluate_on_holdout(
    data_by_ticker: Dict[str, pd.DataFrame],
    best_config: Dict[str, Any],
    max_positions: int = 5,
) -> Dict[str, Any]:
    """
    Seçilen en iyi config'i holdout (son %15) döneminde test eder.
    Bu fonksiyon yalnızca final promotion kararı için çağrılmalıdır —
    parametre seçimi sırasında kesinlikle kullanılmamalıdır.

    Döner: holdout dönemi OOS metrikleri dict'i.
    """
    from .backtest import run_portfolio_backtest

    # Holdout dönemini belirle
    all_dates = []
    for df in data_by_ticker.values():
        if "Date" in df.columns:
            all_dates.extend(pd.to_datetime(df["Date"]).tolist())
        elif df.index is not None and len(df.index) > 0:
            try:
                all_dates.extend(pd.to_datetime(df.index).tolist())
            except Exception:
                pass
    if not all_dates:
        logger.warning("evaluate_on_holdout: veri bulunamadı.")
        return {"error": "no_data"}

    max_date = max(all_dates)
    if hasattr(max_date, "to_pydatetime"):
        max_date = pd.Timestamp(max_date)
    min_date = min(all_dates)
    if hasattr(min_date, "to_pydatetime"):
        min_date = pd.Timestamp(min_date)

    total_days = (max_date - min_date).days
    holdout_days = int(total_days * HOLDOUT_FRACTION)
    holdout_start = max_date - pd.Timedelta(days=holdout_days)

    # Holdout dönemine ait veriyi filtrele
    holdout_data: Dict[str, pd.DataFrame] = {}
    for ticker, df in data_by_ticker.items():
        if "Date" in df.columns:
            mask = pd.to_datetime(df["Date"]) >= holdout_start
            filtered = df[mask].copy()
        elif df.index is not None and len(df.index) > 0:
            try:
                mask = pd.to_datetime(df.index) >= holdout_start
                filtered = df[mask].copy()
            except Exception:
                continue
        else:
            continue

        if not filtered.empty:
            holdout_data[ticker] = filtered

    if not holdout_data:
        logger.warning("evaluate_on_holdout: holdout döneminde veri yok.")
        return {"error": "no_holdout_data", "holdout_start": str(holdout_start.date())}

    logger.info(
        "Holdout değerlendirmesi başlıyor: holdout_start=%s, ticker_count=%d",
        holdout_start.date(),
        len(holdout_data),
    )

    summary = run_portfolio_backtest(
        data_by_ticker=holdout_data,
        max_positions=max_positions,
        holding_days=best_config.get("holding_days"),
        stop_loss=best_config.get("stop_loss"),
        volume_spike_multiplier=best_config.get("volume_spike_multiplier"),
    )

    result = {
        "holdout_start": str(holdout_start.date()),
        "holdout_end": str(max_date.date()),
        "ticker_count": len(holdout_data),
        "total_trades": summary.total_trades,
        "win_rate": summary.win_rate,
        "average_return": summary.average_return,
        "max_drawdown": summary.max_drawdown,
        "cumulative_return": summary.cumulative_return,
        "best_config_used": best_config,
        "warning": (
            "Bu metrik yalnızca FINAL promotion kararı için kullanılmalıdır. "
            "Parametre seçiminde kullanmak multiple testing riskine yol açar."
        ),
    }
    logger.info("Holdout sonucu: %s", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Walk-forward doğrulama: zaman tabanlı train/test ile overfitting kontrolü.",
    )
    parser.add_argument("--ticker-file", type=str, default=str(DEFAULT_TICKER_FILE))
    parser.add_argument("--period", type=str, default="5y")
    parser.add_argument("--train-years", type=float, default=DEFAULT_TRAIN_YEARS)
    parser.add_argument("--test-years", type=float, default=DEFAULT_TEST_YEARS)
    parser.add_argument("--step-years", type=float, default=DEFAULT_STEP_YEARS)
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS)
    parser.add_argument("--position-sizing", type=str, default=POSITION_SIZING)
    parser.add_argument("--ranking-mode", type=str, default=RANKING_MODE)
    parser.add_argument("--strategy-mode", type=str, default=STRATEGY_MODE)
    parser.add_argument("--exit-mode", type=str, default=EXIT_MODE)
    parser.add_argument("--holding-days", type=int, default=HOLDING_DAYS)
    parser.add_argument("--stop-loss", type=float, default=STOP_LOSS)
    parser.add_argument("--exit-lookback", type=int, default=None)
    parser.add_argument("--breakout-lookbacks", type=int, nargs="+", default=None)
    parser.add_argument("--volume-spike-multipliers", type=float, nargs="+", default=None)
    parser.add_argument("--selection-metric", type=str, default=SELECTION_METRIC_DEFAULT)
    parser.add_argument("--output-csv", type=str, default=str(DEFAULT_OUTPUT_DIR / "walk_forward_validation_summary.csv"))
    parser.add_argument("--output-report", type=str, default=str(DEFAULT_OUTPUT_DIR / "reports" / "walk_forward_validation_report.md"))
    parser.add_argument("--output-train-grid", type=str, default=str(DEFAULT_OUTPUT_DIR / "walk_forward_validation_train_grid.csv"))
    parser.add_argument("--output-oos-trades", type=str, default=str(DEFAULT_OUTPUT_DIR / "walk_forward_validation_oos_trades.csv"))
    parser.add_argument(
        "--strict-mode",
        action="store_true",
        help="Eğitim: yalnızca <=train_end barları; girişler [train_start, test_start) aralığında.",
    )
    parser.add_argument(
        "--embargo-bdays",
        type=int,
        default=0,
        help="OOS: girişler test_start + N iş günü sonrasına kayar (0=kapalı).",
    )
    parser.add_argument(
        "--wf-json-dir",
        type=str,
        default=str(DEFAULT_WF_JSON_DIR),
        help="fold_N_summary.json ve aggregate_summary.json dizini.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    breakout_lookbacks = args.breakout_lookbacks or DEFAULT_BREAKOUT_LOOKBACKS
    volume_spike_multipliers = args.volume_spike_multipliers or DEFAULT_VOLUME_SPIKE_MULTIPLIERS

    summary_df, train_grid_df, oos_trades_df, aggregate = run_walk_forward_validation(
        ticker_file=args.ticker_file,
        period=args.period,
        train_years=args.train_years,
        test_years=args.test_years,
        step_years=args.step_years,
        breakout_lookbacks=breakout_lookbacks,
        volume_spike_multipliers=volume_spike_multipliers,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        ranking_mode=args.ranking_mode,
        strategy_mode=args.strategy_mode,
        exit_mode=args.exit_mode,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        exit_lookback=args.exit_lookback,
        selection_metric=args.selection_metric,
        strict_mode=bool(args.strict_mode),
        embargo_bdays=max(0, int(args.embargo_bdays)),
        wf_output_dir=Path(args.wf_json_dir),
    )

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not summary_df.empty:
        summary_df.to_csv(out_csv, index=False)
        logger.info("Walk-forward özet CSV yazıldı: %s", out_csv)

    out_grid = Path(args.output_train_grid)
    if not train_grid_df.empty:
        train_grid_df.to_csv(out_grid, index=False)
        logger.info("Train grid CSV yazıldı: %s", out_grid)

    out_oos = Path(args.output_oos_trades)
    if not oos_trades_df.empty:
        out_oos.parent.mkdir(parents=True, exist_ok=True)
        oos_trades_df.to_csv(out_oos, index=False)
        logger.info("Walk-forward OOS trade CSV yazıldı: %s", out_oos)

    generate_report(
        summary_df,
        aggregate,
        Path(args.output_report),
        ticker_file=args.ticker_file,
        period=args.period,
        train_years=args.train_years,
        test_years=args.test_years,
        step_years=args.step_years,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        ranking_mode=args.ranking_mode,
        breakout_lookbacks=breakout_lookbacks,
        volume_spike_multipliers=volume_spike_multipliers,
        selection_metric=args.selection_metric,
    )


if __name__ == "__main__":
    main()
