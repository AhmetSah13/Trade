# -*- coding: utf-8 -*-
"""
Robustness and Regime Analysis (Phase 5).

Mevcut araştırma çıktıları üzerinde parametre sağlamlığı, rejim analizi ve
stabilite skorları üretir. Simülasyon çalıştırmaz; sadece analiz yapar.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_RESEARCH_OUTPUT_DIR = Path("outputs/research_results")
PARAM_COLUMNS = ["breakout_lookback", "volume_spike_multiplier", "holding_days", "stop_loss", "max_positions"]
REGIME_TREND = "trend"
REGIME_RANGE = "range"
REGIME_HIGH_VOL = "high_volatility"
REGIME_LOW_VOL = "low_volatility"


def _safe_read_csv(path: Union[Path, str]) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:  # pylint: disable=broad-except
        return pd.DataFrame()


def _float_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


# ---------------------------------------------------------------------------
# Parameter robustness
# ---------------------------------------------------------------------------


def parameter_robustness_analysis(
    sweep_df: pd.DataFrame,
    param_columns: Optional[List[str]] = None,
    return_col: str = "cumulative_return",
    drawdown_col: str = "max_drawdown",
    win_rate_col: str = "win_rate",
) -> pd.DataFrame:
    """
    Parametre tarama sonuçlarını gruplayıp ortalama, medyan ve std metrikleri ile
    robustness_score hesaplar.
    robustness_score = mean_return / (1 + return_std + |drawdown_std|)
    """
    if sweep_df.empty:
        return pd.DataFrame()
    param_cols = param_columns or [c for c in PARAM_COLUMNS if c in sweep_df.columns]
    if not param_cols:
        param_cols = [c for c in sweep_df.columns if c in ("breakout_lookback", "volume_spike_multiplier", "holding_days", "stop_loss")]
    if not param_cols:
        return pd.DataFrame()

    returns = _float_series(sweep_df[return_col]) if return_col in sweep_df.columns else pd.Series(dtype=float)
    drawdowns = _float_series(sweep_df[drawdown_col]) if drawdown_col in sweep_df.columns else pd.Series(dtype=float)
    win_rates = _float_series(sweep_df[win_rate_col]) if win_rate_col in sweep_df.columns else pd.Series(dtype=float)

    sweep_df = sweep_df.copy()
    sweep_df["_ret"] = returns
    sweep_df["_dd"] = drawdowns
    sweep_df["_wr"] = win_rates

    agg = {
        "_ret": ["mean", "median", "std", "count"],
        "_dd": ["mean", "std"],
        "_wr": ["mean", "std"],
    }
    grouped = sweep_df.groupby(param_cols, dropna=False).agg(agg)
    grouped.columns = ["_".join(c).strip("_") for c in grouped.columns]
    grouped = grouped.reset_index()

    rename = {
        "ret_mean": "mean_return",
        "ret_median": "median_return",
        "ret_std": "return_std",
        "ret_count": "n_observations",
        "dd_mean": "mean_drawdown",
        "dd_std": "drawdown_std",
        "wr_mean": "mean_win_rate",
        "wr_std": "win_rate_std",
    }
    for k, v in rename.items():
        if k in grouped.columns:
            grouped = grouped.rename(columns={k: v})

    return_std = grouped.get("return_std")
    dd_std = grouped.get("drawdown_std")
    mean_ret = grouped.get("mean_return")
    if return_std is None:
        return_std = pd.Series(0.0, index=grouped.index)
    if dd_std is None:
        dd_std = pd.Series(0.0, index=grouped.index)
    dd_std_abs = dd_std.abs()
    denom = 1.0 + return_std.fillna(0) + dd_std_abs.fillna(0)
    denom = denom.replace(0, float("nan"))
    if mean_ret is not None:
        grouped["robustness_score"] = mean_ret / denom
    else:
        grouped["robustness_score"] = float("nan")
    grouped["timestamp"] = datetime.now(timezone.utc).isoformat()
    return grouped


def run_parameter_robustness_analysis(
    results_dir: Union[Path, str] = DEFAULT_RESEARCH_OUTPUT_DIR,
    sweep_file: str = "parameter_sweep_results.csv",
    output_file: str = "parameter_robustness.csv",
    experiment_id: Optional[str] = None,
    strategy_name: Optional[str] = None,
) -> pd.DataFrame:
    """parameter_sweep_results.csv okuyup parameter_robustness.csv yazar."""
    results_dir = Path(results_dir)
    df = _safe_read_csv(results_dir / sweep_file)
    out = parameter_robustness_analysis(df)
    if not out.empty:
        out.insert(0, "experiment_id", experiment_id or (df["experiment_id"].iloc[0] if "experiment_id" in df.columns else "sweep"))
        out.insert(1, "strategy_name", strategy_name or (df["strategy_name"].iloc[0] if "strategy_name" in df.columns else "default"))
        param_cols = [c for c in PARAM_COLUMNS if c in out.columns]
        out["parameters"] = out.apply(lambda r: ",".join(f"{c}={r[c]}" for c in param_cols), axis=1)
        results_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(results_dir / output_file, index=False)
        logger.info("Parameter robustness yazıldı: %s", results_dir / output_file)
        try:
            from .experiment_registry import PIPELINE_MODE_ROBUSTNESS, register_experiment
            register_experiment(
                PIPELINE_MODE_ROBUSTNESS,
                research_results_dir=results_dir,
                experiment_id=experiment_id,
                strategy_name=strategy_name,
            )
        except Exception:  # pylint: disable=broad-except
            pass
    return out


# ---------------------------------------------------------------------------
# Regime detection
# ---------------------------------------------------------------------------


def detect_market_regimes(
    price_series: pd.Series,
    sma_period: int = 200,
    vol_window: int = 20,
    vol_high_percentile: float = 75.0,
    vol_low_percentile: float = 25.0,
) -> pd.DataFrame:
    """
    Fiyat serisine göre rejim etiketleri üretir.
    price_series: DatetimeIndex indeksli kapanış fiyatı (veya tek kolon).
    trend: fiyat > SMA(sma_period)
    range: fiyat <= SMA(sma_period)
    volatility: getiri serisinin rolling(vol_window).std() ile yüksek/düşük yüzdelik dilim.
    """
    if price_series is None or (hasattr(price_series, "empty") and price_series.empty):
        return pd.DataFrame(columns=["date", "regime_trend", "regime_volatility"])
    if isinstance(price_series, pd.DataFrame):
        if "Close" in price_series.columns:
            prices = price_series["Close"]
        else:
            prices = price_series.iloc[:, 0]
    else:
        prices = price_series
    prices = prices.sort_index()
    sma = prices.rolling(window=min(sma_period, len(prices)), min_periods=1).mean()
    trend = (prices > sma).map({True: REGIME_TREND, False: REGIME_RANGE})
    returns = prices.pct_change().dropna()
    vol = returns.rolling(window=min(vol_window, len(returns)), min_periods=1).std()
    vol_high = vol.quantile(vol_high_percentile / 100.0)
    vol_low = vol.quantile(vol_low_percentile / 100.0)
    vol_regime = vol.apply(lambda v: REGIME_HIGH_VOL if v >= vol_high else (REGIME_LOW_VOL if v <= vol_low else None))
    out = pd.DataFrame({"regime_trend": trend, "regime_volatility": vol_regime}, index=prices.index)
    out.index.name = "date"
    return out.reset_index()


def _trade_return_series(trades: pd.DataFrame) -> pd.Series:
    """Trade tablosundan getiri serisi türetir: return_pct, realized_return veya (exit-entry)/entry."""
    for col in ("return_pct", "realized_return", "return"):
        if col in trades.columns:
            return _float_series(trades[col])
    if "entry_price" in trades.columns and "exit_price" in trades.columns:
        entry = _float_series(trades["entry_price"])
        exit_p = _float_series(trades["exit_price"])
        return (exit_p - entry) / entry.replace(0, float("nan"))
    return pd.Series(dtype=float)


def regime_performance_analysis(
    equity_curve_df: pd.DataFrame,
    trade_history_df: pd.DataFrame,
    regime_df: Optional[pd.DataFrame] = None,
    date_col: str = "date",
    equity_col: str = "equity",
    entry_date_col: str = "entry_date",
    exit_date_col: str = "exit_date",
    return_pct_col: Optional[str] = None,
    experiment_id: Optional[str] = None,
    strategy_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Rejim bazında performans metrikleri (total_trades, win_rate, average_trade_return,
    cumulative_return, max_drawdown). regime_df yoksa tek satır "all" rejimi.
    """
    rows: List[Dict[str, Any]] = []
    if regime_df is None or regime_df.empty:
        regime_df = None

    def metrics_for_trades(trades: pd.DataFrame, label: str) -> Dict[str, Any]:
        if trades.empty:
            return {
                "regime": label,
                "total_trades": 0,
                "win_rate": 0.0,
                "average_trade_return": 0.0,
                "cumulative_return": 0.0,
                "max_drawdown": 0.0,
            }
        n = len(trades)
        if return_pct_col and return_pct_col in trades.columns:
            rets = _float_series(trades[return_pct_col])
        else:
            rets = _trade_return_series(trades)
        rets = rets.dropna()
        nn = len(rets)
        win_rate = float((rets > 0).sum() / nn) if nn else 0.0
        avg_ret = float(rets.mean()) if nn else 0.0
        cum = float((1 + rets).prod() - 1.0) if nn else 0.0
        eq = equity_curve_df
        if not eq.empty and equity_col in eq.columns and date_col in eq.columns:
            eq = eq.copy()
            eq[date_col] = pd.to_datetime(eq[date_col], errors="coerce")
            eq = eq.dropna(subset=[date_col])
            eq = eq.set_index(date_col).sort_index()
            if equity_col in eq.columns:
                eq_ser = eq[equity_col].astype(float)
                run = eq_ser.cummax()
                dd = (eq_ser - run) / run.replace(0, float("nan"))
                max_dd = float(dd.min()) if len(dd) else 0.0
            else:
                max_dd = 0.0
        else:
            max_dd = 0.0
        return {
            "regime": label,
            "total_trades": n,
            "win_rate": win_rate,
            "average_trade_return": avg_ret,
            "cumulative_return": cum,
            "max_drawdown": max_dd,
        }

    if trade_history_df.empty:
        rows.append(metrics_for_trades(trade_history_df, "all"))
    elif regime_df is None or regime_df.empty:
        rows.append(metrics_for_trades(trade_history_df, "all"))
    else:
        if entry_date_col not in trade_history_df.columns:
            entry_date_col = [c for c in trade_history_df.columns if "entry" in c.lower() and "date" in c.lower()]
            entry_date_col = entry_date_col[0] if entry_date_col else "entry_date"
        trade_history_df = trade_history_df.copy()
        trade_history_df["_entry"] = pd.to_datetime(trade_history_df[entry_date_col], errors="coerce")
        regime_df = regime_df.copy()
        regime_df["date"] = pd.to_datetime(regime_df["date"], errors="coerce")
        # regime_engine çıktısı (combined_regime / trend_regime) veya eski regime_trend
        group_col = "combined_regime" if "combined_regime" in regime_df.columns else "trend_regime" if "trend_regime" in regime_df.columns else "regime_trend"
        for regime_val in regime_df[group_col].dropna().unique().tolist():
            regime_dates = set(regime_df[regime_df[group_col] == regime_val]["date"].dt.normalize().astype(str))
            mask = trade_history_df["_entry"].astype(str).str[:10].isin(regime_dates)
            subset = trade_history_df[mask]
            rows.append(metrics_for_trades(subset, str(regime_val)))
        rows.append(metrics_for_trades(trade_history_df, "all"))

    out = pd.DataFrame(rows)
    out["timestamp"] = datetime.now(timezone.utc).isoformat()
    if experiment_id is not None:
        out.insert(0, "experiment_id", experiment_id)
    if strategy_name is not None:
        out.insert(1, "strategy_name", strategy_name)
    return out


def run_regime_performance_analysis(
    equity_curve_path: Union[Path, str],
    trade_history_path: Union[Path, str],
    spy_prices_path: Optional[Union[Path, str]] = None,
    results_dir: Union[Path, str] = DEFAULT_RESEARCH_OUTPUT_DIR,
    output_file: str = "regime_analysis.csv",
    experiment_id: Optional[str] = None,
    strategy_name: Optional[str] = None,
) -> pd.DataFrame:
    """daily_equity_curve ve trade_history ile regime_analysis.csv yazar. Rejim: önce market_regime_series.csv (regime_engine), yoksa SPY ile detect_market_regimes."""
    results_dir = Path(results_dir)
    equity_df = _safe_read_csv(equity_curve_path)
    hist_df = _safe_read_csv(trade_history_path)
    regime_df = None
    # regime_engine çıktısı varsa tek kaynak olarak kullan
    shared_regime_path = results_dir / "market_regime_series.csv"
    if shared_regime_path.exists() and shared_regime_path.stat().st_size > 0:
        regime_df = _safe_read_csv(shared_regime_path)
    if (regime_df is None or regime_df.empty) and spy_prices_path and Path(spy_prices_path).exists():
        spy_df = _safe_read_csv(spy_prices_path)
        if not spy_df.empty:
            date_col = "date" if "date" in spy_df.columns else spy_df.columns[0]
            close_col = "Close" if "Close" in spy_df.columns else "Adj Close" if "Adj Close" in spy_df.columns else spy_df.columns[-1]
            spy_df = spy_df.set_index(pd.to_datetime(spy_df[date_col]))
            regime_df = detect_market_regimes(spy_df[close_col])
    out = regime_performance_analysis(
        equity_df, hist_df, regime_df,
        experiment_id=experiment_id or "single",
        strategy_name=strategy_name or "default",
    )
    if not out.empty:
        results_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(results_dir / output_file, index=False)
        logger.info("Regime analysis yazıldı: %s", results_dir / output_file)
    try:
        from .experiment_registry import PIPELINE_MODE_ROBUSTNESS, register_experiment
        register_experiment(
            PIPELINE_MODE_ROBUSTNESS,
            research_results_dir=results_dir,
            experiment_id=experiment_id,
            strategy_name=strategy_name,
        )
    except Exception:  # pylint: disable=broad-except
        pass
    return out


# ---------------------------------------------------------------------------
# Stability metrics
# ---------------------------------------------------------------------------


def strategy_stability_metrics(
    equity_curve_df: pd.DataFrame,
    equity_col: str = "equity",
    date_col: str = "date",
    return_col: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Tek bir equity curve için stability metrikleri.
    equity_volatility: equity getirilerinin std.
    drawdown_volatility: drawdown serisinin std.
    stability_score = cumulative_return / (1 + max_drawdown + equity_volatility)
    """
    if equity_curve_df.empty or equity_col not in equity_curve_df.columns:
        return {
            "cumulative_return": 0.0,
            "max_drawdown": 0.0,
            "equity_volatility": 0.0,
            "drawdown_volatility": 0.0,
            "stability_score": 0.0,
        }
    df = equity_curve_df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    eq = _float_series(df[equity_col])
    if eq.isna().all() or len(eq) < 2:
        return {
            "cumulative_return": 0.0,
            "max_drawdown": 0.0,
            "equity_volatility": 0.0,
            "drawdown_volatility": 0.0,
            "stability_score": 0.0,
        }
    init = eq.iloc[0]
    cum_return = float(eq.iloc[-1] / init - 1.0) if init and init != 0 else 0.0
    run_max = eq.cummax()
    dd = (eq - run_max) / run_max.replace(0, float("nan"))
    max_dd = float(dd.min()) if len(dd) else 0.0
    rets = eq.pct_change().dropna()
    equity_vol = float(rets.std()) if len(rets) else 0.0
    dd_vol = float(dd.std()) if len(dd) else 0.0
    denom = 1.0 + abs(max_dd) + equity_vol
    stability_score = cum_return / denom if denom else 0.0
    return {
        "cumulative_return": cum_return,
        "max_drawdown": max_dd,
        "equity_volatility": equity_vol,
        "drawdown_volatility": dd_vol,
        "stability_score": stability_score,
    }


def run_stability_scores(
    equity_curve_path: Union[Path, str],
    results_dir: Union[Path, str] = DEFAULT_RESEARCH_OUTPUT_DIR,
    output_file: str = "stability_scores.csv",
    experiment_id: Optional[str] = None,
    strategy_name: Optional[str] = None,
) -> pd.DataFrame:
    """Tek bir equity curve için stability_scores.csv satırı yazar."""
    results_dir = Path(results_dir)
    equity_df = _safe_read_csv(equity_curve_path)
    metrics = strategy_stability_metrics(equity_df)
    row = {
        "experiment_id": experiment_id or "single",
        "strategy_name": strategy_name or "default",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **metrics,
    }
    out = pd.DataFrame([row])
    results_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(results_dir / output_file, index=False)
    logger.info("Stability scores yazıldı: %s", results_dir / output_file)
    try:
        from .experiment_registry import PIPELINE_MODE_ROBUSTNESS, register_experiment
        register_experiment(
            PIPELINE_MODE_ROBUSTNESS,
            research_results_dir=results_dir,
            experiment_id=experiment_id,
            strategy_name=strategy_name,
        )
    except Exception:  # pylint: disable=broad-except
        pass
    return out


# ---------------------------------------------------------------------------
# Optional plotting (matplotlib)
# ---------------------------------------------------------------------------


def plot_equity_by_regime(
    equity_curve_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    output_path: Union[Path, str],
    equity_col: str = "equity",
    date_col: str = "date",
    regime_col: str = "regime_trend",
) -> None:
    """Rejim renkleriyle equity eğrisi çizer."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib yok, plot atlanıyor")
        return
    if equity_curve_df.empty or regime_df.empty:
        return
    eq = equity_curve_df.copy()
    eq[date_col] = pd.to_datetime(eq[date_col], errors="coerce")
    eq = eq.dropna(subset=[date_col]).sort_values(date_col)
    reg = regime_df.copy()
    reg[date_col] = pd.to_datetime(reg[date_col], errors="coerce")
    reg = reg.set_index(date_col)
    eq = eq.set_index(date_col)
    if regime_col not in reg.columns:
        return
    eq = eq.join(reg[[regime_col]], how="left")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    for regime_val in eq[regime_col].dropna().unique():
        mask = eq[regime_col] == regime_val
        ax.plot(eq.index[mask], eq.loc[mask, equity_col], label=str(regime_val), alpha=0.8)
    ax.legend()
    ax.set_ylabel(equity_col)
    ax.set_title("Equity by regime")
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    logger.info("Plot kaydedildi: %s", output_path)


def plot_parameter_heatmap(
    robustness_df: pd.DataFrame,
    output_path: Union[Path, str],
    x_param: str = "breakout_lookback",
    y_param: str = "volume_spike_multiplier",
    value_col: str = "robustness_score",
) -> None:
    """İki parametreye göre robustness_score ısı haritası."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib yok, plot atlanıyor")
        return
    if robustness_df.empty or x_param not in robustness_df.columns or y_param not in robustness_df.columns:
        return
    pivot = robustness_df.pivot_table(index=y_param, columns=x_param, values=value_col, aggfunc="mean")
    if pivot.empty:
        return
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(pivot.fillna(0).values, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel(x_param)
    ax.set_ylabel(y_param)
    ax.set_title("Robustness score heatmap")
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    logger.info("Plot kaydedildi: %s", output_path)


def plot_robustness_surface(
    robustness_df: pd.DataFrame,
    output_path: Union[Path, str],
    x_param: str = "breakout_lookback",
    y_param: str = "volume_spike_multiplier",
    value_col: str = "robustness_score",
) -> None:
    """İki parametreye göre robustness_score yüzey/contour çizer."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib yok, plot atlanıyor")
        return
    if robustness_df.empty or x_param not in robustness_df.columns or y_param not in robustness_df.columns:
        return
    pivot = robustness_df.pivot_table(index=y_param, columns=x_param, values=value_col, aggfunc="mean")
    if pivot.empty or pivot.size < 4:
        return
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    X = range(len(pivot.columns))
    Y = range(len(pivot.index))
    Z = pivot.fillna(0).values
    ax.contourf(X, Y, Z, levels=12, cmap="RdYlGn")
    ax.set_xticks(X)
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(Y)
    ax.set_yticklabels(pivot.index)
    ax.set_xlabel(x_param)
    ax.set_ylabel(y_param)
    ax.set_title("Robustness score surface")
    fig.colorbar(ax.collections[0], ax=ax, label=value_col)
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    logger.info("Plot kaydedildi: %s", output_path)
