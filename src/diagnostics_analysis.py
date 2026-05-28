# -*- coding: utf-8 -*-
"""
Phase 7: Advanced Diagnostics & Attribution.

Mevcut çıktılar (trade_history, daily_equity_curve vb.) üzerinde katkı, drawdown bölümleri,
performans dağılımı ve aykırı değer bağımlılığı analizi. Simülasyon çalıştırmaz.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_RESEARCH_OUTPUT_DIR = Path("outputs/research_results")
RETURN_COLUMN_CANDIDATES = ("realized_return", "return_pct", "return")
HOLDING_BUCKETS = [(1, 3), (4, 7), (8, 14), (15, 9999)]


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


def _detect_return_column(df: pd.DataFrame) -> Optional[str]:
    for col in RETURN_COLUMN_CANDIDATES:
        if col in df.columns:
            return col
    return None


def _holding_bucket_label(days: float) -> str:
    if pd.isna(days):
        return "unknown"
    d = int(days)
    for lo, hi in HOLDING_BUCKETS:
        if lo <= d <= hi:
            return f"{lo}-{hi}" if hi < 9999 else "15+"
    return "15+"


# ---------------------------------------------------------------------------
# 1) Trade contribution analysis
# ---------------------------------------------------------------------------


def trade_contribution_analysis(
    trade_df: pd.DataFrame,
    return_col: Optional[str] = None,
    entry_date_col: str = "entry_date",
    exit_date_col: str = "exit_date",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Her trade için katkı sıralaması ve özet metrikler.
    Döndürür: (contributions_df, summary_dict).
    """
    if trade_df.empty:
        return pd.DataFrame(columns=[
            "ticker", "entry_date", "exit_date", "realized_return", "realized_pnl",
            "contribution_rank", "contribution_sign", "holding_days", "exit_reason",
        ]), {"top_5_trade_contribution_share": 0.0, "top_10_trade_contribution_share": 0.0}

    ret_col = return_col or _detect_return_column(trade_df)
    if ret_col is None:
        if "entry_price" in trade_df.columns and "exit_price" in trade_df.columns:
            trade_df = trade_df.copy()
            trade_df["_ret"] = (trade_df["exit_price"].astype(float) - trade_df["entry_price"].astype(float)) / trade_df["entry_price"].astype(float).replace(0, float("nan"))
            ret_col = "_ret"
        else:
            return pd.DataFrame(), {"top_5_trade_contribution_share": 0.0, "top_10_trade_contribution_share": 0.0}

    df = trade_df.copy()
    df["_ret"] = _float_series(df[ret_col])
    df = df.dropna(subset=["_ret"])
    if df.empty:
        return pd.DataFrame(), {"top_5_trade_contribution_share": 0.0, "top_10_trade_contribution_share": 0.0}

    total_return = (1 + df["_ret"]).prod() - 1.0
    df["_contrib"] = df["_ret"]
    df = df.sort_values("_contrib", ascending=False).reset_index(drop=True)
    df["contribution_rank"] = range(1, len(df) + 1)
    df["contribution_sign"] = df["_contrib"].apply(lambda x: "positive" if x > 0 else "negative")

    realized_pnl = None
    if "entry_price" in df.columns and "exit_price" in df.columns:
        try:
            entry = _float_series(df["entry_price"])
            exit_p = _float_series(df["exit_price"])
            df["realized_pnl"] = (exit_p - entry) * (df.get("position_weight", 1.0) if "position_weight" in df.columns else 1.0)
        except Exception:  # pylint: disable=broad-except
            pass
    df["realized_return"] = df["_ret"]
    if "realized_pnl" not in df.columns and "entry_price" in df.columns and "exit_price" in df.columns:
        try:
            entry = _float_series(df["entry_price"])
            exit_p = _float_series(df["exit_price"])
            df["realized_pnl"] = (exit_p - entry)
        except Exception:  # pylint: disable=broad-except
            pass
    out = df[["ticker", "contribution_rank", "contribution_sign", "realized_return"]].copy()
    out["entry_date"] = df[entry_date_col] if entry_date_col in df.columns else None
    out["exit_date"] = df[exit_date_col] if exit_date_col in df.columns else None
    if "realized_pnl" in df.columns:
        out["realized_pnl"] = df["realized_pnl"]
    if "holding_days" in df.columns:
        out["holding_days"] = df["holding_days"]
    if "exit_reason" in df.columns:
        out["exit_reason"] = df["exit_reason"]
    out = out[["ticker", "entry_date", "exit_date", "realized_return"] + [c for c in ["realized_pnl", "contribution_rank", "contribution_sign", "holding_days", "exit_reason"] if c in out.columns]]

    contrib_abs = df["_contrib"].abs()
    contrib_sum_abs = contrib_abs.sum()
    top5_share = float(contrib_abs.head(5).sum() / contrib_sum_abs) if contrib_sum_abs and contrib_sum_abs != 0 else 0.0
    top10_share = float(contrib_abs.head(10).sum() / contrib_sum_abs) if contrib_sum_abs and contrib_sum_abs != 0 else 0.0
    summary = {"top_5_trade_contribution_share": top5_share, "top_10_trade_contribution_share": top10_share}
    return out, summary


# ---------------------------------------------------------------------------
# 2) Drawdown episode analysis
# ---------------------------------------------------------------------------


def drawdown_episode_analysis(
    equity_df: pd.DataFrame,
    date_col: str = "date",
    equity_col: str = "equity",
    min_drawdown_pct: float = 0.01,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Günlük equity eğrisinden drawdown bölümlerini tespit eder.
    Döndürür: (episodes_df, summary_dict).
    """
    if equity_df.empty or equity_col not in equity_df.columns:
        return pd.DataFrame(columns=[
            "episode_id", "peak_date", "trough_date", "recovery_date", "drawdown_pct",
            "drawdown_days", "recovery_days", "recovered_flag",
        ]), {"max_drawdown_episode_depth": 0.0, "average_drawdown_duration": 0.0, "unrecovered_drawdown_count": 0}

    df = equity_df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
    eq = _float_series(df[equity_col])
    if eq.isna().all() or len(eq) < 2:
        return pd.DataFrame(), {"max_drawdown_episode_depth": 0.0, "average_drawdown_duration": 0.0, "unrecovered_drawdown_count": 0}

    run_max = eq.cummax()
    dd_pct = (eq - run_max) / run_max.replace(0, float("nan"))
    df["_dd"] = dd_pct
    df["_peak"] = run_max

    episodes: List[Dict[str, Any]] = []
    i = 0
    while i < len(df):
        if dd_pct.iloc[i] > -min_drawdown_pct:
            i += 1
            continue
        peak_idx = eq.iloc[: i + 1].idxmax()
        if hasattr(peak_idx, "__iter__") and not isinstance(peak_idx, (int, float)):
            peak_idx = peak_idx[0] if len(peak_idx) else i
        peak_date = df[date_col].iloc[peak_idx]
        peak_val = float(eq.iloc[peak_idx])
        trough_idx = i
        trough_val = float(eq.iloc[i])
        j = i + 1
        while j < len(df):
            if float(eq.iloc[j]) < trough_val:
                trough_val = float(eq.iloc[j])
                trough_idx = j
            if float(eq.iloc[j]) >= peak_val:
                recovery_date = df[date_col].iloc[j]
                trough_date = df[date_col].iloc[trough_idx]
                drawdown_pct = (trough_val - peak_val) / peak_val if peak_val != 0 else 0
                drawdown_days = (pd.Timestamp(trough_date) - pd.Timestamp(peak_date)).days
                recovery_days = (pd.Timestamp(recovery_date) - pd.Timestamp(trough_date)).days
                episodes.append({
                    "episode_id": len(episodes) + 1,
                    "peak_date": peak_date,
                    "trough_date": trough_date,
                    "recovery_date": recovery_date,
                    "drawdown_pct": drawdown_pct,
                    "drawdown_days": drawdown_days,
                    "recovery_days": recovery_days,
                    "recovered_flag": True,
                })
                i = j + 1
                break
            j += 1
        else:
            trough_date = df[date_col].iloc[trough_idx]
            drawdown_pct = (trough_val - peak_val) / peak_val if peak_val != 0 else 0
            drawdown_days = (pd.Timestamp(trough_date) - pd.Timestamp(peak_date)).days
            episodes.append({
                "episode_id": len(episodes) + 1,
                "peak_date": peak_date,
                "trough_date": trough_date,
                "recovery_date": None,
                "drawdown_pct": drawdown_pct,
                "drawdown_days": drawdown_days,
                "recovery_days": None,
                "recovered_flag": False,
            })
            i = j

    out = pd.DataFrame(episodes)
    if out.empty:
        summary = {"max_drawdown_episode_depth": 0.0, "average_drawdown_duration": 0.0, "unrecovered_drawdown_count": 0}
    else:
        summary = {
            "max_drawdown_episode_depth": float(out["drawdown_pct"].min()) if "drawdown_pct" in out.columns else 0.0,
            "average_drawdown_duration": float(out["drawdown_days"].mean()) if "drawdown_days" in out.columns else 0.0,
            "unrecovered_drawdown_count": int((out["recovered_flag"] == False).sum()),
        }
    return out, summary


# ---------------------------------------------------------------------------
# 3) Performance breakdown analysis
# ---------------------------------------------------------------------------


def performance_breakdown_analysis(
    trade_df: pd.DataFrame,
    return_col: Optional[str] = None,
    breakdown_types: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    ticker, exit_reason, holding_days_bucket bazında performans dağılımı.
    """
    if trade_df.empty:
        return pd.DataFrame(columns=["breakdown_type", "breakdown_value", "total_trades", "win_rate", "average_return", "median_return", "cumulative_return"])

    ret_col = return_col or _detect_return_column(trade_df)
    if ret_col is None and "entry_price" in trade_df.columns and "exit_price" in trade_df.columns:
        trade_df = trade_df.copy()
        trade_df["_ret"] = (trade_df["exit_price"].astype(float) - trade_df["entry_price"].astype(float)) / trade_df["entry_price"].astype(float).replace(0, float("nan"))
        ret_col = "_ret"
    elif ret_col:
        trade_df = trade_df.copy()
        trade_df["_ret"] = _float_series(trade_df[ret_col])
    else:
        return pd.DataFrame()

    df = trade_df.dropna(subset=["_ret"])
    if df.empty:
        return pd.DataFrame()

    if "holding_days" in df.columns:
        df = df.copy()
        df["holding_days_bucket"] = df["holding_days"].astype(float).map(_holding_bucket_label)

    types = breakdown_types or ["ticker", "exit_reason", "holding_days_bucket"]
    rows: List[Dict[str, Any]] = []
    for btype in types:
        col = btype if btype in df.columns else ("holding_days_bucket" if btype == "holding_days_bucket" else None)
        if col is None or col not in df.columns:
            continue
        for val, grp in df.groupby(col, dropna=False):
            rets = grp["_ret"]
            n = len(rets)
            if n == 0:
                continue
            cum = float((1 + rets).prod() - 1.0)
            rows.append({
                "breakdown_type": btype,
                "breakdown_value": str(val) if pd.notna(val) else "unknown",
                "total_trades": n,
                "win_rate": float((rets > 0).sum() / n),
                "average_return": float(rets.mean()),
                "median_return": float(rets.median()),
                "cumulative_return": cum,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4) Outlier dependency analysis
# ---------------------------------------------------------------------------


def outlier_dependency_analysis(
    trade_df: pd.DataFrame,
    return_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Top 1/3/5/10 trade'ın toplam getiriye katkı payı ve onlar hariç kalan getiri.
    """
    if trade_df.empty:
        return pd.DataFrame(columns=[
            "top_1_share", "top_3_share", "top_5_share", "top_10_share",
            "return_excluding_top_1", "return_excluding_top_3", "return_excluding_top_5", "concentration_ratio",
        ]), {}

    ret_col = return_col or _detect_return_column(trade_df)
    if ret_col is None and "entry_price" in trade_df.columns and "exit_price" in trade_df.columns:
        trade_df = trade_df.copy()
        trade_df["_ret"] = (trade_df["exit_price"].astype(float) - trade_df["entry_price"].astype(float)) / trade_df["entry_price"].astype(float).replace(0, float("nan"))
        ret_col = "_ret"
    elif ret_col:
        trade_df = trade_df.copy()
        trade_df["_ret"] = _float_series(trade_df[ret_col])
    else:
        return pd.DataFrame(), {}

    df = trade_df.dropna(subset=["_ret"])
    if df.empty or len(df) < 2:
        return pd.DataFrame(), {}

    total_cum = float((1 + df["_ret"]).prod() - 1.0)
    sorted_rets = df["_ret"].sort_values(ascending=False)
    sum_abs = sorted_rets.abs().sum()
    if sum_abs == 0:
        top_1 = top_3 = top_5 = top_10 = 0.0
    else:
        top_1 = float(sorted_rets.iloc[:1].sum() / sum_abs) if len(sorted_rets) >= 1 else 0.0
        top_3 = float(sorted_rets.iloc[:3].sum() / sum_abs) if len(sorted_rets) >= 3 else float(sorted_rets.sum() / sum_abs)
        top_5 = float(sorted_rets.iloc[:5].sum() / sum_abs) if len(sorted_rets) >= 5 else float(sorted_rets.sum() / sum_abs)
        top_10 = float(sorted_rets.iloc[: min(10, len(sorted_rets))].sum() / sum_abs)

    def return_excluding_top(k: int) -> float:
        if k >= len(sorted_rets):
            return 0.0
        rest = sorted_rets.iloc[k:]
        return float((1 + rest).prod() - 1.0)

    ret_ex_1 = return_excluding_top(1)
    ret_ex_3 = return_excluding_top(3)
    ret_ex_5 = return_excluding_top(5)
    concentration_ratio = top_5 if top_5 is not None else 0.0

    out = pd.DataFrame([{
        "top_1_share": top_1,
        "top_3_share": top_3,
        "top_5_share": top_5,
        "top_10_share": top_10,
        "return_excluding_top_1": ret_ex_1,
        "return_excluding_top_3": ret_ex_3,
        "return_excluding_top_5": ret_ex_5,
        "concentration_ratio": concentration_ratio,
        "total_cumulative_return": total_cum,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }])
    summary = {"total_cumulative_return": total_cum, "concentration_ratio": concentration_ratio}
    return out, summary


# ---------------------------------------------------------------------------
# 5) Strategy attribution (Phase 8)
# ---------------------------------------------------------------------------


def strategy_attribution_analysis(
    trade_df: pd.DataFrame,
    execution_log: Optional[pd.DataFrame] = None,
    strategy_weights: Optional[Dict[str, float]] = None,
    return_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Strateji bazında total_trades, win_rate, average_return, cumulative_return, max_drawdown, contribution_to_portfolio_return.
    trade_df'te strategy_name yoksa execution_log'dan FILLED sayısı ve notional payı ile basit satır üretir.
    """
    out_cols = [
        "strategy_name", "total_trades", "win_rate", "average_return", "median_return",
        "cumulative_return", "max_drawdown", "contribution_to_portfolio_return", "timestamp",
    ]
    if trade_df.empty and (execution_log is None or execution_log.empty):
        return pd.DataFrame(columns=out_cols)

    ts = datetime.now(timezone.utc).isoformat()
    if not trade_df.empty and "strategy_name" in trade_df.columns:
        ret_col = return_col or _detect_return_column(trade_df)
        if ret_col is None and "entry_price" in trade_df.columns and "exit_price" in trade_df.columns:
            trade_df = trade_df.copy()
            trade_df["_ret"] = (trade_df["exit_price"].astype(float) - trade_df["entry_price"].astype(float)) / trade_df["entry_price"].astype(float).replace(0, float("nan"))
            ret_col = "_ret"
        elif ret_col:
            trade_df = trade_df.copy()
            trade_df["_ret"] = _float_series(trade_df[ret_col])
        else:
            return pd.DataFrame(columns=out_cols)
        trade_df = trade_df.dropna(subset=["_ret"])
        rows = []
        total_cum = float((1 + trade_df["_ret"]).prod() - 1.0) if len(trade_df) else 0.0
        for strategy_name, grp in trade_df.groupby("strategy_name", dropna=False):
            rets = grp["_ret"]
            n = len(rets)
            if n == 0:
                continue
            cum = float((1 + rets).prod() - 1.0)
            w = float(strategy_weights.get(strategy_name, 1.0)) if strategy_weights else 1.0
            contrib = cum * w if total_cum != 0 else (cum if abs(total_cum) < 1e-12 else 0.0)
            rows.append({
                "strategy_name": str(strategy_name) if pd.notna(strategy_name) else "default",
                "total_trades": n,
                "win_rate": float((rets > 0).sum() / n),
                "average_return": float(rets.mean()),
                "median_return": float(rets.median()),
                "cumulative_return": cum,
                "max_drawdown": float("nan"),
                "contribution_to_portfolio_return": contrib,
                "timestamp": ts,
            })
        return pd.DataFrame(rows)[out_cols] if rows else pd.DataFrame(columns=out_cols)

    if execution_log is not None and not execution_log.empty and "strategy_name" in execution_log.columns:
        filled = execution_log[execution_log["execution_status"].astype(str).str.upper() == "FILLED"].copy()
        if filled.empty:
            return pd.DataFrame(columns=out_cols)
        if "notional" not in filled.columns and "filled_shares" in filled.columns and "effective_fill_price" in filled.columns:
            filled["notional"] = pd.to_numeric(filled["filled_shares"], errors="coerce") * pd.to_numeric(filled["effective_fill_price"], errors="coerce")
        total_notional = float(filled["notional"].sum()) if "notional" in filled.columns else 1.0
        if total_notional == 0:
            total_notional = 1.0
        rows = []
        for strategy_name, grp in filled.groupby("strategy_name", dropna=False):
            n = len(grp)
            notional = float(grp["notional"].sum()) if "notional" in grp.columns else 0.0
            contrib = notional / total_notional if total_notional and total_notional != 0 else 0.0
            rows.append({
                "strategy_name": str(strategy_name) if pd.notna(strategy_name) else "default",
                "total_trades": n,
                "win_rate": float("nan"),
                "average_return": float("nan"),
                "median_return": float("nan"),
                "cumulative_return": float("nan"),
                "max_drawdown": float("nan"),
                "contribution_to_portfolio_return": contrib,
                "timestamp": ts,
            })
        return pd.DataFrame(rows)[out_cols] if rows else pd.DataFrame(columns=out_cols)
    return pd.DataFrame(columns=out_cols)


# ---------------------------------------------------------------------------
# 6) Full diagnostics runner
# ---------------------------------------------------------------------------


def run_full_diagnostics(
    trade_history_path: Optional[Union[Path, str]] = None,
    daily_equity_curve_path: Optional[Union[Path, str]] = None,
    execution_log_path: Optional[Union[Path, str]] = None,
    results_dir: Union[Path, str] = DEFAULT_RESEARCH_OUTPUT_DIR,
    experiment_id: Optional[str] = None,
    strategy_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Mevcut çıktıları yükleyip tüm tanılama analizlerini çalıştırır; CSV yazar.
    Phase 8: execution_log_path ve strategy_weights verilirse strategy_attribution.csv yazar.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "experiment_id": experiment_id or "default",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "trade_contributions_written": False,
        "drawdown_episodes_written": False,
        "performance_breakdowns_written": False,
        "outlier_dependency_written": False,
        "strategy_attribution_written": False,
        "notes": [],
    }

    trade_path = trade_history_path or results_dir.parent / "paper_trading" / "trade_history.csv"
    if not Path(trade_path).exists():
        trade_path = results_dir / "trade_history.csv"
    if not Path(trade_path).exists():
        summary["notes"].append("trade_history.csv bulunamadı; trade ve outlier analizleri atlandı.")
    else:
        trade_df = _safe_read_csv(trade_path)
        if not trade_df.empty:
            contrib_df, contrib_summary = trade_contribution_analysis(trade_df)
            if not contrib_df.empty:
                out_path = results_dir / "trade_contributions.csv"
                contrib_df.to_csv(out_path, index=False)
                summary["trade_contributions_written"] = True
                summary["top_5_trade_contribution_share"] = contrib_summary.get("top_5_trade_contribution_share")
                summary["top_10_trade_contribution_share"] = contrib_summary.get("top_10_trade_contribution_share")

            breakdown_df = performance_breakdown_analysis(trade_df)
            if not breakdown_df.empty:
                (results_dir / "performance_breakdowns.csv").write_text(breakdown_df.to_csv(index=False), encoding="utf-8")
                summary["performance_breakdowns_written"] = True

            outlier_df, _ = outlier_dependency_analysis(trade_df)
            if not outlier_df.empty:
                (results_dir / "outlier_dependency.csv").write_text(outlier_df.to_csv(index=False), encoding="utf-8")
                summary["outlier_dependency_written"] = True

            exec_path = execution_log_path or results_dir.parent / "paper_trading" / "execution_log.csv"
            if not Path(exec_path).exists():
                exec_path = results_dir.parent / "paper_trading" / "execution_log.csv"
            exec_df = _safe_read_csv(exec_path) if Path(exec_path).exists() else pd.DataFrame()
            attr_df = strategy_attribution_analysis(trade_df, execution_log=exec_df, strategy_weights=strategy_weights)
            if not attr_df.empty:
                (results_dir / "strategy_attribution.csv").write_text(attr_df.to_csv(index=False), encoding="utf-8")
                summary["strategy_attribution_written"] = True
        else:
            summary["notes"].append("trade_history boş; trade analizleri atlandı.")

    if not summary.get("strategy_attribution_written"):
        exec_path = execution_log_path or results_dir.parent / "paper_trading" / "execution_log.csv"
        if not Path(exec_path).exists():
            exec_path = results_dir / "execution_log.csv"
        if Path(exec_path).exists():
            exec_df = _safe_read_csv(exec_path)
            attr_df = strategy_attribution_analysis(pd.DataFrame(), execution_log=exec_df, strategy_weights=strategy_weights)
            if not attr_df.empty:
                (results_dir / "strategy_attribution.csv").write_text(attr_df.to_csv(index=False), encoding="utf-8")
                summary["strategy_attribution_written"] = True

    equity_path = daily_equity_curve_path or results_dir.parent / "paper_trading" / "daily_equity_curve.csv"
    if not Path(equity_path).exists():
        equity_path = results_dir / "daily_equity_curve.csv"
    if not Path(equity_path).exists():
        summary["notes"].append("daily_equity_curve.csv bulunamadı; drawdown bölüm analizi atlandı.")
    else:
        equity_df = _safe_read_csv(equity_path)
        if not equity_df.empty:
            episodes_df, ep_summary = drawdown_episode_analysis(equity_df)
            if not episodes_df.empty:
                (results_dir / "drawdown_episodes.csv").write_text(episodes_df.to_csv(index=False), encoding="utf-8")
                summary["drawdown_episodes_written"] = True
                summary["max_drawdown_episode_depth"] = ep_summary.get("max_drawdown_episode_depth")
                summary["unrecovered_drawdown_count"] = ep_summary.get("unrecovered_drawdown_count")
        else:
            summary["notes"].append("daily_equity_curve boş; drawdown analizi atlandı.")

    summary_flat = {k: v for k, v in summary.items() if k != "notes" and not callable(v) and v is not None}
    summary_flat["notes"] = "; ".join(summary.get("notes", [])) if summary.get("notes") else ""
    try:
        pd.DataFrame([summary_flat]).to_csv(results_dir / "diagnostics_summary.csv", index=False)
    except Exception:  # pylint: disable=broad-except
        pass
    try:
        from .experiment_registry import PIPELINE_MODE_DIAGNOSTICS, register_experiment
        register_experiment(
            PIPELINE_MODE_DIAGNOSTICS,
            research_results_dir=results_dir,
            notes=summary.get("experiment_id") or None,
        )
    except Exception:  # pylint: disable=broad-except
        pass
    return summary


# ---------------------------------------------------------------------------
# 6) Optional plotting
# ---------------------------------------------------------------------------


def plot_drawdown_episodes(
    equity_df: pd.DataFrame,
    episodes_df: pd.DataFrame,
    output_path: Union[Path, str],
    date_col: str = "date",
    equity_col: str = "equity",
) -> None:
    """Equity eğrisi ve drawdown bölümlerini işaretleyerek çizer."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib yok, plot atlanıyor")
        return
    if equity_df.empty or episodes_df.empty:
        return
    df = equity_df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df[date_col], df[equity_col], label="equity")
    for _, r in episodes_df.iterrows():
        peak = r.get("peak_date")
        trough = r.get("trough_date")
        if pd.notna(peak) and pd.notna(trough):
            ax.axvspan(pd.to_datetime(peak), pd.to_datetime(trough), alpha=0.2, color="red")
    ax.set_ylabel(equity_col)
    ax.set_title("Drawdown episodes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    logger.info("Plot kaydedildi: %s", output_path)


def plot_trade_contribution_histogram(
    contributions_df: pd.DataFrame,
    output_path: Union[Path, str],
    return_col: str = "realized_return",
) -> None:
    """Trade katkı dağılımı histogramı."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib yok, plot atlanıyor")
        return
    if contributions_df.empty or return_col not in contributions_df.columns:
        return
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(pd.to_numeric(contributions_df[return_col], errors="coerce").dropna(), bins=30, edgecolor="black", alpha=0.7)
    ax.set_xlabel(return_col)
    ax.set_ylabel("count")
    ax.set_title("Trade contribution distribution")
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    logger.info("Plot kaydedildi: %s", output_path)


def plot_breakdown_bar_chart(
    breakdown_df: pd.DataFrame,
    output_path: Union[Path, str],
    value_col: str = "cumulative_return",
    breakdown_value_col: str = "breakdown_value",
) -> None:
    """Breakdown tipine göre bar chart."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib yok, plot atlanıyor")
        return
    if breakdown_df.empty or value_col not in breakdown_df.columns:
        return
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df = breakdown_df.dropna(subset=[value_col])
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(max(6, len(df) * 0.4), 4))
    ax.bar(df[breakdown_value_col].astype(str), pd.to_numeric(df[value_col], errors="coerce"))
    ax.set_ylabel(value_col)
    ax.set_title("Performance breakdown")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    logger.info("Plot kaydedildi: %s", output_path)


def plot_outlier_dependency_curve(
    outlier_df: pd.DataFrame,
    output_path: Union[Path, str],
) -> None:
    """Top-k katkı payı eğrisi."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib yok, plot atlanıyor")
        return
    if outlier_df.empty:
        return
    row = outlier_df.iloc[0]
    xs = [1, 3, 5, 10]
    ys = [row.get("top_1_share"), row.get("top_3_share"), row.get("top_5_share"), row.get("top_10_share")]
    if all(pd.isna(y) for y in ys):
        return
    ys = [float(y) if pd.notna(y) else 0 for y in ys]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xs, ys, marker="o")
    ax.set_xlabel("Top k trades")
    ax.set_ylabel("Contribution share")
    ax.set_title("Outlier dependency")
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    logger.info("Plot kaydedildi: %s", output_path)
