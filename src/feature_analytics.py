# -*- coding: utf-8 -*-
"""
Phase 9: Feature Analytics & Drift Detection Layer.

Sinyal özellik dağılımlarının zaman içinde değişimini, sinyal kalitesini,
özellik aralığına göre performansı ve rejim bazlı etkinliği izler.
signal_feature_store çıktıları üzerinde çalışır; trading motorunu değiştirmez.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)

# Varsayılan çıktı dizini
DEFAULT_RESEARCH_OUTPUT_DIR = Path("outputs/research_results")

# Snapshot'ta executed sayılacak lifecycle değerleri
LIFECYCLE_EXECUTED_VALUES = ("EXECUTED", "OPEN_POSITION", "CLOSED_TRADE_LINKED")

# Sayısal özellik adayları (snapshot'ta varsa kullanılır)
NUMERIC_FEATURE_CANDIDATES = [
    "ranking_score",
    "volume_ratio",
    "breakout_strength",
    "trend_strength",
    "position_weight",
    "close_vs_breakout",
    "volatility_proxy",
]

# Drift için varsayılan eşik (baseline_std'nin katı)
DEFAULT_DRIFT_THRESHOLD_SIGMA = 2.0


def _safe_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _time_bucket_series(
    df: pd.DataFrame,
    date_col: str = "signal_date",
    fallback_col: Optional[str] = "snapshot_timestamp_utc",
    freq: str = "D",
) -> pd.Series:
    """date_col veya fallback_col'dan zaman dilimi etiketi üretir (günlük/haftalık/aylık gruplama için)."""
    s = None
    if date_col in df.columns and not df[date_col].isna().all():
        s = pd.to_datetime(df[date_col], errors="coerce")
    elif fallback_col and fallback_col in df.columns:
        s = pd.to_datetime(df[fallback_col], errors="coerce")
    if s is None:
        return pd.Series(index=df.index, dtype="object")
    if freq == "D":
        return s.dt.normalize()
    if freq == "W":
        p = s.dt.to_period("W")
        return p.astype(str)
    if freq == "M":
        p = s.dt.to_period("M")
        return p.astype(str)
    return s.dt.normalize()


def _numeric_feature_columns(df: pd.DataFrame) -> List[str]:
    """DataFrame'deki sayısal özellik kolonlarını döner (aday listesi + diğer sayısal)."""
    found = [c for c in NUMERIC_FEATURE_CANDIDATES if c in df.columns]
    for c in df.columns:
        if c in found:
            continue
        if df[c].dtype in ("float64", "float32", "int64", "int32") or _safe_numeric(df[c]).notna().any():
            if c not in ("signal_id", "snapshot_timestamp_utc") and not c.startswith("_"):
                found.append(c)
    return found


def compute_feature_distributions(
    snapshot_df: pd.DataFrame,
    time_freq: str = "D",
    date_col: str = "signal_date",
    feature_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Her sayısal özellik için zaman dilimi (günlük/haftalık/aylık) bazında dağılım istatistikleri.
    Çıktı: feature_name, time_bucket, mean, median, std, min, max, sample_count.
    """
    if snapshot_df is None or snapshot_df.empty:
        return pd.DataFrame(columns=[
            "feature_name", "time_bucket", "mean", "median", "std", "min", "max", "sample_count",
        ])
    features = feature_columns or _numeric_feature_columns(snapshot_df)
    if not features:
        return pd.DataFrame(columns=[
            "feature_name", "time_bucket", "mean", "median", "std", "min", "max", "sample_count",
        ])
    df = snapshot_df.copy()
    df["_tb"] = _time_bucket_series(df, date_col=date_col, freq=time_freq)
    if df["_tb"].isna().all():
        return pd.DataFrame(columns=[
            "feature_name", "time_bucket", "mean", "median", "std", "min", "max", "sample_count",
        ])
    rows: List[Dict[str, Any]] = []
    for feat in features:
        if feat not in df.columns:
            continue
        ser = _safe_numeric(df[feat])
        for t, grp in df.groupby("_tb", dropna=True):
            vals = ser.loc[grp.index].dropna()
            if len(vals) == 0:
                continue
            rows.append({
                "feature_name": feat,
                "time_bucket": str(t) if hasattr(t, "isoformat") else str(t),
                "mean": float(vals.mean()),
                "median": float(vals.median()),
                "std": float(vals.std()) if len(vals) > 1 else 0.0,
                "min": float(vals.min()),
                "max": float(vals.max()),
                "sample_count": int(len(vals)),
            })
    return pd.DataFrame(rows)


def compute_signal_quality_metrics(
    snapshot_df: pd.DataFrame,
    outcome_links_df: Optional[pd.DataFrame] = None,
    time_freq: str = "D",
    date_col: str = "signal_date",
) -> pd.DataFrame:
    """
    Zaman dilimi bazında sinyal kalitesi: signal_count, executed_count, win_rate, average_return, median_return.
    outcome_links_df varsa realized_return ile win_rate/return hesaplanır; yoksa sadece executed_count.
    """
    if snapshot_df is None or snapshot_df.empty:
        return pd.DataFrame(columns=[
            "time_bucket", "signal_count", "executed_count", "win_rate", "average_return", "median_return",
        ])
    df = snapshot_df.copy()
    df["_tb"] = _time_bucket_series(df, date_col=date_col, freq=time_freq)
    if df["_tb"].isna().all():
        return pd.DataFrame(columns=[
            "time_bucket", "signal_count", "executed_count", "win_rate", "average_return", "median_return",
        ])
    has_lifecycle = "lifecycle_stage_final" in df.columns
    executed_set = set(LIFECYCLE_EXECUTED_VALUES)
    rows: List[Dict[str, Any]] = []
    for t, grp in df.groupby("_tb", dropna=True):
        n = len(grp)
        if has_lifecycle:
            exec_count = int(grp["lifecycle_stage_final"].astype(str).str.upper().isin(executed_set).sum())
        else:
            exec_count = 0
        win_rate = None
        avg_ret = None
        med_ret = None
        if outcome_links_df is not None and not outcome_links_df.empty and "signal_id" in outcome_links_df.columns:
            ids_in_bucket = set(grp["signal_id"].astype(str)) if "signal_id" in grp.columns else set()
            if "realized_return" in outcome_links_df.columns and ids_in_bucket:
                links_in = outcome_links_df[outcome_links_df["signal_id"].astype(str).isin(ids_in_bucket)]
                rets = _safe_numeric(links_in["realized_return"]).dropna()
                if len(rets) > 0:
                    avg_ret = float(rets.mean())
                    med_ret = float(rets.median())
                    win_rate = float((rets > 0).sum() / len(rets))
        rows.append({
            "time_bucket": str(t) if hasattr(t, "isoformat") else str(t),
            "signal_count": n,
            "executed_count": exec_count,
            "win_rate": win_rate,
            "average_return": avg_ret,
            "median_return": med_ret,
        })
    return pd.DataFrame(rows)


def detect_feature_drift(
    snapshot_df: pd.DataFrame,
    feature_columns: Optional[List[str]] = None,
    baseline_ratio: float = 0.5,
    recent_n: Optional[int] = None,
    date_col: str = "signal_date",
    drift_threshold_sigma: float = DEFAULT_DRIFT_THRESHOLD_SIGMA,
) -> pd.DataFrame:
    """
    Tarih sıralı veride baseline (eski) vs recent (yeni) pencereleri karşılaştırır.
    baseline_ratio: verinin ilk bu oranı baseline (örn. 0.5 = ilk yarı).
    recent_n: son N satır recent; verilmezse (1 - baseline_ratio) oranı kullanılır.
    drift_flag: |mean_shift| > drift_threshold_sigma * baseline_std ise True.
    """
    if snapshot_df is None or snapshot_df.empty:
        return pd.DataFrame(columns=[
            "feature_name", "baseline_mean", "recent_mean", "mean_shift",
            "baseline_std", "recent_std", "std_shift", "drift_flag",
        ])
    features = feature_columns or _numeric_feature_columns(snapshot_df)
    if not features:
        return pd.DataFrame(columns=[
            "feature_name", "baseline_mean", "recent_mean", "mean_shift",
            "baseline_std", "recent_std", "std_shift", "drift_flag",
        ])
    df = snapshot_df.copy()
    if date_col in df.columns:
        df = df.sort_values(date_col).reset_index(drop=True)
    n = len(df)
    if n < 2:
        return pd.DataFrame(columns=[
            "feature_name", "baseline_mean", "recent_mean", "mean_shift",
            "baseline_std", "recent_std", "std_shift", "drift_flag",
        ])
    base_end = max(1, int(n * baseline_ratio))
    if recent_n is not None:
        recent_start = max(0, n - recent_n)
    else:
        recent_start = base_end
    baseline_df = df.iloc[:base_end]
    recent_df = df.iloc[recent_start:]
    rows: List[Dict[str, Any]] = []
    for feat in features:
        if feat not in df.columns:
            continue
        b_ser = _safe_numeric(baseline_df[feat]).dropna()
        r_ser = _safe_numeric(recent_df[feat]).dropna()
        if len(b_ser) == 0 or len(r_ser) == 0:
            continue
        b_mean = float(b_ser.mean())
        r_mean = float(r_ser.mean())
        b_std = float(b_ser.std()) if len(b_ser) > 1 else 0.0
        r_std = float(r_ser.std()) if len(r_ser) > 1 else 0.0
        mean_shift = r_mean - b_mean
        std_shift = r_std - b_std
        threshold = drift_threshold_sigma * b_std if b_std > 0 else 0.0
        drift_flag = abs(mean_shift) > threshold
        rows.append({
            "feature_name": feat,
            "baseline_mean": b_mean,
            "recent_mean": r_mean,
            "mean_shift": mean_shift,
            "baseline_std": b_std,
            "recent_std": r_std,
            "std_shift": std_shift,
            "drift_flag": drift_flag,
        })
    return pd.DataFrame(rows)


def feature_performance_by_bucket(
    snapshot_df: pd.DataFrame,
    outcome_links_df: Optional[pd.DataFrame] = None,
    feature_name: str = "ranking_score",
    buckets: Optional[List[Tuple[float, float]]] = None,
    date_col: str = "signal_date",
) -> pd.DataFrame:
    """
    Belirli bir özelliği aralıklara böler; her aralık için total_signals, executed_signals, win_rate, average_return, median_return.
    buckets verilmezse ranking_score için (0,0.2), (0.2,0.4), (0.4,0.6), (0.6,0.8), (0.8,1.0) kullanılır.
    """
    if snapshot_df is None or snapshot_df.empty or feature_name not in snapshot_df.columns:
        return pd.DataFrame(columns=[
            "feature_name", "bucket_range", "total_signals", "executed_signals",
            "win_rate", "average_return", "median_return",
        ])
    if buckets is None and feature_name == "ranking_score":
        buckets = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    elif buckets is None:
        ser = _safe_numeric(snapshot_df[feature_name]).dropna()
        if len(ser) == 0:
            return pd.DataFrame(columns=[
                "feature_name", "bucket_range", "total_signals", "executed_signals",
                "win_rate", "average_return", "median_return",
            ])
        mn, mx = float(ser.min()), float(ser.max())
        step = (mx - mn) / 5 if mx > mn else 1.0
        buckets = [(mn + i * step, mn + (i + 1) * step) for i in range(5)]
    df = snapshot_df.copy()
    df["_val"] = _safe_numeric(df[feature_name])
    df = df.dropna(subset=["_val"])
    has_lifecycle = "lifecycle_stage_final" in df.columns
    executed_set = set(LIFECYCLE_EXECUTED_VALUES)
    rows: List[Dict[str, Any]] = []
    for lo, hi in buckets:
        mask = (df["_val"] >= lo) & (df["_val"] <= hi)
        grp = df.loc[mask]
        total = len(grp)
        if has_lifecycle:
            exec_count = int(grp["lifecycle_stage_final"].astype(str).str.upper().isin(executed_set).sum())
        else:
            exec_count = 0
        win_rate = None
        avg_ret = None
        med_ret = None
        if outcome_links_df is not None and not outcome_links_df.empty and "signal_id" in outcome_links_df.columns:
            ids_in = set(grp["signal_id"].astype(str)) if "signal_id" in grp.columns else set()
            if "realized_return" in outcome_links_df.columns and ids_in:
                links_in = outcome_links_df[outcome_links_df["signal_id"].astype(str).isin(ids_in)]
                rets = _safe_numeric(links_in["realized_return"]).dropna()
                if len(rets) > 0:
                    avg_ret = float(rets.mean())
                    med_ret = float(rets.median())
                    win_rate = float((rets > 0).sum() / len(rets))
        bucket_label = f"{lo:.2f}-{hi:.2f}"
        rows.append({
            "feature_name": feature_name,
            "bucket_range": bucket_label,
            "total_signals": total,
            "executed_signals": exec_count,
            "win_rate": win_rate,
            "average_return": avg_ret,
            "median_return": med_ret,
        })
    return pd.DataFrame(rows)


def feature_regime_analysis(
    snapshot_df: pd.DataFrame,
    outcome_links_df: Optional[pd.DataFrame] = None,
    regime_col: str = "regime_label",
    feature_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    regime_col varsa özellik bazında rejim gruplu performans: feature_name, regime_label, total_signals, win_rate, average_return.
    """
    if snapshot_df is None or snapshot_df.empty or regime_col not in snapshot_df.columns:
        return pd.DataFrame(columns=[
            "feature_name", "regime_label", "total_signals", "win_rate", "average_return",
        ])
    features = feature_columns or _numeric_feature_columns(snapshot_df)
    if not features:
        return pd.DataFrame(columns=[
            "feature_name", "regime_label", "total_signals", "win_rate", "average_return",
        ])
    df = snapshot_df.copy()
    df["_regime"] = df[regime_col].astype(str).fillna("unknown")
    has_lifecycle = "lifecycle_stage_final" in df.columns
    executed_set = set(LIFECYCLE_EXECUTED_VALUES)
    rows: List[Dict[str, Any]] = []
    for feat in features:
        if feat not in df.columns:
            continue
        for regime, grp in df.groupby("_regime", dropna=False):
            total = len(grp)
            if has_lifecycle:
                exec_count = int(grp["lifecycle_stage_final"].astype(str).str.upper().isin(executed_set).sum())
            else:
                exec_count = 0
            win_rate = None
            avg_ret = None
            if outcome_links_df is not None and not outcome_links_df.empty and "signal_id" in outcome_links_df.columns:
                ids_in = set(grp["signal_id"].astype(str)) if "signal_id" in grp.columns else set()
                if "realized_return" in outcome_links_df.columns and ids_in:
                    links_in = outcome_links_df[outcome_links_df["signal_id"].astype(str).isin(ids_in)]
                    rets = _safe_numeric(links_in["realized_return"]).dropna()
                    if len(rets) > 0:
                        avg_ret = float(rets.mean())
                        win_rate = float((rets > 0).sum() / len(rets))
            rows.append({
                "feature_name": feat,
                "regime_label": str(regime),
                "total_signals": total,
                "win_rate": win_rate,
                "average_return": avg_ret,
            })
    return pd.DataFrame(rows)


def run_feature_analytics(
    snapshot_df: Optional[pd.DataFrame] = None,
    snapshot_path: Optional[Union[Path, str]] = None,
    state_dir: Optional[Union[Path, str]] = None,
    outcome_links_path: Optional[Union[Path, str]] = None,
    results_dir: Union[Path, str] = DEFAULT_RESEARCH_OUTPUT_DIR,
    time_freq: str = "D",
    drift_baseline_ratio: float = 0.5,
    drift_threshold_sigma: float = DEFAULT_DRIFT_THRESHOLD_SIGMA,
    bucket_features: Optional[List[str]] = None,
    write_csv: bool = True,
) -> Dict[str, Any]:
    """
    Tüm feature analytics adımlarını çalıştırır; CSV'leri yazar ve özet döner.
    snapshot_df verilmezse snapshot_path veya state_dir/signal_feature_snapshots.csv okunur.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "feature_distributions_written": False,
        "signal_quality_written": False,
        "feature_drift_written": False,
        "feature_bucket_written": False,
        "feature_regime_written": False,
        "notes": [],
    }
    if snapshot_df is None:
        if snapshot_path and Path(snapshot_path).exists():
            try:
                snapshot_df = pd.read_csv(snapshot_path)
            except Exception as e:  # pylint: disable=broad-except
                summary["notes"].append(f"Snapshot yüklenemedi: {e}")
                return summary
        elif state_dir:
            from .signal_feature_store import load_signal_feature_snapshot
            snapshot_df = load_signal_feature_snapshot(Path(state_dir), which="history")
        else:
            summary["notes"].append("Snapshot verisi yok.")
            return summary
    if snapshot_df is None or snapshot_df.empty:
        summary["notes"].append("Snapshot boş.")
        return summary
    outcome_links_df = None
    if outcome_links_path and Path(outcome_links_path).exists():
        try:
            outcome_links_df = pd.read_csv(outcome_links_path)
        except Exception:  # pylint: disable=broad-except
            pass
    elif state_dir:
        lp = Path(state_dir) / "signal_outcome_links.csv"
        if lp.exists():
            try:
                outcome_links_df = pd.read_csv(lp)
            except Exception:  # pylint: disable=broad-except
                pass

    # 1) Feature distributions
    try:
        dist_df = compute_feature_distributions(snapshot_df, time_freq=time_freq)
        if not dist_df.empty and write_csv:
            dist_df.to_csv(results_dir / "feature_distributions.csv", index=False)
            summary["feature_distributions_written"] = True
    except Exception as e:  # pylint: disable=broad-except
        summary["notes"].append(f"feature_distributions: {e}")

    # 2) Signal quality timeseries
    try:
        quality_df = compute_signal_quality_metrics(
            snapshot_df, outcome_links_df=outcome_links_df, time_freq=time_freq
        )
        if not quality_df.empty and write_csv:
            quality_df.to_csv(results_dir / "signal_quality_timeseries.csv", index=False)
            summary["signal_quality_written"] = True
    except Exception as e:  # pylint: disable=broad-except
        summary["notes"].append(f"signal_quality: {e}")

    # 3) Feature drift
    try:
        drift_df = detect_feature_drift(
            snapshot_df,
            baseline_ratio=drift_baseline_ratio,
            drift_threshold_sigma=drift_threshold_sigma,
        )
        if not drift_df.empty and write_csv:
            drift_df.to_csv(results_dir / "feature_drift_report.csv", index=False)
            summary["feature_drift_written"] = True
    except Exception as e:  # pylint: disable=broad-except
        summary["notes"].append(f"feature_drift: {e}")

    # 4) Feature bucket performance
    bucket_feats = bucket_features or [c for c in NUMERIC_FEATURE_CANDIDATES if c in snapshot_df.columns]
    if not bucket_feats:
        bucket_feats = _numeric_feature_columns(snapshot_df)[:3]
    bucket_dfs: List[pd.DataFrame] = []
    try:
        for feat in bucket_feats:
            bf = feature_performance_by_bucket(
                snapshot_df, outcome_links_df=outcome_links_df, feature_name=feat
            )
            if not bf.empty:
                bucket_dfs.append(bf)
        if bucket_dfs and write_csv:
            combined = pd.concat(bucket_dfs, ignore_index=True)
            combined.to_csv(results_dir / "feature_bucket_performance.csv", index=False)
            summary["feature_bucket_written"] = True
    except Exception as e:  # pylint: disable=broad-except
        summary["notes"].append(f"feature_bucket: {e}")

    # 5) Regime analysis (optional)
    try:
        regime_df = feature_regime_analysis(
            snapshot_df, outcome_links_df=outcome_links_df, feature_columns=bucket_feats[:5]
        )
        if not regime_df.empty and write_csv:
            regime_df.to_csv(results_dir / "feature_regime_analysis.csv", index=False)
            summary["feature_regime_written"] = True
    except Exception as e:  # pylint: disable=broad-except
        summary["notes"].append(f"feature_regime: {e}")

    return summary


def plot_feature_distribution_timeseries(
    dist_df: pd.DataFrame,
    feature_name: str,
    output_path: Union[Path, str],
    value_col: str = "mean",
) -> bool:
    """Opsiyonel: feature dağılım zaman serisini çizer (mean vb.)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if dist_df.empty or feature_name not in dist_df["feature_name"].values:
        return False
    sub = dist_df[dist_df["feature_name"] == feature_name].copy()
    sub["time_bucket"] = pd.to_datetime(sub["time_bucket"], errors="coerce")
    sub = sub.dropna(subset=["time_bucket"]).sort_values("time_bucket")
    if sub.empty or value_col not in sub.columns:
        return False
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(sub["time_bucket"], sub[value_col], marker="o", markersize=3)
    ax.set_title(f"Feature: {feature_name} ({value_col})")
    ax.set_ylabel(value_col)
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    return True


def plot_feature_bucket_performance(
    bucket_df: pd.DataFrame,
    feature_name: str,
    output_path: Union[Path, str],
    metric_col: str = "average_return",
) -> bool:
    """Opsiyonel: özellik kova performansı bar chart."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if bucket_df.empty or "feature_name" not in bucket_df.columns:
        return False
    sub = bucket_df[bucket_df["feature_name"] == feature_name]
    if sub.empty or metric_col not in sub.columns:
        return False
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(sub)), sub[metric_col].fillna(0), tick_label=sub["bucket_range"].tolist())
    ax.set_title(f"{feature_name} by bucket ({metric_col})")
    ax.set_ylabel(metric_col)
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    return True


def plot_feature_drift_summary(
    drift_df: pd.DataFrame,
    output_path: Union[Path, str],
) -> bool:
    """Opsiyonel: drift raporu özeti (mean_shift bar)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if drift_df.empty or "feature_name" not in drift_df.columns or "mean_shift" not in drift_df.columns:
        return False
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(drift_df["feature_name"], drift_df["mean_shift"])
    ax.axvline(0, color="gray", linestyle="--")
    ax.set_title("Feature mean shift (recent - baseline)")
    ax.set_xlabel("mean_shift")
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
    return True
