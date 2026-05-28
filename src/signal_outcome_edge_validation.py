# -*- coding: utf-8 -*-
"""
Signal Outcome Edge Validation (v1).

Amaç:
- signal_outcome_edge_analysis'ın ürettiği band-level edge_state sınıflamasının
  "predictive validity" (forward validity) testini yapmak.

Kritik kurallar:
- Train window ve test window kesin ayrıdır (data leakage yok).
- edge_state SADECE train verisiyle hesaplanır.
- Test window'da edge_state sabittir (recompute yok; train mapping uygulanır).
- Her window için ayrı metrikler tutulur.
- Global agregasyon window-weighted yapılır (trade sayısı ile ağırlık).
- Low sample durumları açıkça işaretlenir.

Çıktılar:
- reports/signal_outcome_edge_validation.json
- reports/signal_outcome_edge_validation.md
- opsiyonel: reports/signal_outcome_edge_validation_windows.csv
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd


@dataclass(frozen=True)
class ValidationThresholds:
    # Edge state sınıflaması (train üzerinde)
    min_trades_for_data: int = 10
    strong_expectancy: float = 0.003
    strong_win_rate: float = 0.55

    # Verdict için minimumlar
    min_windows_for_conclusion: int = 3
    min_total_test_trades_per_state: int = 50

    # Gap eşikleri (test tarafında)
    min_gap_validated: float = 0.003
    min_gap_weakly: float = 0.001


@dataclass(frozen=True)
class WindowConfig:
    train_window_days: int = 60
    test_window_days: int = 20
    step_days: Optional[int] = None  # None => test_window_days
    max_windows: Optional[int] = 20


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _to_date_series(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").dt.date


def _safe_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _compute_realized_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """
    df: sadece realized subset (outcome_status == realized) olmalı.
    """
    if df is None or df.empty:
        return {
            "realized_trade_count": 0,
            "win_rate": None,
            "avg_realized_return": None,
            "median_realized_return": None,
            "avg_forward_return_1d": None,
            "avg_forward_return_3d": None,
            "avg_forward_return_5d": None,
            "expectancy": None,
        }
    rr = _safe_numeric(df.get("realized_return", pd.Series([], dtype=float))).dropna()
    if rr.empty:
        return {
            "realized_trade_count": int(len(df)),
            "win_rate": None,
            "avg_realized_return": None,
            "median_realized_return": None,
            "avg_forward_return_1d": None,
            "avg_forward_return_3d": None,
            "avg_forward_return_5d": None,
            "expectancy": None,
        }

    wins = int((rr > 0).sum())
    win_rate = wins / float(len(rr))
    avg_rr = float(rr.mean())
    med_rr = float(rr.median())

    def _avg(col: str) -> Optional[float]:
        if col not in df.columns:
            return None
        s = _safe_numeric(df[col]).dropna()
        return float(s.mean()) if not s.empty else None

    f1 = _avg("forward_return_1d")
    f3 = _avg("forward_return_3d")
    f5 = _avg("forward_return_5d")

    return {
        "realized_trade_count": int(len(rr)),
        "win_rate": win_rate,
        "avg_realized_return": avg_rr,
        "median_realized_return": med_rr,
        "avg_forward_return_1d": f1,
        "avg_forward_return_3d": f3,
        "avg_forward_return_5d": f5,
        # Expectancy: realized_return ortalaması
        "expectancy": avg_rr,
    }


def _classify_edge_state_from_train(
    realized_metrics: Mapping[str, Any],
    thresholds: ValidationThresholds,
) -> str:
    n = int(realized_metrics.get("realized_trade_count") or 0)
    if n < int(thresholds.min_trades_for_data):
        return "no_data"
    exp = realized_metrics.get("expectancy")
    wr = realized_metrics.get("win_rate")
    if exp is None or wr is None:
        return "no_data"
    if isinstance(exp, float) and math.isnan(exp):
        return "no_data"
    expv = float(exp)
    wrv = float(wr)
    if expv > float(thresholds.strong_expectancy) and wrv >= float(thresholds.strong_win_rate):
        return "strong"
    if expv > 0.0:
        return "weak"
    return "negative"


def _state_metrics_from_df(
    df: pd.DataFrame,
    *,
    state_col: str,
) -> Dict[str, Dict[str, Any]]:
    """
    df: test window dataframe, içinde state_col olmalı (strong/weak/negative/no_data).
    Sadece test metriklerini ölçer (realized subsette).
    """
    out: Dict[str, Dict[str, Any]] = {}
    if df is None or df.empty or state_col not in df.columns:
        for st in ("strong", "weak", "negative", "no_data"):
            out[st] = _compute_realized_metrics(pd.DataFrame())
        return out
    for st in ("strong", "weak", "negative", "no_data"):
        sub = df[df[state_col].astype(str).str.lower() == st].copy()
        # realized subset
        if "outcome_status" in sub.columns:
            os = sub["outcome_status"].astype(str).str.lower().fillna("")
            sub = sub[os == "realized"]
        out[st] = _compute_realized_metrics(sub)
    return out


def _weighted_aggregate_state_metrics(
    windows: List[Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    windows: her window'da test_state_metrics var.
    Agregasyon: realized_trade_count ile ağırlık.
    - avg_realized_return / expectancy / forward ortalamaları: trade-weighted mean
    - win_rate: (sum wins) / (sum trades) olarak elde edilecek (win_rate * trades üzerinden)
    """
    agg: Dict[str, Dict[str, Any]] = {}
    for st in ("strong", "weak", "negative", "no_data"):
        total_trades = 0
        sum_avg_rr = 0.0
        sum_f1 = 0.0
        sum_f3 = 0.0
        sum_f5 = 0.0
        sum_wins = 0.0

        has_rr = False
        has_f1 = False
        has_f3 = False
        has_f5 = False

        for w in windows:
            m = (w.get("test_state_metrics") or {}).get(st) or {}
            n = int(m.get("realized_trade_count") or 0)
            if n <= 0:
                continue
            total_trades += n

            ar = m.get("avg_realized_return")
            if ar is not None:
                sum_avg_rr += float(ar) * n
                has_rr = True

            wr = m.get("win_rate")
            if wr is not None:
                sum_wins += float(wr) * n

            f1 = m.get("avg_forward_return_1d")
            if f1 is not None:
                sum_f1 += float(f1) * n
                has_f1 = True
            f3 = m.get("avg_forward_return_3d")
            if f3 is not None:
                sum_f3 += float(f3) * n
                has_f3 = True
            f5 = m.get("avg_forward_return_5d")
            if f5 is not None:
                sum_f5 += float(f5) * n
                has_f5 = True

        agg[st] = {
            "window_count": int(
                sum(
                    1
                    for w in windows
                    if int(((w.get("test_state_metrics") or {}).get(st) or {}).get("realized_trade_count") or 0) > 0
                )
            ),
            "realized_trade_count_test": total_trades,
            "avg_realized_return_test": (sum_avg_rr / total_trades) if (total_trades > 0 and has_rr) else None,
            "avg_forward_return_1d_test": (sum_f1 / total_trades) if (total_trades > 0 and has_f1) else None,
            "avg_forward_return_3d_test": (sum_f3 / total_trades) if (total_trades > 0 and has_f3) else None,
            "avg_forward_return_5d_test": (sum_f5 / total_trades) if (total_trades > 0 and has_f5) else None,
            "win_rate_test": (sum_wins / total_trades) if total_trades > 0 else None,
            "expectancy_test": (sum_avg_rr / total_trades) if (total_trades > 0 and has_rr) else None,
        }
    return agg


def _compute_comparisons(state_level: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    def _get(st: str, k: str) -> Optional[float]:
        v = (state_level.get(st) or {}).get(k)
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    strong_rr = _get("strong", "avg_realized_return_test")
    weak_rr = _get("weak", "avg_realized_return_test")
    neg_rr = _get("negative", "avg_realized_return_test")

    out: Dict[str, Any] = {
        "strong_minus_negative_return_gap": (strong_rr - neg_rr) if (strong_rr is not None and neg_rr is not None) else None,
        "strong_minus_weak_return_gap": (strong_rr - weak_rr) if (strong_rr is not None and weak_rr is not None) else None,
        # False positive/negative rate hesapları window-level'de yapılacak; burada placeholder
        "strong_false_positive_rate": None,
        "negative_false_negative_rate": None,
    }
    return out


def _compute_false_rates(
    windows: List[Mapping[str, Any]],
) -> Dict[str, Optional[float]]:
    """
    Window bazlı "flip" oranları:
    - strong_false_positive_rate:
      train'de strong olan state'in test expectancy <= 0 olduğu window oranı (strong test trades > 0 koşulu ile).
    - negative_false_negative_rate:
      train'de negative olan state'in test expectancy > 0 olduğu window oranı (negative test trades > 0 koşulu ile).
    """
    strong_total = 0
    strong_bad = 0
    neg_total = 0
    neg_bad = 0
    for w in windows:
        train_states = w.get("train_band_edge_state") or {}
        # Bu validasyon v1: band-level mapping -> state; burada "strong state" test performansı aggregate edilmiş.
        # Window içinde test_state_metrics'e bakıyoruz.
        tsm = w.get("test_state_metrics") or {}

        # strong
        sm = tsm.get("strong") or {}
        s_n = int(sm.get("realized_trade_count") or 0)
        s_exp = sm.get("expectancy")
        if s_n > 0:
            strong_total += 1
            if s_exp is not None and float(s_exp) <= 0.0:
                strong_bad += 1

        # negative
        nm = tsm.get("negative") or {}
        n_n = int(nm.get("realized_trade_count") or 0)
        n_exp = nm.get("expectancy")
        if n_n > 0:
            neg_total += 1
            if n_exp is not None and float(n_exp) > 0.0:
                neg_bad += 1

    return {
        "strong_false_positive_rate": (strong_bad / strong_total) if strong_total > 0 else None,
        "negative_false_negative_rate": (neg_bad / neg_total) if neg_total > 0 else None,
    }


def _verdict(
    *,
    state_level: Mapping[str, Mapping[str, Any]],
    comparisons: Mapping[str, Any],
    thresholds: ValidationThresholds,
    warnings: List[str],
) -> str:
    """
    Verdict mantığı (minimal v1).
    """
    gap_sn = comparisons.get("strong_minus_negative_return_gap")
    strong_trades = int((state_level.get("strong") or {}).get("realized_trade_count_test") or 0)
    neg_trades = int((state_level.get("negative") or {}).get("realized_trade_count_test") or 0)
    strong_windows = int((state_level.get("strong") or {}).get("window_count") or 0)
    neg_windows = int((state_level.get("negative") or {}).get("window_count") or 0)

    # Veri yeterliliği
    if strong_windows < thresholds.min_windows_for_conclusion or neg_windows < thresholds.min_windows_for_conclusion:
        warnings.append("insufficient_windows_for_conclusion")
        return "inconclusive"
    if strong_trades < thresholds.min_total_test_trades_per_state or neg_trades < thresholds.min_total_test_trades_per_state:
        warnings.append("insufficient_test_trades_for_conclusion")
        return "inconclusive"
    if gap_sn is None:
        warnings.append("gap_missing")
        return "inconclusive"

    gap_sn_f = float(gap_sn)
    if gap_sn_f < 0:
        return "contradicted"
    if gap_sn_f >= thresholds.min_gap_validated:
        return "validated"
    if gap_sn_f >= thresholds.min_gap_weakly:
        return "weakly_validated"
    return "inconclusive"


def build_signal_outcome_edge_validation(
    *,
    state_dir: Path,
    reports_dir: Path,
    window_cfg: Optional[WindowConfig] = None,
    thresholds: Optional[ValidationThresholds] = None,
) -> Dict[str, Any]:
    window_cfg = window_cfg or WindowConfig()
    thresholds = thresholds or ValidationThresholds()
    state_dir = Path(state_dir)
    reports_dir = Path(reports_dir)

    p = state_dir / "signal_outcomes.csv"
    df = _safe_read_csv(p)
    if df.empty or "signal_date" not in df.columns:
        warnings = ["signal_outcomes_missing_or_empty"]
        return {
            "generated_at_utc": _now_utc_iso(),
            "state_dir": str(state_dir),
            "windows_evaluated": 0,
            "overall_verdict": "inconclusive",
            "state_level_metrics": {
                "strong": {},
                "weak": {},
                "negative": {},
                "no_data": {},
            },
            "comparisons": {
                "strong_minus_negative_return_gap": None,
                "strong_minus_weak_return_gap": None,
                "strong_false_positive_rate": None,
                "negative_false_negative_rate": None,
            },
            "warnings": warnings,
            "recommended_actions": ["Daha fazla outcome verisi biriktirin (realized trade sayısı düşük)."],
            "window_config": asdict(window_cfg),
            "thresholds": asdict(thresholds),
            "windows": [],
        }

    df = df.copy()
    df["signal_date"] = _to_date_series(df["signal_date"])
    df = df.dropna(subset=["signal_date"])
    if df.empty:
        return build_signal_outcome_edge_validation(
            state_dir=state_dir,
            reports_dir=reports_dir,
            window_cfg=window_cfg,
            thresholds=thresholds,
        )

    if "signal_quality_band" not in df.columns:
        df["signal_quality_band"] = "unknown"
    df["signal_quality_band"] = df["signal_quality_band"].astype(str).str.lower().fillna("unknown")
    if "outcome_status" in df.columns:
        df["outcome_status"] = df["outcome_status"].astype(str).str.lower().fillna("unknown")
    else:
        df["outcome_status"] = "unknown"

    # Window generation
    min_d = min(df["signal_date"])
    max_d = max(df["signal_date"])
    # _to_date_series ile normalize edildiği için dt.date beklenir; yine de fail-safe.
    if not isinstance(min_d, date) and min_d is not None:
        min_d = pd.to_datetime(min_d, errors="coerce").date()
    if not isinstance(max_d, date) and max_d is not None:
        max_d = pd.to_datetime(max_d, errors="coerce").date()

    train_days = int(window_cfg.train_window_days)
    test_days = int(window_cfg.test_window_days)
    step_days = int(window_cfg.step_days) if window_cfg.step_days is not None else test_days
    max_windows = int(window_cfg.max_windows) if window_cfg.max_windows is not None else None

    windows: List[Dict[str, Any]] = []
    cursor = min_d
    i = 0
    while True:
        train_start = cursor
        train_end = train_start + timedelta(days=train_days)
        test_start = train_end
        test_end = test_start + timedelta(days=test_days)

        if test_start > max_d:
            break
        if test_end > (max_d + timedelta(days=1)):
            # son window kısmi olabilir; ama leakage riskini artırmamak için kır
            break

        train_df = df[(df["signal_date"] >= train_start) & (df["signal_date"] < train_end)].copy()
        test_df = df[(df["signal_date"] >= test_start) & (df["signal_date"] < test_end)].copy()

        # Train: band -> edge_state mapping
        band_state: Dict[str, str] = {}
        band_train_metrics: Dict[str, Any] = {}
        for band, sub in train_df.groupby("signal_quality_band", dropna=False):
            # realized subset
            rs = sub[sub["outcome_status"] == "realized"].copy()
            rm = _compute_realized_metrics(rs)
            st = _classify_edge_state_from_train(rm, thresholds)
            band_state[str(band)] = st
            band_train_metrics[str(band)] = rm

        # Test: mapping sabit uygulanır (recompute yok)
        test_df["edge_state_train"] = test_df["signal_quality_band"].map(lambda b: band_state.get(str(b), "no_data"))
        test_state_metrics = _state_metrics_from_df(test_df, state_col="edge_state_train")

        # Low sample işaretleme
        low_sample_states: List[str] = []
        for st in ("strong", "weak", "negative"):
            n = int((test_state_metrics.get(st) or {}).get("realized_trade_count") or 0)
            if n > 0 and n < thresholds.min_trades_for_data:
                low_sample_states.append(st)

        window_warnings: List[str] = []
        if test_df.empty:
            window_warnings.append("empty_test_window")
        if not band_state:
            window_warnings.append("empty_train_window")
        if low_sample_states:
            window_warnings.append("low_sample_states:" + ",".join(sorted(low_sample_states)))

        windows.append(
            {
                "window_index": i,
                "train_start": str(train_start),
                "train_end": str(train_end),
                "test_start": str(test_start),
                "test_end": str(test_end),
                "train_band_edge_state": band_state,
                "train_band_metrics": band_train_metrics,
                "test_state_metrics": test_state_metrics,
                "warnings": window_warnings,
            }
        )

        i += 1
        if max_windows is not None and i >= max_windows:
            break
        cursor = cursor + timedelta(days=step_days)

    state_level = _weighted_aggregate_state_metrics(windows)
    comparisons = _compute_comparisons(state_level)
    false_rates = _compute_false_rates(windows)
    comparisons.update(false_rates)

    warnings: List[str] = []
    if not windows:
        warnings.append("no_windows_evaluated")

    overall = _verdict(
        state_level=state_level,
        comparisons=comparisons,
        thresholds=thresholds,
        warnings=warnings,
    )

    recommended_actions: List[str] = []
    if overall in {"inconclusive"}:
        recommended_actions.append("Daha fazla realized outcome biriktirin veya train/test pencerelerini büyütün.")
    if overall in {"contradicted"}:
        recommended_actions.append("Edge threshold'larını yeniden kalibre edin; strong/negative ayrımı ters çalışıyor olabilir.")
    if comparisons.get("strong_false_positive_rate") is not None and float(comparisons["strong_false_positive_rate"]) > 0.20:
        recommended_actions.append("Strong false positive oranı yüksek; strong eşiğini sıkılaştırmayı düşünün.")

    return {
        "generated_at_utc": _now_utc_iso(),
        "state_dir": str(state_dir),
        "windows_evaluated": int(len(windows)),
        "overall_verdict": overall,
        "state_level_metrics": state_level,
        "comparisons": comparisons,
        "warnings": warnings,
        "recommended_actions": recommended_actions,
        "window_config": asdict(window_cfg),
        "thresholds": asdict(thresholds),
        "windows": windows,
    }


def write_signal_outcome_edge_validation_artifacts(
    *,
    summary: Mapping[str, Any],
    reports_dir: Path,
    write_windows_csv: bool = True,
) -> Dict[str, str]:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    json_path = reports_dir / "signal_outcome_edge_validation.json"
    md_path = reports_dir / "signal_outcome_edge_validation.md"
    csv_path = reports_dir / "signal_outcome_edge_validation_windows.csv"

    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")

    if write_windows_csv:
        rows: List[Dict[str, Any]] = []
        for w in summary.get("windows") or []:
            tsm = w.get("test_state_metrics") or {}
            # window satırı: strong/weak/negative için özet
            for st in ("strong", "weak", "negative", "no_data"):
                m = tsm.get(st) or {}
                rows.append(
                    {
                        "window_index": w.get("window_index"),
                        "train_start": w.get("train_start"),
                        "train_end": w.get("train_end"),
                        "test_start": w.get("test_start"),
                        "test_end": w.get("test_end"),
                        "edge_state": st,
                        "realized_trade_count": m.get("realized_trade_count"),
                        "expectancy": m.get("expectancy"),
                        "win_rate": m.get("win_rate"),
                        "avg_realized_return": m.get("avg_realized_return"),
                        "avg_forward_return_1d": m.get("avg_forward_return_1d"),
                        "avg_forward_return_3d": m.get("avg_forward_return_3d"),
                        "avg_forward_return_5d": m.get("avg_forward_return_5d"),
                        "warnings": ";".join(w.get("warnings") or []),
                    }
                )
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    return {"json": str(json_path), "md": str(md_path), "csv": str(csv_path)}


def render_markdown_report(summary: Mapping[str, Any]) -> str:
    def _v(x: Any) -> str:
        if x is None:
            return "—"
        if isinstance(x, float):
            return f"{x:.6g}"
        return str(x)

    lines: List[str] = []
    lines.append("# Signal Outcome Edge Validation Report")
    lines.append("")
    lines.append("## Genel Verdict")
    lines.append("")
    lines.append(f"- **overall_verdict:** {_v(summary.get('overall_verdict'))}")
    lines.append(f"- **windows_evaluated:** {_v(summary.get('windows_evaluated'))}")
    lines.append(f"- **generated_at_utc:** {_v(summary.get('generated_at_utc'))}")
    lines.append("")

    comps = summary.get("comparisons") or {}
    lines.append("## Karşılaştırmalar")
    lines.append("")
    for k in (
        "strong_minus_negative_return_gap",
        "strong_minus_weak_return_gap",
        "strong_false_positive_rate",
        "negative_false_negative_rate",
    ):
        lines.append(f"- **{k}:** {_v(comps.get(k))}")
    lines.append("")

    st = summary.get("state_level_metrics") or {}
    lines.append("## Edge state özet (test pencereleri, trade-weighted)")
    lines.append("")
    lines.append("| state | windows | realized_trades | win_rate | expectancy | fwd_1d | fwd_3d | fwd_5d |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in ("strong", "weak", "negative", "no_data"):
        m = st.get(s) or {}
        lines.append(
            f"| {s} | {_v(m.get('window_count'))} | {_v(m.get('realized_trade_count_test'))} | "
            f"{_v(m.get('win_rate_test'))} | {_v(m.get('expectancy_test'))} | "
            f"{_v(m.get('avg_forward_return_1d_test'))} | {_v(m.get('avg_forward_return_3d_test'))} | {_v(m.get('avg_forward_return_5d_test'))} |"
        )
    lines.append("")

    warnings = summary.get("warnings") or []
    lines.append("## Uyarılar")
    lines.append("")
    if not warnings:
        lines.append("*Yok.*")
    else:
        for w in warnings:
            lines.append(f"- {w}")
    lines.append("")

    rec = summary.get("recommended_actions") or []
    lines.append("## Önerilen aksiyonlar")
    lines.append("")
    if not rec:
        lines.append("*Yok.*")
    else:
        for r in rec:
            lines.append(f"- {r}")
    lines.append("")

    lines.append("## Metodoloji notu (data leakage önleme)")
    lines.append("")
    lines.append(
        "- Edge state **yalnızca train window** içindeki realized outcomes ile hesaplanır.\n"
        "- Test window'da edge state **sabit mapping** olarak uygulanır (recompute edilmez).\n"
        "- Bu nedenle train/test ayrımı **data leakage** riskini minimize eder.\n"
    )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Signal outcomes tabanlı edge_state forward validation.")
    p.add_argument("--state-dir", type=str, required=True, help="signal_outcomes.csv içeren state klasörü.")
    p.add_argument("--reports-dir", type=str, default="reports", help="Rapor yazılacak klasör.")
    p.add_argument("--train-window-days", type=int, default=60)
    p.add_argument("--test-window-days", type=int, default=20)
    p.add_argument("--step-days", type=int, default=None)
    p.add_argument("--max-windows", type=int, default=20)
    p.add_argument("--write-windows-csv", action="store_true", help="Window detay CSV üret.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    wc = WindowConfig(
        train_window_days=int(args.train_window_days),
        test_window_days=int(args.test_window_days),
        step_days=int(args.step_days) if args.step_days is not None else None,
        max_windows=int(args.max_windows) if args.max_windows is not None else None,
    )
    summary = build_signal_outcome_edge_validation(
        state_dir=Path(args.state_dir),
        reports_dir=Path(args.reports_dir),
        window_cfg=wc,
    )
    paths = write_signal_outcome_edge_validation_artifacts(
        summary=summary,
        reports_dir=Path(args.reports_dir),
        write_windows_csv=bool(args.write_windows_csv),
    )
    print(f"Yazıldı: {paths['json']}")  # noqa: T201
    print(f"Yazıldı: {paths['md']}")  # noqa: T201
    if bool(args.write_windows_csv):
        print(f"Yazıldı: {paths['csv']}")  # noqa: T201
    print(f"Verdict: {summary.get('overall_verdict')}")  # noqa: T201


if __name__ == "__main__":
    main()

