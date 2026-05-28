# -*- coding: utf-8 -*-
"""
Multi-run capacity pressure backtest-style rapor (analytics layer).

Hedef:
- Capacity baskısı (MAX_POSITIONS_REACHED / portfolio_capacity_reject) kalıcı mı?
- Capacity reject adayları zaman içinde approve edilenlerden daha mı iyi?
- +1 / +2 counterfactual multi-run boyunca umut veriyor mu?
- Aynı ticker tekrarları / konsantrasyon tekrarlayan pattern mi?

Öncelikli kaynak:
- reports/execution_outcome_evaluation_dataset*.csv (tarihçeli snapshot varsa onları kullanır)
Fallback:
- reports/execution_outcome_evaluation_dataset.csv (tek dosya)
- state_dir/latest_risk_checks.csv + state_dir/latest_signals.csv + state_dir/signal_outcomes.csv ile best-effort reconstruction

Çıktı:
- reports/multi_run_capacity_pressure_backtest_report.json
- reports/multi_run_capacity_pressure_backtest_report.md
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
    except OSError:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _safe_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _safe_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _to_str(s: pd.Series) -> pd.Series:
    return s.fillna("NA").astype(str) if s is not None else pd.Series(dtype=str)


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce") if s is not None else pd.Series(dtype=float)


def _mean_or_none(s: pd.Series) -> Optional[float]:
    x = _to_num(s).dropna()
    return None if x.empty else float(x.mean())


def _median_or_none(s: pd.Series) -> Optional[float]:
    x = _to_num(s).dropna()
    return None if x.empty else float(x.median())


def _positive_rate(s: pd.Series) -> Optional[float]:
    x = _to_num(s).dropna()
    return None if x.empty else float((x > 0).sum() / len(x))


def identify_capacity_rejects(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=bool)
    m = pd.Series(False, index=df.index)
    if "risk_reject_class" in df.columns:
        m = m | (_to_str(df["risk_reject_class"]) == "portfolio_capacity_reject")
    if "normalized_risk_reason" in df.columns:
        m = m | (_to_str(df["normalized_risk_reason"]).str.lower() == "max_positions_reached")
    return m.fillna(False).astype(bool)


def identify_true_risk_rejects(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=bool)
    if "risk_reject_class" in df.columns:
        return (_to_str(df["risk_reject_class"]) == "true_risk_reject").fillna(False).astype(bool)
    # fallback: risk_decision=REJECT and not max_positions_reached
    if "risk_decision" in df.columns:
        rej = _to_str(df["risk_decision"]).str.upper() == "REJECT"
        cap = identify_capacity_rejects(df)
        return (rej & (~cap)).fillna(False).astype(bool)
    return pd.Series(False, index=df.index, dtype=bool)


def identify_approved(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty or "risk_decision" not in df.columns:
        return pd.Series(False, index=df.index if df is not None else None, dtype=bool)
    return (_to_str(df["risk_decision"]).str.upper() == "APPROVE").fillna(False).astype(bool)


def identify_position_reduce(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=bool)
    if "position_decision_status" in df.columns:
        return (_to_str(df["position_decision_status"]).str.upper() == "REDUCE").fillna(False).astype(bool)
    return pd.Series(False, index=df.index, dtype=bool)


def identify_executed(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=bool)
    if "has_execution" in df.columns:
        return df["has_execution"].fillna(False).astype(bool)
    if "execution_created" in df.columns:
        return df["execution_created"].fillna(False).astype(bool)
    return pd.Series(False, index=df.index, dtype=bool)


def identify_non_executed(df: pd.DataFrame) -> pd.Series:
    ex = identify_executed(df)
    return (~ex).fillna(False).astype(bool)


def _top_counts(s: pd.Series, top_n: int = 10) -> Dict[str, int]:
    x = _to_str(s).astype(str).str.strip()
    x = x[x != ""]
    if x.empty:
        return {}
    vc = x.value_counts().head(int(top_n))
    return {str(k): int(v) for k, v in vc.to_dict().items()}


def _parse_date_key(v: Any) -> str:
    # evaluator dataset bazen "2026-03-23 00:00:00" biçiminde gelebiliyor
    if v is None:
        return "NA"
    s = str(v)
    if s == "" or s.lower() == "nan":
        return "NA"
    return s.split(" ")[0] if " " in s else s


def _normalize_signal_date_column(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty or "signal_date" not in df.columns:
        return df
    out = df.copy()
    out["signal_date"] = out["signal_date"].map(_parse_date_key)
    return out


@dataclass
class Coverage:
    runs_requested: int
    runs_found: int
    dates_found: int
    source_mode: str
    data_completeness_notes: List[str]
    run_ids: List[str]


def _glob_reports_datasets(reports_dir: Path) -> List[Path]:
    # tarihçeli dosyalar yoksa en azından base dosyayı döndür
    pats = [
        "execution_outcome_evaluation_dataset_*.csv",
        "execution_outcome_evaluation_dataset*.csv",
    ]
    found: List[Path] = []
    for pat in pats:
        found.extend(sorted(reports_dir.glob(pat)))
    # uniq
    uniq: Dict[str, Path] = {}
    for p in found:
        uniq[str(p.resolve())] = p
    out = list(uniq.values())
    # en yeni önce
    out.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    return out


def _extract_snapshot_timestamp(name: str, *, prefix: str, suffix: str) -> Optional[str]:
    """
    Örnek:
    - execution_outcome_evaluation_dataset_20260401_154504.csv
    - execution_outcome_evaluation_summary_20260401_154504.json
    """
    pattern = rf"^{re.escape(prefix)}(\d{{8}}_\d{{6}}){re.escape(suffix)}$"
    m = re.match(pattern, str(name))
    if not m:
        return None
    return str(m.group(1))


def _discover_history_snapshot_pairs(
    reports_dir: Path,
    *,
    lookback_runs: int,
) -> Tuple[List[Tuple[str, Path, Path]], List[str]]:
    """
    reports/history altında dataset+summary timestamp eşleşmelerini bulur.
    Çıktı: [(timestamp, dataset_path, summary_path), ...]
    """
    notes: List[str] = []
    history_dir = reports_dir / "history"
    if not history_dir.exists() or not history_dir.is_dir():
        notes.append("reports/history bulunamadı.")
        return [], notes

    ds_files = sorted(history_dir.glob("execution_outcome_evaluation_dataset_*.csv"))
    sm_files = sorted(history_dir.glob("execution_outcome_evaluation_summary_*.json"))
    if not ds_files and not sm_files:
        notes.append("reports/history altında evaluator snapshot bulunamadı.")
        return [], notes

    ds_map: Dict[str, List[Path]] = {}
    sm_map: Dict[str, List[Path]] = {}

    for p in ds_files:
        ts = _extract_snapshot_timestamp(
            p.name,
            prefix="execution_outcome_evaluation_dataset_",
            suffix=".csv",
        )
        if ts:
            ds_map.setdefault(ts, []).append(p)

    for p in sm_files:
        ts = _extract_snapshot_timestamp(
            p.name,
            prefix="execution_outcome_evaluation_summary_",
            suffix=".json",
        )
        if ts:
            sm_map.setdefault(ts, []).append(p)

    all_ts = sorted(set(ds_map.keys()) | set(sm_map.keys()), reverse=True)
    pairs: List[Tuple[str, Path, Path]] = []

    for ts in all_ts:
        ds_list = ds_map.get(ts, [])
        sm_list = sm_map.get(ts, [])
        if len(ds_list) == 0:
            notes.append(f"history skip: dataset eksik (ts={ts}).")
            continue
        if len(sm_list) == 0:
            notes.append(f"history skip: summary eksik (ts={ts}).")
            continue
        if len(ds_list) > 1:
            notes.append(f"history skip: duplicate dataset timestamp (ts={ts}, count={len(ds_list)}).")
            continue
        if len(sm_list) > 1:
            notes.append(f"history skip: duplicate summary timestamp (ts={ts}, count={len(sm_list)}).")
            continue
        ds = ds_list[0]
        sm = sm_list[0]
        if (not ds.exists()) or (not sm.exists()):
            notes.append(f"history skip: dosya bulunamadi (ts={ts}).")
            continue
        try:
            if ds.stat().st_size == 0 or sm.stat().st_size == 0:
                notes.append(f"history skip: bos dosya (ts={ts}).")
                continue
        except OSError:
            notes.append(f"history skip: stat hatasi (ts={ts}).")
            continue
        pairs.append((ts, ds, sm))

    if lookback_runs > 0:
        pairs = pairs[: int(lookback_runs)]
    return pairs, notes


def _best_effort_reconstruct_from_state(state_dir: Path) -> Tuple[pd.DataFrame, List[str]]:
    notes: List[str] = []
    risk = _safe_read_csv(state_dir / "latest_risk_checks.csv")
    sig = _safe_read_csv(state_dir / "latest_signals.csv")
    outc = _safe_read_csv(state_dir / "signal_outcomes.csv")

    if risk.empty and sig.empty and outc.empty:
        notes.append("state_dir reconstruction: latest_risk_checks/latest_signals/signal_outcomes bulunamadı veya boş.")
        return pd.DataFrame(), notes

    # normalize columns
    if "ticker" not in risk.columns and "symbol" in risk.columns:
        risk = risk.rename(columns={"symbol": "ticker"})
    if "ticker" not in sig.columns and "symbol" in sig.columns:
        sig = sig.rename(columns={"symbol": "ticker"})

    # risk_decision + normalized_risk_reason
    if "decision" in risk.columns and "risk_decision" not in risk.columns:
        risk = risk.rename(columns={"decision": "risk_decision"})
    if "risk_reason" in risk.columns and "normalized_risk_reason" not in risk.columns:
        risk = risk.rename(columns={"risk_reason": "normalized_risk_reason"})
    if "reason" in risk.columns and "normalized_risk_reason" not in risk.columns:
        risk = risk.rename(columns={"reason": "normalized_risk_reason"})

    # signal_date
    if "signal_date" not in sig.columns and "date" in sig.columns:
        sig = sig.rename(columns={"date": "signal_date"})

    base = sig.copy() if not sig.empty else pd.DataFrame()
    if base.empty and not risk.empty:
        base = risk.copy()
    if base.empty:
        base = pd.DataFrame()

    if not base.empty and not risk.empty and ("ticker" in base.columns) and ("ticker" in risk.columns):
        base = base.merge(risk, on="ticker", how="left", suffixes=("", "_risk"))
        notes.append("state_dir reconstruction: latest_signals + latest_risk_checks ticker ile birleştirildi.")
    else:
        notes.append("state_dir reconstruction: risk/signal birleştirme sınırlı (ticker eksik olabilir).")

    if not outc.empty and ("ticker" in base.columns) and ("ticker" in outc.columns):
        # signal_date varsa ticker+signal_date ile; yoksa ticker ile
        if "signal_date" in base.columns and "signal_date" in outc.columns:
            base = base.merge(outc, on=["ticker", "signal_date"], how="left", suffixes=("", "_outcome"))
            notes.append("state_dir reconstruction: signal_outcomes ticker+signal_date ile birleştirildi.")
        else:
            base = base.merge(outc, on=["ticker"], how="left", suffixes=("", "_outcome"))
            notes.append("state_dir reconstruction: signal_outcomes sadece ticker ile birleştirildi (zayıf eşleşme).")
    else:
        notes.append("state_dir reconstruction: signal_outcomes yok veya birleştirilemedi.")

    return base, notes


def load_historical_inputs(
    *,
    state_dir: Path,
    reports_dir: Path,
    lookback_runs: int = 30,
) -> Tuple[pd.DataFrame, Coverage]:
    notes: List[str] = []

    # 1) Öncelik: reports/history timestamp eşleşmiş snapshot çiftleri
    history_pairs, history_notes = _discover_history_snapshot_pairs(
        reports_dir,
        lookback_runs=int(lookback_runs),
    )
    notes.extend(history_notes)
    if history_pairs:
        run_ids: List[str] = []
        dfs: List[pd.DataFrame] = []
        for ts, ds_path, sm_path in history_pairs:
            # summary dosyasını da parse etmeyi deneriz; bozuksa skip
            try:
                _ = json.loads(sm_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                notes.append(f"history skip: bozuk summary json (ts={ts}, file={sm_path.name}).")
                continue

            df = _safe_read_csv(ds_path)
            if df.empty:
                notes.append(f"history skip: boş/okunamayan dataset (ts={ts}, file={ds_path.name}).")
                continue
            rid = ts
            run_ids.append(rid)
            df = df.copy()
            df["source_run_id"] = rid
            dfs.append(df)

        if dfs:
            big = pd.concat(dfs, ignore_index=True)
            big = _normalize_signal_date_column(big)
            dates_found = int(_to_str(big["signal_date"]).nunique()) if "signal_date" in big.columns else 0
            notes.append(f"Kaynak: reports/history snapshot pair mode ({len(dfs)} run).")
            cov = Coverage(
                runs_requested=int(lookback_runs),
                runs_found=int(len(dfs)),
                dates_found=dates_found,
                source_mode="reports_history_snapshot_pairs",
                data_completeness_notes=notes,
                run_ids=run_ids,
            )
            return big, cov
        notes.append("reports/history eşleşmeleri bulundu ancak geçerli dataset yüklenemedi.")

    # 2) Fallback: reports/ kök dataset keşfi
    paths = _glob_reports_datasets(reports_dir)
    paths = paths[: int(lookback_runs)]

    run_ids: List[str] = []
    dfs: List[pd.DataFrame] = []

    if paths:
        for p in paths:
            df = _safe_read_csv(p)
            if df.empty:
                continue
            rid = p.name
            run_ids.append(rid)
            df = df.copy()
            df["source_run_id"] = rid
            dfs.append(df)
        if dfs:
            big = pd.concat(dfs, ignore_index=True)
            big = _normalize_signal_date_column(big)
            dates_found = int(_to_str(big["signal_date"]).nunique()) if "signal_date" in big.columns else 0
            notes.append(f"Kaynak: reports_dir dataset snapshot(ları) ({len(dfs)} dosya).")
            cov = Coverage(
                runs_requested=int(lookback_runs),
                runs_found=int(len(dfs)),
                dates_found=dates_found,
                source_mode="reports_dir_evaluator_datasets",
                data_completeness_notes=notes,
                run_ids=run_ids,
            )
            return big, cov
        notes.append("reports_dir altında dataset dosyaları var ama okunabilir/boş olmayan bulunamadı.")

    # 3) Fallback reconstruction (state_dir)
    recon, recon_notes = _best_effort_reconstruct_from_state(state_dir)
    recon = _normalize_signal_date_column(recon) if not recon.empty else recon
    if not recon_notes:
        recon_notes = []
    notes.extend(recon_notes)
    dates_found = int(_to_str(recon["signal_date"]).nunique()) if (not recon.empty and "signal_date" in recon.columns) else 0
    cov = Coverage(
        runs_requested=int(lookback_runs),
        runs_found=1 if not recon.empty else 0,
        dates_found=dates_found,
        source_mode="state_dir_best_effort_reconstruction",
        data_completeness_notes=notes,
        run_ids=["state_dir_reconstruction"] if not recon.empty else [],
    )
    return recon, cov


def build_time_series(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or "signal_date" not in df.columns:
        return {
            "by_date": {},
            "worst_pressure_days": [],
            "best_pressure_days": [],
            "days_where_capacity_rejects_outperformed_approvals": [],
        }
    cap_m = identify_capacity_rejects(df)
    app_m = identify_approved(df)
    exec_m = identify_executed(df)

    out: Dict[str, Any] = {}
    dates = _to_str(df["signal_date"])
    for d in sorted(dates.unique()):
        sub = df[dates == d].copy()
        if sub.empty:
            continue
        sub_cap = sub[cap_m.loc[sub.index]] if isinstance(cap_m, pd.Series) else pd.DataFrame()
        sub_app = sub[app_m.loc[sub.index]] if isinstance(app_m, pd.Series) else pd.DataFrame()

        cand = int(len(sub))
        cap_n = int(len(sub_cap))
        app_n = int(len(sub_app))
        ex_n = int(exec_m.loc[sub.index].sum()) if isinstance(exec_m, pd.Series) else 0
        rate = float(cap_n / cand) if cand else 0.0

        out[d] = {
            "candidate_count": cand,
            "approve_count": app_n,
            "portfolio_capacity_reject_count": cap_n,
            "capacity_reject_rate": rate,
            "executed_count": ex_n,
            "avg_ranking_score_approved": _mean_or_none(sub_app.get("ranking_score")) if "ranking_score" in sub_app.columns else None,
            "avg_ranking_score_capacity_rejected": _mean_or_none(sub_cap.get("ranking_score")) if "ranking_score" in sub_cap.columns else None,
            "avg_realized_return_approved": _mean_or_none(sub_app.get("realized_return")) if "realized_return" in sub_app.columns else None,
            "avg_realized_return_capacity_rejected": _mean_or_none(sub_cap.get("realized_return")) if "realized_return" in sub_cap.columns else None,
        }

    items = [(k, v["portfolio_capacity_reject_count"], v["capacity_reject_rate"]) for k, v in out.items()]
    worst = sorted(items, key=lambda x: (x[1], x[2]), reverse=True)[:10]
    best = sorted(items, key=lambda x: (x[1], x[2]))[:10]

    outperf: List[Dict[str, Any]] = []
    for k, v in out.items():
        cap_rr = v.get("avg_realized_return_capacity_rejected")
        app_rr = v.get("avg_realized_return_approved")
        if cap_rr is None or app_rr is None:
            continue
        if float(cap_rr) > float(app_rr):
            outperf.append({"signal_date": k, "cap_avg_realized_return": float(cap_rr), "app_avg_realized_return": float(app_rr)})
    outperf.sort(key=lambda x: (x["cap_avg_realized_return"] - x["app_avg_realized_return"]), reverse=True)

    return {
        "by_date": out,
        "worst_pressure_days": [{"signal_date": k, "capacity_reject_count": int(c), "capacity_reject_rate": float(r)} for k, c, r in worst],
        "best_pressure_days": [{"signal_date": k, "capacity_reject_count": int(c), "capacity_reject_rate": float(r)} for k, c, r in best],
        "days_where_capacity_rejects_outperformed_approvals": outperf[:10],
    }


def compare_groups_aggregate(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty:
        return {"assessment": "insufficient_data", "reasoning": ["Veri yok."]}
    cap = df[identify_capacity_rejects(df)].copy()
    app = df[identify_approved(df)].copy()

    def stats(sub: pd.DataFrame) -> Dict[str, Any]:
        return {
            "row_count": int(len(sub)),
            "avg_ranking_score": _mean_or_none(sub.get("ranking_score")) if "ranking_score" in sub.columns else None,
            "median_ranking_score": _median_or_none(sub.get("ranking_score")) if "ranking_score" in sub.columns else None,
            "avg_realized_return": _mean_or_none(sub.get("realized_return")) if "realized_return" in sub.columns else None,
            "median_realized_return": _median_or_none(sub.get("realized_return")) if "realized_return" in sub.columns else None,
            "positive_realized_return_rate": _positive_rate(sub.get("realized_return")) if "realized_return" in sub.columns else None,
            "avg_forward_return_1d": _mean_or_none(sub.get("forward_return_1d")) if "forward_return_1d" in sub.columns else None,
            "avg_forward_return_3d": _mean_or_none(sub.get("forward_return_3d")) if "forward_return_3d" in sub.columns else None,
            "avg_forward_return_5d": _mean_or_none(sub.get("forward_return_5d")) if "forward_return_5d" in sub.columns else None,
        }

    app_s = stats(app)
    cap_s = stats(cap)
    reasoning: List[str] = []

    if app_s["row_count"] < 2 or cap_s["row_count"] < 2:
        return {
            "approved_group_stats": app_s,
            "capacity_rejected_group_stats": cap_s,
            "assessment": "insufficient_data",
            "reasoning": ["Gruplar için örneklem yetersiz."],
        }

    app_rr = app_s.get("avg_realized_return")
    cap_rr = cap_s.get("avg_realized_return")
    if app_rr is not None and cap_rr is not None:
        reasoning.append(f"Avg realized_return: APPROVE={app_rr:.4f}, CAPACITY_REJECT={cap_rr:.4f}.")

    if app_rr is not None and cap_rr is not None and float(cap_rr) >= float(app_rr):
        assessment = "capacity_constraint_may_be_too_tight"
        reasoning.append("Capacity-reject outcome APPROVE'a yakın/üstte; kapasite kısıtı fazla sıkı olabilir.")
    elif app_rr is not None and cap_rr is not None and float(app_rr) > float(cap_rr) + 0.005:
        assessment = "current_capacity_selection_looks_reasonable"
        reasoning.append("APPROVE belirgin daha iyi; mevcut kapasite seçimi makul görünüyor olabilir.")
    else:
        assessment = "mixed"
        reasoning.append("Fark net değil; mixed.")

    return {
        "approved_group_stats": app_s,
        "capacity_rejected_group_stats": cap_s,
        "assessment": assessment,
        "reasoning": reasoning,
    }


def stability_of_signal(time_series: Dict[str, Any]) -> Dict[str, Any]:
    by_date = (time_series or {}).get("by_date") or {}
    if not isinstance(by_date, dict) or not by_date:
        return {"assessment": "insufficient_data", "reasoning": ["Gün bazlı seri yok."]}

    dates = list(by_date.keys())
    total_days = len(dates)
    if total_days == 0:
        return {"assessment": "insufficient_data", "reasoning": ["Gün sayısı 0."]}

    pressure_days = 0
    cap_better_days = 0
    app_better_days = 0
    for d, v in by_date.items():
        if int(v.get("portfolio_capacity_reject_count", 0)) > 0:
            pressure_days += 1
        cap_rr = v.get("avg_realized_return_capacity_rejected")
        app_rr = v.get("avg_realized_return_approved")
        if cap_rr is None or app_rr is None:
            continue
        if float(cap_rr) > float(app_rr):
            cap_better_days += 1
        elif float(app_rr) > float(cap_rr):
            app_better_days += 1

    frac_pressure = float(pressure_days / total_days)
    frac_cap_better = float(cap_better_days / total_days)
    frac_app_better = float(app_better_days / total_days)

    reasoning: List[str] = [
        f"capacity_pressure_present_in_fraction_of_days={frac_pressure:.2f}",
        f"capacity_rejects_outperformed_in_fraction_of_days={frac_cap_better:.2f}",
        f"approved_outperformed_in_fraction_of_days={frac_app_better:.2f}",
    ]

    if total_days < 3:
        return {
            "capacity_pressure_present_in_fraction_of_days": frac_pressure,
            "capacity_rejects_outperformed_in_fraction_of_days": frac_cap_better,
            "approved_outperformed_in_fraction_of_days": frac_app_better,
            "assessment": "insufficient_data",
            "reasoning": reasoning + ["Gün sayısı çok az; stabilite yorumu için yetersiz."],
        }

    if frac_pressure >= 0.4 and frac_cap_better >= 0.3:
        assessment = "persistent_capacity_pressure_signal"
        reasoning.append("Birçok günde capacity baskısı var ve capacity reject performansı sıkça daha iyi; kalıcı sinyal olabilir.")
    elif frac_pressure < 0.2:
        assessment = "weak_or_unstable_signal"
        reasoning.append("Capacity baskısı nadir; zayıf/istikrarsız sinyal.")
    else:
        assessment = "weak_or_unstable_signal"
        reasoning.append("Pattern tutarsız; zayıf/istikrarsız sinyal.")

    return {
        "capacity_pressure_present_in_fraction_of_days": frac_pressure,
        "capacity_rejects_outperformed_in_fraction_of_days": frac_cap_better,
        "approved_outperformed_in_fraction_of_days": frac_app_better,
        "assessment": assessment,
        "reasoning": reasoning,
    }


def _pick_added_candidates_for_day(sub: pd.DataFrame, plus_k: int) -> pd.DataFrame:
    if sub.empty or "ranking_score" not in sub.columns:
        return pd.DataFrame()
    cap = sub[identify_capacity_rejects(sub)].copy()
    if cap.empty:
        return pd.DataFrame()
    cap["_rk"] = _to_num(cap["ranking_score"])
    cap = cap.dropna(subset=["_rk"]).sort_values("_rk", ascending=False).head(int(plus_k))
    return cap


def simulate_counterfactuals(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or "signal_date" not in df.columns:
        return {"plus_1_assessment": "insufficient_data", "plus_2_assessment": "insufficient_data"}

    dates = _to_str(df["signal_date"])
    plus1_added: List[pd.DataFrame] = []
    plus2_added: List[pd.DataFrame] = []
    plus1_win = 0
    plus2_win = 0
    days_considered = 0

    for d in sorted(dates.unique()):
        sub = df[dates == d].copy()
        if sub.empty:
            continue
        days_considered += 1
        a1 = _pick_added_candidates_for_day(sub, 1)
        a2 = _pick_added_candidates_for_day(sub, 2)
        if not a1.empty:
            plus1_added.append(a1)
            rr = _mean_or_none(a1.get("realized_return")) if "realized_return" in a1.columns else None
            if rr is not None and rr > 0:
                plus1_win += 1
        if not a2.empty:
            plus2_added.append(a2)
            rr2 = _mean_or_none(a2.get("realized_return")) if "realized_return" in a2.columns else None
            if rr2 is not None and rr2 > 0:
                plus2_win += 1

    add1 = pd.concat(plus1_added, ignore_index=True) if plus1_added else pd.DataFrame()
    add2 = pd.concat(plus2_added, ignore_index=True) if plus2_added else pd.DataFrame()

    def _summary(add: pd.DataFrame) -> Dict[str, Any]:
        return {
            "total_additional_candidates": int(len(add)),
            "avg_realized_return_of_added_candidates": _mean_or_none(add.get("realized_return")) if "realized_return" in add.columns else None,
            "positive_realized_return_rate": _positive_rate(add.get("realized_return")) if "realized_return" in add.columns else None,
            "avg_forward_return_1d": _mean_or_none(add.get("forward_return_1d")) if "forward_return_1d" in add.columns else None,
            "avg_forward_return_3d": _mean_or_none(add.get("forward_return_3d")) if "forward_return_3d" in add.columns else None,
            "avg_forward_return_5d": _mean_or_none(add.get("forward_return_5d")) if "forward_return_5d" in add.columns else None,
        }

    s1 = _summary(add1)
    s2 = _summary(add2)
    win1 = float(plus1_win / days_considered) if days_considered else 0.0
    win2 = float(plus2_win / days_considered) if days_considered else 0.0

    def _assess(s: Dict[str, Any], win: float) -> str:
        if days_considered < 3 or s.get("total_additional_candidates", 0) == 0:
            return "insufficient_data"
        rr = s.get("avg_realized_return_of_added_candidates")
        if rr is None:
            return "insufficient_data"
        if float(rr) > 0 and win >= 0.4:
            return "promising"
        if float(rr) > 0 or win >= 0.4:
            return "mixed"
        return "not_supported"

    return {
        "plus_1_total_additional_candidates": int(s1["total_additional_candidates"]),
        "plus_2_total_additional_candidates": int(s2["total_additional_candidates"]),
        "plus_1_avg_realized_return_of_added_candidates": s1["avg_realized_return_of_added_candidates"],
        "plus_2_avg_realized_return_of_added_candidates": s2["avg_realized_return_of_added_candidates"],
        "plus_1_positive_realized_return_rate": s1["positive_realized_return_rate"],
        "plus_2_positive_realized_return_rate": s2["positive_realized_return_rate"],
        "plus_1_avg_forward_return_1d": s1["avg_forward_return_1d"],
        "plus_1_avg_forward_return_3d": s1["avg_forward_return_3d"],
        "plus_1_avg_forward_return_5d": s1["avg_forward_return_5d"],
        "plus_2_avg_forward_return_1d": s2["avg_forward_return_1d"],
        "plus_2_avg_forward_return_3d": s2["avg_forward_return_3d"],
        "plus_2_avg_forward_return_5d": s2["avg_forward_return_5d"],
        "plus_1_day_level_win_rate": win1,
        "plus_2_day_level_win_rate": win2,
        "plus_1_assessment": _assess(s1, win1),
        "plus_2_assessment": _assess(s2, win2),
        "notes": [
            f"days_considered={days_considered}",
            "Counterfactual: her gün capacity reject grubundan ranking_score en yüksek ilk k aday eklendi varsayımı.",
        ],
    }


def cutoff_quality_over_time(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or "signal_date" not in df.columns or "ranking_score" not in df.columns:
        return {"assessment": "insufficient_data", "reasoning": ["signal_date veya ranking_score yok."]}

    dates = _to_str(df["signal_date"])
    app_m = identify_approved(df)
    cap_m = identify_capacity_rejects(df)
    rk = _to_num(df["ranking_score"])

    day_rows: Dict[str, Any] = {}
    days_with_above = 0
    total_above = 0

    for d in sorted(dates.unique()):
        sub_idx = df.index[dates == d]
        app_idx = [i for i in sub_idx if bool(app_m.loc[i])]
        cap_idx = [i for i in sub_idx if bool(cap_m.loc[i])]
        if not app_idx or not cap_idx:
            continue
        app_scores = rk.loc[app_idx].dropna()
        cap_scores = rk.loc[cap_idx].dropna()
        if app_scores.empty or cap_scores.empty:
            continue
        cutoff = float(app_scores.min())
        above = int((cap_scores > cutoff).sum())
        total_above += above
        if above > 0:
            days_with_above += 1
        day_rows[d] = {
            "approved_bottom_band_avg_score": float(app_scores.nsmallest(min(3, len(app_scores))).mean()),
            "capacity_rejected_top_band_avg_score": float(cap_scores.nlargest(min(3, len(cap_scores))).mean()),
            "capacity_rejected_above_cutoff_count": above,
        }

    if not day_rows:
        return {"days_with_rejected_above_cutoff": 0, "total_rejected_above_cutoff_count": 0, "assessment": "insufficient_data", "reasoning": ["Gün bazlı cutoff karşılaştırması üretilemedi."]}

    frac = float(days_with_above / len(day_rows)) if day_rows else 0.0
    reasoning = [f"days_with_rejected_above_cutoff={days_with_above}", f"total_rejected_above_cutoff_count={total_above}", f"fraction_of_days_with_above={frac:.2f}"]
    if frac >= 0.3 and total_above > 0:
        assessment = "cutoff_mismatch_suggested"
        reasoning.append("Sıklıkla capacity reject adayları APPROVE cutoff üstünde; cutoff/selection iyileştirmesi gerekli olabilir.")
    elif total_above == 0:
        assessment = "cutoff_looks_consistent"
        reasoning.append("Capacity reject adayları cutoff üstünde görünmüyor; cutoff tutarlı olabilir.")
    else:
        assessment = "mixed"
        reasoning.append("Kısmi işaretler var; mixed.")

    return {
        "by_date": day_rows,
        "days_with_rejected_above_cutoff": int(days_with_above),
        "total_rejected_above_cutoff_count": int(total_above),
        "assessment": assessment,
        "reasoning": reasoning,
    }


def concentration_patterns_over_time(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty or "signal_date" not in df.columns or "ticker" not in df.columns:
        return {"assessment": "insufficient_data", "reasoning": ["signal_date/ticker yok."]}
    cap = df[identify_capacity_rejects(df)].copy()
    if cap.empty:
        return {
            "same_day_duplicate_ticker_days": 0,
            "duplicate_ticker_frequency": {},
            "top_repeated_tickers_among_capacity_rejects": {},
            "assessment": "concentration_not_a_major_factor",
            "reasoning": ["Capacity reject yok; konsantrasyon etkisi ölçülemedi."],
        }
    cap = _normalize_signal_date_column(cap)
    key = _to_str(cap["signal_date"]) + "|" + _to_str(cap["ticker"])
    vc = key.value_counts()
    dup = vc[vc > 1]
    dup_days = int(_to_str(dup.index.to_series()).str.split("|").str[0].nunique()) if not dup.empty else 0

    # per ticker frequency among capacity rejects
    top_tickers = _top_counts(cap["ticker"], top_n=20)
    strat = _top_counts(cap["strategy_name"], top_n=20) if "strategy_name" in cap.columns else {}

    reasoning: List[str] = [f"same_day_duplicate_ticker_days={dup_days}"]
    if dup_days >= 2:
        assessment = "concentration_likely_contributes_to_capacity_pressure"
        reasoning.append("Birden fazla günde aynı ticker tekrarları var; konsantrasyon kapasite baskısına katkı yapıyor olabilir.")
    elif dup_days == 0:
        assessment = "concentration_not_a_major_factor"
        reasoning.append("Aynı gün duplicate ticker görülmedi.")
    else:
        assessment = "mixed"
        reasoning.append("Sınırlı duplicate; mixed.")

    return {
        "same_day_duplicate_ticker_days": dup_days,
        "duplicate_ticker_frequency": {str(k): int(v) for k, v in dup.head(50).to_dict().items()},
        "top_repeated_tickers_among_capacity_rejects": top_tickers,
        "strategy_concentration": strat,
        "assessment": assessment,
        "reasoning": reasoning,
    }


def build_decision_recommendation(
    *,
    stability: Dict[str, Any],
    counterfactual: Dict[str, Any],
    concentration: Dict[str, Any],
    cutoff: Dict[str, Any],
    agg_cmp: Dict[str, Any],
    coverage: Coverage,
) -> Dict[str, Any]:
    why: List[str] = []
    alternatives: List[str] = []

    # veri azsa direkt konservatif
    if coverage.dates_found < 3:
        return {
            "recommended_next_step": "keep_capacity_constant",
            "confidence": "low",
            "why": ["Yeterli tarihsel veri yok (dates_found < 3)."] + (coverage.data_completeness_notes or [])[:3],
            "alternative_options": ["Tarihçeli evaluator dataset snapshot üret (run başına)."],
        }

    conc_assess = str(concentration.get("assessment") or "")
    cutoff_assess = str(cutoff.get("assessment") or "")
    st_assess = str(stability.get("assessment") or "")
    p1 = str(counterfactual.get("plus_1_assessment") or "")
    p2 = str(counterfactual.get("plus_2_assessment") or "")

    if conc_assess == "concentration_likely_contributes_to_capacity_pressure":
        why.append("Aynı ticker tekrarları birden fazla günde görülüyor; önce konsantrasyon kontrolü iyileştirilmeli.")
        alternatives.extend(["test_plus_one_in_paper_trading", "keep_capacity_constant"])
        return {
            "recommended_next_step": "improve_concentration_controls_before_capacity_change",
            "confidence": "medium",
            "why": why + (concentration.get("reasoning") or [])[:2],
            "alternative_options": alternatives,
        }

    if cutoff_assess == "cutoff_mismatch_suggested":
        why.append("Capacity reject adayları sıkça APPROVE cutoff üstünde; selection/cutoff iyileştirmesi öncelikli.")
        alternatives.extend(["test_plus_one_in_paper_trading", "keep_capacity_constant"])
        return {
            "recommended_next_step": "improve_selection_cutoff_before_capacity_change",
            "confidence": "medium",
            "why": why + (cutoff.get("reasoning") or [])[:2],
            "alternative_options": alternatives,
        }

    if st_assess == "persistent_capacity_pressure_signal" and p1 == "promising":
        why.append("Capacity baskısı birçok günde var ve +1 counterfactual istikrarlı biçimde umut verici.")
        why.extend((agg_cmp.get("reasoning") or [])[:1])
        return {
            "recommended_next_step": "test_plus_one_in_paper_trading",
            "confidence": "medium",
            "why": why,
            "alternative_options": ["keep_capacity_constant", "consider_plus_two_only_after_more_data"],
        }

    if p2 == "promising" and p1 in ("mixed", "not_supported"):
        why.append("+2 umut verici görünüyor ama +1 karışık; daha fazla veri olmadan +2 erken.")
        return {
            "recommended_next_step": "consider_plus_two_only_after_more_data",
            "confidence": "low",
            "why": why + (counterfactual.get("notes") or [])[:1],
            "alternative_options": ["test_plus_one_in_paper_trading", "keep_capacity_constant"],
        }

    # default: veri var ama ikna edici değil
    why.append("Çoklu-run sinyali yeterince net değil; şimdilik kapasite sabit tutmak daha güvenli.")
    alternatives.extend(["test_plus_one_in_paper_trading", "improve_concentration_controls_before_capacity_change"])
    return {
        "recommended_next_step": "keep_capacity_constant",
        "confidence": "low",
        "why": why,
        "alternative_options": alternatives,
    }


def render_markdown_report(payload: Dict[str, Any]) -> str:
    es = payload.get("executive_summary") or {}
    cov = payload.get("run_coverage") or {}
    ts = payload.get("capacity_pressure_time_series") or {}
    agg = payload.get("aggregate_approved_vs_capacity_rejected") or {}
    stab = payload.get("stability_of_signal") or {}
    cf = payload.get("counterfactual_simulation_summary") or {}
    cutoff = payload.get("cutoff_quality_over_time") or {}
    conc = payload.get("concentration_patterns_over_time") or {}
    rec = payload.get("decision_recommendation") or {}

    lines: List[str] = []
    lines.append("# Multi-Run Capacity Pressure Backtest Report")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append(f"- runs_analyzed: **{es.get('runs_analyzed', 0)}**")
    lines.append(f"- dates_analyzed: **{es.get('dates_analyzed', 0)}**")
    lines.append(f"- overall_capacity_reject_rate: **{es.get('overall_capacity_reject_rate', 0.0):.2%}**")
    for t in es.get("top_takeaways", []) or []:
        lines.append(f"- {t}")
    lines.append("")

    lines.append("## Coverage and Data Quality")
    lines.append(f"- runs_requested: **{cov.get('runs_requested', 0)}**, runs_found: **{cov.get('runs_found', 0)}**, dates_found: **{cov.get('dates_found', 0)}**")
    lines.append(f"- source_mode: `{cov.get('source_mode', '')}`")
    for n in cov.get("data_completeness_notes", [])[:5]:
        lines.append(f"- {n}")
    lines.append("")

    lines.append("## Capacity Pressure Over Time")
    worst = ts.get("worst_pressure_days") or []
    if worst:
        lines.append("En yüksek baskı günleri (top 5):")
        for it in worst[:5]:
            lines.append(f"- {it.get('signal_date')}: count={it.get('capacity_reject_count')}, rate={it.get('capacity_reject_rate'):.2%}")
    else:
        lines.append("Time-series üretilemedi (signal_date yok veya veri yetersiz).")
    lines.append("")

    lines.append("## Approved vs Capacity-Rejected")
    lines.append(f"- assessment: **{agg.get('assessment', 'insufficient_data')}**")
    for r in (agg.get("reasoning") or [])[:3]:
        lines.append(f"- {r}")
    lines.append("")

    lines.append("## Counterfactual: +1 and +2")
    lines.append(f"- plus_1_assessment: **{cf.get('plus_1_assessment', 'insufficient_data')}**, day_level_win_rate={cf.get('plus_1_day_level_win_rate', 0.0):.2f}")
    lines.append(f"- plus_2_assessment: **{cf.get('plus_2_assessment', 'insufficient_data')}**, day_level_win_rate={cf.get('plus_2_day_level_win_rate', 0.0):.2f}")
    lines.append("")

    lines.append("## Cutoff Quality Over Time")
    lines.append(f"- assessment: **{cutoff.get('assessment', 'insufficient_data')}**")
    for r in (cutoff.get("reasoning") or [])[:3]:
        lines.append(f"- {r}")
    lines.append("")

    lines.append("## Concentration Patterns")
    lines.append(f"- assessment: **{conc.get('assessment', 'insufficient_data')}**")
    for r in (conc.get("reasoning") or [])[:3]:
        lines.append(f"- {r}")
    lines.append("")

    lines.append("## Final Recommendation")
    lines.append(f"- recommended_next_step: **{rec.get('recommended_next_step', '')}**")
    lines.append(f"- confidence: **{rec.get('confidence', '')}**")
    for w in rec.get("why", [])[:5]:
        lines.append(f"- {w}")
    if rec.get("alternative_options"):
        lines.append("- alternative_options: " + ", ".join([str(x) for x in rec.get("alternative_options")[:5]]))
    lines.append("")
    return "\n".join(lines)


def build_payload(*, df: pd.DataFrame, coverage: Coverage, lookback_runs: int) -> Dict[str, Any]:
    df = _normalize_signal_date_column(df) if df is not None else pd.DataFrame()

    total_rows = int(len(df))
    cap_rows = int(identify_capacity_rejects(df).sum()) if not df.empty else 0
    dates_analyzed = int(_to_str(df["signal_date"]).nunique()) if (not df.empty and "signal_date" in df.columns) else 0
    days_with_pressure = 0
    if not df.empty and "signal_date" in df.columns:
        ts = build_time_series(df)
        by = ts.get("by_date") or {}
        days_with_pressure = int(sum(1 for _, v in by.items() if int(v.get("portfolio_capacity_reject_count", 0)) > 0))
    else:
        ts = build_time_series(df)

    agg = compare_groups_aggregate(df)
    stab = stability_of_signal(ts)
    cf = simulate_counterfactuals(df)
    cutoff = cutoff_quality_over_time(df)
    conc = concentration_patterns_over_time(df)

    rec = build_decision_recommendation(
        stability=stab,
        counterfactual=cf,
        concentration=conc,
        cutoff=cutoff,
        agg_cmp=agg,
        coverage=coverage,
    )

    takeaways: List[str] = []
    takeaways.append(f"Capacity reject toplamı: {cap_rows} / {total_rows} (rate={(cap_rows/total_rows) if total_rows else 0.0:.2%}).")
    takeaways.append(f"Stability assessment: {stab.get('assessment', 'insufficient_data')}.")
    takeaways.append(f"Counterfactual +1/+2: {cf.get('plus_1_assessment')}/{cf.get('plus_2_assessment')}.")

    return {
        "generated_at_utc": _now_utc_iso(),
        "executive_summary": {
            "runs_analyzed": int(coverage.runs_found),
            "dates_analyzed": int(dates_analyzed),
            "total_rows": int(total_rows),
            "total_capacity_reject_rows": int(cap_rows),
            "overall_capacity_reject_rate": float(cap_rows / total_rows) if total_rows else 0.0,
            "days_with_capacity_pressure": int(days_with_pressure),
            "top_takeaways": takeaways[:3],
        },
        "run_coverage": {
            "runs_requested": int(coverage.runs_requested),
            "runs_found": int(coverage.runs_found),
            "dates_found": int(coverage.dates_found),
            "source_mode": coverage.source_mode,
            "data_completeness_notes": coverage.data_completeness_notes,
            "run_ids": coverage.run_ids[:50],
        },
        "capacity_pressure_time_series": ts,
        "aggregate_approved_vs_capacity_rejected": agg,
        "stability_of_signal": stab,
        "counterfactual_simulation_summary": cf,
        "cutoff_quality_over_time": cutoff,
        "concentration_patterns_over_time": conc,
        "decision_recommendation": rec,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", type=str, required=True)
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--lookback-runs", type=int, default=30)
    parser.add_argument("--lookback-days", type=int, default=30)  # şimdilik sadece rapor metadata; reconstruction genişletilebilir
    args = parser.parse_args(argv)

    state_dir = Path(args.state_dir)
    reports_dir = Path(args.reports_dir)

    df, cov = load_historical_inputs(state_dir=state_dir, reports_dir=reports_dir, lookback_runs=int(args.lookback_runs))
    payload = build_payload(df=df, coverage=cov, lookback_runs=int(args.lookback_runs))
    payload["params"] = {"lookback_runs": int(args.lookback_runs), "lookback_days": int(args.lookback_days)}
    payload["input_paths"] = {"state_dir": str(state_dir), "reports_dir": str(reports_dir)}

    out_json = reports_dir / "multi_run_capacity_pressure_backtest_report.json"
    out_md = reports_dir / "multi_run_capacity_pressure_backtest_report.md"
    _safe_write_json(out_json, payload)
    _safe_write_text(out_md, render_markdown_report(payload))
    logger.info("multi-run capacity report written: %s", str(out_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

