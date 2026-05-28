# -*- coding: utf-8 -*-
"""
Edge threshold debug artifact.

Amaç:
- edge do_not_trade bloklarının neden tuning ile değişmediğini netleştirmek.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import pandas as pd

from .signal_feature_store import generate_signal_id


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_read_json(path: Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _safe_read_csv(path: Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _norm(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    if s.lower() in {"nan", "none"}:
        return ""
    return s


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:  # noqa: BLE001
        return None


def _get(d: Any, *keys: str) -> Any:
    cur = d
    for k in keys:
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(k)
    return cur


def _extract_edge_fields(ud: Mapping[str, Any]) -> Dict[str, Any]:
    edge_layer = _get(ud, "final", "layers", "edge") or _get(ud, "intermediate", "edge") or {}
    if not isinstance(edge_layer, Mapping):
        edge_layer = {}
    overall = _norm(edge_layer.get("overall_status")).lower()
    reason = _norm(edge_layer.get("reason")).lower()
    # edge_score tercihen raw edge_decision raporundan
    edge_score = _safe_float(_get(ud, "intermediate", "edge", "edge_score"))
    if edge_score is None:
        edge_score = _safe_float(_get(ud, "final", "layers", "edge", "edge_score"))
    if edge_score is None:
        # bazı artefaktlar sadece raw keys içerir, fallback
        edge_score = _safe_float(_get(ud, "final", "layers", "edge", "edge_score"))
    rule_fired = _norm(_get(edge_layer, "edge_details_inferred", "rule_fired"))
    if not rule_fired:
        rule_fired = _norm(_get(ud, "intermediate", "edge", "decision_details", "rule_fired"))
    if not rule_fired:
        rule_fired = "unknown"
    tuning = _get(edge_layer, "edge_tuning")
    if not isinstance(tuning, Mapping):
        tuning = {}
    tuning_enabled = bool(tuning.get("enabled")) if "enabled" in tuning else False
    tuning_mode = _norm(tuning.get("mode") or "")
    tuning_applied = False
    det = _get(edge_layer, "edge_details_inferred")
    if isinstance(det, Mapping):
        tdet = det.get("tuning")
        if isinstance(tdet, Mapping):
            tuning_enabled = bool(tdet.get("enabled")) if "enabled" in tdet else tuning_enabled
            tuning_mode = _norm(tdet.get("mode") or tuning_mode)
            applied = tdet.get("applied")
            if isinstance(applied, Mapping) and len(applied) > 0:
                tuning_applied = True
    # robust: edge decision do_not_trade yakalama
    final_edge_status = "do_not_trade" if (overall == "do_not_trade" or reason == "edge_do_not_trade") else overall or ""
    return {
        "edge_score": edge_score,
        "rule_fired": rule_fired,
        "final_edge_status": final_edge_status,
        "tuning_enabled": bool(tuning_enabled),
        "tuning_mode": tuning_mode or "",
        "tuning_applied": bool(tuning_applied),
    }


def _compute_should_have_softened(*, tuning_enabled: bool, tuning_mode: str, edge_score: Optional[float], threshold: float) -> bool:
    if not tuning_enabled or edge_score is None:
        return False
    tm = str(tuning_mode or "").strip().lower()
    if tm == "conservative":
        lower_bound = threshold - 0.01
    elif tm == "moderate":
        lower_bound = threshold - 0.03
    else:
        lower_bound = threshold
    return (edge_score >= lower_bound) and (edge_score < threshold)


def build_edge_threshold_debug(
    *,
    state_dir: Path | str,
    reports_dir: Path | str,
) -> Dict[str, Any]:
    state_dir = Path(state_dir)
    reports_dir = Path(reports_dir)

    # Mode discovery: evaluator varsa onun altındaki unified_decision'ları kullan
    mode_paths: Dict[str, Path] = {}
    eval_root = reports_dir / "edge_policy_eval"
    if eval_root.exists():
        for m in ("baseline", "conservative", "moderate"):
            p = eval_root / m / "unified_decision.json"
            if p.exists() and p.stat().st_size > 0:
                mode_paths[m] = p
    if not mode_paths:
        # fallback: current run unified_decision.json
        p0 = reports_dir / "unified_decision.json"
        if p0.exists() and p0.stat().st_size > 0:
            mode_paths["baseline"] = p0

    sig_df = _safe_read_csv(state_dir / "latest_signals.csv")
    risk_df = _safe_read_csv(state_dir / "latest_risk_checks.csv")

    # signal_id üretimi için optional alanlar
    if not sig_df.empty:
        if "ticker" in sig_df.columns:
            sig_df["ticker"] = sig_df["ticker"].astype(str).str.strip().str.upper()
        if "signal_date" in sig_df.columns:
            sig_df["signal_date"] = pd.to_datetime(sig_df["signal_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        else:
            sig_df["signal_date"] = None

    records: list[Dict[str, Any]] = []
    diag_counts: Dict[str, int] = {}

    threshold_default = 0.12

    for mode, upath in mode_paths.items():
        ud = _safe_read_json(upath)
        ef = _extract_edge_fields(ud)
        # threshold: default 0.12; artefakt içinden varsa (decision_details.thresholds_used.do_not_trade_edge_score_min)
        thr = _safe_float(_get(ud, "final", "layers", "edge", "edge_details_inferred", "thresholds_used", "do_not_trade_edge_score_min"))
        if thr is None:
            thr = _safe_float(_get(ud, "intermediate", "edge", "decision_details", "thresholds_used", "do_not_trade_edge_score_min"))
        threshold = float(thr) if thr is not None else float(threshold_default)

        # tuning_mode inference: evaluator mod adı varsa onu kullan
        tuning_mode = ef.get("tuning_mode") or mode
        tuning_enabled = bool(ef.get("tuning_enabled")) if mode != "baseline" else bool(ef.get("tuning_enabled"))
        if mode in ("conservative", "moderate") and ef.get("tuning_mode") == "":
            tuning_enabled = True

        # edge do_not_trade değilse bu mod için kayıt yok
        if str(ef.get("final_edge_status") or "") != "do_not_trade":
            continue

        # per-signal record: do_not_trade global olduğu için tüm latest_signals satırları
        if sig_df.empty or "ticker" not in sig_df.columns:
            # hiç sinyal yoksa bile bir özet kayıt üretme; sadece boş geç
            continue

        for _, row in sig_df.iterrows():
            ticker = _norm(row.get("ticker")).upper()
            sdate = _norm(row.get("signal_date"))
            sid = _norm(row.get("signal_id")) if "signal_id" in sig_df.columns else ""
            if not sid:
                strat = _norm(row.get("strategy_name") or "default")
                rk = row.get("ranking_score") if "ranking_score" in sig_df.columns else None
                sid = generate_signal_id(ticker, sdate, strat, rk)

            edge_score = ef.get("edge_score")
            if edge_score is not None:
                try:
                    edge_score = float(edge_score)
                except Exception:  # noqa: BLE001
                    edge_score = None

            score_gap = (edge_score - threshold) if (edge_score is not None) else None

            should_have_softened = _compute_should_have_softened(
                tuning_enabled=tuning_enabled,
                tuning_mode=tuning_mode,
                edge_score=edge_score,
                threshold=threshold,
            )

            tuning_applied = bool(ef.get("tuning_applied"))

            diagnosis = "not_borderline"
            if edge_score is None:
                diagnosis = "missing_edge_score"
            else:
                if score_gap is not None and score_gap < -0.05:
                    diagnosis = "far_below_threshold"
                elif should_have_softened and not tuning_applied:
                    diagnosis = "tuning_not_applied_bug"
                elif should_have_softened and tuning_applied:
                    diagnosis = "softened_but_still_blocked"
                else:
                    diagnosis = "not_borderline"

            diag_counts[diagnosis] = int(diag_counts.get(diagnosis, 0) + 1)

            records.append(
                {
                    "ticker": ticker,
                    "signal_date": sdate,
                    "signal_id": sid,
                    "edge_score": edge_score,
                    "threshold": threshold,
                    "score_gap": score_gap,
                    "rule_fired": str(ef.get("rule_fired") or "unknown"),
                    "final_edge_status": "do_not_trade",
                    "tuning_enabled": bool(tuning_enabled),
                    "tuning_mode": tuning_mode,
                    "tuning_applied": bool(tuning_applied),
                    "should_have_softened": bool(should_have_softened),
                    "diagnosis": diagnosis,
                }
            )

    payload = {
        "generated_at_utc": _now_iso(),
        "total_records": int(len(records)),
        "diagnosis_counts": dict(diag_counts),
        "records": records,
    }
    return payload


def write_edge_threshold_debug(
    *,
    state_dir: Path | str,
    reports_dir: Path | str,
) -> Path:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = build_edge_threshold_debug(state_dir=state_dir, reports_dir=reports_dir)
    path = reports_dir / "edge_threshold_debug.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


__all__ = [
    "build_edge_threshold_debug",
    "write_edge_threshold_debug",
]

