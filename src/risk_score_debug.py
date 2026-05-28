# -*- coding: utf-8 -*-
"""
Risk score debug artifact.

Amaç:
- risk_score = 0.0 çöküşünün nedenini (gerçek risk koşulu mu, veri eksikliği mi, clamp/veto mu)
  mevcut artefaktlar üzerinden mümkün olan en iyi şekilde açıklamak.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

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
        if isinstance(x, float) and x != x:
            return None
        return float(x)
    except Exception:  # noqa: BLE001
        return None


def _truthy(x: Any) -> bool:
    if x is None:
        return False
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    return s in {"1", "true", "yes", "y", "on"}


def _get(d: Any, *keys: str) -> Any:
    cur = d
    for k in keys:
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(k)
    return cur


def _discover_unified_paths(reports_dir: Path) -> Dict[str, Path]:
    mode_paths: Dict[str, Path] = {}
    eval_root = Path(reports_dir) / "edge_policy_eval"
    if eval_root.exists():
        for m in ("baseline", "conservative", "moderate"):
            p = eval_root / m / "unified_decision.json"
            if p.exists() and p.stat().st_size > 0:
                mode_paths[m] = p
    if not mode_paths:
        p0 = Path(reports_dir) / "unified_decision.json"
        if p0.exists() and p0.stat().st_size > 0:
            mode_paths["current"] = p0
    return mode_paths


def _extract_scores(ud: Mapping[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    edge = _get(ud, "final", "layers", "edge") or {}
    if not isinstance(edge, Mapping):
        edge = {}
    risk_score = _safe_float(edge.get("risk_score"))
    edge_score = _safe_float(edge.get("edge_score"))
    return risk_score, edge_score


def _extract_rule_fired(ud: Mapping[str, Any]) -> str:
    v = _get(ud, "final", "layers", "edge", "decision_details", "rule_fired")
    if not v:
        v = _get(ud, "final", "layers", "edge", "edge_details_inferred", "rule_fired")
    if not v:
        v = _get(ud, "intermediate", "edge", "decision_details", "rule_fired")
    return _norm(v) or "unknown"


def _extract_risk_inputs(
    ud: Mapping[str, Any],
    edge_decision_payload: Mapping[str, Any],
) -> Tuple[Dict[str, Any], list[str]]:
    missing: list[str] = []
    out: Dict[str, Any] = {}

    # Öncelik: edge_decision.json.metrics (en ham kaynak)
    metrics = edge_decision_payload.get("metrics") if isinstance(edge_decision_payload.get("metrics"), Mapping) else {}
    if isinstance(metrics, Mapping):
        for k in ("avg_throttle", "strategy_concentration_avg", "avg_drawdown_5d"):
            if k in metrics:
                out[k] = metrics.get(k)

    # Fallback: unified edge decision_details.comparisons
    comp = _get(ud, "final", "layers", "edge", "decision_details", "comparisons")
    if isinstance(comp, Mapping):
        for k in ("risk_score", "edge_score", "consistency_score", "days_count"):
            if k in comp and k not in out:
                out[k] = comp.get(k)

    # Also include throttle/drawdown flags if present elsewhere
    rd = _get(ud, "final", "layers", "risk_drawdown") or _get(ud, "intermediate", "risk_drawdown") or {}
    if isinstance(rd, Mapping):
        for k in ("risk_decision", "risk_scale_factor"):
            if k in rd:
                out[f"risk_drawdown.{k}"] = rd.get(k)
        if "reasons" in rd:
            out["risk_drawdown.reasons"] = rd.get("reasons")

    # Missing detection for core inputs
    for k in ("avg_throttle", "strategy_concentration_avg", "avg_drawdown_5d"):
        if k not in out or out.get(k) is None or (isinstance(out.get(k), float) and out.get(k) != out.get(k)):
            missing.append(k)

    return out, missing


def _extract_risk_flags(ud: Mapping[str, Any], edge_decision_payload: Mapping[str, Any]) -> Dict[str, Any]:
    flags: Dict[str, Any] = {}

    tc = _get(ud, "final", "layers", "trading_control") or _get(ud, "intermediate", "trading_control") or {}
    if isinstance(tc, Mapping):
        if "trading_paused" in tc:
            flags["trading_control_paused"] = bool(tc.get("trading_paused"))

    rh = _get(ud, "final", "layers", "risk_engine_halt") or _get(ud, "intermediate", "risk_engine_halt") or {}
    if isinstance(rh, Mapping):
        if "halt" in rh:
            flags["risk_engine_halt"] = bool(rh.get("halt"))

    rd = _get(ud, "final", "layers", "risk_drawdown") or _get(ud, "intermediate", "risk_drawdown") or {}
    if isinstance(rd, Mapping):
        dec = _norm(rd.get("risk_decision")).upper()
        if dec:
            flags["risk_drawdown_decision"] = dec

    # edge_decision warnings/recommendations might imply risk pressure
    for k in ("warnings", "recommendations"):
        v = edge_decision_payload.get(k)
        if v is not None:
            flags[f"edge_decision_{k}"] = v

    return flags


def _extract_risk_penalties(ud: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    # Bu projede risk_score için açık penalty terimleri artefakta yazılmıyor; ama varsa yakala
    dd = _get(ud, "final", "layers", "edge", "decision_details")
    if isinstance(dd, Mapping):
        tuning = dd.get("tuning")
        if isinstance(tuning, Mapping):
            out["edge_decision_tuning"] = tuning
    return out


def _extract_risk_thresholds(edge_decision_payload: Mapping[str, Any]) -> Dict[str, Any]:
    th: Dict[str, Any] = {}
    dd = edge_decision_payload.get("decision_details") if isinstance(edge_decision_payload.get("decision_details"), Mapping) else {}
    if isinstance(dd, Mapping):
        tu = dd.get("thresholds_used")
        if isinstance(tu, Mapping):
            th.update(dict(tu))
    return th


def _detect_punitive_defaults(
    *,
    risk_score: Optional[float],
    risk_inputs_missing: list[str],
    edge_decision_payload: Mapping[str, Any],
) -> list[str]:
    tags: list[str] = []
    if risk_score is not None and risk_score == 0.0:
        tags.append("zero_risk_score")
    if risk_inputs_missing:
        tags.append("missing_risk_input")

    # evidence of defaults/fallback in texty areas
    txt = " ".join([_norm(x) for x in (edge_decision_payload.get("warnings") or [])]) + " " + " ".join(
        [_norm(x) for x in (edge_decision_payload.get("regime_notes") or [])]
    )
    t = txt.lower()
    if "yetersiz" in t or "veri yok" in t or "minimum" in t:
        tags.append("default_zero_fallback")
    if "clamp" in t or "floor" in t or "zero" in t:
        tags.append("hard_zero_clamp")

    return list(dict.fromkeys(tags))


def _classify_zero_cause(
    *,
    risk_score: Optional[float],
    risk_inputs_missing: list[str],
    risk_flags: Mapping[str, Any],
    risk_penalties: Mapping[str, Any],
    punitive_tags: list[str],
) -> str:
    if risk_score is None:
        return "unknown_zero_cause"
    if risk_score != 0.0:
        return "unknown_zero_cause"

    # Hard veto signals
    if _truthy(risk_flags.get("trading_control_paused")) or _truthy(risk_flags.get("risk_engine_halt")):
        return "hard_risk_veto"
    if str(risk_flags.get("risk_drawdown_decision") or "").upper() == "BLOCK":
        return "hard_risk_veto"

    if "missing_risk_input" in punitive_tags or risk_inputs_missing:
        return "missing_data_default_zero"

    # Penalty evidence (rare in artifacts)
    if risk_penalties:
        return "penalty_multiplied_to_zero"

    return "unknown_zero_cause"


def _diagnosis_from_zero_cause(risk_score: Optional[float], zero_cause: str, punitive_tags: list[str]) -> str:
    if risk_score is None:
        return "missing_risk_score"
    if zero_cause == "missing_data_default_zero":
        return "missing_data_zeroing"
    if zero_cause == "hard_risk_veto":
        return "hard_veto_zeroing"
    if zero_cause == "penalty_multiplied_to_zero":
        return "penalty_collapse"
    if zero_cause == "all_risk_components_zero":
        return "broad_risk_weakness"
    if zero_cause == "single_component_zero_drag":
        return "single_component_collapse"
    if risk_score == 0.0:
        return "unexplained_zero_risk_score"
    return "unexplained_zero_risk_score"


def build_risk_score_debug(
    *,
    state_dir: Path | str,
    reports_dir: Path | str,
) -> Dict[str, Any]:
    state_dir = Path(state_dir)
    reports_dir = Path(reports_dir)

    mode_paths = _discover_unified_paths(reports_dir)

    sig_df = _safe_read_csv(state_dir / "latest_signals.csv")
    if not sig_df.empty:
        if "ticker" in sig_df.columns:
            sig_df["ticker"] = sig_df["ticker"].astype(str).str.strip().str.upper()
        if "signal_date" in sig_df.columns:
            sig_df["signal_date"] = pd.to_datetime(sig_df["signal_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        else:
            sig_df["signal_date"] = None

    risk_df = _safe_read_csv(state_dir / "latest_risk_checks.csv")
    if not risk_df.empty and "ticker" in risk_df.columns:
        risk_df["ticker"] = risk_df["ticker"].astype(str).str.strip().str.upper()

    # edge_decision.json (global, current reports_dir) optional
    edge_decision = _safe_read_json(reports_dir / "edge_decision.json")

    records: list[Dict[str, Any]] = []
    diagnosis_counts: Dict[str, int] = {}
    zero_cause_counts: Dict[str, int] = {}
    punitive_default_counts: Dict[str, int] = {}
    flag_counts: Dict[str, int] = {}

    sum_risk = 0.0
    sum_edge = 0.0
    n_risk = 0
    n_edge = 0

    for mode, upath in mode_paths.items():
        ud = _safe_read_json(upath)
        if not ud:
            continue

        # consider only edge do_not_trade decisions
        edge_layer = _get(ud, "final", "layers", "edge") or _get(ud, "intermediate", "edge") or {}
        if not isinstance(edge_layer, Mapping):
            continue
        overall = _norm(edge_layer.get("overall_status")).lower()
        reason = _norm(edge_layer.get("reason")).lower()
        if not (overall == "do_not_trade" or reason == "edge_do_not_trade"):
            continue

        risk_score, edge_score = _extract_scores(ud)
        rule_fired = _extract_rule_fired(ud)

        risk_inputs, missing_inputs = _extract_risk_inputs(ud, edge_decision)
        risk_flags = _extract_risk_flags(ud, edge_decision)
        risk_penalties = _extract_risk_penalties(ud)
        risk_thresholds = _extract_risk_thresholds(edge_decision)

        punitive_tags = _detect_punitive_defaults(
            risk_score=risk_score,
            risk_inputs_missing=missing_inputs,
            edge_decision_payload=edge_decision,
        )

        zero_cause = _classify_zero_cause(
            risk_score=risk_score,
            risk_inputs_missing=missing_inputs,
            risk_flags=risk_flags,
            risk_penalties=risk_penalties,
            punitive_tags=punitive_tags,
        )
        diagnosis = _diagnosis_from_zero_cause(risk_score, zero_cause, punitive_tags)

        # Aggregations
        diagnosis_counts[diagnosis] = int(diagnosis_counts.get(diagnosis, 0) + (len(sig_df) if not sig_df.empty else 1))
        zero_cause_counts[zero_cause] = int(zero_cause_counts.get(zero_cause, 0) + (len(sig_df) if not sig_df.empty else 1))
        for t in punitive_tags:
            punitive_default_counts[t] = int(punitive_default_counts.get(t, 0) + (len(sig_df) if not sig_df.empty else 1))
        for fk, fv in risk_flags.items():
            if _truthy(fv) or (isinstance(fv, str) and fv.strip().upper() in {"BLOCK", "HALT", "PAUSED"}):
                flag_counts[str(fk)] = int(flag_counts.get(str(fk), 0) + (len(sig_df) if not sig_df.empty else 1))

        if risk_score is not None:
            sum_risk += float(risk_score)
            n_risk += 1
        if edge_score is not None:
            sum_edge += float(edge_score)
            n_edge += 1

        # per-signal record (global edge decision)
        if sig_df.empty or "ticker" not in sig_df.columns:
            records.append(
                {
                    "ticker": None,
                    "signal_date": None,
                    "signal_id": None,
                    "mode": mode,
                    "risk_score": risk_score,
                    "edge_score": edge_score,
                    "risk_inputs": dict(risk_inputs),
                    "risk_flags": dict(risk_flags),
                    "risk_penalties": dict(risk_penalties),
                    "risk_thresholds": dict(risk_thresholds),
                    "rule_fired": rule_fired,
                    "zero_cause": zero_cause,
                    "final_edge_status": "do_not_trade",
                    "missing_inputs": list(missing_inputs),
                    "punitive_defaults_detected": punitive_tags,
                    "diagnosis": diagnosis,
                }
            )
            continue

        for _, row in sig_df.iterrows():
            ticker = _norm(row.get("ticker")).upper()
            sdate = _norm(row.get("signal_date"))
            sid = _norm(row.get("signal_id")) if "signal_id" in sig_df.columns else ""
            if not sid:
                strat = _norm(row.get("strategy_name") or "default")
                rk = row.get("ranking_score") if "ranking_score" in sig_df.columns else None
                sid = generate_signal_id(ticker, sdate, strat, rk)

            records.append(
                {
                    "ticker": ticker,
                    "signal_date": sdate,
                    "signal_id": sid,
                    "mode": mode,
                    "risk_score": risk_score,
                    "edge_score": edge_score,
                    "risk_inputs": dict(risk_inputs),
                    "risk_flags": dict(risk_flags),
                    "risk_penalties": dict(risk_penalties),
                    "risk_thresholds": dict(risk_thresholds),
                    "rule_fired": rule_fired,
                    "zero_cause": zero_cause,
                    "final_edge_status": "do_not_trade",
                    "missing_inputs": list(missing_inputs),
                    "punitive_defaults_detected": punitive_tags,
                    "diagnosis": diagnosis,
                }
            )

    payload = {
        "generated_at_utc": _now_iso(),
        "total_records": int(len(records)),
        "diagnosis_counts": dict(diagnosis_counts),
        "zero_cause_counts": dict(zero_cause_counts),
        "avg_risk_score": float(sum_risk / n_risk) if n_risk > 0 else None,
        "avg_edge_score": float(sum_edge / n_edge) if n_edge > 0 else None,
        "punitive_default_counts": dict(punitive_default_counts),
        "flag_counts": dict(flag_counts),
        "records": records,
    }
    return payload


def write_risk_score_debug(
    *,
    state_dir: Path | str,
    reports_dir: Path | str,
) -> Path:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = build_risk_score_debug(state_dir=state_dir, reports_dir=reports_dir)
    path = reports_dir / "risk_score_debug.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


__all__ = [
    "build_risk_score_debug",
    "write_risk_score_debug",
]

