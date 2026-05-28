# -*- coding: utf-8 -*-
"""
Edge score breakdown debug.

Amaç:
- edge_score düşük olduğunda bunun hangi bileşenlerden kaynaklandığını mümkün olan en iyi
  artefakt verisiyle görünür kılmak.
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


def _get(d: Any, *keys: str) -> Any:
    cur = d
    for k in keys:
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(k)
    return cur


def _is_do_not_trade(ud: Mapping[str, Any]) -> bool:
    edge = _get(ud, "final", "layers", "edge") or _get(ud, "intermediate", "edge") or {}
    if not isinstance(edge, Mapping):
        return False
    overall = _norm(edge.get("overall_status")).lower()
    reason = _norm(edge.get("reason")).lower()
    return overall == "do_not_trade" or reason == "edge_do_not_trade"


def _extract_threshold(ud: Mapping[str, Any]) -> float:
    thr = _safe_float(_get(ud, "final", "layers", "edge", "decision_details", "thresholds_used", "do_not_trade_edge_score_min"))
    if thr is None:
        thr = _safe_float(_get(ud, "final", "layers", "edge", "edge_details_inferred", "thresholds_used", "do_not_trade_edge_score_min"))
    if thr is None:
        thr = _safe_float(_get(ud, "intermediate", "edge", "decision_details", "thresholds_used", "do_not_trade_edge_score_min"))
    return float(thr) if thr is not None else 0.12


def _extract_rule_fired(ud: Mapping[str, Any]) -> str:
    v = _get(ud, "final", "layers", "edge", "decision_details", "rule_fired")
    if not v:
        v = _get(ud, "final", "layers", "edge", "edge_details_inferred", "rule_fired")
    if not v:
        v = _get(ud, "intermediate", "edge", "decision_details", "rule_fired")
    return _norm(v) or "unknown"


def _extract_numeric_scores(ud: Mapping[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any], str, list[str]]:
    """
    subscores + weights (varsa) + formula_hint + missing_inputs
    """
    missing: list[str] = []
    subs: Dict[str, float] = {}
    weights: Dict[str, Any] = {}

    edge = _get(ud, "final", "layers", "edge") or {}
    if not isinstance(edge, Mapping):
        edge = {}

    def _put(name: str, val: Any) -> None:
        f = _safe_float(val)
        if f is None:
            return
        subs[name] = float(f)

    # Çekirdek skorlar (en az)
    _put("edge_score", edge.get("edge_score"))
    _put("consistency_score", edge.get("consistency_score"))
    _put("risk_score", edge.get("risk_score"))
    _put("confidence", _get(ud, "intermediate", "edge", "confidence") or edge.get("confidence"))

    # decision_details.comparisons içindeki sayısallar
    comp = _get(edge, "decision_details", "comparisons")
    if isinstance(comp, Mapping):
        for k, v in comp.items():
            if k in {"edge_score", "consistency_score", "risk_score"}:
                continue
            f = _safe_float(v)
            if f is not None:
                subs[str(k)] = float(f)

    # edge_decision.json metrikleri (mevcut ise unified raw_report_keys içinde değil; ama evaluator outputs'u edge_json kaynaklı olabilir)
    # Bu modül "prefer artifacts first" kuralına uysun diye, unified_decision içindeki decision_details.thresholds_used var mı diye bakıyoruz.
    # Metrics yoksa boş geç.

    # weights: artefakta yok → {}
    formula_hint = "formula unavailable in artifact"
    if "edge_score" in subs and ("consistency_score" in subs or "risk_score" in subs):
        formula_hint = "edge_score available; consistency_score and risk_score available as components"

    for need in ("edge_score", "consistency_score", "risk_score", "decision_details"):
        if need == "decision_details":
            if not isinstance(edge.get("decision_details"), Mapping) and not isinstance(edge.get("edge_details_inferred"), Mapping):
                missing.append("decision_details")
        else:
            if need not in subs:
                missing.append(need)

    return subs, weights, formula_hint, missing


def _detect_punitive_defaults(subscores: Mapping[str, float], missing_inputs: list[str]) -> list[str]:
    tags: list[str] = []
    if "edge_score" in subscores and subscores.get("edge_score") == 0.0:
        tags.append("zero_edge_score")
    for k in ("consistency_score", "risk_score", "confidence"):
        if k in subscores and subscores.get(k) == 0.0:
            tags.append(f"zero_{k}")
    if "edge_score" in missing_inputs:
        tags.append("missing_edge_score_filled_or_absent")
    if len(missing_inputs) >= 3:
        tags.append("many_missing_inputs")
    return list(dict.fromkeys(tags))


def _pick_dominant_drag_component(subscores: Mapping[str, float]) -> Tuple[str, Optional[float]]:
    if not subscores:
        return "unknown", None
    # edge_score hariç en düşük bileşeni seç
    items = [(k, v) for k, v in subscores.items() if isinstance(v, (int, float)) and k != "edge_score"]
    if not items:
        return "unknown", None
    items.sort(key=lambda kv: kv[1])
    return str(items[0][0]), float(items[0][1])


def _diagnose(edge_score: Optional[float], subscores: Mapping[str, float], missing_inputs: list[str], dominant: str, dom_val: Optional[float]) -> str:
    if edge_score is None:
        return "missing_edge_score"
    if len(missing_inputs) >= 3:
        return "insufficient_inputs"
    if edge_score == 0.0 and any(v == 0.0 for v in subscores.values()):
        return "score_collapse_to_zero"
    if dominant != "unknown" and dom_val is not None:
        # diğerlerine göre belirgin düşük mü? (konservatif)
        vals = [v for k, v in subscores.items() if k != "edge_score"]
        if vals:
            mx = max(vals)
            if mx - dom_val >= 0.3:
                return f"component_drag:{dominant}"
    return "broadly_weak_scores"


def build_edge_score_breakdown_debug(
    *,
    state_dir: Path | str,
    reports_dir: Path | str,
) -> Dict[str, Any]:
    state_dir = Path(state_dir)
    reports_dir = Path(reports_dir)

    # Mode discovery: evaluator çıktılarını öncelikle kullan
    mode_paths: Dict[str, Path] = {}
    eval_root = reports_dir / "edge_policy_eval"
    if eval_root.exists():
        for m in ("baseline", "conservative", "moderate"):
            p = eval_root / m / "unified_decision.json"
            if p.exists() and p.stat().st_size > 0:
                mode_paths[m] = p
    if not mode_paths:
        p0 = reports_dir / "unified_decision.json"
        if p0.exists() and p0.stat().st_size > 0:
            mode_paths["current"] = p0

    sig_df = _safe_read_csv(state_dir / "latest_signals.csv")
    if not sig_df.empty:
        if "ticker" in sig_df.columns:
            sig_df["ticker"] = sig_df["ticker"].astype(str).str.strip().str.upper()
        if "signal_date" in sig_df.columns:
            sig_df["signal_date"] = pd.to_datetime(sig_df["signal_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        else:
            sig_df["signal_date"] = None

    records: list[Dict[str, Any]] = []
    diagnosis_counts: Dict[str, int] = {}
    drag_counts: Dict[str, int] = {}
    punitive_counts: Dict[str, int] = {}

    sum_edge = 0.0
    sum_thr = 0.0
    sum_gap = 0.0
    n_edge = 0
    n_thr = 0
    n_gap = 0
    sub_sum: Dict[str, float] = {}
    sub_cnt: Dict[str, int] = {}

    for mode, upath in mode_paths.items():
        ud = _safe_read_json(upath)
        if not ud or not _is_do_not_trade(ud):
            continue

        threshold = _extract_threshold(ud)
        edge = _get(ud, "final", "layers", "edge") or {}
        if not isinstance(edge, Mapping):
            edge = {}
        edge_score = _safe_float(edge.get("edge_score"))
        consistency_score = _safe_float(edge.get("consistency_score"))
        risk_score = _safe_float(edge.get("risk_score"))
        rule_fired = _extract_rule_fired(ud)

        subscores, weights, formula_hint, missing_inputs = _extract_numeric_scores(ud)
        dominant, dom_val = _pick_dominant_drag_component(subscores)
        punitive_tags = _detect_punitive_defaults(subscores, missing_inputs)
        diag = _diagnose(edge_score, subscores, missing_inputs, dominant, dom_val)

        diagnosis_counts[diag] = int(diagnosis_counts.get(diag, 0) + (len(sig_df) if not sig_df.empty else 1))
        drag_counts[dominant] = int(drag_counts.get(dominant, 0) + (len(sig_df) if not sig_df.empty else 1))
        for t in punitive_tags:
            punitive_counts[t] = int(punitive_counts.get(t, 0) + (len(sig_df) if not sig_df.empty else 1))

        if edge_score is not None:
            sum_edge += float(edge_score)
            n_edge += 1
        sum_thr += float(threshold)
        n_thr += 1
        if edge_score is not None:
            sum_gap += float(edge_score - threshold)
            n_gap += 1

        for k, v in subscores.items():
            if not isinstance(v, (int, float)):
                continue
            if k == "edge_score":
                continue
            sub_sum[k] = float(sub_sum.get(k, 0.0) + float(v))
            sub_cnt[k] = int(sub_cnt.get(k, 0) + 1)

        # Per-signal record (global decision: bütün sinyaller için aynı edge kararı)
        if sig_df.empty or "ticker" not in sig_df.columns:
            records.append(
                {
                    "ticker": None,
                    "signal_date": None,
                    "signal_id": None,
                    "mode": mode,
                    "edge_score": edge_score,
                    "threshold": threshold,
                    "score_gap": (edge_score - threshold) if (edge_score is not None) else None,
                    "consistency_score": consistency_score,
                    "risk_score": risk_score,
                    "subscores": dict(subscores),
                    "weights": dict(weights),
                    "formula_hint": formula_hint,
                    "rule_fired": rule_fired,
                    "final_edge_status": "do_not_trade",
                    "dominant_drag_component": dominant,
                    "dominant_drag_value": dom_val,
                    "missing_inputs": list(missing_inputs),
                    "punitive_defaults_detected": punitive_tags,
                    "diagnosis": diag,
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
                    "edge_score": edge_score,
                    "threshold": threshold,
                    "score_gap": (edge_score - threshold) if (edge_score is not None) else None,
                    "consistency_score": consistency_score,
                    "risk_score": risk_score,
                    "subscores": dict(subscores),
                    "weights": dict(weights),
                    "formula_hint": formula_hint,
                    "rule_fired": rule_fired,
                    "final_edge_status": "do_not_trade",
                    "dominant_drag_component": dominant,
                    "dominant_drag_value": dom_val,
                    "missing_inputs": list(missing_inputs),
                    "punitive_defaults_detected": punitive_tags,
                    "diagnosis": diag,
                }
            )

    avg_sub: Dict[str, float] = {}
    for k, s in sub_sum.items():
        c = sub_cnt.get(k, 0)
        if c > 0:
            avg_sub[k] = float(s / c)

    payload = {
        "generated_at_utc": _now_iso(),
        "total_records": int(len(records)),
        "diagnosis_counts": dict(diagnosis_counts),
        "dominant_drag_component_counts": dict(drag_counts),
        "avg_edge_score": float(sum_edge / n_edge) if n_edge > 0 else None,
        "avg_threshold": float(sum_thr / n_thr) if n_thr > 0 else None,
        "avg_score_gap": float(sum_gap / n_gap) if n_gap > 0 else None,
        "avg_subscores": avg_sub,
        "punitive_default_counts": dict(punitive_counts),
        "records": records,
    }
    return payload


def write_edge_score_breakdown_debug(
    *,
    state_dir: Path | str,
    reports_dir: Path | str,
) -> Path:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = build_edge_score_breakdown_debug(state_dir=state_dir, reports_dir=reports_dir)
    path = reports_dir / "edge_score_breakdown_debug.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


__all__ = [
    "build_edge_score_breakdown_debug",
    "write_edge_score_breakdown_debug",
]

