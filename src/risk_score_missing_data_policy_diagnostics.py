# -*- coding: utf-8 -*-
"""
Risk score missing-data policy diagnostics.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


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


def build_risk_score_missing_data_policy_diagnostics(
    *,
    reports_dir: Path | str,
    unified_cfg: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    reports_dir = Path(reports_dir)
    policy = {}
    try:
        ude = (unified_cfg or {}).get("risk_score_missing_data_policy") if isinstance(unified_cfg, Mapping) else {}
        if isinstance(ude, Mapping):
            policy = dict(ude)
    except Exception:  # noqa: BLE001
        policy = {}

    # records: evaluator varsa mode bazlı unified_decision.json'ları tarar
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

    records_examined = 0
    missing_cases = 0
    fallback_applied = 0
    hard_veto_preserved = 0
    fb_dist: Dict[str, int] = {}
    examples: list[Dict[str, Any]] = []

    for mode, p in mode_paths.items():
        ud = _safe_read_json(p)
        edge = ((ud.get("final") or {}).get("layers") or {}).get("edge") if isinstance(ud.get("final"), dict) else None
        if not isinstance(edge, dict):
            continue
        dd = edge.get("decision_details")
        if not isinstance(dd, dict):
            continue
        rs = dd.get("risk_score_details")
        if not isinstance(rs, dict):
            continue
        records_examined += 1
        miss = rs.get("missing_inputs") or []
        if isinstance(miss, list) and len(miss) > 0:
            missing_cases += 1
        if bool(rs.get("missing_data_fallback_applied")):
            fallback_applied += 1
            fb = rs.get("fallback_score_used")
            if fb is not None:
                key = str(fb)
                fb_dist[key] = int(fb_dist.get(key, 0) + 1)
        if bool(rs.get("hard_veto_preserved")):
            hard_veto_preserved += 1
        if len(examples) < 3:
            examples.append(
                {
                    "mode": mode,
                    "risk_score": edge.get("risk_score"),
                    "missing_inputs": miss,
                    "fallback_applied": bool(rs.get("missing_data_fallback_applied")),
                    "fallback_score_used": rs.get("fallback_score_used"),
                    "hard_veto_preserved": bool(rs.get("hard_veto_preserved")),
                }
            )

    return {
        "generated_at_utc": _now_iso(),
        "policy": dict(policy),
        "summary": {
            "records_examined": int(records_examined),
            "missing_data_cases": int(missing_cases),
            "fallback_applied_count": int(fallback_applied),
            "hard_veto_preserved_count": int(hard_veto_preserved),
        },
        "fallback_score_distribution": dict(fb_dist),
        "examples": examples,
    }


def write_risk_score_missing_data_policy_diagnostics(
    *,
    reports_dir: Path | str,
    unified_cfg: Optional[Mapping[str, Any]] = None,
) -> Path:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = build_risk_score_missing_data_policy_diagnostics(reports_dir=reports_dir, unified_cfg=unified_cfg)
    path = reports_dir / "risk_score_missing_data_policy_diagnostics.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


__all__ = [
    "build_risk_score_missing_data_policy_diagnostics",
    "write_risk_score_missing_data_policy_diagnostics",
]

