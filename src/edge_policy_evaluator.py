# -*- coding: utf-8 -*-
"""
Edge policy mode evaluator.

Amaç:
- Aynı input state üzerinde edge_policy_tuning modlarını (baseline/conservative/moderate)
  karşılaştırmak ve tek bir karşılaştırma artefaktı üretmek.

Notlar:
- Varsayılan pipeline davranışını değiştirmez (explicit çağrı).
- Ana state_dir üzerinde destructive write yapmaz; raporlar reports_dir altına yazılır.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import pandas as pd
import yaml

from .outcome_engine import build_no_execution_diagnostics, build_signal_outcomes
from .edge_threshold_debug import write_edge_threshold_debug
from .edge_score_breakdown_debug import write_edge_score_breakdown_debug
from .risk_score_debug import write_risk_score_debug
from .risk_score_missing_data_policy_diagnostics import write_risk_score_missing_data_policy_diagnostics
from .unified_decision_engine import (
    filter_positions_by_unified_decision,
    make_position_level_decisions,
    make_unified_decision,
    write_unified_decision_artifact,
    write_unified_position_decisions_csv,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not Path(path).exists() or Path(path).stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return default
        if isinstance(x, bool):
            return int(x)
        return int(float(x))
    except Exception:  # noqa: BLE001
        return default


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:  # noqa: BLE001
        return default


def _dict_get_int(d: Mapping[str, Any], key: str) -> int:
    try:
        return _safe_int(d.get(key), 0)
    except Exception:  # noqa: BLE001
        return 0


def _get_nested_count(d: Mapping[str, Any], *keys: str) -> int:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, Mapping):
            return 0
        cur = cur.get(k)
    if isinstance(cur, Mapping):
        return 0
    return _safe_int(cur, 0)


def _count_quality_bands(df: pd.DataFrame) -> Dict[str, int]:
    if df is None or df.empty or "signal_quality_band" not in df.columns:
        return {}
    try:
        s = df["signal_quality_band"].astype(str).str.strip().str.lower()
        s = s.replace({"nan": "", "none": ""})
        s = s[s != ""]
        return {str(k): int(v) for k, v in s.value_counts().to_dict().items()}
    except Exception:  # noqa: BLE001
        return {}


def _mode_cfg_variants(base_cfg: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    base config -> 3 in-memory variant.
    """
    root = dict(base_cfg or {})
    ude = dict((root.get("unified_decision_engine") or {}))

    def _mk(tuning: Dict[str, Any]) -> Dict[str, Any]:
        cfg2 = dict(root)
        ude2 = dict(ude)
        ude2["edge_policy_tuning"] = dict(tuning)
        cfg2["unified_decision_engine"] = ude2
        return cfg2

    baseline = _mk({"enabled": False})
    conservative = _mk(
        {
            "enabled": True,
            "mode": "conservative",
            "allow_softening_of_do_not_trade": True,
        }
    )
    moderate = _mk(
        {
            "enabled": True,
            "mode": "moderate",
            "allow_softening_of_do_not_trade": True,
        }
    )
    return {"baseline": baseline, "conservative": conservative, "moderate": moderate}


def _risk_policy_cfg_variants(base_cfg: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    root = dict(base_cfg or {})
    ude = dict((root.get("unified_decision_engine") or {}))

    def _mk(pol: Dict[str, Any]) -> Dict[str, Any]:
        cfg2 = dict(root)
        ude2 = dict(ude)
        ude2["risk_score_missing_data_policy"] = dict(pol)
        cfg2["unified_decision_engine"] = ude2
        return cfg2

    # Bu varyantlar explicit evaluation içindir; daily pipeline davranışı değişmez.
    return {
        "zero": _mk({"enabled": True, "mode": "zero"}),
        "neutral": _mk({"enabled": True, "mode": "neutral", "neutral_score": 0.5, "require_minimum_present_inputs": 3}),
        "partial_penalty": _mk(
            {"enabled": True, "mode": "partial_penalty", "partial_penalty_score": 0.25, "require_minimum_present_inputs": 3}
        ),
    }


def _build_mode_metrics(
    *,
    mode: str,
    state_dir: Path,
    reports_dir: Path,
    cfg_variant: Mapping[str, Any],
) -> Dict[str, Any]:
    # Base artifacts (shared inputs)
    latest_signals = _safe_read_csv(state_dir / "latest_signals.csv")
    risk_checks = _safe_read_csv(state_dir / "latest_risk_checks.csv")

    signals_total = int(len(latest_signals)) if latest_signals is not None else 0
    risk_checks_total = int(len(risk_checks)) if risk_checks is not None else 0
    risk_approve_count = 0
    risk_reject_count = 0
    if not risk_checks.empty and "decision" in risk_checks.columns:
        try:
            dec = risk_checks["decision"].astype(str).str.strip().str.upper()
            risk_approve_count = int((dec == "APPROVE").sum())
            risk_reject_count = int((dec == "REJECT").sum())
        except Exception:  # noqa: BLE001
            pass

    # Unified decision + position decisions (per-mode)
    # Mode-specific scratch reports to avoid overwriting primary artifacts
    mode_dir = reports_dir / "edge_policy_eval" / mode
    mode_dir.mkdir(parents=True, exist_ok=True)

    # Evaluator güvenliği: edge_decision.json'ı kullanma; her mod için monitoring geçmişinden türet.
    # Bu sayede tuning + risk missing-data policy modları gerçek hesaplanır (stale shared edge_json kullanılmaz).
    cfgv = dict(cfg_variant or {})
    ude = dict(cfgv.get("unified_decision_engine") or {})
    ude["reports_dir"] = str(mode_dir)
    ude["edge_json_filename"] = "_edge_decision_disabled_for_eval.json"
    # monitoring history: ana reports_dir altından kopyala (varsa)
    hist_src = reports_dir / str(ude.get("monitoring_history_filename") or "monitoring_key_metrics.csv")
    hist_dst = mode_dir / str(ude.get("monitoring_history_filename") or "monitoring_key_metrics.csv")
    try:
        if hist_src.exists() and hist_src.stat().st_size > 0 and (not hist_dst.exists() or hist_dst.stat().st_size == 0):
            hist_dst.write_bytes(hist_src.read_bytes())
    except Exception:  # noqa: BLE001
        pass
    cfgv["unified_decision_engine"] = ude

    ucfg = ude if isinstance(ude, Mapping) else None
    u = make_unified_decision(state_dir=state_dir, baseline_yaml=cfgv, unified_cfg=ucfg)
    pos_decisions, pos_summary = make_position_level_decisions(
        u,
        state_dir=state_dir,
        baseline_yaml=cfgv,
        unified_cfg=ucfg,
        initial_capital=100_000.0,
        max_positions=5,
        sizing_mode="equal_weight",
        fixed_notional=10_000.0,
    )
    write_unified_decision_artifact(
        u,
        inputs={"state_dir": str(state_dir), "edge_policy_mode": mode},
        path=mode_dir / "unified_decision.json",
        position_decisions=pos_decisions,
        summary=pos_summary,
    )
    write_unified_position_decisions_csv(pos_decisions, path=mode_dir / "unified_position_decisions.csv")

    # Hard assertion (sadece evaluator akışında): edge explainability alanları boş olmamalı.
    try:
        data = json.loads((mode_dir / "unified_decision.json").read_text(encoding="utf-8"))
        edge_layer = ((data.get("final") or {}).get("layers") or {}).get("edge") or {}
        dd = edge_layer.get("decision_details") or {}
        rsd = (dd.get("risk_score_details") or {}) if isinstance(dd, dict) else {}
        ok = False
        if isinstance(dd, dict) and dd:
            ok = True
        if edge_layer.get("edge_score") is not None or edge_layer.get("risk_score") is not None:
            ok = True
        if isinstance(dd, dict) and dd.get("rule_fired"):
            ok = True
        if isinstance(rsd, dict) and rsd:
            ok = True
        if not ok:
            raise RuntimeError(f"Evaluator: edge explainability eksik (mode={mode})")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Evaluator: unified_decision.json edge detay doğrulaması başarısız (mode={mode}): {exc}") from exc

    # Candidates flow proxy: allowed positions count (what would be sent to execution)
    # Minimum viable: use portfolio_candidate_signals.csv if present; else fall back to latest_signals
    candidates = _safe_read_csv(state_dir / "portfolio_candidate_signals.csv")
    if candidates.empty:
        candidates = latest_signals
    try:
        filtered = filter_positions_by_unified_decision(pos_decisions, candidates)
        expected_order_count = int(len(filtered))
    except Exception:  # noqa: BLE001
        expected_order_count = 0

    # Outcomes (per-mode) computed against mode_dir unified artifacts
    outcomes = build_signal_outcomes(state_dir=state_dir, reports_dir=mode_dir, source_run_id=f"edge_policy_eval:{mode}")
    noex_diag = build_no_execution_diagnostics(outcomes)
    quality_band_counts = _count_quality_bands(outcomes)

    return {
        "mode": mode,
        "signals_total": signals_total,
        "latest_signals_rows": int(len(latest_signals)) if latest_signals is not None else 0,
        "risk_checks_total": risk_checks_total,
        "risk_approve_count": risk_approve_count,
        "risk_reject_count": risk_reject_count,
        "unified_status": str(u.status),
        "requested_positions": _safe_int((pos_summary or {}).get("requested_positions") if isinstance(pos_summary, Mapping) else 0, 0),
        "unified_capital_multiplier": _safe_float(u.capital_multiplier, 0.0),
        "position_decisions_count": int(len(pos_decisions)) if pos_decisions is not None else 0,
        "order_log_count": expected_order_count,
        "execution_log_count": expected_order_count,
        "signal_outcomes_count": int(len(outcomes)),
        "no_execution_count": _safe_int(noex_diag.get("no_execution_rows"), 0),
        "no_execution_reason_counts": dict(noex_diag.get("reason_counts") or {}),
        "global_block_reason_counts": dict(noex_diag.get("global_block_reason_counts") or {}),
        "edge_block_reason_counts": dict(noex_diag.get("edge_block_reason_counts") or {}),
        "quality_band_counts": quality_band_counts,
    }


def _delta_counts(a: Mapping[str, Any], b: Mapping[str, Any]) -> Dict[str, Any]:
    """
    delta = a - b
    """
    def _cnt(m: Mapping[str, Any], k: str) -> int:
        return _safe_int(m.get(k), 0)

    def _dict_cnt(m: Mapping[str, Any], key: str, sub: str) -> int:
        d = m.get(key)
        if not isinstance(d, Mapping):
            return 0
        return _safe_int(d.get(sub), 0)

    weak = _dict_cnt(a, "quality_band_counts", "watch") - _dict_cnt(b, "quality_band_counts", "watch")
    neg = _dict_cnt(a, "quality_band_counts", "reject") - _dict_cnt(b, "quality_band_counts", "reject")
    return {
        "requested_positions_delta": _cnt(a, "requested_positions") - _cnt(b, "requested_positions"),
        "order_log_count_delta": _cnt(a, "order_log_count") - _cnt(b, "order_log_count"),
        "execution_log_count_delta": _cnt(a, "execution_log_count") - _cnt(b, "execution_log_count"),
        "signal_outcomes_count_delta": _cnt(a, "signal_outcomes_count") - _cnt(b, "signal_outcomes_count"),
        "no_execution_count_delta": _cnt(a, "no_execution_count") - _cnt(b, "no_execution_count"),
        "global_block_delta": _dict_cnt(a, "no_execution_reason_counts", "global_block") - _dict_cnt(b, "no_execution_reason_counts", "global_block"),
        "edge_block_delta": _dict_cnt(a, "global_block_reason_counts", "edge_block") - _dict_cnt(b, "global_block_reason_counts", "edge_block"),
        "do_not_trade_delta": _dict_cnt(a, "edge_block_reason_counts", "do_not_trade") - _dict_cnt(b, "edge_block_reason_counts", "do_not_trade"),
        "risk_reject_delta": _cnt(a, "risk_reject_count") - _cnt(b, "risk_reject_count"),
        "weak_band_delta": int(weak),
        "negative_band_delta": int(neg),
    }


def _compute_verdict(modes: Mapping[str, Mapping[str, Any]], deltas: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    warnings: list[str] = []
    rec = "baseline"

    cons = deltas.get("conservative_vs_baseline") or {}
    mod = deltas.get("moderate_vs_baseline") or {}
    mod_vs_cons = deltas.get("moderate_vs_conservative") or {}

    cons_gain = _safe_int(cons.get("requested_positions_delta"), 0)
    cons_dnt = -_safe_int(cons.get("do_not_trade_delta"), 0)

    mod_gain = _safe_int(mod.get("requested_positions_delta"), 0)
    mod_dnt = -_safe_int(mod.get("do_not_trade_delta"), 0)

    # Baseline → conservative fayda yoksa baseline
    if cons_gain <= 0 and cons_dnt <= 0:
        rec = "baseline"
        return {
            "recommended_mode": rec,
            "summary": "Conservative anlamlı bir akış artışı sağlamıyor; baseline önerilir.",
            "warnings": warnings,
        }

    rec = "conservative"
    summary = "Conservative, do_not_trade bloklarını azaltarak candidate akışını artırıyor."

    # Moderate sadece conservative'e anlamlı ek fayda getiriyorsa öner
    extra_gain = _safe_int(mod_vs_cons.get("requested_positions_delta"), 0)
    extra_dnt = -_safe_int(mod_vs_cons.get("do_not_trade_delta"), 0)
    if extra_gain > 0 or extra_dnt > 0:
        # Güvenlik: moderate, conservative'e göre net fayda yoksa önerme
        rec = "moderate"
        summary = "Moderate, conservative'e göre ek candidate akışı sağlıyor."
    else:
        warnings.append("Moderate, conservative'e göre ek fayda göstermiyor; conservative daha güvenli.")

    # Muhafazakâr uyarılar (band artışı varsa)
    if _safe_int(cons.get("weak_band_delta"), 0) > 0 or _safe_int(cons.get("negative_band_delta"), 0) > 0:
        warnings.append("Conservative modda watch/reject band satırları artıyor; kalite dağılımını izleyin.")
    if _safe_int(mod.get("weak_band_delta"), 0) > 0 or _safe_int(mod.get("negative_band_delta"), 0) > 0:
        warnings.append("Moderate modda watch/reject band satırları artıyor; ek risk olabilir.")

    # Çok konservatif: moderate önerisini zorlaştır
    if rec == "moderate" and (mod_gain <= cons_gain and mod_dnt <= cons_dnt):
        rec = "conservative"
        summary = "Conservative, moderate’a yakın fayda sağlıyor; daha güvenli tercih."

    return {"recommended_mode": rec, "summary": summary, "warnings": warnings}


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def _write_csv(path: Path, modes: Mapping[str, Mapping[str, Any]]) -> Path:
    rows = []
    for name, m in modes.items():
        rows.append(
            {
                "mode": name,
                "signals_total": _safe_int(m.get("signals_total"), 0),
                "risk_approve_count": _safe_int(m.get("risk_approve_count"), 0),
                "risk_reject_count": _safe_int(m.get("risk_reject_count"), 0),
                "unified_status": str(m.get("unified_status") or ""),
                "requested_positions": _safe_int(m.get("requested_positions"), 0),
                "unified_capital_multiplier": _safe_float(m.get("unified_capital_multiplier"), 0.0),
                "position_decisions_count": _safe_int(m.get("position_decisions_count"), 0),
                "order_log_count": _safe_int(m.get("order_log_count"), 0),
                "execution_log_count": _safe_int(m.get("execution_log_count"), 0),
                "signal_outcomes_count": _safe_int(m.get("signal_outcomes_count"), 0),
                "no_execution_count": _safe_int(m.get("no_execution_count"), 0),
                "global_block": _safe_int((m.get("no_execution_reason_counts") or {}).get("global_block"), 0),
                "edge_block": _safe_int((m.get("global_block_reason_counts") or {}).get("edge_block"), 0),
                "do_not_trade": _safe_int((m.get("edge_block_reason_counts") or {}).get("do_not_trade"), 0),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def evaluate_edge_policy_modes(
    *,
    state_dir: Path | str,
    reports_dir: Path | str,
    base_config_path: Path | str = "configs/baseline.yaml",
) -> Dict[str, Any]:
    state_dir = Path(state_dir)
    reports_dir = Path(reports_dir)
    base_config_path = Path(base_config_path)

    base_cfg = {}
    try:
        base_cfg = yaml.safe_load(base_config_path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        base_cfg = {}

    variants = _mode_cfg_variants(base_cfg)

    mode_metrics: Dict[str, Dict[str, Any]] = {}
    for mode_name, cfgv in variants.items():
        mode_metrics[mode_name] = _build_mode_metrics(mode=mode_name, state_dir=state_dir, reports_dir=reports_dir, cfg_variant=cfgv)

    deltas = {
        "conservative_vs_baseline": _delta_counts(mode_metrics["conservative"], mode_metrics["baseline"]),
        "moderate_vs_baseline": _delta_counts(mode_metrics["moderate"], mode_metrics["baseline"]),
        "moderate_vs_conservative": _delta_counts(mode_metrics["moderate"], mode_metrics["conservative"]),
    }
    verdict = _compute_verdict(mode_metrics, deltas)

    payload: Dict[str, Any] = {
        "generated_at_utc": _now_iso(),
        "modes": mode_metrics,
        "deltas": deltas,
        "verdict": verdict,
    }

    # Ek: risk_score_missing_data_policy karşılaştırması (explicit evaluation kapsamında)
    try:
        # edge tuning baseline tutulur; sadece risk missing-data policy vary edilir
        risk_pol_variants = _risk_policy_cfg_variants(base_cfg)
        rpm: Dict[str, Dict[str, Any]] = {}
        for pol_name, cfgv in risk_pol_variants.items():
            rpm[pol_name] = _build_mode_metrics(mode=f"risk_policy_{pol_name}", state_dir=state_dir, reports_dir=reports_dir, cfg_variant=cfgv)
        payload["risk_score_missing_data_policy_modes"] = rpm
    except Exception:  # noqa: BLE001
        pass

    _write_json(reports_dir / "edge_policy_mode_comparison.json", payload)
    try:
        _write_csv(reports_dir / "edge_policy_mode_comparison.csv", mode_metrics)
    except Exception:  # noqa: BLE001
        pass
    try:
        write_edge_threshold_debug(state_dir=state_dir, reports_dir=reports_dir)
    except Exception:  # noqa: BLE001
        pass
    try:
        write_edge_score_breakdown_debug(state_dir=state_dir, reports_dir=reports_dir)
    except Exception:  # noqa: BLE001
        pass
    try:
        write_risk_score_debug(state_dir=state_dir, reports_dir=reports_dir)
    except Exception:  # noqa: BLE001
        pass
    try:
        ude = base_cfg.get("unified_decision_engine") if isinstance(base_cfg, Mapping) else None
        write_risk_score_missing_data_policy_diagnostics(reports_dir=reports_dir, unified_cfg=ude if isinstance(ude, Mapping) else None)
    except Exception:  # noqa: BLE001
        pass
    return payload


def _main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--state-dir", required=True)
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--base-config-path", default="configs/baseline.yaml")
    args = p.parse_args(argv)
    evaluate_edge_policy_modes(state_dir=args.state_dir, reports_dir=args.reports_dir, base_config_path=args.base_config_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

