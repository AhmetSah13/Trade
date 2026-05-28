# -*- coding: utf-8 -*-
"""
Günlük çalıştırma için normalize monitoring / observability payload üretimi.
Trading kararı vermez; yalnızca mevcut snapshot ve DataFrame'lerden özet türetir.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]

from config.paths import PROJECT_ROOT

DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
KEY_METRICS_CSV_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "signal_date",
    "tier1_count",
    "tier2_count",
    "tier3_count",
    "selected_position_count",
    "total_allocated_capital",
    "throttle_multiplier",
    "recommended_min_breakout_strength",
    "online_global_threshold",
    "top_strategy_by_weight",
    "probation_selected_count",
    "shadow_selected_count",
)

__all__ = [
    "build_monitoring_snapshot",
    "derive_monitoring_warnings",
    "render_monitoring_markdown",
    "append_monitoring_key_metrics_csv",
    "write_monitoring_artifacts",
    "write_monitoring_artifacts_safe",
    "try_write_pipeline_monitoring_snapshot",
]


def _safe_float(x: Any, default: Optional[float] = None) -> Optional[float]:
    if x is None:
        return default
    try:
        if pd is not None and isinstance(x, (float, int)) and isinstance(x, float) and pd.isna(x):
            return default
        v = float(x)
        if v != v:  # nan
            return default
        return v
    except (TypeError, ValueError):
        return default


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None or (pd is not None and isinstance(x, float) and pd.isna(x)):
            return default
        return int(x)
    except (TypeError, ValueError):
        return default


def _tier_from_row(row: Mapping[str, Any]) -> int:
    st = str(row.get("strategy_type") or "").lower()
    if st == "conditional":
        return 2
    if st == "watchlist":
        return 3
    return _safe_int(row.get("tier"), 1)


def _top_reasons(counts: Optional[Mapping[str, Any]], n: int = 8) -> List[Dict[str, Any]]:
    if not counts or not isinstance(counts, dict):
        return []
    items = [(str(k), int(v)) for k, v in counts.items() if v is not None]
    items.sort(key=lambda x: x[1], reverse=True)
    return [{"reason": k, "count": v} for k, v in items[:n]]


def summarize_execution_from_df(df: Any) -> Dict[str, Any]:
    """final_df (CSV çıktısı) üzerinden yürütme / tahsis özeti."""
    out: Dict[str, Any] = {
        "selected_position_count": 0,
        "total_raw_allocated_capital": None,
        "total_allocated_capital": None,
        "avg_weight": None,
        "avg_risk_adjusted_weight": None,
        "execution_bucket_counts": {},
        "tier1_execution_count": 0,
        "tier2_probation_execution_count": 0,
        "cash_leftover_estimate": None,
    }
    if df is None or pd is None:
        return out
    try:
        if hasattr(df, "empty") and df.empty:
            return out
        d = df.copy()
    except Exception:  # noqa: BLE001
        return out

    try:
        if "tier" in d.columns:
            ti = pd.to_numeric(d["tier"], errors="coerce").fillna(1).astype(int)
        else:
            ti = pd.Series([_tier_from_row(d.iloc[i].to_dict()) for i in range(len(d))])

        t1_mask = ti == 1
        out["tier1_execution_count"] = int(t1_mask.sum())

        if "selected_flag" in d.columns:
            sel = d["selected_flag"].astype(str).str.lower().isin(["true", "1", "yes"])
            out["selected_position_count"] = int((sel & t1_mask).sum())
        else:
            out["selected_position_count"] = int(t1_mask.sum())

        for col, key in (
            ("raw_allocated_capital", "total_raw_allocated_capital"),
            ("allocated_capital", "total_allocated_capital"),
            ("weight", "_w"),
            ("risk_adjusted_weight", "_rw"),
        ):
            if col in d.columns:
                s = pd.to_numeric(d.loc[t1_mask, col], errors="coerce").dropna()
                if not s.empty:
                    if key == "_w":
                        out["avg_weight"] = float(s.mean())
                    elif key == "_rw":
                        out["avg_risk_adjusted_weight"] = float(s.mean())
                    else:
                        out[key] = float(s.sum())

        if "execution_bucket" in d.columns:
            vc = d["execution_bucket"].astype(str).value_counts(dropna=False)
            out["execution_bucket_counts"] = {str(k): int(v) for k, v in vc.items()}
            prob = d["execution_bucket"].astype(str).str.contains("probation", case=False, na=False)
            out["tier2_probation_execution_count"] = int((prob & (ti == 2)).sum())
    except Exception as exc:  # noqa: BLE001
        logger.debug("summarize_execution_from_df: %s", exc)

    return out


def summarize_probation_from_params(aux: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    ps = (aux or {}).get("probation_summary") if aux else None
    if not isinstance(ps, dict):
        ps = {}
    tickers: List[str] = []
    for p in ps.get("selected_positions") or []:
        if isinstance(p, dict) and p.get("ticker"):
            tickers.append(str(p["ticker"]))
    n = _safe_int(ps.get("position_count"), 0)
    tot = _safe_float(ps.get("total_capital_allocated"), 0.0) or 0.0
    avg_w = None
    if n > 0 and tickers:
        wsum = 0.0
        wc = 0
        for p in ps.get("selected_positions") or []:
            if isinstance(p, dict):
                w = _safe_float(p.get("probation_weight"))
                if w is not None:
                    wsum += w
                    wc += 1
        if wc:
            avg_w = wsum / wc
    return {
        "probation_enabled": bool(ps.get("enabled")),
        "probation_selected_count": n,
        "probation_total_capital": float(tot),
        "probation_avg_weight": avg_w,
        "probation_execution_tickers": tickers,
    }


def summarize_shadow_from_aux(aux: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    sim = (aux or {}).get("shadow_sim_result") if aux else None
    if not isinstance(sim, dict):
        sim = {}
    flag = (aux or {}).get("shadow_enabled_flag") if aux else None
    sel = sim.get("selected_positions") or []
    tickers = [str(p.get("ticker", "")) for p in sel if isinstance(p, dict) and p.get("ticker")]
    shadow_on = bool(flag) if flag is not None else bool(sim)
    return {
        "shadow_enabled": shadow_on,
        "shadow_selected_count": int(sim.get("selected_count", len(sel)) or 0),
        "shadow_portfolio_ret_5d": _safe_float(sim.get("portfolio_ret_5d")),
        "shadow_portfolio_ret_10d": _safe_float(sim.get("portfolio_ret_10d")),
        "shadow_avg_max_upside_5d": _safe_float(sim.get("portfolio_avg_max_upside_5d")),
        "shadow_avg_max_drawdown_5d": _safe_float(sim.get("portfolio_avg_max_drawdown_5d")),
        "shadow_selected_tickers": tickers,
    }


def _merge_risk_summary(
    params: Optional[Dict[str, Any]],
    risk_snapshot: Optional[Mapping[str, Any]],
    final_df: Any,
) -> Dict[str, Any]:
    p = params or {}
    re = dict(risk_snapshot) if isinstance(risk_snapshot, dict) else dict(p.get("risk_engine_snapshot") or {})
    rs = dict(p.get("risk_sizing_snapshot") or {})
    rt = dict(p.get("risk_throttle_snapshot") or {})

    rej = re.get("rejections") if isinstance(re.get("rejections"), dict) else {}
    prc = re.get("post_risk_weight_cap") if isinstance(re.get("post_risk_weight_cap"), dict) else {}

    cap_applied = None
    cap_feasible = None
    if final_df is not None and pd is not None:
        try:
            if not final_df.empty and "risk_weight_cap_applied" in final_df.columns:
                s = final_df["risk_weight_cap_applied"]
                cap_applied = bool(s.fillna(False).any())
            if not final_df.empty and "risk_weight_cap_feasible" in final_df.columns:
                s2 = final_df["risk_weight_cap_feasible"]
                cap_feasible = bool(s2.fillna(True).all())
        except Exception:  # noqa: BLE001
            pass

    return {
        "risk_engine_enabled": bool((p.get("risk_engine") or {}).get("enabled")) if isinstance(p.get("risk_engine"), dict) else bool(re.get("enabled")),
        "risk_rejections_sector": _safe_int(rej.get("sector"), 0),
        "risk_rejections_correlation": _safe_int(rej.get("correlation"), 0),
        "risk_rejections_pattern": _safe_int(rej.get("pattern"), 0),
        "post_risk_weight_cap_enabled": bool(prc.get("enabled")) if prc else bool(
            (p.get("risk_engine") or {}).get("use_post_risk_weight_cap")
        ),
        "post_risk_weight_cap_applied": cap_applied if cap_applied is not None else bool(prc.get("applied")),
        "post_risk_weight_cap_feasible": cap_feasible if cap_feasible is not None else bool(prc.get("feasible", True)),
        "risk_sizing_enabled": bool((p.get("risk_sizing") or {}).get("enabled")) if isinstance(p.get("risk_sizing"), dict) else bool(rs.get("enabled")),
        "risk_sizing_applied": (bool(rs.get("applied")) if rs else None),
        "risk_throttle_enabled": bool(rt.get("enabled")),
        "throttle_multiplier": _safe_float(rt.get("throttle_multiplier"), 1.0),
        "throttle_reason": rt.get("throttle_reason"),
        "current_drawdown": _safe_float(rt.get("current_drawdown")),
        "recent_avg_return": _safe_float(rt.get("recent_avg_return")),
        "halt_mode_active": None,
        "halt_reason": None,
    }


def _adaptive_summary_from_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    p = params or {}
    at = p.get("adaptive_thresholds") if isinstance(p.get("adaptive_thresholds"), dict) else {}
    ath = p.get("adaptive_thresholds_snapshot") or {}
    reg = p.get("regime_thresholds_snapshot") or {}
    oas = p.get("online_adaptive_snapshot") or {}

    bull = bear = side = glob = None
    if isinstance(reg, dict):
        for key, attr in (("bull", "bull_threshold"), ("bear", "bear_threshold"), ("sideways", "sideways_threshold")):
            blk = reg.get(key)
            if isinstance(blk, dict):
                v = blk.get("recommended_min_breakout_strength")
                if attr == "bull_threshold":
                    bull = v
                elif attr == "bear_threshold":
                    bear = v
                else:
                    side = v
        gl = reg.get("global")
        if isinstance(gl, dict):
            glob = gl.get("recommended_min_breakout_strength")

    online_g = None
    ct = oas.get("current_thresholds") if isinstance(oas.get("current_thresholds"), dict) else {}
    if isinstance(ct, dict):
        g = ct.get("global")
        if isinstance(g, dict):
            online_g = g.get("recommended_min_breakout_strength")

    return {
        "adaptive_enabled": bool(at.get("enabled")),
        "adaptive_use_for_tier1": bool(at.get("use_adaptive_for_tier1")),
        "baseline_min_breakout_strength": ath.get("baseline_min_breakout_strength"),
        "recommended_min_breakout_strength": ath.get("recommended_min_breakout_strength"),
        "adaptive_confidence": _safe_float(ath.get("confidence")),
        "adaptive_sample_size": ath.get("sample_size"),
        "regime_adaptive_enabled": bool((p.get("regime_adaptive") or {}).get("enabled"))
        if isinstance(p.get("regime_adaptive"), dict)
        else None,
        "bull_threshold": bull,
        "bear_threshold": bear,
        "sideways_threshold": side,
        "global_threshold": glob,
        "adaptive_online_enabled": bool(oas.get("enabled")),
        "online_history_days": oas.get("history_days"),
        "online_smoothing_alpha": _safe_float(oas.get("smoothing_alpha")),
        "online_global_threshold": online_g,
    }


def _strategy_summary_from_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    p = params or {}
    meta = p.get("meta_strategy") if isinstance(p.get("meta_strategy"), dict) else {}
    strats = p.get("strategies") if isinstance(p.get("strategies"), list) else []
    enabled_names = [str(s.get("name", "")) for s in strats if isinstance(s, dict) and s.get("enabled")]
    weights = p.get("strategy_weights") if isinstance(p.get("strategy_weights"), dict) else {}
    srb = p.get("strategy_risk_budget_snapshot") if isinstance(p.get("strategy_risk_budget_snapshot"), dict) else {}
    perf = p.get("strategy_performance") if isinstance(p.get("strategy_performance"), dict) else {}
    srb_cfg = p.get("strategy_risk_budget") if isinstance(p.get("strategy_risk_budget"), dict) else {}

    top_w = None
    if weights:
        top_w = max(weights.items(), key=lambda x: float(x[1] or 0))[0]

    top_perf = None
    best_sc = None
    perf_rows: Dict[str, Any] = {}
    for name, m in perf.items():
        if not isinstance(m, dict):
            continue
        ar = _safe_float(m.get("avg_ret_5d"))
        perf_rows[name] = {
            "avg_ret_5d": ar,
            "win_rate_5d": _safe_float(m.get("win_rate_5d")),
            "avg_drawdown": _safe_float(m.get("avg_drawdown")),
            "signal_count": _safe_int(m.get("signal_count"), 0),
        }
        if ar is not None and (best_sc is None or ar > best_sc):
            best_sc = ar
            top_perf = name

    return {
        "meta_strategy_enabled": bool(meta.get("enabled")),
        "strategy_count": len(enabled_names),
        "enabled_strategy_names": enabled_names,
        "strategy_weights": dict(weights) if weights else {},
        "strategy_risk_budget_enabled": bool(srb_cfg.get("enabled")),
        "strategy_risk_budget_weights": dict(srb.get("weights") or {}),
        "top_strategy_by_weight": top_w,
        "top_strategy_by_performance": top_perf,
        "strategy_performance_summary": perf_rows,
    }


def build_monitoring_snapshot(
    *,
    signal_rows: Optional[List[Dict[str, Any]]] = None,
    final_df: Any = None,
    params: Optional[Dict[str, Any]] = None,
    portfolio_summary: Optional[Dict[str, Any]] = None,
    risk_snapshot: Optional[Dict[str, Any]] = None,
    output_paths: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Dağınık kaynaklardan tek normalize monitoring payload üretir.
    output_paths içinde 'auxiliary' anahtarı: tier_diag, probation_summary, shadow_sim_result,
    quality_stats, portfolio_stats (opsiyonel; write_signal_outputs tarafından doldurulabilir).
    """
    p = dict(params or {})
    aux = {}
    if isinstance(output_paths, dict) and isinstance(output_paths.get("auxiliary"), dict):
        aux = dict(output_paths["auxiliary"])

    rows = list(signal_rows or [])
    ts_utc = datetime.now(timezone.utc).isoformat()
    run_id = ts_utc.replace(":", "").replace("+00:00", "Z")[:17]

    from .strategy_risk_budget import merge_strategy_risk_budget_config
    from .strategy_runner import merge_meta_strategy_config

    at_cfg = p.get("adaptive_thresholds") if isinstance(p.get("adaptive_thresholds"), dict) else {}
    ra_cfg = p.get("regime_adaptive") if isinstance(p.get("regime_adaptive"), dict) else {}
    ao_cfg = p.get("adaptive_online") if isinstance(p.get("adaptive_online"), dict) else {}
    re_cfg = p.get("risk_engine") if isinstance(p.get("risk_engine"), dict) else {}
    rs_cfg = p.get("risk_sizing") if isinstance(p.get("risk_sizing"), dict) else {}
    rt_cfg = p.get("risk_throttle") if isinstance(p.get("risk_throttle"), dict) else {}

    meta_m = merge_meta_strategy_config(p.get("meta_strategy"))
    srb_m = merge_strategy_risk_budget_config(p.get("strategy_risk_budget"))

    eff_date = None
    if p.get("effective_date") is not None:
        try:
            if pd is not None:
                eff_date = str(pd.Timestamp(p["effective_date"]).date())
        except Exception:  # noqa: BLE001
            eff_date = str(p.get("effective_date"))

    tier_diag = aux.get("tier_diag")
    if tier_diag is None and rows:
        from .signal_tier_diagnostics import summarize_signal_tiers

        tier_diag = summarize_signal_tiers([dict(x) for x in rows])
    if not isinstance(tier_diag, dict):
        tier_diag = {}

    t1 = _safe_int(tier_diag.get("tier1_count"), 0)
    t2 = _safe_int(tier_diag.get("tier2_count"), 0)
    t3 = _safe_int(tier_diag.get("tier3_count"), 0)
    tot_t = max(1, t1 + t2 + t3)

    exec_sum = summarize_execution_from_df(final_df)
    qual = aux.get("quality_stats") if isinstance(aux.get("quality_stats"), dict) else {}
    port = portfolio_summary if isinstance(portfolio_summary, dict) else aux.get("portfolio_stats")
    if isinstance(port, dict) and port.get("selected") is not None:
        exec_sum["selected_position_count"] = max(
            exec_sum.get("selected_position_count") or 0, _safe_int(port.get("selected"), 0)
        )

    total_final = 0
    if final_df is not None and pd is not None:
        try:
            total_final = len(final_df) if not final_df.empty else 0
        except Exception:  # noqa: BLE001
            total_final = 0

    tradable_df = 0
    watchlike_df = 0
    if final_df is not None and pd is not None and not final_df.empty:
        try:
            if "tier" in final_df.columns:
                ti = pd.to_numeric(final_df["tier"], errors="coerce").fillna(1).astype(int)
                tradable_df = int((ti == 1).sum())
                watchlike_df = int((ti >= 2).sum())
            else:
                tradable_df = total_final
        except Exception:  # noqa: BLE001
            tradable_df = total_final

    snapshot: Dict[str, Any] = {
        "run_metadata": {
            "timestamp_utc": ts_utc,
            "run_id": run_id,
            "signal_date": eff_date or aux.get("signal_date"),
            "effective_date": eff_date,
            "strategy_mode": p.get("strategy_mode"),
            "strategy_name": p.get("strategy_name"),
            "meta_strategy_enabled": bool(meta_m.get("enabled")),
            "strategy_risk_budget_enabled": bool(srb_m.get("enabled")),
            "adaptive_thresholds_enabled": bool(at_cfg.get("enabled")),
            "regime_adaptive_enabled": bool(ra_cfg.get("enabled")),
            "adaptive_online_enabled": bool(ao_cfg.get("enabled")),
            "risk_engine_enabled": bool(re_cfg.get("enabled")),
            "risk_sizing_enabled": bool(rs_cfg.get("enabled")),
            "risk_throttle_enabled": bool(rt_cfg.get("enabled")),
            "tier2_probation_enabled": bool(p.get("enable_tier2_probation_execution")),
            "tier2_shadow_enabled": bool(p.get("include_tier2_shadow_portfolio")),
            "include_forward_outcomes": bool(p.get("include_forward_outcomes")),
        },
        "signal_counts": {
            "total_signal_rows": len(rows),
            "total_final_rows": total_final,
            "tradable_rows": tradable_df,
            "watchlike_rows": watchlike_df,
        },
        "tier_summary": {
            "tier1_count": t1,
            "tier2_count": t2,
            "tier3_count": t3,
            "tier1_pct": round(t1 / tot_t, 6),
            "tier2_pct": round(t2 / tot_t, 6),
            "tier3_pct": round(t3 / tot_t, 6),
            "top_tier2_reasons": _top_reasons(tier_diag.get("tier2_reason_counts")),
            "top_tier3_reasons": _top_reasons(tier_diag.get("tier3_reason_counts")),
            "top_failed_gates": _top_reasons(tier_diag.get("failed_gate_counts")),
        },
        "execution_summary": {
            **exec_sum,
            "quality_total_signals": qual.get("total_signals"),
            "quality_accepted": qual.get("accepted_signals"),
            "quality_rejected": qual.get("rejected_signals"),
            "portfolio_construction_selected": port.get("selected") if isinstance(port, dict) else None,
        },
        "risk_summary": _merge_risk_summary(p, risk_snapshot, final_df),
        "adaptive_summary": _adaptive_summary_from_params(p),
        "strategy_summary": _strategy_summary_from_params(p),
        "probation_summary": summarize_probation_from_params(aux),
        "shadow_summary": summarize_shadow_from_aux(aux),
        "output_files": {
            "output_csv": str(output_paths["output_csv"]) if isinstance(output_paths, dict) and output_paths.get("output_csv") else None,
            "output_report": str(output_paths["output_report"]) if isinstance(output_paths, dict) and output_paths.get("output_report") else None,
            "output_json": str(output_paths["output_json"]) if isinstance(output_paths, dict) and output_paths.get("output_json") else None,
        },
        "warnings": [],
    }

    erx = aux.get("execution_realism_summary")
    if erx is None and isinstance(p.get("execution_realism_snapshot"), dict):
        erx = p.get("execution_realism_snapshot")
    if isinstance(erx, dict):
        sm = erx.get("summary") or {}
        snapshot["execution_summary"]["realism_enabled"] = bool(erx.get("enabled"))
        snapshot["execution_summary"]["realism_fill_rate"] = sm.get("fill_rate")
        snapshot["execution_summary"]["realism_avg_slippage_bps"] = sm.get("avg_slippage_bps")
        snapshot["execution_summary"]["realism_partial_fill_count"] = sm.get("partial_fill_count")
        snapshot["execution_summary"]["realism_rejected_count"] = sm.get("rejected_count")
        snapshot["execution_summary"]["realism_total_filled_capital"] = sm.get("total_filled_capital")

    ic = _safe_float(p.get("initial_capital"))
    tac = snapshot["execution_summary"].get("total_allocated_capital")
    if ic is not None and tac is not None:
        snapshot["execution_summary"]["cash_leftover_estimate"] = max(0.0, float(ic) - float(tac))

    snapshot["warnings"] = derive_monitoring_warnings(snapshot)
    return snapshot


def derive_monitoring_warnings(snapshot: Mapping[str, Any]) -> List[str]:
    """Açıklanabilir, kısa uyarılar."""
    warn: List[str] = []
    try:
        sc = snapshot.get("signal_counts") or {}
        ts = snapshot.get("tier_summary") or {}
        if _safe_int(sc.get("total_signal_rows"), 0) > 0 and _safe_int(ts.get("tier1_count"), 0) == 0:
            warn.append("Tier 1 yürütülebilir sinyal üretilmedi.")

        rs = snapshot.get("risk_summary") or {}
        mult = _safe_float(rs.get("throttle_multiplier"), 1.0)
        if mult is not None and mult < 0.5:
            warn.append("Risk throttle sermaye tahsisini güçlü şekilde düşürüyor.")

        t1, t2 = _safe_int(ts.get("tier1_count"), 0), _safe_int(ts.get("tier2_count"), 0)
        if t1 > 0 and t2 > t1 * 3:
            warn.append("Tier 2 aday sayısı Tier 1’i belirgin şekilde aşıyor; sıkı yürütülebilir kapıları gözden geçirin.")

        ad = snapshot.get("adaptive_summary") or {}
        if bool(ad.get("adaptive_enabled")):
            conf = ad.get("adaptive_confidence")
            if conf is not None and float(conf) < 0.3:
                warn.append("Uyarlanır eşik güveni düşük.")

        ss = snapshot.get("strategy_summary") or {}
        if bool(ss.get("strategy_risk_budget_enabled")):
            for _n, w in (ss.get("strategy_risk_budget_weights") or {}).items():
                fw = _safe_float(w, 0.0) or 0.0
                if fw > 0.8:
                    warn.append("Strateji konsantrasyonu yüksek.")
                    break

        if bool(rs.get("post_risk_weight_cap_enabled")) and rs.get("post_risk_weight_cap_feasible") is False:
            warn.append("Risk sonrası ağırlık tavanı istendi ancak uygulanabilir değil.")

        if bool(rs.get("risk_sizing_enabled")) and rs.get("risk_sizing_applied") is False:
            warn.append("Risk boyutlandırma açık ama uygulanmadı.")

        ex = snapshot.get("execution_summary") or {}
        if bool(ex.get("realism_enabled")):
            rpc = _safe_int(ex.get("realism_rejected_count"), 0)
            if rpc > 0:
                warn.append(
                    f"Execution realism: {rpc} pozisyon düşük fill nedeniyle reddedildi."
                )
            afr = _safe_float(ex.get("realism_fill_rate"))
            if afr is not None and afr < 0.65:
                warn.append("Ortalama fill oranı düşük; likidite vekil alanlarını inceleyin.")

        u_req = _safe_int(ex.get("requested_position_count"), 0)
        u_rej = _safe_int(ex.get("rejected_position_count"), 0)
        u_red = _safe_int(ex.get("reduced_position_count"), 0)
        if u_req > 0 and u_rej >= max(3, int(u_req * 0.5)):
            warn.append("Birleşik pozisyon kararı: reddedilen aday oranı yüksek.")
        if u_red >= 4:
            warn.append("Birleşik pozisyon kararı: çok sayıda REDUCE (kısmi sermaye tavanı).")
        t2p = _safe_int(ex.get("tier2_probation_execution_count"), 0)
        u_all = _safe_int(ex.get("allowed_position_count"), 0)
        if t2p >= 2 and u_all > 0:
            warn.append("Birleşik yürütme: probation (Tier 2) seçimi belirgin; kapasiteyi izleyin.")
    except Exception as exc:  # noqa: BLE001
        warn.append(f"Uyarı motoru hatası: {exc}")
    return warn


def render_monitoring_markdown(snapshot: Mapping[str, Any]) -> str:
    def _fmt(v: Any) -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.6g}"
        if isinstance(v, bool):
            return "evet" if v else "hayır"
        return str(v)

    lines = [
        "# İzleme özeti",
        "",
        "## Çalıştırma üst verileri",
        "",
    ]
    rm = snapshot.get("run_metadata") or {}
    for k in sorted(rm.keys()):
        lines.append(f"- **{k}:** {_fmt(rm.get(k))}")
    lines.extend(["", "## Sinyal ve tier özeti", ""])
    sc = snapshot.get("signal_counts") or {}
    for k in sorted(sc.keys()):
        lines.append(f"- **{k}:** {_fmt(sc.get(k))}")
    ts = snapshot.get("tier_summary") or {}
    for k in ("tier1_count", "tier2_count", "tier3_count", "tier1_pct", "tier2_pct", "tier3_pct"):
        if k in ts:
            lines.append(f"- **{k}:** {_fmt(ts.get(k))}")
    for label, key in (
        ("Öne çıkan Tier 2 nedenleri", "top_tier2_reasons"),
        ("Öne çıkan Tier 3 nedenleri", "top_tier3_reasons"),
        ("Öne çıkan başarısız kapılar", "top_failed_gates"),
    ):
        arr = ts.get(key) or []
        lines.append(f"- **{label}:** {arr if arr else '—'}")
    lines.extend(["", "## Yürütme özeti", ""])
    es = snapshot.get("execution_summary") or {}
    for k in sorted(es.keys()):
        lines.append(f"- **{k}:** {_fmt(es.get(k))}")
    lines.extend(["", "## Risk özeti", ""])
    rk = snapshot.get("risk_summary") or {}
    for k in sorted(rk.keys()):
        lines.append(f"- **{k}:** {_fmt(rk.get(k))}")
    lines.extend(["", "## Uyarlanır eşik özeti", ""])
    ad = snapshot.get("adaptive_summary") or {}
    for k in sorted(ad.keys()):
        lines.append(f"- **{k}:** {_fmt(ad.get(k))}")
    lines.extend(["", "## Strateji özeti", ""])
    st = snapshot.get("strategy_summary") or {}
    lines.append(f"- **enabled_strategy_names:** {st.get('enabled_strategy_names') or '—'}")
    lines.append(f"- **strategy_weights:** {st.get('strategy_weights') or '—'}")
    lines.append(f"- **top_strategy_by_weight:** {_fmt(st.get('top_strategy_by_weight'))}")
    lines.append(f"- **top_strategy_by_performance:** {_fmt(st.get('top_strategy_by_performance'))}")
    lines.extend(["", "## Deneme (probation) / gölge özeti", ""])
    pr = snapshot.get("probation_summary") or {}
    sh = snapshot.get("shadow_summary") or {}
    lines.append("### Deneme (probation)")
    for k in sorted(pr.keys()):
        lines.append(f"- **{k}:** {_fmt(pr.get(k))}")
    lines.append("### Gölge (shadow)")
    for k in sorted(sh.keys()):
        lines.append(f"- **{k}:** {_fmt(sh.get(k))}")
    lines.extend(["", "## Uyarılar", ""])
    for w in snapshot.get("warnings") or []:
        lines.append(f"- {w}")
    if not snapshot.get("warnings"):
        lines.append("- *Uyarı yok.*")
    lines.extend(["", "## Çıktı dosyaları", ""])
    of = snapshot.get("output_files") or {}
    for k in sorted(of.keys()):
        lines.append(f"- **{k}:** {_fmt(of.get(k))}")
    return "\n".join(lines)


def append_monitoring_key_metrics_csv(snapshot: Mapping[str, Any], path: Optional[Path] = None) -> Path:
    """Şema-stabil tek satır append."""
    pth = Path(path) if path else DEFAULT_REPORTS_DIR / "monitoring_key_metrics.csv"
    pth.parent.mkdir(parents=True, exist_ok=True)

    rm = snapshot.get("run_metadata") or {}
    ts = snapshot.get("tier_summary") or {}
    es = snapshot.get("execution_summary") or {}
    rk = snapshot.get("risk_summary") or {}
    ad = snapshot.get("adaptive_summary") or {}
    st = snapshot.get("strategy_summary") or {}
    pr = snapshot.get("probation_summary") or {}
    sh = snapshot.get("shadow_summary") or {}

    online_g = ad.get("online_global_threshold")

    row = {
        "run_id": rm.get("run_id", ""),
        "signal_date": rm.get("signal_date") or rm.get("effective_date") or "",
        "tier1_count": ts.get("tier1_count", 0),
        "tier2_count": ts.get("tier2_count", 0),
        "tier3_count": ts.get("tier3_count", 0),
        "selected_position_count": es.get("selected_position_count", 0),
        "total_allocated_capital": es.get("total_allocated_capital", ""),
        "throttle_multiplier": rk.get("throttle_multiplier", ""),
        "recommended_min_breakout_strength": ad.get("recommended_min_breakout_strength", ""),
        "online_global_threshold": online_g if online_g is not None else "",
        "top_strategy_by_weight": st.get("top_strategy_by_weight", ""),
        "probation_selected_count": pr.get("probation_selected_count", 0),
        "shadow_selected_count": sh.get("shadow_selected_count", 0),
    }

    write_header = not pth.exists() or pth.stat().st_size == 0
    with pth.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(KEY_METRICS_CSV_COLUMNS), extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in KEY_METRICS_CSV_COLUMNS})
    return pth


def write_monitoring_artifacts(
    snapshot: Mapping[str, Any],
    *,
    reports_dir: Optional[Path] = None,
    write_csv: bool = True,
) -> Dict[str, Optional[str]]:
    """JSON + Markdown (+ CSV) yazar; dönüş: yazılan yollar."""
    base = Path(reports_dir) if reports_dir else DEFAULT_REPORTS_DIR
    base.mkdir(parents=True, exist_ok=True)
    jp = base / "monitoring_snapshot.json"
    mp = base / "monitoring_snapshot.md"
    out: Dict[str, Optional[str]] = {"json": str(jp), "markdown": str(mp), "csv": None}
    with jp.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2, default=str)
    mp.write_text(render_monitoring_markdown(snapshot), encoding="utf-8")
    if write_csv:
        cp = append_monitoring_key_metrics_csv(snapshot, base / "monitoring_key_metrics.csv")
        out["csv"] = str(cp)
    return out


def write_monitoring_artifacts_safe(
    *,
    signal_rows: Optional[List[Dict[str, Any]]] = None,
    final_df: Any = None,
    params: Optional[Dict[str, Any]] = None,
    portfolio_summary: Optional[Dict[str, Any]] = None,
    risk_snapshot: Optional[Dict[str, Any]] = None,
    output_paths: Optional[Dict[str, Any]] = None,
    reports_dir: Optional[Path] = None,
) -> None:
    """Hata yutar; ana akışı bozmaz."""
    try:
        snap = build_monitoring_snapshot(
            signal_rows=signal_rows,
            final_df=final_df,
            params=params,
            portfolio_summary=portfolio_summary,
            risk_snapshot=risk_snapshot,
            output_paths=output_paths,
        )
        write_monitoring_artifacts(snap, reports_dir=reports_dir)
        try:
            from .monitoring_insights import write_monitoring_insights_safe

            write_monitoring_insights_safe(snapshot=snap, reports_dir=reports_dir)
        except Exception as ins_exc:  # noqa: BLE001
            logger.warning("Monitoring insights atlandı: %s", ins_exc)
        try:
            from .edge_decision_engine import write_edge_decision_safe

            write_edge_decision_safe(reports_dir=reports_dir, snapshot=snap)
        except Exception as edge_exc:  # noqa: BLE001
            logger.warning("Edge decision atlandı: %s", edge_exc)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Monitoring snapshot üretilemedi: %s", exc)


def _merge_unified_position_metrics_into_snapshot(
    snap: Dict[str, Any],
    reports_dir: Optional[Path],
) -> None:
    """summary_row veya unified_decision.json üzerinden birleşik pozisyon metriklerini execution_summary'e yazar."""
    base = Path(reports_dir) if reports_dir else DEFAULT_REPORTS_DIR
    path = base / "unified_decision.json"
    if not path.exists() or path.stat().st_size == 0:
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.debug("unified_decision.json okunamadı: %s", exc)
        return
    summ = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    if not summ:
        return
    es = snap.setdefault("execution_summary", {})
    es["requested_position_count"] = summ.get("requested_positions")
    es["allowed_position_count"] = summ.get("allowed_positions")
    es["reduced_position_count"] = summ.get("reduced_positions")
    es["rejected_position_count"] = summ.get("rejected_positions")
    es["total_final_capital_after_unified_decision"] = summ.get("total_final_capital")


def _merge_outcome_engine_summary_into_snapshot(
    snap: Dict[str, Any],
    reports_dir: Optional[Path],
) -> None:
    """
    reports/outcome_engine_summary.json üzerinden outcome özet metriklerini snapshot'a yazar.
    Dosya yoksa veya okunamazsa: nötr değerler set edilir (snapshot bozulmaz).
    """
    base = Path(reports_dir) if reports_dir else DEFAULT_REPORTS_DIR
    path = base / "outcome_engine_summary.json"

    # Nötr varsayılanlar (şema-stabil)
    es = snap.setdefault("execution_summary", {})
    es.setdefault("outcome_total_rows", 0)
    es.setdefault("outcome_realized_count", 0)
    es.setdefault("outcome_pending_count", 0)
    es.setdefault("outcome_failed_count", 0)
    es.setdefault("outcome_no_execution_count", 0)
    es.setdefault("outcome_avg_realized_return", None)
    es.setdefault("outcome_expand_count", 0)
    es.setdefault("outcome_expand_realized_count", 0)

    if not path.exists() or path.stat().st_size == 0:
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.debug("outcome_engine_summary.json okunamadı: %s", exc)
        return

    # Beklenen anahtarlar yoksa da snapshot kırılmasın
    def _i(x: Any, default: int = 0) -> int:
        try:
            return int(x)
        except Exception:  # noqa: BLE001
            return default

    def _f(x: Any) -> Optional[float]:
        try:
            if x is None:
                return None
            return float(x)
        except Exception:  # noqa: BLE001
            return None

    es["outcome_total_rows"] = _i(data.get("total_rows"), es["outcome_total_rows"])
    es["outcome_realized_count"] = _i(data.get("realized_count"), es["outcome_realized_count"])
    es["outcome_pending_count"] = _i(data.get("pending_count"), es["outcome_pending_count"])
    es["outcome_failed_count"] = _i(data.get("failed_count"), es["outcome_failed_count"])
    es["outcome_no_execution_count"] = _i(data.get("no_execution_count"), es["outcome_no_execution_count"])
    es["outcome_avg_realized_return"] = _f(data.get("avg_realized_return"))
    es["outcome_expand_count"] = _i(data.get("expand_count"), es["outcome_expand_count"])
    es["outcome_expand_realized_count"] = _i(data.get("expand_realized_count"), es["outcome_expand_realized_count"])


def try_write_pipeline_monitoring_snapshot(
    *,
    state_dir: Path,
    summary_row: Optional[Mapping[str, Any]] = None,
    reports_dir: Optional[Path] = None,
) -> None:
    """Paper pipeline sonunda: latest_signals.csv + özet satırından ince monitoring."""
    try:
        if pd is None:
            return
        sig_path = Path(state_dir) / "latest_signals.csv"
        rows: List[Dict[str, Any]] = []
        final_df = None
        if sig_path.exists() and sig_path.stat().st_size > 0:
            final_df = pd.read_csv(sig_path)
            rows = final_df.to_dict("records")

        sr = dict(summary_row or {})
        aux_date = None
        try:
            ed = sr.get("effective_date")
            if ed is not None and pd is not None:
                aux_date = str(pd.to_datetime(ed).date())
        except Exception:  # noqa: BLE001
            aux_date = str(sr.get("effective_date", ""))

        params: Dict[str, Any] = {
            "effective_date": sr.get("effective_date"),
            "strategy_name": "pipeline",
        }
        try:
            import yaml

            from config.paths import BASELINE_CONFIG

            with open(BASELINE_CONFIG, encoding="utf-8") as yf:
                yb = yaml.safe_load(yf) or {}
            params["risk_engine"] = yb.get("risk_engine") or {}
            params["risk_throttle"] = yb.get("risk_throttle") or {}
            params["risk_sizing"] = yb.get("risk_sizing") or {}
            params["adaptive_thresholds"] = yb.get("adaptive_thresholds") or {}
            params["regime_adaptive"] = yb.get("regime_adaptive") or {}
            params["adaptive_online"] = yb.get("adaptive_online") or {}
            params["meta_strategy"] = yb.get("meta_strategy") or {}
        except Exception:  # noqa: BLE001
            pass

        tier_diag = None
        if rows:
            from .signal_tier_diagnostics import summarize_signal_tiers

            tier_diag = summarize_signal_tiers([dict(x) for x in rows])

        aux = {
            "signal_date": aux_date,
            "tier_diag": tier_diag or {},
            "probation_summary": {"enabled": False, "position_count": 0},
            "shadow_sim_result": {},
            "quality_stats": {
                "total_signals": sr.get("total_signals"),
                "accepted_signals": sr.get("approved_signal_count"),
                "rejected_signals": sr.get("rejected_signal_count"),
            },
        }

        snap = build_monitoring_snapshot(
            signal_rows=rows,
            final_df=final_df,
            params=params,
            portfolio_summary=None,
            risk_snapshot=None,
            output_paths={
                "output_csv": str(sig_path),
                "auxiliary": aux,
            },
        )
        snap["run_metadata"]["source"] = "daily_pipeline_runner"
        snap["execution_summary"]["pipeline_approved_signal_count"] = sr.get("approved_signal_count")
        snap["execution_summary"]["pipeline_rejected_signal_count"] = sr.get("rejected_signal_count")
        snap["execution_summary"]["simulated_orders_count"] = sr.get("simulated_orders_count")
        snap["execution_summary"]["simulated_fills_count"] = sr.get("simulated_fills_count")
        _merge_unified_position_metrics_into_snapshot(snap, reports_dir)
        _merge_outcome_engine_summary_into_snapshot(snap, reports_dir)
        snap["warnings"] = derive_monitoring_warnings(snap)
        write_monitoring_artifacts(snap, reports_dir=reports_dir)
        try:
            from .monitoring_insights import write_monitoring_insights_safe

            write_monitoring_insights_safe(snapshot=snap, reports_dir=reports_dir)
        except Exception as ins_exc:  # noqa: BLE001
            logger.warning("Pipeline monitoring insights atlandı: %s", ins_exc)
        try:
            from .edge_decision_engine import write_edge_decision_safe

            write_edge_decision_safe(reports_dir=reports_dir, snapshot=snap)
        except Exception as edge_exc:  # noqa: BLE001
            logger.warning("Pipeline edge decision atlandı: %s", edge_exc)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Pipeline monitoring snapshot üretilemedi: %s", exc)
