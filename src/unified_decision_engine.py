# -*- coding: utf-8 -*-
"""
Birleşik karar motoru — günlük yürütme için tek otorite (daily_pipeline_runner).

Sıra (sabit):
1) Edge (edge_decision.json veya monitoring geçmişinden türetilir)
2) Risk durdurma (risk_engine global halt + trading_control + risk_drawdown_engine)
3) Guardrail özeti (portfolio_guardrail_checks.csv)
4) Risk throttle (sermaye çarpanı)
5) İsteğe bağlı execution realism (snapshot varsa)

Çıktı şeması: make_unified_decision() sonucu + reports/unified_decision.json
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_UNIFIED_DECISION_PATH = DEFAULT_REPORTS_DIR / "unified_decision.json"
DEFAULT_UNIFIED_POSITION_CSV = DEFAULT_REPORTS_DIR / "unified_position_decisions.csv"

STATUS_BLOCK = "BLOCK"
STATUS_REDUCE = "REDUCE"
STATUS_ALLOW = "ALLOW"


def merge_unified_decision_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """baseline unified_decision_engine birleştirmesi."""
    out: Dict[str, Any] = {
        "use_unified_decision_engine": False,
        "reports_dir": str(DEFAULT_REPORTS_DIR),
        "edge_json_filename": "edge_decision.json",
        "monitoring_history_filename": "monitoring_key_metrics.csv",
        "min_edge_days_default": 10,
        "small_capital_multiplier": 0.25,
        "paper_only_multiplier": 0.5,
        "block_when_edge_missing": True,
        "include_risk_drawdown_layer": True,
        "block_when_position_risk_missing": False,
        "probation_max_multiplier": 0.5,
        "reject_probation_when_global_reduce": False,
        "edge_policy_tuning": {
            "enabled": False,
            "mode": "conservative",
            "allow_softening_of_do_not_trade": False,
            "score_threshold_delta": 0.0,
            "confirmation_requirement_delta": 0,
            "allow_borderline_signals": False,
            "allow_neutral_regime_signals": False,
            "soften_missing_data_blocks": False,
        },
        "risk_score_missing_data_policy": {
            "enabled": False,
            "mode": "zero",  # zero | neutral | partial_penalty
            "neutral_score": 0.5,
            "partial_penalty_score": 0.25,
            "require_minimum_present_inputs": 1,
            "preserve_hard_veto": True,
            "preserve_explicit_block_flags": True,
        },
        "edge_score_missing_data_policy": {
            "enabled": False,
            "cap_usage_missing_mode": "neutral",  # neutral | partial_penalty | keep_zero
            "selected_positions_missing_mode": "neutral",  # neutral | partial_penalty | keep_zero
            "neutral_value": 0.5,
            "partial_penalty_value": 0.25,
        },
        "startup_limited_mode": {
            "enabled": False,
            "max_positions": 2,
            "capital_multiplier_cap": 0.3,
        },
        "startup_safety_gate": {
            "enabled": False,
            "lookback_trades": 10,
            "min_recent_avg_return": 0.0,
            "max_drawdown_hard_block": 0.10,
        },
    }
    if isinstance(user, Mapping):
        out.update(dict(user))
    return out


def _safe_read_json(path: Path) -> Dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning("JSON okunamadı %s: %s", path, exc)
        return {}


def build_edge_policy_diagnostics(unified_cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    cfg = merge_unified_decision_config(unified_cfg)
    tuning = cfg.get("edge_policy_tuning") if isinstance(cfg.get("edge_policy_tuning"), Mapping) else {}
    try:
        from .edge_decision_engine import DEFAULT_EDGE_POLICY  # local import: döngü riskini azalt

        base_policy = dict(DEFAULT_EDGE_POLICY)
    except Exception:  # noqa: BLE001
        base_policy = {
            "min_days_required": int(cfg.get("min_edge_days_default", 10)),
            "do_not_trade_edge_score_min": 0.12,
        }
    base_policy["min_days_required"] = int(cfg.get("min_edge_days_default", base_policy.get("min_days_required", 10)))

    do_not_trade_sources = [
        {
            "rule_name": "min_days_required_not_met",
            "description": "Yeterli günlük veri yoksa paper_only (execution akışı kısılır).",
            "current_setting": str(base_policy.get("min_days_required")),
            "strictness_assessment": "medium",
        },
        {
            "rule_name": "edge_score_below_do_not_trade_threshold",
            "description": "edge_score çok düşükse do_not_trade (global BLOCK).",
            "current_setting": str(base_policy.get("do_not_trade_edge_score_min", 0.12)),
            "strictness_assessment": "high",
        },
    ]

    rec = [
        {
            "change_id": "edge_loosen_01_conservative",
            "target": "edge_policy_tuning",
            "current_value": {
                "enabled": False,
                "mode": "conservative",
                "allow_softening_of_do_not_trade": False,
                "score_threshold_delta": 0.0,
            },
            "proposed_value": {
                "enabled": True,
                "mode": "conservative",
                "allow_softening_of_do_not_trade": True,
                "score_threshold_delta": -0.01,
            },
            "expected_effect": "Sınırda (edge_score ~0.11–0.12) do_not_trade yerine paper_only/small_capital ile akışa girer.",
            "risk_level": "low",
        },
        {
            "change_id": "edge_loosen_02_moderate",
            "target": "edge_policy_tuning",
            "current_value": None,
            "proposed_value": {
                "enabled": True,
                "mode": "moderate",
                "allow_softening_of_do_not_trade": True,
                "score_threshold_delta": -0.03,
            },
            "expected_effect": "Daha fazla sınır vaka akışa girer; kalite kaybı riski artar, sadece ölçümlü deney için.",
            "risk_level": "medium",
        },
    ]

    return {
        "generated_at_utc": datetime.utcnow().replace(tzinfo=timezone.utc).isoformat(),
        "current_policy": {
            "thresholds": dict(base_policy),
            "flags": {
                "block_when_edge_missing": bool(cfg.get("block_when_edge_missing", True)),
            },
            "tuning_cfg": dict(tuning) if isinstance(tuning, Mapping) else {},
        },
        "do_not_trade_sources": do_not_trade_sources,
        "recommended_changes": rec,
    }


def write_edge_policy_diagnostics(*, reports_dir: Path, unified_cfg: Optional[Mapping[str, Any]]) -> Path:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = build_edge_policy_diagnostics(unified_cfg)
    path = reports_dir / "edge_policy_diagnostics.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def _load_signal_outcome_edge_state_by_band(
    reports_dir: Path,
) -> Dict[str, str]:
    """
    reports/signal_outcome_edge_summary.json içinden band bazlı edge_state haritası okur.
    Hata / eksik dosya durumunda boş dict döner (davranış değişmez).
    """
    path = Path(reports_dir) / "signal_outcome_edge_summary.json"
    data = _safe_read_json(path)
    if not data:
        return {}
    by_band = data.get("by_signal_quality_band")
    if not isinstance(by_band, dict):
        return {}
    out: Dict[str, str] = {}
    for k, v in by_band.items():
        try:
            band = str(k).strip().lower()
            es = str((v or {}).get("edge_state") or "").strip().lower()
            if band:
                out[band] = es or "no_data"
        except Exception:  # noqa: BLE001
            continue
    return out


def _load_edge_report(
    reports_dir: Path,
    *,
    edge_name: str,
    history_name: str,
    min_days: int,
    block_when_missing: bool,
    tuning_cfg: Optional[Mapping[str, Any]] = None,
    risk_score_missing_data_policy: Optional[Mapping[str, Any]] = None,
    edge_score_missing_data_policy: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Any], str]:
    """
    Önce edge_decision.json dener; yoksa monitoring CSV ile build_edge_decision_report.
    Döndürür: (report_dict, source_label)
    """
    edge_path = reports_dir / edge_name
    if edge_path.exists() and edge_path.stat().st_size > 0:
        data = _safe_read_json(edge_path)
        if data and "overall_status" in data:
            # Evaluator / rollout güvenliği:
            # Eğer policy'ler aktifse ama edge_json bu detayları taşımıyorsa, stale edge_json yerine derived yolu kullan.
            try:
                policy_required = False
                if isinstance(tuning_cfg, Mapping) and bool(tuning_cfg.get("enabled")):
                    policy_required = True
                if isinstance(risk_score_missing_data_policy, Mapping) and bool(risk_score_missing_data_policy.get("enabled")):
                    policy_required = True
                if isinstance(edge_score_missing_data_policy, Mapping) and bool(edge_score_missing_data_policy.get("enabled")):
                    policy_required = True

                if policy_required:
                    dd = data.get("decision_details") if isinstance(data.get("decision_details"), Mapping) else None
                    has_risk_details = False
                    has_edge_details = False
                    if isinstance(dd, Mapping):
                        has_risk_details = isinstance(dd.get("risk_score_details"), Mapping)
                        has_edge_details = isinstance(dd.get("edge_score_details"), Mapping)
                        has_rule = bool(str(dd.get("rule_fired") or "").strip())
                    else:
                        has_rule = False

                    # Policy aktifse, edge_json ancak policy'nin uygulandığına dair izleri taşıyorsa kullanılabilir.
                    # Aksi halde stale edge_json riskini önlemek için derived yolu zorla.
                    ok = bool(has_rule and (has_risk_details or has_edge_details))

                    if ok and isinstance(edge_score_missing_data_policy, Mapping) and bool(
                        edge_score_missing_data_policy.get("enabled")
                    ):
                        esd = dd.get("edge_score_details") if isinstance(dd, Mapping) else None
                        es_policy_marker = dd.get("edge_score_missing_data_policy") if isinstance(dd, Mapping) else None
                        es_enabled = bool(
                            isinstance(esd, Mapping)
                            and bool(esd.get("missing_data_policy_enabled"))
                        )
                        ok = ok and (es_enabled or es_policy_marker is not None)

                    if ok and isinstance(risk_score_missing_data_policy, Mapping) and bool(
                        risk_score_missing_data_policy.get("enabled")
                    ):
                        rsd = dd.get("risk_score_details") if isinstance(dd, Mapping) else None
                        rs_enabled = bool(
                            isinstance(rsd, Mapping)
                            and bool(rsd.get("missing_data_policy_enabled"))
                        )
                        ok = ok and rs_enabled

                    if ok and isinstance(tuning_cfg, Mapping) and bool(tuning_cfg.get("enabled")):
                        t = dd.get("tuning") if isinstance(dd, Mapping) else None
                        t_enabled = bool(isinstance(t, Mapping) and bool(t.get("enabled")))
                        ok = ok and t_enabled

                    if ok:
                        return data, "edge_json"
                else:
                    return data, "edge_json"
            except Exception:  # noqa: BLE001
                # Şüpheli edge_json -> derived
                pass

    from .edge_decision_engine import build_edge_decision_report, load_monitoring_metrics_history

    hp = reports_dir / history_name
    hist = load_monitoring_metrics_history(hp, max_rows=30)
    report = build_edge_decision_report(
        history_rows=hist,
        min_days_required=min_days,
        tuning_cfg=tuning_cfg,
        risk_score_missing_data_policy=risk_score_missing_data_policy,
        edge_score_missing_data_policy=edge_score_missing_data_policy,
    )
    if not hist and block_when_missing:
        return report, "derived_empty_history_strict"
    return report, "derived_monitoring_csv"


def _map_edge_to_decision(
    overall_status: str,
    *,
    small_cap_mult: float,
    paper_only_mult: float,
) -> Tuple[str, float, str]:
    """Edge overall_status → (status, multiplier, reason)."""
    st = str(overall_status or "").strip()
    if st == "do_not_trade":
        return STATUS_BLOCK, 0.0, "edge_do_not_trade"
    if st == "small_capital":
        return STATUS_REDUCE, float(small_cap_mult), "edge_small_capital"
    if st == "scale":
        return STATUS_ALLOW, 1.0, "edge_scale"
    if st == "paper_only":
        return STATUS_REDUCE, float(paper_only_mult), "edge_paper_only"
    return STATUS_BLOCK, 0.0, f"edge_bilinmeyen_durum:{st or 'bos'}"


def _load_equity_curve_values(state_dir: Path) -> List[float]:
    import pandas as pd

    p = Path(state_dir) / "daily_equity_curve.csv"
    if not p.exists() or p.stat().st_size == 0:
        return []
    try:
        df = pd.read_csv(p)
    except Exception:  # noqa: BLE001
        return []
    if df.empty or "equity" not in df.columns:
        return []
    s = pd.to_numeric(df["equity"], errors="coerce").dropna()
    return [float(x) for x in s.tolist()]


def _summarize_guardrails(state_dir: Path) -> Dict[str, Any]:
    import pandas as pd

    p = Path(state_dir) / "portfolio_guardrail_checks.csv"
    out: Dict[str, Any] = {
        "rows": 0,
        "allow_count": 0,
        "block_count": 0,
        "all_blocked": False,
        "path": str(p),
    }
    if not p.exists() or p.stat().st_size == 0:
        out["note"] = "guardrail_csv_yok"
        return out
    try:
        df = pd.read_csv(p)
    except Exception as exc:  # noqa: BLE001
        out["note"] = f"guardrail_csv_okunamadi:{exc}"
        return out
    if df.empty or "guardrail_decision" not in df.columns:
        out["note"] = "guardrail_bos"
        return out
    g = df["guardrail_decision"].astype(str).str.strip().str.upper()
    out["rows"] = int(len(df))
    out["allow_count"] = int((g == "ALLOW").sum())
    out["block_count"] = int((g == "BLOCK").sum())
    out["all_blocked"] = bool(out["block_count"] > 0 and out["allow_count"] == 0)
    return out


@dataclass
class UnifiedDecisionResult:
    status: str
    reason: str
    capital_multiplier: float
    allow_new_trades: bool
    allow_position_increase: bool
    notes: List[str]
    layers: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "capital_multiplier": self.capital_multiplier,
            "allow_new_trades": self.allow_new_trades,
            "allow_position_increase": self.allow_position_increase,
            "notes": list(self.notes),
            "layers": dict(self.layers),
        }


def _global_decision_payload(res: UnifiedDecisionResult) -> Dict[str, Any]:
    """Rapor ve snapshot için global_decision sözlüğü."""
    return {
        "status": res.status,
        "reason": res.reason,
        "capital_multiplier": float(res.capital_multiplier),
        "allow_new_trades": bool(res.allow_new_trades),
        "allow_position_increase": bool(res.allow_position_increase),
        "notes": list(res.notes),
    }


def _sig_row_for_ticker(sig_df: Any, ticker: str) -> Dict[str, Any]:
    """latest_signals içinden ticker için ilk satır (yoksa boş)."""
    import pandas as pd

    if sig_df is None or (hasattr(sig_df, "empty") and sig_df.empty):
        return {}
    if "ticker" not in sig_df.columns:
        return {}
    m = sig_df[sig_df["ticker"].astype(str).str.upper() == str(ticker).upper()]
    if m.empty:
        return {}
    return m.iloc[0].to_dict()


def _tier_from_context(sig_row: Mapping[str, Any], risk_row: Mapping[str, Any]) -> int:
    for src in (sig_row, risk_row):
        if not src:
            continue
        t = src.get("tier")
        if t is None or (isinstance(t, float) and t != t):  # nan
            continue
        try:
            return int(float(t))
        except (TypeError, ValueError):
            continue
    st = str((sig_row or {}).get("strategy_type") or "").lower()
    if st == "watchlist":
        return 3
    return 1


def _risk_decision_for_ticker(risk_df: Any, ticker: str) -> Optional[str]:
    import pandas as pd

    if risk_df is None or risk_df.empty or "ticker" not in risk_df.columns:
        return None
    sub = risk_df[risk_df["ticker"].astype(str).str.upper() == str(ticker).upper()]
    if sub.empty:
        return None
    return str(sub.iloc[0].get("decision", "")).strip().upper()


def _guardrail_for_ticker(guard_df: Any, ticker: str) -> str:
    import pandas as pd

    if guard_df is None or guard_df.empty or "guardrail_decision" not in guard_df.columns:
        return "ALLOW"
    if "ticker" not in guard_df.columns:
        return "ALLOW"
    sub = guard_df[guard_df["ticker"].astype(str).str.upper() == str(ticker).upper()]
    if sub.empty:
        return "ALLOW"
    return str(sub.iloc[0].get("guardrail_decision", "ALLOW")).strip().upper()


def _realism_factor_from_signal(sig_row: Mapping[str, Any]) -> Tuple[float, str, str]:
    """
    Sinyal satırındaki execution realism alanlarından (çarpan, durum etiketi, açıklama).
    Eksikse: nötr (1.0, filled).
    """
    st = str(sig_row.get("execution_status") or sig_row.get("unified_realism_execution_status") or "").strip().lower()
    fr_raw = sig_row.get("execution_fill_ratio")
    if fr_raw is None:
        fr_raw = sig_row.get("unified_realism_fill_ratio")
    try:
        fr = float(fr_raw) if fr_raw is not None else 1.0
    except (TypeError, ValueError):
        fr = 1.0
    fr = max(0.0, min(1.0, fr))
    if st == "rejected":
        return 0.0, "rejected", "execution_realism_reddedildi"
    if st == "partial":
        return fr, "partial", "execution_realism_kismi_dolum"
    if st == "filled" or st == "":
        return 1.0, "filled", "execution_realism_dolum_tamam"
    # Bilinmeyen etiket: ek ceza uygulama
    return 1.0, "filled", f"execution_realism_yoksayildi:{st}"


def _requested_capital_per_slot(
    *,
    initial_capital: float,
    max_positions: int,
    sizing_mode: str,
    fixed_notional: Optional[float],
    position_weight: Optional[float],
) -> float:
    """Execution ile uyumlu tek slot tahsis tutarı (equal_weight: equity/max_positions)."""
    from .position_sizer import compute_allocation

    return float(
        compute_allocation(
            sizing_mode,
            float(initial_capital),
            int(max_positions),
            current_open_positions=0,
            fixed_notional=fixed_notional,
            target_weight=position_weight,
        )
    )


def compute_recent_expand_performance(
    *,
    state_dir: Path,
    reports_dir: Path,
    adaptive_cfg: Mapping[str, Any],
    performance_window_signal_decision_files: int = 10,
    performance_join_on_entry_date: bool = True,
) -> Dict[str, Any]:
    """
    Expand bandına ait recent performansı hesaplar (faz 4).

    Veri eşleme yaklaşımı (minimum invaziv):
    - Expand kararları: `reports/unified_position_decisions_*.csv` ve varsa `reports/unified_position_decisions.csv`
    - Gerçekleşen return/win rate: `state_dir/signal_outcome_links.csv` (execution success'e bağlanır)
    - Eşleme anahtarı: `ticker` + `signal_date` (karar) -> `execution_log.csv` (success filtre) + `signal_outcome_links.csv` (realized_return)

    Eşleme başarısızsa -> no_data.
    """
    min_trades = int(adaptive_cfg.get("sufficient_trade_count", 10))
    match_window_days_used = max(0, int(adaptive_cfg.get("match_window_days", 3)))

    # IO yoksa/kolonlar yoksa no_data.
    try:
        import pandas as pd
    except Exception:  # pragma: no cover
        return {
            "trade_count": 0,
            "avg_return": None,
            "win_rate": None,
            "avg_final_multiplier": None,
            "state": "no_data",
            "candidate_expand_count": 0,
            "matched_trade_count": 0,
            "match_rate": 0.0,
            "match_window_days_used": match_window_days_used,
            "match_candidates_found": 0,
            "match_selected_days_diff": [],
        }

    # trade_history bağımlılığı kaldırıldı.
    # trade_df; execution_log'dan success filtrelenerek,
    # gerçekleşen return (varsa) signal_outcome_links.csv'den türetilir.
    trade_df: Optional[Any] = None

    # Execution/log bridge (minimum invaziv):
    # Eğer aynı state_dir altında execution_log mevcutsa, "FAILED_*" olan sinyalleri
    # trade_history match aramasına sokmadan elimine ederiz.
    exec_df: Optional[Any] = None
    exec_log_path = Path(state_dir) / "execution_log.csv"
    if exec_log_path.exists() and exec_log_path.stat().st_size > 0:
        try:
            exec_df = pd.read_csv(exec_log_path)
            if (
                "ticker" in exec_df.columns
                and "signal_date" in exec_df.columns
                and "actual_execution_date" in exec_df.columns
                and "execution_status" in exec_df.columns
            ):
                exec_df = exec_df.copy()
                exec_df["ticker"] = exec_df["ticker"].astype(str).str.upper()
                exec_df["signal_date"] = pd.to_datetime(exec_df["signal_date"], errors="coerce").dt.date
                exec_df["actual_execution_date"] = pd.to_datetime(exec_df["actual_execution_date"], errors="coerce").dt.date
                exec_df["execution_status"] = exec_df["execution_status"].astype(str).str.lower()
                exec_df["is_success"] = (
                    exec_df["actual_execution_date"].notna()
                    & ~exec_df["execution_status"].str.startswith("failed")
                )
            else:
                exec_df = None
        except Exception:  # noqa: BLE001
            exec_df = None

    # trade_df'yi artık trade_history.csv'den değil, execution_log başarısına göre türetiyoruz.
    # execution_log pre-execution aşamasında boş kalabildiği için, mininvaziv şekilde
    # signal_feature_snapshots üzerinden execution_success fallback'i ekliyoruz.
    exec_success_df: Optional[Any] = None
    rejected_match_reasons: Dict[str, int] = {}

    if exec_df is None or exec_df.empty or "is_success" not in exec_df.columns:
        # Fallback: feature snapshot içinden execution_success türet.
        feats_path = Path(state_dir) / "signal_feature_snapshots.csv"
        if not feats_path.exists() or feats_path.stat().st_size == 0:
            return {
                "trade_count": 0,
                "avg_return": None,
                "win_rate": None,
                "avg_final_multiplier": None,
                "state": "no_data",
                "candidate_expand_count": 0,
                "matched_trade_count": 0,
                "match_rate": 0.0,
                "match_window_days_used": match_window_days_used,
                "match_candidates_found": 0,
                "match_selected_days_diff": [],
                "match_strategy_used": "signal_feature_snapshots fallback (execution_success) + signal_outcome_links realized_return",
                "raw_candidate_matches": 0,
                "rejected_match_reasons": {"execution_log_missing_or_invalid": 1, "signal_feature_snapshots_missing": 1},
            }
        try:
            feats_df = pd.read_csv(feats_path)
            need_cols = ["ticker", "signal_date", "execution_status"]
            if any(c not in feats_df.columns for c in need_cols):
                feats_df = pd.DataFrame()
            else:
                feats_df = feats_df.copy()
                feats_df["ticker"] = feats_df["ticker"].astype(str).str.upper()
                feats_df["signal_date"] = pd.to_datetime(feats_df["signal_date"], errors="coerce").dt.date
                feats_df["execution_status"] = feats_df["execution_status"].astype(str).str.lower()
                feats_df["is_success"] = feats_df["execution_status"].notna() & (~feats_df["execution_status"].str.startswith("failed"))
                feats_df = feats_df.dropna(subset=["ticker", "signal_date"])
                exec_success_df = feats_df[feats_df["is_success"] == True].copy()  # noqa: E712
                # Matching'de entry_date olarak signal_date kullanacağız (minimum invaziv).
                exec_success_df["actual_execution_date"] = exec_success_df["signal_date"]
                rejected_match_reasons["execution_log_fallback_used"] = 1
        except Exception:  # noqa: BLE001
            exec_success_df = pd.DataFrame()

    else:
        exec_success_df = exec_df[exec_df["is_success"] == True].copy()  # noqa: E712

    if exec_success_df is None or exec_success_df.empty:
        return {
            "trade_count": 0,
            "avg_return": None,
            "win_rate": None,
            "avg_final_multiplier": None,
            "state": "no_data",
            "candidate_expand_count": 0,
            "matched_trade_count": 0,
            "match_rate": 0.0,
            "match_window_days_used": match_window_days_used,
            "match_candidates_found": 0,
            "match_selected_days_diff": [],
            "match_strategy_used": "execution_log (or fallback) execution_success -> realized_return",
            "raw_candidate_matches": 0,
            "rejected_match_reasons": rejected_match_reasons or {"no_execution_success_found": 1},
        }

    sol_path = Path(state_dir) / "signal_outcome_links.csv"
    sol_df: Optional[Any] = None
    if sol_path.exists() and sol_path.stat().st_size > 0:
        try:
            sol_df = pd.read_csv(sol_path)
            if "ticker" in sol_df.columns and "signal_date" in sol_df.columns:
                sol_df = sol_df.copy()
                sol_df["ticker"] = sol_df["ticker"].astype(str).str.upper()
                sol_df["signal_date"] = pd.to_datetime(sol_df["signal_date"], errors="coerce").dt.date
                if "realized_return" in sol_df.columns:
                    sol_df["realized_return"] = pd.to_numeric(sol_df["realized_return"], errors="coerce")
        except Exception:  # noqa: BLE001
            sol_df = None

    # trade_df: success execution kayıtları ile realized_return'i (varsa) bağla.
    trade_df = exec_success_df.copy()
    trade_df = trade_df.rename(columns={"actual_execution_date": "entry_date"})
    if sol_df is not None and "realized_return" in sol_df.columns:
        merge_cols = ["ticker", "signal_date", "realized_return"]
        if "signal_id" in sol_df.columns:
            merge_cols = ["ticker", "signal_date", "signal_id", "realized_return"]
        trade_df = trade_df.merge(
            sol_df[merge_cols],
            on=["ticker", "signal_date"],
            how="left",
        )
    else:
        trade_df["realized_return"] = None
        trade_df["signal_id"] = None

    # Matching için gerekli kolonlar
    if "ticker" not in trade_df.columns or "entry_date" not in trade_df.columns or "realized_return" not in trade_df.columns:
        return {
            "trade_count": 0,
            "avg_return": None,
            "win_rate": None,
            "avg_final_multiplier": None,
            "state": "no_data",
            "candidate_expand_count": 0,
            "matched_trade_count": 0,
            "match_rate": 0.0,
            "match_window_days_used": match_window_days_used,
            "match_candidates_found": 0,
            "match_selected_days_diff": [],
            "match_strategy_used": "execution_log success (ticker+signal_date) + signal_outcome_links realized_return",
            "raw_candidate_matches": 0,
            "rejected_match_reasons": {"derived_trade_df_missing_columns": 1},
        }

    trade_df["entry_date"] = pd.to_datetime(trade_df["entry_date"], errors="coerce").dt.date
    if trade_df.empty:
        return {
            "trade_count": 0,
            "avg_return": None,
            "win_rate": None,
            "avg_final_multiplier": None,
            "state": "no_data",
            "candidate_expand_count": 0,
            "matched_trade_count": 0,
            "match_rate": 0.0,
            "match_window_days_used": match_window_days_used,
            "match_candidates_found": 0,
            "match_selected_days_diff": [],
            "match_strategy_used": "execution_log success (ticker+signal_date) + signal_outcome_links realized_return",
            "raw_candidate_matches": 0,
            "rejected_match_reasons": {"derived_trade_df_empty_after_normalization": 1},
        }

    # Expand filtresi ve performansı direkt execution başarısına göre hesapla.
    # Bu, unified_position_decisions.csv sıralama/üstüne yazılma problemlerini engeller.
    match_strategy_used = "execution_log success (actual_execution_date) + signal_outcome_links realized_return + signal_feature_snapshots expand label"
    rejected_match_reasons: Dict[str, int] = {}

    perf_df = trade_df
    try:
        feats_path = Path(state_dir) / "signal_feature_snapshots.csv"
        if feats_path.exists() and feats_path.stat().st_size > 0 and "signal_id" in perf_df.columns:
            feats_df = pd.read_csv(feats_path)
            if "signal_id" in feats_df.columns and "signal_quality_band" in feats_df.columns:
                feats_df = feats_df.copy()
                feats_df["signal_id"] = feats_df["signal_id"].astype(str)
                feats_df["signal_quality_band"] = feats_df["signal_quality_band"].astype(str).str.lower()
                if "snapshot_timestamp_utc" in feats_df.columns:
                    feats_df["snapshot_timestamp_utc"] = pd.to_datetime(feats_df["snapshot_timestamp_utc"], errors="coerce")
                    feats_df = feats_df.sort_values("snapshot_timestamp_utc").groupby("signal_id").tail(1)
                feats_df = feats_df[feats_df["signal_quality_band"] == "expand"]
                perf_df = perf_df.merge(
                    feats_df[["signal_id", "signal_quality_band"]],
                    on=["signal_id"],
                    how="inner",
                )
    except Exception:  # noqa: BLE001
        rejected_match_reasons["expand_label_join_failed"] = rejected_match_reasons.get("expand_label_join_failed", 0) + 1

    if perf_df.empty:
        # Expand label bulunamadıysa; en azından execution success sayısını kullanarak state neutral döndür.
        perf_df = trade_df
        rejected_match_reasons["expand_label_missing_or_empty"] = rejected_match_reasons.get("expand_label_missing_or_empty", 0) + 1

    # Aşırı tekrarları kırmak için benzersiz execution başarısı say.
    if "signal_id" in perf_df.columns:
        uniq_key_cols = [c for c in ["ticker", "signal_date", "entry_date", "signal_id"] if c in perf_df.columns]
    else:
        uniq_key_cols = [c for c in ["ticker", "signal_date", "entry_date"] if c in perf_df.columns]
    perf_df_unique = perf_df.drop_duplicates(subset=uniq_key_cols)

    trade_count = int(len(perf_df_unique))
    returns_known_df = perf_df_unique.copy()
    returns_known_df["realized_return"] = pd.to_numeric(returns_known_df["realized_return"], errors="coerce")
    realized_mask = returns_known_df["realized_return"].notna()
    matched_trade_count = int(realized_mask.sum())
    match_rate = float(matched_trade_count / trade_count) if trade_count > 0 else 0.0

    avg_return = float(returns_known_df.loc[realized_mask, "realized_return"].mean()) if matched_trade_count > 0 else None
    win_rate = (
        float((returns_known_df.loc[realized_mask, "realized_return"] > 0).mean()) if matched_trade_count > 0 else None
    )
    avg_final_multiplier = None

    if trade_count <= 0:
        state = "no_data"
    else:
        if matched_trade_count <= 0 or avg_return is None or win_rate is None:
            state = "neutral"
        else:
            strong_avg = float(adaptive_cfg.get("strong_avg_return_threshold", 0.01))
            weak_avg = float(adaptive_cfg.get("weak_avg_return_threshold", -0.005))
            strong_win = float(adaptive_cfg.get("strong_win_rate_threshold", 0.55))
            weak_win = float(adaptive_cfg.get("weak_win_rate_threshold", 0.45))

            if match_rate < 0.3 or matched_trade_count < min_trades:
                state = "neutral"
            elif (avg_return >= strong_avg) and (win_rate >= strong_win):
                state = "strong"
            elif (avg_return <= weak_avg) or (win_rate <= weak_win):
                state = "weak"
            else:
                state = "neutral"

    return {
        "trade_count": trade_count,
        "avg_return": avg_return,
        "win_rate": win_rate,
        "avg_final_multiplier": avg_final_multiplier,
        "state": state,
        "candidate_expand_count": trade_count,
        "matched_trade_count": matched_trade_count,
        "match_rate": match_rate,
        "match_window_days_used": match_window_days_used,
        "match_candidates_found": trade_count,
        "match_selected_days_diff": [],
        "match_strategy_used": match_strategy_used,
        "raw_candidate_matches": trade_count,
        "rejected_match_reasons": rejected_match_reasons,
    }

    # Karar dosyalarını topla.
    candidates = []
    try:
        candidates.extend(sorted(reports_dir.glob("unified_position_decisions_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True))
    except Exception:  # noqa: BLE001
        candidates = []
    # En son dosyayı da ekle (signal_date eşlemesi başarısızsa yine no_data olur).
    latest_path = reports_dir / "unified_position_decisions.csv"
    if latest_path.exists():
        candidates.insert(0, latest_path)

    candidates = candidates[: max(1, int(performance_window_signal_decision_files))]

    expand_rows: list[Dict[str, Any]] = []
    for p in candidates:
        if not p.exists() or p.stat().st_size == 0:
            continue
        try:
            df = pd.read_csv(p)
        except Exception:  # noqa: BLE001
            continue

        if "ticker" not in df.columns or "signal_quality_band" not in df.columns:
            continue
        if "signal_date" not in df.columns:
            # Faz 4 için sinyal tarih eşlemesi gerekir; eski CSV formatları skip edilir.
            continue

        df = df.copy()
        df["ticker"] = df["ticker"].astype(str).str.upper()
        df["signal_quality_band"] = df["signal_quality_band"].astype(str).str.lower()
        df = df[df["signal_quality_band"] == "expand"]
        if df.empty:
            continue

        df["signal_date"] = pd.to_datetime(df["signal_date"], errors="coerce").dt.date
        if performance_join_on_entry_date:
            df = df.dropna(subset=["signal_date"])
        if df.empty:
            continue

        # Sadece fiilen yürütülen expand denemelerini ölçmek için final_capital > 0 filtrele.
        if "final_capital" in df.columns:
            df["final_capital"] = pd.to_numeric(df["final_capital"], errors="coerce")
            df = df[df["final_capital"].fillna(0.0) > 1e-9]
        if df.empty:
            continue

        # capital_multiplier expand için avg_final_multiplier tarafında kullanılır.
        if "capital_multiplier" in df.columns:
            df["capital_multiplier"] = pd.to_numeric(df["capital_multiplier"], errors="coerce")
        else:
            df["capital_multiplier"] = None

        if "dynamic_expand_multiplier" in df.columns:
            df["dynamic_expand_multiplier"] = pd.to_numeric(df["dynamic_expand_multiplier"], errors="coerce")

        expand_rows.extend(df.to_dict("records"))

    if not expand_rows:
        return {
            "trade_count": 0,
            "avg_return": None,
            "win_rate": None,
            "avg_final_multiplier": None,
            "state": "no_data",
            "candidate_expand_count": 0,
            "matched_trade_count": 0,
            "match_rate": 0.0,
            "match_window_days_used": match_window_days_used,
            "match_candidates_found": 0,
            "match_selected_days_diff": [],
        }

    expand_df = pd.DataFrame(expand_rows)
    if expand_df.empty or "signal_date" not in expand_df.columns:
        return {
            "trade_count": 0,
            "avg_return": None,
            "win_rate": None,
            "avg_final_multiplier": None,
            "state": "no_data",
            "candidate_expand_count": 0,
            "matched_trade_count": 0,
            "match_rate": 0.0,
            "match_window_days_used": match_window_days_used,
            "match_candidates_found": 0,
            "match_selected_days_diff": [],
        }

    expand_df["signal_date"] = pd.to_datetime(expand_df["signal_date"], errors="coerce").dt.date
    expand_df = expand_df.dropna(subset=["signal_date"])
    if expand_df.empty:
        return {
            "trade_count": 0,
            "avg_return": None,
            "win_rate": None,
            "avg_final_multiplier": None,
            "state": "no_data",
            "candidate_expand_count": 0,
            "matched_trade_count": 0,
            "match_rate": 0.0,
            "match_window_days_used": match_window_days_used,
            "match_candidates_found": 0,
            "match_selected_days_diff": [],
            "match_strategy_used": "execution_log success (actual_execution_date as entry_date) + signal_outcome_links realized_return",
            "raw_candidate_matches": 0,
            "rejected_match_reasons": {},
        }

    match_window_days = match_window_days_used

    match_strategy_used = "execution_log success (actual_execution_date as entry_date) + signal_outcome_links realized_return"
    rejected_match_reasons: Dict[str, int] = {}

    # Güvenilir veri filtresi:
    # trade_history only entry_date'i olan (yani kapanmış) işlemleri içerir.
    # Son trade entry_date'inden daha ileri signal_date'ler, bu pencere içinde match bulamayacağı için
    # gereksiz aday üretmesin diye filtreliyoruz.
    try:
        max_trade_entry_date = max(trade_df["entry_date"])
        cutoff_ts = pd.Timestamp(max_trade_entry_date) + pd.Timedelta(days=match_window_days_used)
        signal_ts = pd.to_datetime(expand_df["signal_date"], errors="coerce")
        expand_df = expand_df[signal_ts <= cutoff_ts]
    except Exception:  # noqa: BLE001
        pass

    if expand_df.empty:
        return {
            "trade_count": 0,
            "avg_return": None,
            "win_rate": None,
            "avg_final_multiplier": None,
            "state": "no_data",
            "candidate_expand_count": 0,
            "matched_trade_count": 0,
            "match_rate": 0.0,
            "match_window_days_used": match_window_days_used,
            "match_candidates_found": 0,
            "match_selected_days_diff": [],
            "match_strategy_used": match_strategy_used,
            "raw_candidate_matches": 0,
            "rejected_match_reasons": rejected_match_reasons,
        }

    candidate_expand_count = int(len(expand_df))
    match_candidates_found = 0
    success_match_count = 0
    selected_days_diffs: list[int] = []
    selected_returns: list[float] = []
    selected_multipliers: list[float] = []

    # Güvenilir eşleştirme:
    # - ticker aynı
    # - entry_date [signal_date, signal_date + 3]
    # - birden çok match -> sinyale en yakın (zaten forward pencere olduğundan minimum gün farkı)
    for _, er in expand_df.iterrows():
        tk = str(er.get("ticker") or "").upper()
        sd = er.get("signal_date")
        if not tk or sd is None:
            continue

        if isinstance(sd, str):
            sd = pd.to_datetime(sd, errors="coerce").date()
        if sd is None:
            continue

        cand = pd.DataFrame()
        ref_date = sd

        # 1) Execution bridge uygulanabiliyorsa önce onu kullan.
        #    Aynı sinyal tarihinde execution_log kaydı varsa ve tamamı failed ise bu kararı elimine et.
        if exec_df is not None and not exec_df.empty:
            ex_sub = exec_df[(exec_df["ticker"] == tk) & (exec_df["signal_date"] == sd)]
            if not ex_sub.empty:
                success_dates = sorted(set(ex_sub.loc[ex_sub["is_success"], "actual_execution_date"].tolist()))
                if not success_dates:
                    rejected_match_reasons["execution_failed_no_success_for_signal_date"] = rejected_match_reasons.get(
                        "execution_failed_no_success_for_signal_date",
                        0,
                    ) + 1
                    continue

                # Trade_history'ye başarının olduğu execution gününden forward pencereyle bak.
                ref_date = min(success_dates)
                window_end = pd.Timestamp(ref_date) + pd.Timedelta(days=match_window_days_used)
                cand = trade_df[
                    (trade_df["ticker"] == tk)
                    & (trade_df["entry_date"] >= ref_date)
                    & (trade_df["entry_date"] <= window_end.date())
                ]
            else:
                # Execution_log kaydı yoksa klasik sinyal_date pencere match'e geri dön.
                window_end = sd + pd.Timedelta(days=match_window_days_used)
                cand = trade_df[
                    (trade_df["ticker"] == tk)
                    & (trade_df["entry_date"] >= sd)
                    & (trade_df["entry_date"] <= window_end)
                ]
        else:
            # Execution bridge yoksa klasik sinyal_date pencere match'e geri dön.
            window_end = sd + pd.Timedelta(days=match_window_days_used)
            cand = trade_df[
                (trade_df["ticker"] == tk)
                & (trade_df["entry_date"] >= sd)
                & (trade_df["entry_date"] <= window_end)
            ]

        if cand.empty:
            rejected_match_reasons["no_execution_success_match_in_window"] = rejected_match_reasons.get(
                "no_execution_success_match_in_window",
                0,
            ) + 1
            continue
        match_candidates_found += int(len(cand))

        # Bu expand satırı için execution_success var (entry_date match edildi).
        success_match_count += 1

        cand = cand.copy()
        cand["d"] = pd.to_datetime(cand["entry_date"]).dt.date.apply(lambda x: (x - ref_date).days)
        # En küçük ileri farkı seç (closest)
        best = cand.sort_values("d").iloc[0]
        d_days = int(best["d"])
        selected_days_diffs.append(d_days)
        rr = best.get("realized_return")
        if rr is not None and rr == rr and pd.notna(rr):
            selected_returns.append(float(rr))

        # Expand satırından multiplier'ı al
        cm = er.get("capital_multiplier")
        try:
            if cm is not None and cm == cm:
                selected_multipliers.append(float(cm))
        except Exception:
            pass

    matched_trade_count = int(len(selected_returns))  # return bulunan başarımların sayısı
    trade_count = int(success_match_count)  # execution_success (FAILED_* hariç) sayısı
    match_rate = float(matched_trade_count / trade_count) if trade_count > 0 else 0.0

    avg_return = float(sum(selected_returns) / len(selected_returns)) if selected_returns else None
    win_rate = float(sum(1 for x in selected_returns if x > 0) / len(selected_returns)) if selected_returns else None
    avg_final_multiplier = (
        float(sum(selected_multipliers) / len(selected_multipliers)) if selected_multipliers else None
    )

    strong_avg = float(adaptive_cfg.get("strong_avg_return_threshold", 0.01))
    weak_avg = float(adaptive_cfg.get("weak_avg_return_threshold", -0.005))
    strong_win = float(adaptive_cfg.get("strong_win_rate_threshold", 0.55))
    weak_win = float(adaptive_cfg.get("weak_win_rate_threshold", 0.45))

    if trade_count <= 0:
        state = "no_data"
    else:
        # Execution var ama return bilgisi yoksa agresif güncelleme yapma.
        if matched_trade_count <= 0 or avg_return is None or win_rate is None:
            state = "neutral"
        else:
            # Yetersiz/kalitesiz eşleşme varsa yine neutral tut.
            if match_rate < 0.3 or matched_trade_count < min_trades:
                state = "neutral"
            elif (avg_return >= strong_avg) and (win_rate >= strong_win):
                state = "strong"
            elif (avg_return <= weak_avg) or (win_rate <= weak_win):
                state = "weak"
            else:
                state = "neutral"

    return {
        "trade_count": trade_count,
        "avg_return": avg_return,
        "win_rate": win_rate,
        "avg_final_multiplier": avg_final_multiplier,
        "state": state,
        "candidate_expand_count": candidate_expand_count,
        "matched_trade_count": matched_trade_count,
        "match_rate": match_rate,
        "match_window_days_used": match_window_days_used,
        "match_candidates_found": match_candidates_found,
        "match_selected_days_diff": selected_days_diffs,
        "match_strategy_used": match_strategy_used,
        "raw_candidate_matches": match_candidates_found,
        "rejected_match_reasons": rejected_match_reasons,
    }


def compute_adaptive_expand_base_multiplier(
    *,
    previous_multiplier: float,
    default_base_multiplier: float,
    performance_summary: Mapping[str, Any],
    adaptive_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Performansa göre kurallı adaptive base multiplier üretir.

    Güvenlik:
    - günlük değişim adımı: `step_up/step_down`
    - clamp: `min_multiplier/max_multiplier`
    """
    step_up = float(adaptive_cfg.get("step_up", 0.05))
    step_down = float(adaptive_cfg.get("step_down", 0.05))
    min_mult = float(adaptive_cfg.get("min_multiplier", 0.20))
    max_mult = float(adaptive_cfg.get("max_multiplier", 0.60))

    prev = float(previous_multiplier)
    default_base = float(default_base_multiplier)

    state = str(performance_summary.get("state") or "no_data").lower().strip()

    reasons: List[str] = []
    if state == "strong":
        action = "step_up"
        target = prev + step_up
        reasons.append("SIGNAL_BAND_EXPAND_ADAPTIVE_STRONG")
    elif state == "weak":
        action = "step_down"
        target = prev - step_down
        reasons.append("SIGNAL_BAND_EXPAND_ADAPTIVE_WEAK")
    elif state == "neutral":
        action = "hold"
        target = prev
        reasons.append("SIGNAL_BAND_EXPAND_ADAPTIVE_NEUTRAL")
    else:
        action = "default"
        # no_dataPolicy keep_default: default hedeflenir ama güvenli sıçrama engellenir.
        target = default_base
        reasons.append("SIGNAL_BAND_EXPAND_ADAPTIVE_NO_DATA_DEFAULT")

    # Sıçrama engeli: target, previous'tan step sınırını aşamaz.
    allowed_low = prev - step_down
    allowed_high = prev + step_up
    target = float(min(allowed_high, max(allowed_low, target)))

    # Clamp: min/max güvenli bant
    target = float(min(max_mult, max(min_mult, target)))

    return {
        "base_multiplier": target,
        "previous_multiplier": prev,
        "default_base_multiplier": default_base,
        "state": state,
        "action": action,
        "reasons": reasons,
    }


def compute_dynamic_expand_multiplier(
    *,
    base_expand_multiplier: float,
    global_status: str,
    layers: Mapping[str, Any],
    sq_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Expand bandı için dinamik çarpan (faz 3).

    V1 aktif faktörler:
    - global
    - risk_pressure
    - drawdown_pressure

    performance_pressure kod iskeleti mevcut; varsayılan kapalıdır.
    """
    try:
        from .signal_quality_band import merge_signal_quality_band_config
    except Exception:  # noqa: BLE001
        merge_signal_quality_band_config = None  # type: ignore[assignment]

    cfg = (
        merge_signal_quality_band_config(sq_cfg)
        if merge_signal_quality_band_config is not None
        else dict(sq_cfg or {})
    )

    base = float(base_expand_multiplier)
    base = max(0.0, min(1.0, base))

    enabled = bool(cfg.get("dynamic_expand_enabled", False))
    if not enabled:
        return {
            "multiplier": base,
            "factors": {
                "base": base,
                "global": 1.0,
                "risk_pressure": 1.0,
                "performance": 1.0,
                "drawdown": 1.0,
            },
            "states": {
                "global": str(global_status or ""),
                "risk_pressure": "kapali",
                "drawdown": "kapali",
                "performance": "kapali",
            },
            "reasons": [],
        }

    reasons: List[str] = ["SIGNAL_BAND_EXPAND_DYNAMIC"]

    # A) Global factor
    gs = str(global_status or "").strip().upper()
    if gs == STATUS_REDUCE:
        g = float(cfg.get("dynamic_global_reduce_factor", 0.5))
        reasons.append("SIGNAL_BAND_EXPAND_GLOBAL_REDUCE")
        global_state = "REDUCE"
    else:
        g = float(cfg.get("dynamic_global_allow_factor", 1.0))
        reasons.append("SIGNAL_BAND_EXPAND_GLOBAL_ALLOW")
        global_state = "ALLOW"
    g = max(0.0, min(1.0, g))

    # B) Risk pressure factor (throttle + risk_drawdown)
    risk_factor = 1.0
    risk_state = "normal"
    if bool(cfg.get("dynamic_risk_pressure_enabled", True)):
        th = layers.get("throttle") if isinstance(layers.get("throttle"), dict) else {}
        rd = layers.get("risk_drawdown") if isinstance(layers.get("risk_drawdown"), dict) else {}
        try:
            th_mult = float(th.get("throttle_multiplier", 1.0) or 1.0)
        except (TypeError, ValueError):
            th_mult = 1.0
        rd_dec = str(rd.get("risk_decision") or "ALLOW").strip().upper()
        try:
            thr_hi = float(cfg.get("dynamic_risk_pressure_throttle_high_threshold", 0.7))
        except (TypeError, ValueError):
            thr_hi = 0.7

        high = False
        if th_mult < thr_hi:
            high = True
        if rd_dec and rd_dec != "ALLOW":
            high = True

        if high:
            try:
                risk_factor = float(cfg.get("dynamic_risk_pressure_high_factor", 0.5))
            except (TypeError, ValueError):
                risk_factor = 0.5
            risk_factor = max(0.0, min(1.0, risk_factor))
            risk_state = "high"
            reasons.append("SIGNAL_BAND_EXPAND_RISK_PRESSURE_HIGH")
        else:
            try:
                risk_factor = float(cfg.get("dynamic_risk_pressure_normal_factor", 1.0))
            except (TypeError, ValueError):
                risk_factor = 1.0
            risk_factor = max(0.0, min(1.0, risk_factor))

    # C) Performance pressure (iskelet; varsayılan kapalı)
    perf_factor = 1.0
    perf_state = "kapali"
    if bool(cfg.get("dynamic_performance_pressure_enabled", False)):
        perf_state = "normal"
        th = layers.get("throttle") if isinstance(layers.get("throttle"), dict) else {}
        rar = th.get("recent_avg_return")
        if rar is None:
            try:
                perf_factor = float(cfg.get("dynamic_performance_pressure_no_data_factor", 1.0))
            except (TypeError, ValueError):
                perf_factor = 1.0
            perf_factor = max(0.0, min(1.0, perf_factor))
            perf_state = "no_data"
        else:
            try:
                rr = float(rar)
            except (TypeError, ValueError):
                rr = 0.0
            try:
                weak_thr = float(cfg.get("dynamic_performance_pressure_weak_threshold", 0.0))
            except (TypeError, ValueError):
                weak_thr = 0.0
            if rr < weak_thr:
                try:
                    perf_factor = float(cfg.get("dynamic_performance_pressure_weak_factor", 0.6))
                except (TypeError, ValueError):
                    perf_factor = 0.6
                perf_factor = max(0.0, min(1.0, perf_factor))
                perf_state = "weak"
                reasons.append("SIGNAL_BAND_EXPAND_PERFORMANCE_WEAK")
            else:
                try:
                    perf_factor = float(cfg.get("dynamic_performance_pressure_normal_factor", 1.0))
                except (TypeError, ValueError):
                    perf_factor = 1.0
                perf_factor = max(0.0, min(1.0, perf_factor))

    # D) Drawdown pressure factor
    dd_factor = 1.0
    dd_state = "normal"
    if bool(cfg.get("dynamic_drawdown_pressure_enabled", True)):
        th = layers.get("throttle") if isinstance(layers.get("throttle"), dict) else {}
        cur_dd = th.get("current_drawdown")
        try:
            dd_thr = float(cfg.get("dynamic_drawdown_pressure_elevated_threshold", 0.15))
        except (TypeError, ValueError):
            dd_thr = 0.15
        if cur_dd is None:
            dd_state = "no_data"
            try:
                dd_factor = float(cfg.get("dynamic_drawdown_pressure_normal_factor", 1.0))
            except (TypeError, ValueError):
                dd_factor = 1.0
            dd_factor = max(0.0, min(1.0, dd_factor))
        else:
            try:
                ddv = float(cur_dd)
            except (TypeError, ValueError):
                ddv = 0.0
            if ddv > dd_thr:
                dd_state = "elevated"
                try:
                    dd_factor = float(cfg.get("dynamic_drawdown_pressure_elevated_factor", 0.5))
                except (TypeError, ValueError):
                    dd_factor = 0.5
                dd_factor = max(0.0, min(1.0, dd_factor))
                reasons.append("SIGNAL_BAND_EXPAND_DRAWDOWN_ELEVATED")
            else:
                try:
                    dd_factor = float(cfg.get("dynamic_drawdown_pressure_normal_factor", 1.0))
                except (TypeError, ValueError):
                    dd_factor = 1.0
                dd_factor = max(0.0, min(1.0, dd_factor))

    raw = base * g * risk_factor * perf_factor * dd_factor

    try:
        lo = float(cfg.get("dynamic_min_final_expand_multiplier", 0.0))
    except (TypeError, ValueError):
        lo = 0.0
    try:
        hi = float(cfg.get("dynamic_max_final_expand_multiplier", base))
    except (TypeError, ValueError):
        hi = base
    lo = max(0.0, min(1.0, lo))
    hi = max(0.0, min(1.0, hi))
    if hi < lo:
        hi = lo

    mult = max(lo, min(hi, float(raw)))

    return {
        "multiplier": mult,
        "factors": {
            "base": base,
            "global": g,
            "risk_pressure": risk_factor,
            "performance": perf_factor,
            "drawdown": dd_factor,
        },
        "states": {
            "global": global_state,
            "risk_pressure": risk_state,
            "drawdown": dd_state,
            "performance": perf_state,
        },
        "reasons": reasons,
    }


def make_position_level_decisions(
    global_result: UnifiedDecisionResult,
    *,
    state_dir: Path,
    baseline_yaml: Optional[Mapping[str, Any]] = None,
    unified_cfg: Optional[Mapping[str, Any]] = None,
    initial_capital: float = 100_000.0,
    max_positions: int = 5,
    sizing_mode: str = "equal_weight",
    fixed_notional: Optional[float] = 10_000.0,
    candidate_approved_df: Optional[Any] = None,
    risk_df_override: Optional[Any] = None,
    # Test/diagnostik amaçlı opsiyonel override'lar (prod davranışını bozmaz).
    adaptive_previous_base_multiplier_override: Optional[float] = None,
    recent_expand_performance_override: Optional[Mapping[str, Any]] = None,
    adaptive_state_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Global karara göre pozisyon bazlı ALLOW / REDUCE / REJECT üretir.
    Guardrail ve risk CSV girdileri burada değerlendirilir; execution_simulator yalnızca tüketir.
    """
    import pandas as pd

    from .execution_simulator import get_approved_signals, load_execution_inputs

    cfg = merge_unified_decision_config(unified_cfg)
    yb = dict(baseline_yaml or {})
    # Sinyal quality-band: watch/reject yürütülemez, expand config’e bağlı.
    try:
        from .signal_quality_band import merge_signal_quality_band_config as _merge_sqb
    except Exception:  # noqa: BLE001
        _merge_sqb = None
    sq_cfg = _merge_sqb(
        yb.get("signal_quality_bands") or yb.get("signal_quality_band")
    ) if _merge_sqb else {}
    expand_execution_enabled = bool(sq_cfg.get("expand_execution_enabled", True))
    reject_expand_when_probation = bool(sq_cfg.get("reject_expand_when_probation", True))
    reject_expand_when_risk_missing = bool(sq_cfg.get("reject_expand_when_risk_missing", True))
    try:
        expand_min_pos_risk_mult = float(sq_cfg.get("expand_min_position_risk_multiplier", 0.0))
    except (TypeError, ValueError):
        expand_min_pos_risk_mult = 0.0

    adaptive_enabled = bool(sq_cfg.get("adaptive_expand_enabled", False))
    adaptive_params: Dict[str, Any] = {
        # base/adım/clamp
        "default_base_multiplier": float(sq_cfg.get("adaptive_expand_default_base_multiplier", sq_cfg.get("expand_multiplier", 0.35))),
        "min_multiplier": float(sq_cfg.get("adaptive_expand_min_multiplier", 0.20)),
        "max_multiplier": float(sq_cfg.get("adaptive_expand_max_multiplier", 0.60)),
        "step_up": float(sq_cfg.get("adaptive_expand_step_up", 0.05)),
        "step_down": float(sq_cfg.get("adaptive_expand_step_down", 0.05)),
        # performans eşikleri
        "sufficient_trade_count": int(sq_cfg.get("adaptive_expand_sufficient_trade_count", 10)),
        "strong_avg_return_threshold": float(sq_cfg.get("adaptive_expand_strong_avg_return_threshold", 0.01)),
        "weak_avg_return_threshold": float(sq_cfg.get("adaptive_expand_weak_avg_return_threshold", -0.005)),
        "strong_win_rate_threshold": float(sq_cfg.get("adaptive_expand_strong_win_rate_threshold", 0.55)),
        "weak_win_rate_threshold": float(sq_cfg.get("adaptive_expand_weak_win_rate_threshold", 0.45)),
        "no_data_policy": str(sq_cfg.get("adaptive_expand_no_data_policy", "keep_default")),
    }

    reports_dir = Path(cfg.get("reports_dir") or DEFAULT_REPORTS_DIR)
    adaptive_state_file = (
        Path(adaptive_state_path)
        if adaptive_state_path is not None
        else (reports_dir / "adaptive_expand_state.json")
    )
    adaptive_effective_base: Optional[float] = None
    adaptive_state: Optional[str] = None
    adaptive_action: Optional[str] = None
    adaptive_previous_base: Optional[float] = None
    adaptive_default_base: Optional[float] = None
    adaptive_performance_summary: Optional[Dict[str, Any]] = None
    adaptive_reasons: List[str] = []

    # Edge integration (signal_outcome_edge_summary.json) — Faz 2 (soft adjustment).
    ude_cfg = yb.get("unified_decision_engine") if isinstance(yb.get("unified_decision_engine"), dict) else {}
    edge_int_cfg = ude_cfg.get("edge_integration") if isinstance(ude_cfg.get("edge_integration"), dict) else {}
    edge_int_enabled = bool(edge_int_cfg.get("enabled", False))
    edge_negative_factor = float(edge_int_cfg.get("negative_multiplier_factor", 0.5))
    edge_strong_boost = float(edge_int_cfg.get("strong_multiplier_boost", 1.05))
    edge_enable_strong_boost = bool(edge_int_cfg.get("enable_strong_boost", False))
    edge_state_by_band: Dict[str, str] = {}
    if edge_int_enabled:
        edge_state_by_band = _load_signal_outcome_edge_state_by_band(reports_dir)

    tp_cfg = yb.get("tier2_probation") if isinstance(yb.get("tier2_probation"), dict) else {}
    prob_enabled = bool(tp_cfg.get("enable_execution", False))
    block_risk_missing = bool(cfg.get("block_when_position_risk_missing", False))
    probation_max_mult = float(cfg.get("probation_max_multiplier", 0.5))
    probation_max_mult = max(0.0, min(1.0, probation_max_mult))
    reject_prob_on_reduce = bool(cfg.get("reject_probation_when_global_reduce", False))
    global_mult = float(max(0.0, min(1.0, global_result.capital_multiplier)))

    # LIMITED MODE: deadlock kırıcı edge_score_missing_data_policy devreye girdiyse, yürütümü kısıtla.
    # Varsayılan kapalı; açılmadıkça davranış değişmez.
    limited_cfg = cfg.get("startup_limited_mode") if isinstance(cfg.get("startup_limited_mode"), Mapping) else {}
    try:
        edge_layer = (global_result.layers or {}).get("edge") if isinstance(global_result.layers, dict) else {}
        dd = (edge_layer or {}).get("decision_details") if isinstance(edge_layer, dict) else {}
        esd = (dd or {}).get("edge_score_details") if isinstance(dd, dict) else {}
        edge_fallback_applied = bool(esd.get("missing_data_fallback_applied")) if isinstance(esd, dict) else False
    except Exception:  # noqa: BLE001
        edge_fallback_applied = False

    if bool(limited_cfg.get("enabled")) and edge_fallback_applied:
        try:
            cap_cap = float(limited_cfg.get("capital_multiplier_cap", 0.3))
        except (TypeError, ValueError):
            cap_cap = 0.3
        cap_cap = max(0.0, min(1.0, cap_cap))
        global_mult = min(global_mult, cap_cap)
        try:
            mp_cap = int(limited_cfg.get("max_positions", 2))
        except (TypeError, ValueError):
            mp_cap = 2
        if mp_cap > 0:
            max_positions = min(int(max_positions), int(mp_cap))

    risk_df, sig_df, open_df, guard_df = load_execution_inputs(Path(state_dir))
    if risk_df_override is not None:
        risk_df = risk_df_override

    if candidate_approved_df is not None:
        approved = candidate_approved_df.copy()
    else:
        approved = get_approved_signals(risk_df, open_df, sig_df, guardrail_df=None)

    # Güvenlik/determinism: max_positions'e göre aday setini burada sınırla.
    # Bu, downstream (execution) ile tutarlı bir "requested_positions" ve karar listesi üretir.
    try:
        mp = int(max_positions)
    except (TypeError, ValueError):
        mp = 0
    if mp > 0 and not approved.empty:
        try:
            if "ranking_score" in approved.columns:
                approved = approved.copy()
                approved["_rk"] = pd.to_numeric(approved["ranking_score"], errors="coerce")
                approved = approved.sort_values(["_rk"], ascending=False).drop(columns=["_rk"], errors="ignore")
            approved = approved.head(mp)
        except Exception:  # noqa: BLE001
            approved = approved.head(mp)

    if approved.empty:
        summary = {
            "requested_positions": 0,
            "allowed_positions": 0,
            "reduced_positions": 0,
            "rejected_positions": 0,
            "total_requested_capital": 0.0,
            "total_final_capital": 0.0,
        }
        return [], summary

    er_cfg = yb.get("execution_realism") if isinstance(yb.get("execution_realism"), dict) else {}
    realism_enabled = bool(er_cfg.get("enabled", False))

    out: List[Dict[str, Any]] = []
    total_req = 0.0
    total_fin = 0.0
    n_allow = n_reduce = n_rej = 0

    for _, row in approved.iterrows():
        ticker = str(row.get("ticker", "")).strip()
        if not ticker:
            continue

        sig_row = _sig_row_for_ticker(sig_df, ticker)
        risk_sub = (
            risk_df[risk_df["ticker"].astype(str).str.upper() == ticker.upper()]
            if not risk_df.empty and "ticker" in risk_df.columns
            else pd.DataFrame()
        )
        risk_row = risk_sub.iloc[0].to_dict() if not risk_sub.empty else {}

        tier = _tier_from_context(sig_row, risk_row)
        strategy_type = str(sig_row.get("strategy_type") or risk_row.get("strategy_type") or "")

        reasons: List[str] = []
        flags = {
            "from_global_block": False,
            "from_guardrail_block": False,
            "from_risk_reject": False,
            "from_execution_realism_reject": False,
            "from_probation_rule": False,
            "from_tier3_rule": False,
        }

        pos_mult = 1.0
        hard_reject = False

        if global_result.status == STATUS_BLOCK:
            hard_reject = True
            pos_mult = 0.0
            flags["from_global_block"] = True
            reasons.append("global_BLOCK")

        if not hard_reject and tier >= 3:
            hard_reject = True
            pos_mult = 0.0
            flags["from_tier3_rule"] = True
            reasons.append("tier3_veya_watchlist_reddedildi")

        st_w = str(strategy_type).lower()
        if not hard_reject and st_w == "watchlist":
            hard_reject = True
            pos_mult = 0.0
            flags["from_tier3_rule"] = True
            reasons.append("watchlist_strateji")

        gd = _guardrail_for_ticker(guard_df, ticker)
        if not hard_reject and gd == "BLOCK":
            hard_reject = True
            pos_mult = 0.0
            flags["from_guardrail_block"] = True
            reasons.append("guardrail_BLOCK")

        r_dec = _risk_decision_for_ticker(risk_df, ticker)
        if not hard_reject:
            if r_dec is None:
                if block_risk_missing:
                    hard_reject = True
                    pos_mult = 0.0
                    reasons.append("risk_satir_yok_reddedildi")
                else:
                    reasons.append("risk_satir_yok_nötr")
            elif r_dec == "REJECT":
                hard_reject = True
                pos_mult = 0.0
                flags["from_risk_reject"] = True
                reasons.append("risk_REJECT")
            elif r_dec != "APPROVE":
                hard_reject = True
                pos_mult = 0.0
                reasons.append(f"risk_beklenmeyen:{r_dec}")

        bucket = str(sig_row.get("execution_bucket") or "").lower()
        is_probation = "probation" in bucket or bool(sig_row.get("probation_selected"))

        if not hard_reject and is_probation and tier == 2:
            flags["from_probation_rule"] = True
            if not prob_enabled:
                hard_reject = True
                pos_mult = 0.0
                reasons.append("probation_kapali")
            else:
                pos_mult = min(pos_mult, probation_max_mult)
                reasons.append(f"probation_tavan:{probation_max_mult}")
            if reject_prob_on_reduce and global_result.status == STATUS_REDUCE:
                hard_reject = True
                pos_mult = 0.0
                reasons.append("global_REDUCE_i_probation_reddet")

        sq_band = str(sig_row.get("signal_quality_band") or "").strip().lower()
        sq_mult = sig_row.get("signal_band_multiplier")

        # Adaptive expand: sadece `expand` bandı için base üretir.
        # Bu base, dynamic faktörlerin üstünde (öncesinde) kullanılır.
        if adaptive_enabled and adaptive_effective_base is None and sq_band == "expand":
            base_expand_default: float = 0.35
            try:
                if sq_mult is not None:
                    base_expand_default = float(sq_mult)
            except (TypeError, ValueError):
                base_expand_default = 0.35
            if base_expand_default <= 0:
                try:
                    base_expand_default = float(sq_cfg.get("expand_multiplier", 0.35))
                except (TypeError, ValueError):
                    base_expand_default = 0.35

            adaptive_default_base = float(adaptive_params.get("default_base_multiplier", base_expand_default))
            adaptive_default_base = float(min(adaptive_params.get("max_multiplier", 0.60), max(adaptive_params.get("min_multiplier", 0.20), adaptive_default_base)))

            if adaptive_previous_base_multiplier_override is not None:
                adaptive_previous_base = float(adaptive_previous_base_multiplier_override)
            else:
                # State dosyasından önceki base'i oku (fail-safe: default).
                try:
                    if adaptive_state_file.exists() and adaptive_state_file.stat().st_size > 0:
                        prev_payload = _safe_read_json(adaptive_state_file)
                        adaptive_previous_base = float(
                            prev_payload.get("base_multiplier")
                            or prev_payload.get("previous_multiplier")
                            or adaptive_default_base
                        )
                except Exception:  # noqa: BLE001
                    adaptive_previous_base = adaptive_default_base

            if adaptive_previous_base is None:
                adaptive_previous_base = adaptive_default_base

            if recent_expand_performance_override is not None:
                adaptive_performance_summary = dict(recent_expand_performance_override)
            else:
                adaptive_performance_summary = compute_recent_expand_performance(
                    state_dir=Path(state_dir),
                    reports_dir=reports_dir,
                    adaptive_cfg=adaptive_params,
                )

            # Debug alanları: early return'larda performans özetinde alan olmayabiliyor.
            # Burada güvenli default'lar koyarak JSON'da boş/None görünmesini engelliyoruz.
            if isinstance(adaptive_performance_summary, dict):
                adaptive_performance_summary.setdefault(
                    "match_strategy_used",
                    "execution_log success (actual_execution_date as entry_date) + signal_outcome_links realized_return",
                )
                adaptive_performance_summary.setdefault(
                    "raw_candidate_matches",
                    adaptive_performance_summary.get("match_candidates_found", 0) or 0,
                )
                adaptive_performance_summary.setdefault("rejected_match_reasons", {})

            adaptive_calc = compute_adaptive_expand_base_multiplier(
                previous_multiplier=float(adaptive_previous_base),
                default_base_multiplier=float(adaptive_default_base),
                performance_summary=adaptive_performance_summary,
                adaptive_cfg=adaptive_params,
            )
            adaptive_effective_base = float(adaptive_calc.get("base_multiplier") or adaptive_default_base)
            adaptive_state = adaptive_calc.get("state") or "no_data"
            adaptive_action = adaptive_calc.get("action") or "default"
            adaptive_previous_base = float(adaptive_calc.get("previous_multiplier") or adaptive_previous_base)
            adaptive_default_base = float(adaptive_calc.get("default_base_multiplier") or adaptive_default_base)
            adaptive_reasons = list(adaptive_calc.get("reasons") or [])

        if not hard_reject and is_probation and sq_band == "expand" and reject_expand_when_probation:
            hard_reject = True
            pos_mult = 0.0
            reasons.append("SIGNAL_BAND_EXPAND_REJECT_PROBATION")

        # Watch/Reject: sistem dışarıdan gelse bile kesinlikle yürütülemez.
        if not hard_reject and sq_band in ("watch", "reject"):
            hard_reject = True
            pos_mult = 0.0
            reasons.append(f"signal_quality_band_{sq_band}_non_exec")

        # Expand: config’e bağlı yürütülemez.
        if not hard_reject and sq_band == "expand" and not expand_execution_enabled:
            hard_reject = True
            pos_mult = 0.0
            reasons.append("signal_quality_band_expand_execution_kapali")

        # Expand: risk satırı eksikse (konfig ile) reddet
        if (
            not hard_reject
            and sq_band == "expand"
            and reject_expand_when_risk_missing
            and r_dec is None
        ):
            hard_reject = True
            pos_mult = 0.0
            reasons.append("SIGNAL_BAND_EXPAND_REJECT_RISK_MISSING")

        # Expand: pozisyon risk baskısı (en kötü durum: global_mult) düşükse reddet
        if (
            not hard_reject
            and sq_band == "expand"
            and expand_min_pos_risk_mult > 0
            and float(global_mult) < float(expand_min_pos_risk_mult)
        ):
            hard_reject = True
            pos_mult = 0.0
            reasons.append("SIGNAL_BAND_EXPAND_REJECT_LOW_RISK_MULTIPLIER")

        has_realism_fields = bool(sig_row.get("execution_status") or sig_row.get("execution_fill_ratio"))
        if not hard_reject and (realism_enabled or has_realism_fields):
            rf, _rst, rnote = _realism_factor_from_signal(sig_row)
            if rf <= 1e-12:
                hard_reject = True
                pos_mult = 0.0
                flags["from_execution_realism_reject"] = True
                reasons.append("execution_realism_reddedildi")
            else:
                pos_mult = min(pos_mult, rf)
                if rf < 0.999:
                    reasons.append(rnote)

        dyn_expand = None
        dyn_mult = None
        if not hard_reject and sq_band == "expand":
            base_expand = float(adaptive_effective_base) if adaptive_effective_base is not None else None
            # fallback: sinyal satırındaki band multiplier (veya config default)
            if sq_mult is not None:
                try:
                    if base_expand is None:
                        base_expand = float(sq_mult)
                except (TypeError, ValueError):
                    base_expand = None
            if base_expand is None:
                try:
                    base_expand = float(sq_cfg.get("expand_multiplier", 0.35))
                except (TypeError, ValueError):
                    base_expand = 0.35
            dyn_expand = compute_dynamic_expand_multiplier(
                base_expand_multiplier=base_expand,
                global_status=global_result.status,
                layers=global_result.layers or {},
                sq_cfg=sq_cfg,
            )
            dyn_mult = float(dyn_expand.get("multiplier") or base_expand)
            pos_mult = min(pos_mult, max(0.0, dyn_mult))
            for rc in (dyn_expand.get("reasons") or []):
                if isinstance(rc, str) and rc and rc not in reasons:
                    reasons.append(rc)
            # Adaptive base reason'larını her expand pozisyonuna ekle (izlenebilirlik).
            for rc in adaptive_reasons or []:
                if isinstance(rc, str) and rc and rc not in reasons:
                    reasons.append(rc)
            if "SIGNAL_BAND_EXPAND_ALLOW" not in reasons:
                reasons.append("SIGNAL_BAND_EXPAND_ALLOW")

        # Edge integration: band-level edge_state → multiplier/reason ayarı (soft).
        edge_state = None
        edge_mult_effect = 1.0
        if edge_int_enabled and sq_band:
            es = edge_state_by_band.get(sq_band, "no_data")
            edge_state = es
            if es == "strong":
                reasons.append("EDGE_STRONG")
                if edge_enable_strong_boost:
                    edge_mult_effect = float(max(0.0, edge_strong_boost))
                    pos_mult = min(pos_mult * edge_mult_effect, 1.0)
            elif es == "weak":
                reasons.append("EDGE_WEAK")
                edge_mult_effect = 1.0
            elif es == "negative":
                reasons.append("EDGE_NEGATIVE")
                edge_mult_effect = float(max(0.0, min(1.0, edge_negative_factor)))
                pos_mult = pos_mult * edge_mult_effect
            else:
                reasons.append("EDGE_NO_DATA")
                edge_mult_effect = 1.0

        if not hard_reject:
            # Global çarpan her pozisyona tavan
            pos_mult = min(pos_mult, global_mult)

        pw = row.get("position_weight_assumed")
        try:
            req_cap = _requested_capital_per_slot(
                initial_capital=initial_capital,
                max_positions=max_positions,
                sizing_mode=sizing_mode,
                fixed_notional=fixed_notional,
                position_weight=float(pw) if pw is not None else None,
            )
        except (TypeError, ValueError):
            req_cap = _requested_capital_per_slot(
                initial_capital=initial_capital,
                max_positions=max_positions,
                sizing_mode=sizing_mode,
                fixed_notional=fixed_notional,
                position_weight=None,
            )

        final_cap = float(req_cap) * float(pos_mult)
        total_req += float(req_cap)
        total_fin += max(0.0, final_cap)

        if hard_reject or final_cap <= 1e-9:
            st = "REJECT"
            n_rej += 1
        elif pos_mult < 0.999:
            st = "REDUCE"
            n_reduce += 1
        else:
            st = "ALLOW"
            n_allow += 1

        if r_dec is None:
            rsk_display = "MISSING" if block_risk_missing else "NEUTRAL"
        else:
            rsk_display = r_dec

        out.append(
            {
                "ticker": ticker,
                "status": st,
                "capital_multiplier": float(max(0.0, min(1.0, pos_mult))),
                "reasons": reasons,
                "source_flags": flags,
                "guardrail_status": gd,
                "risk_check_status": rsk_display,
                "execution_bucket": str(sig_row.get("execution_bucket") or ""),
                "signal_quality_band": sq_band,
                "signal_band_multiplier": float(sq_mult) if sq_mult is not None else None,
                "signal_date": sig_row.get("signal_date"),
                "adaptive_expand_base_multiplier": float(adaptive_effective_base) if adaptive_effective_base is not None else None,
                "adaptive_expand_state": adaptive_state,
                "adaptive_expand_action": adaptive_action,
                "dynamic_expand_multiplier": float(dyn_mult) if dyn_mult is not None else None,
                "dynamic_expand_factors": dyn_expand.get("factors") if isinstance(dyn_expand, dict) else None,
                "dynamic_expand_states": dyn_expand.get("states") if isinstance(dyn_expand, dict) else None,
                "requested_capital": float(req_cap),
                "final_capital": float(final_cap),
                "edge_state": edge_state,
                "edge_multiplier_effect": float(edge_mult_effect),
            }
        )

    summary = {
        "requested_positions": int(len(out)),
        "allowed_positions": int(n_allow),
        "reduced_positions": int(n_reduce),
        "rejected_positions": int(n_rej),
        "total_requested_capital": float(total_req),
        "total_final_capital": float(total_fin),
    }

    if adaptive_enabled:
        summary["adaptive_expand"] = {
            "effective_base_multiplier": adaptive_effective_base,
            "previous_multiplier": adaptive_previous_base,
            "default_base_multiplier": adaptive_default_base,
            "state": adaptive_state,
            "action": adaptive_action,
            "performance_summary": adaptive_performance_summary,
            "thresholds_used": {
                "sufficient_trade_count": adaptive_params.get("sufficient_trade_count"),
                "strong_avg_return_threshold": adaptive_params.get("strong_avg_return_threshold"),
                "weak_avg_return_threshold": adaptive_params.get("weak_avg_return_threshold"),
                "strong_win_rate_threshold": adaptive_params.get("strong_win_rate_threshold"),
                "weak_win_rate_threshold": adaptive_params.get("weak_win_rate_threshold"),
            },
        }

        # Rapor/teşhis artefaktı: günlük seçilen base'i sakla.
        if adaptive_effective_base is not None:
            try:
                adaptive_state_file.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "previous_multiplier": adaptive_previous_base,
                    "default_base_multiplier": adaptive_default_base,
                    "base_multiplier": adaptive_effective_base,
                    "performance_summary": adaptive_performance_summary,
                    # Match/debug (faz 4 — eşleştirme kanıtı)
                    "match_window_days_used": adaptive_performance_summary.get("match_window_days_used"),
                    "match_candidates_found": adaptive_performance_summary.get("match_candidates_found"),
                    "match_selected_days_diff": adaptive_performance_summary.get("match_selected_days_diff"),
                    "match_strategy_used": adaptive_performance_summary.get("match_strategy_used"),
                    "raw_candidate_matches": adaptive_performance_summary.get("raw_candidate_matches"),
                    "rejected_match_reasons": adaptive_performance_summary.get("rejected_match_reasons"),
                    "state": adaptive_state,
                    "action": adaptive_action,
                    "thresholds_used": {
                        "sufficient_trade_count": adaptive_params.get("sufficient_trade_count"),
                        "strong_avg_return_threshold": adaptive_params.get("strong_avg_return_threshold"),
                        "weak_avg_return_threshold": adaptive_params.get("weak_avg_return_threshold"),
                        "strong_win_rate_threshold": adaptive_params.get("strong_win_rate_threshold"),
                        "weak_win_rate_threshold": adaptive_params.get("weak_win_rate_threshold"),
                    },
                }
                adaptive_state_file.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )
                # History kopyası (overwrite etme): zaman serisi analiz için sakla.
                # Backward compatibility: `adaptive_expand_state.json` (latest) path'i değişmez.
                try:
                    from datetime import UTC, datetime

                    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
                    history_dir = adaptive_state_file.parent / "adaptive_expand_history"
                    history_dir.mkdir(parents=True, exist_ok=True)
                    history_path = history_dir / f"adaptive_expand_state_{ts}.json"
                    history_path.write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8",
                    )
                except Exception:  # noqa: BLE001
                    # History yazımı başarısızsa davranışı bozma.
                    pass
            except Exception:  # noqa: BLE001
                # Teşhis artefaktı yazılamazsa, karar davranışı bozulmamalı.
                pass
    return out, summary


def make_unified_position_decision(
    global_result: UnifiedDecisionResult,
    **kwargs: Any,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """make_position_level_decisions ile aynı (API takma adı)."""
    return make_position_level_decisions(global_result, **kwargs)


def filter_positions_by_unified_decision(
    position_decisions: List[Dict[str, Any]],
    approved_df: Any,
) -> Any:
    """
    ALLOW / REDUCE ve final_capital > 0 olan pozisyonları execution_simulator girdisi için döndürür.
    """
    import pandas as pd

    if not position_decisions:
        return pd.DataFrame()
    if approved_df is None or (hasattr(approved_df, "empty") and approved_df.empty):
        return pd.DataFrame()

    dec_map = {str(d["ticker"]).upper(): d for d in position_decisions}
    rows: List[Dict[str, Any]] = []
    for _, r in approved_df.iterrows():
        t = str(r.get("ticker", "")).upper()
        d = dec_map.get(t)
        if not d:
            continue
        if d.get("status") == "REJECT":
            continue
        fc = float(d.get("final_capital") or 0.0)
        if fc <= 1e-9:
            continue
        nr = dict(r)
        nr["position_final_capital"] = fc
        nr["unified_position_capital_multiplier"] = float(d.get("capital_multiplier") or 0.0)
        nr["unified_position_status"] = str(d.get("status") or "")
        rows.append(nr)
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def write_unified_position_decisions_csv(
    position_decisions: List[Dict[str, Any]],
    path: Optional[Path] = None,
) -> Path:
    """reports/unified_position_decisions.csv yazar."""
    import pandas as pd

    out_path = Path(path) if path else DEFAULT_UNIFIED_POSITION_CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "ticker",
        "status",
        "capital_multiplier",
        "requested_capital",
        "final_capital",
        "reasons",
        "execution_bucket",
        "signal_quality_band",
        "signal_band_multiplier",
        "signal_date",
        "adaptive_expand_base_multiplier",
        "adaptive_expand_state",
        "adaptive_expand_action",
        "dynamic_expand_multiplier",
        "dynamic_expand_global_factor",
        "dynamic_expand_risk_factor",
        "dynamic_expand_performance_factor",
        "dynamic_expand_drawdown_factor",
        "edge_state",
        "edge_multiplier_effect",
    ]
    rows = []
    for p in position_decisions:
        f = p.get("dynamic_expand_factors") if isinstance(p.get("dynamic_expand_factors"), dict) else {}
        rows.append(
            {
                "ticker": p.get("ticker"),
                "status": p.get("status"),
                "capital_multiplier": p.get("capital_multiplier"),
                "requested_capital": p.get("requested_capital"),
                "final_capital": p.get("final_capital"),
                "reasons": "; ".join(p.get("reasons") or []),
                "execution_bucket": p.get("execution_bucket") or "",
                "signal_quality_band": p.get("signal_quality_band") or "",
                "signal_band_multiplier": p.get("signal_band_multiplier"),
                "signal_date": p.get("signal_date"),
                "adaptive_expand_base_multiplier": p.get("adaptive_expand_base_multiplier"),
                "adaptive_expand_state": p.get("adaptive_expand_state") or "",
                "adaptive_expand_action": p.get("adaptive_expand_action") or "",
                "dynamic_expand_multiplier": p.get("dynamic_expand_multiplier"),
                "dynamic_expand_global_factor": f.get("global"),
                "dynamic_expand_risk_factor": f.get("risk_pressure"),
                "dynamic_expand_performance_factor": f.get("performance"),
                "dynamic_expand_drawdown_factor": f.get("drawdown"),
                "edge_state": p.get("edge_state") or "",
                "edge_multiplier_effect": p.get("edge_multiplier_effect"),
            }
        )
    pd.DataFrame(rows, columns=cols).to_csv(out_path, index=False)
    logger.info("Pozisyon birleşik karar CSV: %s satır=%s", out_path, len(rows))
    return out_path


def make_unified_decision(
    *,
    state_dir: Path,
    baseline_yaml: Optional[Mapping[str, Any]] = None,
    unified_cfg: Optional[Mapping[str, Any]] = None,
) -> UnifiedDecisionResult:
    """
    Tüm katmanları sırayla değerlendirir; tek nihai karar üretir.
    Belirsiz / kritik güvenlik: katman 2'de trading_control veya risk_engine halt → BLOCK.
    """
    notes: List[str] = []
    layers: Dict[str, Any] = {}

    cfg = merge_unified_decision_config(unified_cfg)
    reports_dir = Path(cfg.get("reports_dir") or DEFAULT_REPORTS_DIR)
    reports_dir.mkdir(parents=True, exist_ok=True)

    yb = dict(baseline_yaml or {})
    edge_cfg_block = bool(cfg.get("block_when_edge_missing", True))

    # --- 1) Edge ---
    tuning_cfg = None
    try:
        tuning_cfg = cfg.get("edge_policy_tuning") if isinstance(cfg.get("edge_policy_tuning"), Mapping) else None
    except Exception:  # noqa: BLE001
        tuning_cfg = None
    risk_missing_cfg = None
    try:
        risk_missing_cfg = (
            cfg.get("risk_score_missing_data_policy")
            if isinstance(cfg.get("risk_score_missing_data_policy"), Mapping)
            else None
        )
    except Exception:  # noqa: BLE001
        risk_missing_cfg = None
    edge_score_missing_cfg = None
    try:
        edge_score_missing_cfg = (
            cfg.get("edge_score_missing_data_policy")
            if isinstance(cfg.get("edge_score_missing_data_policy"), Mapping)
            else None
        )
    except Exception:  # noqa: BLE001
        edge_score_missing_cfg = None
    edge_report, edge_src = _load_edge_report(
        reports_dir,
        edge_name=str(cfg.get("edge_json_filename", "edge_decision.json")),
        history_name=str(cfg.get("monitoring_history_filename", "monitoring_key_metrics.csv")),
        min_days=int(cfg.get("min_edge_days_default", 10)),
        block_when_missing=edge_cfg_block,
        tuning_cfg=tuning_cfg,
        risk_score_missing_data_policy=risk_missing_cfg,
        edge_score_missing_data_policy=edge_score_missing_cfg,
    )
    overall = str(edge_report.get("overall_status", "") or "")

    inferred_edge_details: Dict[str, Any] = {}
    try:
        if isinstance(tuning_cfg, Mapping) and bool(tuning_cfg.get("enabled")):
            from .edge_decision_engine import derive_overall_status_with_details

            es = float(edge_report.get("edge_score") or 0.0)
            cs = float(edge_report.get("consistency_score") or 0.0)
            rs = float(edge_report.get("risk_score") or 1.0)

            days_count = None
            if isinstance(edge_report.get("metrics"), dict):
                days_count = (edge_report.get("metrics") or {}).get("days_count")
            if days_count is None:
                days_count = edge_report.get("days_count")
            try:
                days_i = int(days_count) if days_count is not None else int(cfg.get("min_edge_days_default", 10))
            except (TypeError, ValueError):
                days_i = int(cfg.get("min_edge_days_default", 10))

            inferred_edge_details = derive_overall_status_with_details(
                es,
                cs,
                rs,
                days_i,
                base_min_days_required=int(cfg.get("min_edge_days_default", 10)),
                tuning_cfg=tuning_cfg,
            )

            if overall == "do_not_trade" and bool(tuning_cfg.get("allow_softening_of_do_not_trade")):
                tuned_overall = str(inferred_edge_details.get("overall_status") or overall)
                if tuned_overall and tuned_overall != "do_not_trade":
                    overall = tuned_overall
    except Exception:  # noqa: BLE001
        inferred_edge_details = {}
    if edge_src == "derived_empty_history_strict" and edge_cfg_block:
        layers["edge"] = {
            "source": edge_src,
            "overall_status": overall,
            "action": STATUS_BLOCK,
            "multiplier": 0.0,
        }
        notes.append("edge_verisi_yok_ve_block_when_edge_missing=true")
        return UnifiedDecisionResult(
            status=STATUS_BLOCK,
            reason="edge_verisi_yok",
            capital_multiplier=0.0,
            allow_new_trades=False,
            allow_position_increase=False,
            notes=notes,
            layers=layers,
        )

    st_e, mult_e, reason_e = _map_edge_to_decision(
        overall,
        small_cap_mult=float(cfg.get("small_capital_multiplier", 0.25)),
        paper_only_mult=float(cfg.get("paper_only_multiplier", 0.5)),
    )
    layers["edge"] = {
        "source": edge_src,
        "overall_status": overall,
        "raw_report_keys": list(edge_report.keys())[:20],
        "edge_score": edge_report.get("edge_score"),
        "consistency_score": edge_report.get("consistency_score"),
        "risk_score": edge_report.get("risk_score"),
        "decision_details": edge_report.get("decision_details"),
        "mapped_status": st_e,
        "multiplier": mult_e,
        "reason": reason_e,
        "edge_details_inferred": inferred_edge_details or None,
        "edge_tuning": dict(tuning_cfg) if isinstance(tuning_cfg, Mapping) else None,
        "risk_score_missing_data_policy": dict(risk_missing_cfg) if isinstance(risk_missing_cfg, Mapping) else None,
        "edge_score_missing_data_policy": dict(edge_score_missing_cfg) if isinstance(edge_score_missing_cfg, Mapping) else None,
    }

    capital_multiplier = 1.0
    hard_block = False

    if st_e == STATUS_BLOCK:
        hard_block = True
        capital_multiplier = 0.0
        notes.append(reason_e)
    else:
        capital_multiplier *= mult_e
        if st_e == STATUS_REDUCE:
            notes.append(reason_e)

    # --- 2) Risk halt: trading_control + risk_engine + risk_drawdown ---
    from .risk_engine import compute_global_risk_halt, merge_risk_engine_config
    from .risk_drawdown_engine import RiskDrawdownConfig, risk_decision_for_state_dir
    from .trading_control import load_trading_control_state

    tc_state = load_trading_control_state()
    tc_pause = bool(tc_state.trading_paused) if tc_state is not None else False
    layers["trading_control"] = {
        "trading_paused": tc_pause,
        "pause_reason_codes": list(tc_state.pause_reason_codes) if tc_state else [],
    }
    if tc_pause:
        hard_block = True
        capital_multiplier = 0.0
        notes.append("trading_control_pause")

    re_cfg = merge_risk_engine_config(yb.get("risk_engine"))
    halt, halt_reason = compute_global_risk_halt(Path(state_dir), re_cfg)
    layers["risk_engine_halt"] = {"halt": halt, "detail": halt_reason}
    if halt:
        hard_block = True
        capital_multiplier = 0.0
        notes.append(halt_reason)

    if bool(cfg.get("include_risk_drawdown_layer", True)):
        rdd = risk_decision_for_state_dir(state_dir, RiskDrawdownConfig())
        dec = rdd.get("decision") or {}
        rd = str(dec.get("risk_decision", "ALLOW"))
        rsf = float(dec.get("risk_scale_factor", 1.0))
        layers["risk_drawdown"] = {"risk_decision": rd, "risk_scale_factor": rsf, "reasons": dec.get("risk_reasons")}
        from .risk_drawdown_engine import RISK_BLOCK, RISK_REDUCE

        if rd == RISK_BLOCK:
            hard_block = True
            capital_multiplier = 0.0
            notes.append("risk_drawdown_block")
        elif rd == RISK_REDUCE:
            capital_multiplier *= max(0.0, min(1.0, rsf))
            notes.append("risk_drawdown_reduce")

    # --- 3) Guardrails ---
    gsum = _summarize_guardrails(Path(state_dir))
    layers["guardrails"] = gsum
    if gsum.get("rows", 0) > 0 and gsum.get("all_blocked"):
        hard_block = True
        capital_multiplier = 0.0
        notes.append("tum_guardrail_adaylari_block")

    # --- 4) Throttle ---
    from .risk_throttle import compute_risk_throttle, merge_risk_throttle_config

    rt_cfg = merge_risk_throttle_config(yb.get("risk_throttle"))
    ec = _load_equity_curve_values(state_dir)
    from .risk_engine import load_trade_returns_from_state_dir

    rr = load_trade_returns_from_state_dir(Path(state_dir))
    th = compute_risk_throttle(equity_curve=ec, recent_returns=rr, config=rt_cfg)
    layers["throttle"] = dict(th)
    tm = float(th.get("throttle_multiplier", 1.0))
    if bool(rt_cfg.get("enabled")):
        capital_multiplier *= max(0.0, min(1.0, tm))
        notes.append(f"risk_throttle:{th.get('throttle_reason')}")

    # --- 5) Execution realism (isteğe bağlı) ---
    realism_mult = 1.0
    ex_sum = edge_report.get("execution_summary") if isinstance(edge_report, dict) else None
    if isinstance(ex_sum, dict) and bool(ex_sum.get("realism_enabled")):
        fr = ex_sum.get("realism_fill_rate")
        try:
            frf = float(fr) if fr is not None else 1.0
        except (TypeError, ValueError):
            frf = 1.0
        if frf < 0.75:
            realism_mult = max(0.5, frf)
            capital_multiplier *= realism_mult
            notes.append("execution_realism_dusuk_dolum_orani")
    layers["execution_realism"] = {"applied_multiplier": realism_mult, "had_snapshot": bool(ex_sum)}

    # --- Nihai durum ---
    if hard_block:
        final_status = STATUS_BLOCK
        final_reason = notes[0] if notes else "block"
        capital_multiplier = 0.0
    elif capital_multiplier < 0.999:
        final_status = STATUS_REDUCE
        final_reason = "aggregate_reduce:" + ",".join(notes[:5])
    else:
        final_status = STATUS_ALLOW
        final_reason = "aggregate_allow"

    allow_new = final_status != STATUS_BLOCK
    allow_inc = final_status != STATUS_BLOCK and capital_multiplier > 1e-9

    # Startup safety gate (opsiyonel, default kapalı): kötü performans/drawdown -> FORCE BLOCK.
    # Bu gate, deadlock kırma sonrası "kontrollü rollout" için tasarlanmıştır.
    gate = cfg.get("startup_safety_gate") if isinstance(cfg.get("startup_safety_gate"), Mapping) else {}
    if bool(gate.get("enabled")):
        try:
            from .risk_engine import load_trade_returns_from_state_dir

            lookback = int(gate.get("lookback_trades", 10))
            min_avg = float(gate.get("min_recent_avg_return", 0.0))
            max_dd = float(gate.get("max_drawdown_hard_block", 0.10))
        except Exception:  # noqa: BLE001
            lookback = 10
            min_avg = 0.0
            max_dd = 0.10

        recent = load_trade_returns_from_state_dir(Path(state_dir))
        if recent and lookback > 0:
            tail = recent[-lookback:]
            avg_ret = float(sum(tail) / len(tail)) if tail else 0.0
        else:
            avg_ret = 0.0

        # drawdown: equity curve üzerinden kaba max drawdown
        ec2 = _load_equity_curve_values(state_dir)
        if len(ec2) >= 2:
            peak = ec2[0]
            max_drawdown = 0.0
            for v in ec2:
                peak = max(peak, v)
                dd = (v - peak) / peak if peak > 1e-9 else 0.0
                max_drawdown = min(max_drawdown, dd)
            max_drawdown = abs(max_drawdown)
        else:
            max_drawdown = 0.0

        layers["startup_safety_gate"] = {
            "enabled": True,
            "lookback_trades": lookback,
            "recent_avg_return": avg_ret,
            "min_recent_avg_return": min_avg,
            "max_drawdown_observed": max_drawdown,
            "max_drawdown_hard_block": max_dd,
        }

        if (lookback > 0 and recent and avg_ret <= min_avg) or (max_drawdown >= max_dd):
            final_status = STATUS_BLOCK
            final_reason = "startup_safety_gate_block"
            capital_multiplier = 0.0
            allow_new = False
            allow_inc = False
            notes = list(dict.fromkeys(list(notes) + ["startup_safety_gate_block"]))

    return UnifiedDecisionResult(
        status=final_status,
        reason=final_reason,
        capital_multiplier=float(max(0.0, min(1.0, capital_multiplier))),
        allow_new_trades=allow_new,
        allow_position_increase=allow_inc,
        notes=notes,
        layers=layers,
    )


def write_unified_decision_artifact(
    result: UnifiedDecisionResult,
    *,
    inputs: Optional[Dict[str, Any]] = None,
    path: Optional[Path] = None,
    position_decisions: Optional[List[Dict[str, Any]]] = None,
    summary: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    reports/unified_decision.json yazar.
    position_decisions ve summary verilirse genişletilmiş şema (global + pozisyon + özet) kullanılır.
    """
    out_path = Path(path) if path else DEFAULT_UNIFIED_DECISION_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "inputs": inputs or {},
        "intermediate": result.layers,
        "final": result.to_dict(),
    }
    if position_decisions is not None:
        payload["global_decision"] = _global_decision_payload(result)
        payload["position_decisions"] = list(position_decisions)
        payload["summary"] = dict(summary or {})
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    logger.info("Birleşik karar yazıldı: %s status=%s", out_path, result.status)
    return out_path


__all__ = [
    "merge_unified_decision_config",
    "make_unified_decision",
    "make_position_level_decisions",
    "make_unified_position_decision",
    "filter_positions_by_unified_decision",
    "compute_recent_expand_performance",
    "compute_adaptive_expand_base_multiplier",
    "write_unified_decision_artifact",
    "write_unified_position_decisions_csv",
    "UnifiedDecisionResult",
    "DEFAULT_UNIFIED_DECISION_PATH",
    "DEFAULT_UNIFIED_POSITION_CSV",
]
