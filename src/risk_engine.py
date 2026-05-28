# -*- coding: utf-8 -*-
"""
Çeşitlendirme odaklı portföy seçimi: sektör, korelasyon vekil (rs/trend), tier_reason tekrarı.
"""

from __future__ import annotations

import logging
import math
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "ReturnsDrawdownEngine",
    "build_risk_engine_from_returns",
    "merge_risk_engine_config",
    "violates_risk_rules",
    "select_diversified_portfolio",
    "write_latest_risk_checks",
    "load_trade_returns_from_state_dir",
    "compute_global_risk_halt",
    "main",
]

from .signal_quality_band import merge_signal_quality_band_config, row_executable_for_risk

logger = logging.getLogger(__name__)


def merge_risk_engine_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """baseline / params risk_engine birleştirmesi."""
    out: Dict[str, Any] = {
        "enabled": False,
        "max_per_sector": 2,
        "max_similar_rs_gap": 0.1,
        "max_similar_trend_gap": 0.1,
        "max_same_reason": 2,
        "use_post_risk_weight_cap": False,
        "post_risk_max_weight_per_position": 0.35,
        "post_risk_cap_mode": "hard_cap",
        "max_drawdown": 0.10,
        "lookback_trades": 20,
        "min_avg_return": 0.0,
    }
    if isinstance(user, Mapping):
        out.update(dict(user))
    return out


def _safe_float(x: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if x is None:
            return default
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except (TypeError, ValueError):
        return default


def _sector_key(signal: Mapping[str, Any]) -> str:
    sec = signal.get("sector")
    if sec is None:
        sec = signal.get("Sector")
    if sec is not None and str(sec).strip():
        return str(sec).strip().lower()
    tk = str(signal.get("ticker", "") or "")
    return f"ticker:{tk}" if tk else "unknown"


def violates_risk_rules(
    signal: Mapping[str, Any],
    selected: Sequence[Mapping[str, Any]],
    risk_config: Mapping[str, Any],
) -> Tuple[bool, Optional[str]]:
    """
    True dönerse sinyal seçilmemeli; ikinci değer ret nedeni (sector | correlation | pattern).
    """
    max_sec = int(risk_config.get("max_per_sector", 2))
    rs_gap = float(risk_config.get("max_similar_rs_gap", 0.1))
    tr_gap = float(risk_config.get("max_similar_trend_gap", 0.1))
    max_reason = int(risk_config.get("max_same_reason", 2))

    sk = _sector_key(signal)
    same_sec = sum(1 for o in selected if _sector_key(o) == sk)
    if same_sec >= max_sec:
        return True, "sector"

    rs_s = _safe_float(signal.get("rs_score"), 0.5)
    tr_s = _safe_float(signal.get("trend_strength"), 0.5)
    if rs_s is None:
        rs_s = 0.5
    if tr_s is None:
        tr_s = 0.5

    for o in selected:
        rs_o = _safe_float(o.get("rs_score"), 0.5)
        tr_o = _safe_float(o.get("trend_strength"), 0.5)
        if rs_o is None:
            rs_o = 0.5
        if tr_o is None:
            tr_o = 0.5
        if abs(rs_s - rs_o) < rs_gap and abs(tr_s - tr_o) < tr_gap:
            return True, "correlation"

    nr = str(signal.get("tier_reason") or "")
    same_r = sum(1 for o in selected if str(o.get("tier_reason") or "") == nr)
    if same_r >= max_reason:
        return True, "pattern"

    return False, None


def select_diversified_portfolio(
    *,
    signals: List[Dict[str, Any]],
    max_positions: int,
    risk_config: Mapping[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    ranking_score azalan greedy seçim; kural ihlalinde sayaç artar.
    """
    rc = merge_risk_engine_config(risk_config)
    stats = {"sector": 0, "correlation": 0, "pattern": 0}

    def _rk(s: Mapping[str, Any]) -> float:
        v = _safe_float(s.get("ranking_score"), 0.0)
        return float(v) if v is not None else 0.0

    sorted_signals = sorted(signals, key=_rk, reverse=True)
    selected: List[Dict[str, Any]] = []
    for sig in sorted_signals:
        if len(selected) >= max(0, int(max_positions)):
            break
        bad, reason = violates_risk_rules(sig, selected, rc)
        if bad and reason:
            stats[reason] = stats.get(reason, 0) + 1
            continue
        selected.append(dict(sig))

    return selected, {
        "enabled": True,
        "selected_count": len(selected),
        "rejections": dict(stats),
    }


class ReturnsDrawdownEngine:
    """
    Kapanmış işlemlerin getiri serisi üzerinden drawdown ve durdurma kararı.
    paper_trading_pipeline ile uyumlu (max_drawdown, lookback_trades, min_avg_return).
    """

    def __init__(self, returns: Sequence[float], cfg: Optional[Mapping[str, Any]] = None) -> None:
        self.trade_returns = [float(x) for x in returns]
        self._cfg = merge_risk_engine_config(cfg)

    def compute_drawdown(self) -> float:
        """Güncel equity'nin tepeye göre drawdown oranı (0..1 aralığında, pozitif = düşüş)."""
        if not self.trade_returns:
            return 0.0
        eq = 1.0
        peak = 1.0
        for r in self.trade_returns:
            eq *= 1.0 + float(r)
            if eq > peak:
                peak = eq
        if peak <= 0:
            return 0.0
        return max(0.0, (peak - eq) / peak)

    def should_stop_trading(self) -> bool:
        cfg = self._cfg
        if not bool(cfg.get("enabled")):
            return False
        max_dd = float(cfg.get("max_drawdown", 0.10))
        if self.compute_drawdown() >= max_dd:
            return True
        lb = max(0, int(cfg.get("lookback_trades", 20)))
        min_avg = float(cfg.get("min_avg_return", 0.0))
        if lb == 0:
            return False
        tail = self.trade_returns[-lb:] if len(self.trade_returns) >= lb else self.trade_returns
        if not tail:
            return False
        avg = sum(tail) / len(tail)
        return avg < min_avg


def build_risk_engine_from_returns(
    returns: Sequence[float],
    cfg: Optional[Mapping[str, Any]] = None,
) -> ReturnsDrawdownEngine:
    return ReturnsDrawdownEngine(returns, cfg)


def write_latest_risk_checks(
    state_dir: Path,
    *,
    max_positions: int,
    risk_cfg: Mapping[str, Any],
    trade_returns: Sequence[float],
    signal_quality_band_cfg: Optional[Mapping[str, Any]] = None,
    audit_output_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """
    latest_signals + open_positions + trade geçmişi ile risk satırları üretir.
    Dönüş: (satırlar, global_halt).

    signal_quality_band_cfg: latest_signals.csv içinde signal_quality_band kolonu varsa
    watch/reject ve expand_observe_only expand için onaylanmaz.
    """
    import pandas as pd

    sqb_merged = merge_signal_quality_band_config(signal_quality_band_cfg)
    expand_obs = bool(sqb_merged.get("expand_observe_only", True))

    state_dir = Path(state_dir)
    sig_path = state_dir / "latest_signals.csv"
    open_path = state_dir / "open_positions.csv"

    def _read_csv(p: Path) -> Any:
        if not p.exists() or p.stat().st_size == 0:
            return pd.DataFrame()
        try:
            return pd.read_csv(p)
        except Exception:  # noqa: BLE001
            return pd.DataFrame()

    sig_df = _read_csv(sig_path)
    open_df = _read_csv(open_path)
    generated_at_utc = datetime.now(timezone.utc).isoformat()
    source_latest_signals_mtime_utc = (
        datetime.fromtimestamp(sig_path.stat().st_mtime, tz=timezone.utc).isoformat()
        if sig_path.exists()
        else None
    )
    source_latest_signals_path = str(sig_path.resolve())

    merged_cfg = merge_risk_engine_config(risk_cfg)
    engine = build_risk_engine_from_returns(trade_returns, merged_cfg)
    halt = bool(merged_cfg.get("enabled")) and engine.should_stop_trading()

    open_n = 0
    if not open_df.empty and "ticker" in open_df.columns:
        open_n = len(open_df)

    slots = max(0, int(max_positions) - open_n)
    rows_out: List[Dict[str, Any]] = []

    def _lineage_fields(signal_date_value: Any) -> Dict[str, Any]:
        return {
            "signal_date": signal_date_value,
            "risk_generated_at_utc": generated_at_utc,
            "source_latest_signals_mtime_utc": source_latest_signals_mtime_utc,
            "source_latest_signals_path": source_latest_signals_path,
        }

    if sig_df.empty or "ticker" not in sig_df.columns:
        _write_cutoff_boundary_audit(
            rows=[],
            audit_output_path=audit_output_path,
            note="latest_signals empty_or_missing_ticker",
        )
        return rows_out, halt

    def _is_tier1(row: Mapping[str, Any]) -> bool:
        tier = row.get("tier")
        if tier is None or pd.isna(tier):
            return True
        if isinstance(tier, str) and not str(tier).strip():
            return True
        try:
            return int(float(tier)) == 1
        except (TypeError, ValueError):
            return True

    candidates: List[Dict[str, Any]] = []
    for _, row in sig_df.iterrows():
        d = dict(row)
        d["_tier1"] = _is_tier1(d)
        candidates.append(d)

    def _score(d: Mapping[str, Any]) -> float:
        v = _safe_float(d.get("ranking_score"), 0.0)
        return float(v) if v is not None else 0.0

    def _tie(v: Any, default: float = 0.0) -> float:
        x = _safe_float(v, default)
        return float(x) if x is not None else float(default)

    def _candidate_sort_key(d: Mapping[str, Any]) -> Tuple[float, float, float, float, str, int]:
        # Deterministik tie-break:
        # ranking_score > breakout_strength > volume_ratio > trend_strength > strategy_name > _source_idx
        return (
            _score(d),
            _tie(d.get("breakout_strength"), 0.0),
            _tie(d.get("volume_ratio"), 0.0),
            _tie(d.get("trend_strength"), 0.0),
            str(d.get("strategy_name", "") or ""),
            -int(d.get("_source_idx", 0)),
        )

    for i, c in enumerate(candidates):
        c["_source_idx"] = i

    # Same-day same-ticker dedupe:
    # kapasite/selection kararına girmeden önce her ticker için tek temsilci bırak.
    by_ticker: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates:
        tk = str(c.get("ticker", "")).strip()
        if not tk:
            continue
        by_ticker.setdefault(tk, []).append(c)

    deduped_candidates: List[Dict[str, Any]] = []
    dropped_due_to_dedupe: List[Dict[str, Any]] = []
    for tk, bucket in by_ticker.items():
        ranked = sorted(bucket, key=_candidate_sort_key, reverse=True)
        keep = dict(ranked[0])
        keep["dedupe_status"] = "selected_as_ticker_representative"
        keep["dedupe_group_size"] = int(len(ranked))
        deduped_candidates.append(keep)
        for loser in ranked[1:]:
            dropped = dict(loser)
            dropped["dedupe_status"] = "deduped_by_ticker"
            dropped["dedupe_group_size"] = int(len(ranked))
            dropped_due_to_dedupe.append(dropped)

    candidates = sorted(deduped_candidates, key=_candidate_sort_key, reverse=True)

    approved_left = slots if not halt else 0
    w_assume = 1.0 / max(1, int(max_positions))

    # Dedupe ile elenenleri audit amaçlı çıktıya yaz (slot yarışına girmezler).
    for d in dropped_due_to_dedupe:
        tk = str(d.get("ticker", "")).strip()
        if not tk:
            continue
        rs = _safe_float(d.get("ranking_score"), 0.0) or 0.0
        strat = d.get("strategy_name")
        if strat is None or pd.isna(strat):
            strat = d.get("meta_strategy_name", "default")
        if strat is None or pd.isna(strat) or not str(strat).strip():
            strat = "default"
        rows_out.append(
            {
                "ticker": tk,
                "decision": "REJECT",
                "reason": "DEDUPED_BY_TICKER",
                "ranking_score": rs,
                "position_weight_assumed": w_assume,
                "strategy_name": strat,
                **_lineage_fields(d.get("signal_date")),
                "dedupe_status": "deduped_by_ticker",
                "dedupe_group_size": int(d.get("dedupe_group_size", 1)),
                "dedupe_representative_ticker": tk,
            }
        )

    for d in candidates:
        tk = str(d.get("ticker", "")).strip()
        if not tk:
            continue
        rs = _safe_float(d.get("ranking_score"), 0.0) or 0.0
        strat = d.get("strategy_name")
        if strat is None or pd.isna(strat):
            strat = d.get("meta_strategy_name", "default")
        if strat is None or pd.isna(strat) or not str(strat).strip():
            strat = "default"

        if halt:
            rows_out.append(
                {
                    "ticker": tk,
                    "decision": "REJECT",
                    "reason": "RISK_ENGINE_HALT",
                    "ranking_score": rs,
                    "position_weight_assumed": w_assume,
                    "strategy_name": strat,
                    **_lineage_fields(d.get("signal_date")),
                    "dedupe_status": d.get("dedupe_status", "unique_ticker_candidate"),
                    "dedupe_group_size": int(d.get("dedupe_group_size", 1)),
                    "dedupe_representative_ticker": tk,
                }
            )
            continue
        if not d.get("_tier1", True):
            rows_out.append(
                {
                    "ticker": tk,
                    "decision": "REJECT",
                    "reason": "NOT_TIER_1",
                    "ranking_score": rs,
                    "position_weight_assumed": w_assume,
                    "strategy_name": strat,
                    **_lineage_fields(d.get("signal_date")),
                    "dedupe_status": d.get("dedupe_status", "unique_ticker_candidate"),
                    "dedupe_group_size": int(d.get("dedupe_group_size", 1)),
                    "dedupe_representative_ticker": tk,
                }
            )
            continue
        ok_band, band_reason = row_executable_for_risk(d, expand_observe_only=expand_obs)
        if not ok_band:
            rows_out.append(
                {
                    "ticker": tk,
                    "decision": "REJECT",
                    "reason": band_reason or "SIGNAL_QUALITY_BAND",
                    "ranking_score": rs,
                    "position_weight_assumed": w_assume,
                    "strategy_name": strat,
                    **_lineage_fields(d.get("signal_date")),
                    "dedupe_status": d.get("dedupe_status", "unique_ticker_candidate"),
                    "dedupe_group_size": int(d.get("dedupe_group_size", 1)),
                    "dedupe_representative_ticker": tk,
                }
            )
            continue
        if approved_left > 0:
            rows_out.append(
                {
                    "ticker": tk,
                    "decision": "APPROVE",
                    "reason": "NONE",
                    "ranking_score": rs,
                    "position_weight_assumed": w_assume,
                    "strategy_name": strat,
                    **_lineage_fields(d.get("signal_date")),
                    "dedupe_status": d.get("dedupe_status", "unique_ticker_candidate"),
                    "dedupe_group_size": int(d.get("dedupe_group_size", 1)),
                    "dedupe_representative_ticker": tk,
                }
            )
            approved_left -= 1
        else:
            rows_out.append(
                {
                    "ticker": tk,
                    "decision": "REJECT",
                    "reason": "MAX_POSITIONS_REACHED",
                    "ranking_score": rs,
                    "position_weight_assumed": w_assume,
                    "strategy_name": strat,
                    **_lineage_fields(d.get("signal_date")),
                    "dedupe_status": d.get("dedupe_status", "unique_ticker_candidate"),
                    "dedupe_group_size": int(d.get("dedupe_group_size", 1)),
                    "dedupe_representative_ticker": tk,
                }
            )

    _apply_cutoff_boundary_guard(rows_out)
    _write_cutoff_boundary_audit(rows=rows_out, audit_output_path=audit_output_path)
    return rows_out, halt


def _normalize_signal_date_key(value: Any) -> str:
    if value is None:
        return "__single_batch__"
    txt = str(value).strip()
    if not txt:
        return "__single_batch__"
    return txt


def _apply_cutoff_boundary_guard(rows: List[Dict[str, Any]]) -> None:
    """
    Audit-only cutoff kontrolü.
    APPROVE/REJECT kararlarına dokunmaz; satırlara audit alanı ekler.
    """
    if not rows:
        return
    by_date: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        key = _normalize_signal_date_key(r.get("signal_date"))
        by_date.setdefault(key, []).append(r)

    per_date: Dict[str, Dict[str, Any]] = {}
    for dkey, bucket in by_date.items():
        app_scores: List[float] = []
        cap_scores: List[float] = []
        violation_tickers: List[str] = []
        violation_strategies: List[str] = []
        for r in bucket:
            score = _safe_float(r.get("ranking_score"), None)
            if score is None:
                continue
            if str(r.get("decision", "")).upper() == "APPROVE":
                app_scores.append(float(score))
            if str(r.get("reason", "")).upper() == "MAX_POSITIONS_REACHED":
                cap_scores.append(float(score))

        if not app_scores:
            per_date[dkey] = {
                "status": "not_applicable_no_approved",
                "gap": None,
                "note": "approved set yok",
                "violation_count": 0,
            }
            continue
        if not cap_scores:
            per_date[dkey] = {
                "status": "no_capacity_reject",
                "gap": None,
                "note": "capacity reject yok",
                "violation_count": 0,
            }
            continue

        approved_min = float(min(app_scores))
        cap_max = float(max(cap_scores))
        gap = float(cap_max - approved_min)
        violation_count = 0
        for r in bucket:
            score = _safe_float(r.get("ranking_score"), None)
            if score is None:
                continue
            if str(r.get("reason", "")).upper() == "MAX_POSITIONS_REACHED" and float(score) > approved_min:
                violation_count += 1
                tk = str(r.get("ticker", "")).strip()
                st = str(r.get("strategy_name", "")).strip()
                if tk:
                    violation_tickers.append(tk)
                if st:
                    violation_strategies.append(st)

        status = "violation" if violation_count > 0 else "no_violation"
        note = (
            f"approved_min={approved_min:.6f}, capacity_rejected_max={cap_max:.6f}, violation_count={violation_count}"
        )
        if dkey == "__single_batch__":
            note += "; signal_date yok, single_batch olarak değerlendirildi"
        per_date[dkey] = {
            "status": status,
            "gap": gap,
            "note": note,
            "violation_count": int(violation_count),
            "violation_tickers": sorted(set(violation_tickers)),
            "violation_strategy_names": sorted(set(violation_strategies)),
            "approved_min_ranking_score": approved_min,
            "capacity_rejected_max_ranking_score": cap_max,
        }

    for r in rows:
        dkey = _normalize_signal_date_key(r.get("signal_date"))
        meta = per_date.get(dkey, {})
        r["cutoff_boundary_status"] = meta.get("status", "insufficient_data")
        r["cutoff_boundary_gap"] = meta.get("gap")
        r["cutoff_boundary_note"] = meta.get("note", "cutoff guard not computed")


def _write_cutoff_boundary_audit(
    rows: List[Dict[str, Any]],
    audit_output_path: Optional[Path],
    note: Optional[str] = None,
) -> None:
    if audit_output_path is None:
        return
    path = Path(audit_output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    by_date: Dict[str, Dict[str, Any]] = {}
    top_examples: List[Dict[str, Any]] = []
    for r in rows:
        dkey = _normalize_signal_date_key(r.get("signal_date"))
        g = by_date.setdefault(
            dkey,
            {
                "cutoff_boundary_status": r.get("cutoff_boundary_status"),
                "approved_min_ranking_score": None,
                "capacity_rejected_max_ranking_score": None,
                "violation_count": 0,
                "violation_gap_max": None,
                "violation_tickers": set(),
                "violation_strategy_names": set(),
                "notes": set(),
            },
        )
        g["cutoff_boundary_status"] = r.get("cutoff_boundary_status", g["cutoff_boundary_status"])
        rnote = str(r.get("cutoff_boundary_note", "")).strip()
        if rnote:
            g["notes"].add(rnote)
        score = _safe_float(r.get("ranking_score"), None)
        if score is not None:
            if str(r.get("decision", "")).upper() == "APPROVE":
                cur = g["approved_min_ranking_score"]
                g["approved_min_ranking_score"] = float(score) if cur is None else min(float(cur), float(score))
            if str(r.get("reason", "")).upper() == "MAX_POSITIONS_REACHED":
                cur = g["capacity_rejected_max_ranking_score"]
                g["capacity_rejected_max_ranking_score"] = float(score) if cur is None else max(float(cur), float(score))
        if str(r.get("cutoff_boundary_status", "")).lower() == "violation":
            if str(r.get("reason", "")).upper() == "MAX_POSITIONS_REACHED":
                g["violation_count"] += 1
                tk = str(r.get("ticker", "")).strip()
                st = str(r.get("strategy_name", "")).strip()
                if tk:
                    g["violation_tickers"].add(tk)
                if st:
                    g["violation_strategy_names"].add(st)
                gap = _safe_float(r.get("cutoff_boundary_gap"), None)
                if gap is not None:
                    cur_gap = g["violation_gap_max"]
                    g["violation_gap_max"] = float(gap) if cur_gap is None else max(float(cur_gap), float(gap))
                top_examples.append(
                    {
                        "signal_date": dkey,
                        "ticker": tk,
                        "strategy_name": st,
                        "ranking_score": _safe_float(r.get("ranking_score"), None),
                        "reason": r.get("reason"),
                        "cutoff_boundary_gap": _safe_float(r.get("cutoff_boundary_gap"), None),
                    }
                )

    per_date_summary: Dict[str, Any] = {}
    dates_with_violation = 0
    total_violation_count = 0
    for dkey, meta in by_date.items():
        if int(meta.get("violation_count", 0)) > 0:
            dates_with_violation += 1
            total_violation_count += int(meta.get("violation_count", 0))
        per_date_summary[dkey] = {
            "cutoff_boundary_status": meta.get("cutoff_boundary_status"),
            "approved_min_ranking_score": meta.get("approved_min_ranking_score"),
            "capacity_rejected_max_ranking_score": meta.get("capacity_rejected_max_ranking_score"),
            "violation_count": int(meta.get("violation_count", 0)),
            "violation_gap_max": meta.get("violation_gap_max"),
            "violation_tickers": sorted(meta.get("violation_tickers", set())),
            "violation_strategy_names": sorted(meta.get("violation_strategy_names", set())),
            "notes": sorted(meta.get("notes", set())),
        }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_signal_dates_checked": int(len(per_date_summary)),
        "dates_with_violation": int(dates_with_violation),
        "total_violation_count": int(total_violation_count),
        "per_date_summary": per_date_summary,
        "top_violation_examples": sorted(
            top_examples,
            key=lambda x: (_safe_float(x.get("cutoff_boundary_gap"), 0.0) or 0.0),
            reverse=True,
        )[:20],
    }
    if note:
        payload["note"] = note
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_trade_returns_from_state_dir(state_dir: Path) -> List[float]:
    """trade_history.csv üzerinden risk_engine halt hesabı için getiri listesi."""
    import pandas as pd

    hist_path = Path(state_dir) / "trade_history.csv"
    if not hist_path.exists() or hist_path.stat().st_size == 0:
        return []
    try:
        h = pd.read_csv(hist_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("trade_history okunamadı: %s", exc)
        return []
    col = None
    for c in ("return_pct", "realized_return"):
        if c in h.columns:
            col = c
            break
    if not col:
        return []
    return pd.to_numeric(h[col], errors="coerce").dropna().astype(float).tolist()


def compute_global_risk_halt(
    state_dir: Path,
    risk_cfg: Optional[Mapping[str, Any]] = None,
    trade_returns: Optional[Sequence[float]] = None,
) -> Tuple[bool, str]:
    """
    ReturnsDrawdownEngine tabanlı global durdurma (write_latest_risk_checks ile aynı mantık).
    Döndürür: (halt_aktif, açıklama).
    """
    merged = merge_risk_engine_config(risk_cfg)
    rets: List[float]
    if trade_returns is not None:
        rets = [float(x) for x in trade_returns]
    else:
        rets = load_trade_returns_from_state_dir(state_dir)
    eng = build_risk_engine_from_returns(rets, merged)
    halt = bool(merged.get("enabled")) and eng.should_stop_trading()
    if not halt:
        return False, "risk_engine_halt_kapali_veya_esik_asilmadi"
    return True, "RISK_ENGINE_HALT_drawdown_veya_ortalama_getiri"


def main() -> None:
    """CLI: --state-dir altında latest_risk_checks.csv ve risk_engine_report.md üretir."""
    import argparse
    import yaml

    import pandas as pd

    from config.paths import BASELINE_CONFIG

    parser = argparse.ArgumentParser(prog="risk_engine")
    parser.add_argument("--state-dir", type=str, required=True)
    args = parser.parse_args()
    state_dir = Path(args.state_dir)

    try:
        with open(BASELINE_CONFIG, encoding="utf-8") as f:
            yb = yaml.safe_load(f) or {}
    except OSError:
        yb = {}
    pos = yb.get("position") or {}
    max_pos = int(pos.get("max_positions", 5))
    re_cfg = merge_risk_engine_config(yb.get("risk_engine"))

    returns = load_trade_returns_from_state_dir(state_dir)

    _sqb = merge_signal_quality_band_config(yb.get("signal_quality_bands") or yb.get("signal_quality_band"))

    rows, halt = write_latest_risk_checks(
        state_dir,
        max_positions=max_pos,
        risk_cfg=re_cfg,
        trade_returns=returns,
        signal_quality_band_cfg=_sqb,
        audit_output_path=Path("reports") / "risk_cutoff_boundary_audit.json",
    )

    state_dir.mkdir(parents=True, exist_ok=True)
    cols = [
        "ticker",
        "decision",
        "reason",
        "ranking_score",
        "position_weight_assumed",
        "strategy_name",
        "dedupe_status",
        "dedupe_group_size",
        "dedupe_representative_ticker",
        "signal_date",
        "risk_generated_at_utc",
        "source_latest_signals_mtime_utc",
        "source_latest_signals_path",
        "cutoff_boundary_status",
        "cutoff_boundary_gap",
        "cutoff_boundary_note",
    ]
    out_df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    out_df.to_csv(state_dir / "latest_risk_checks.csv", index=False)

    report_path = state_dir / "reports" / "risk_engine_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    eng = build_risk_engine_from_returns(returns, re_cfg)
    lines = [
        "# Risk engine",
        "",
        f"- **state_dir:** `{state_dir}`",
        f"- **max_positions:** {max_pos}",
        f"- **risk_engine.enabled:** {bool(re_cfg.get('enabled'))}",
        f"- **global_halt:** {halt}",
        f"- **trade_returns_used:** {len(returns)}",
        f"- **compute_drawdown:** {eng.compute_drawdown():.6f}",
        f"- **approved_rows:** {sum(1 for r in rows if r.get('decision') == 'APPROVE')}",
        f"- **rejected_rows:** {sum(1 for r in rows if r.get('decision') == 'REJECT')}",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("risk_engine: %d satır yazıldı (halt=%s).", len(rows), halt)


if __name__ == "__main__":
    main()
