# -*- coding: utf-8 -*-
"""
Yürütme gerçekçiliği: slipaj, spread, likidite ve kısmi fill simülasyonu.
Sinyal üretimi veya seçim mantığını değiştirmez; tahsis sonrası ayrı alanlar üretir.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .monitoring_snapshot import DEFAULT_REPORTS_DIR, _safe_float

logger = logging.getLogger(__name__)

DEFAULT_EXECUTION_REALISM: Dict[str, Any] = {
    "enabled": False,
    "mode": "simple",
    "slippage_model": "tiered_bps",
    "base_slippage_bps": 10.0,
    "spread_bps": 5.0,
    "liquidity_cap_enabled": True,
    "max_fill_ratio": 1.0,
    "min_fill_ratio": 0.35,
    "liquidity_reference_field": "volume_ratio",
    "partial_fill_enabled": True,
    "reject_if_fill_ratio_below": 0.20,
    "apply_to_probation": True,
}

REALISM_OUTPUT_FIELDS: Tuple[str, ...] = (
    "execution_requested_capital",
    "execution_fill_ratio",
    "execution_filled_capital",
    "execution_slippage_bps",
    "execution_spread_bps",
    "execution_total_cost_bps",
    "execution_price_impact",
    "execution_status",
    "execution_notes",
)

EXECUTION_REALISM_LOG_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "signal_date",
    "requested_count",
    "filled_count",
    "partial_fill_count",
    "rejected_count",
    "avg_slippage_bps",
    "avg_fill_ratio",
    "total_requested_capital",
    "total_filled_capital",
)

__all__ = [
    "merge_execution_realism_config",
    "compute_fill_ratio",
    "compute_slippage_bps",
    "derive_execution_status",
    "apply_execution_realism_to_positions",
    "summarize_execution_realism",
    "simulate_execution_realism",
    "append_execution_realism_log_csv",
    "write_execution_realism_log_safe",
]


def merge_execution_realism_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """baseline.execution_realism ile birleştirilmiş deterministik konfigürasyon."""
    out = dict(DEFAULT_EXECUTION_REALISM)
    if isinstance(user, dict):
        for k, v in user.items():
            if v is not None:
                out[k] = v
    return out


def _liquidity_proxy(position: Mapping[str, Any], config: Mapping[str, Any]) -> float:
    field = str(config.get("liquidity_reference_field") or "volume_ratio")
    v = position.get(field)
    if v is None:
        v = position.get("volume_ratio")
    x = _safe_float(v, 1.0)
    return float(x) if x is not None else 1.0


def _vol_tradeable_ok(position: Mapping[str, Any]) -> bool:
    vt = position.get("vol_tradeable")
    if vt is None:
        return True
    if isinstance(vt, str):
        return vt.lower() in ("true", "1", "yes")
    return bool(vt)


def compute_fill_ratio(position: Mapping[str, Any], config: Mapping[str, Any]) -> float:
    """Likidite vekilinden fill oranı; clamp [min_fill_ratio, max_fill_ratio]."""
    cfg = merge_execution_realism_config(config)
    mx = float(cfg.get("max_fill_ratio") or 1.0)
    mn = float(cfg.get("min_fill_ratio") or 0.35)
    if not bool(cfg.get("liquidity_cap_enabled", True)):
        return max(mn, min(mx, 1.0))

    vr = _liquidity_proxy(position, cfg)
    if vr >= 2.0:
        r = mx
    elif vr >= 1.2:
        r = 0.85
    elif vr >= 0.8:
        r = 0.65
    elif vr >= 0.5:
        r = 0.45
    else:
        r = mn

    if not _vol_tradeable_ok(position):
        r = min(r, 0.35)

    return max(mn, min(mx, float(r)))


def compute_slippage_bps(
    position: Mapping[str, Any],
    fill_ratio: float,
    config: Mapping[str, Any],
) -> float:
    """tiered_bps slipaj modeli."""
    cfg = merge_execution_realism_config(config)
    base = float(cfg.get("base_slippage_bps") or 10.0)
    slip = base
    fr = float(fill_ratio)
    if fr < 0.75:
        slip += 5.0
    if fr < 0.50:
        slip += 10.0
    bs = _safe_float(position.get("breakout_strength"), 0.0) or 0.0
    if bs > 0.8:
        slip += 5.0
    eb = str(position.get("execution_bucket") or "").lower()
    if "probation" in eb and bool(cfg.get("apply_to_probation", True)):
        slip += 3.0
    return float(max(0.0, slip))


def derive_execution_status(fill_ratio: float, config: Mapping[str, Any]) -> str:
    cfg = merge_execution_realism_config(config)
    fr = float(fill_ratio)
    rej = float(cfg.get("reject_if_fill_ratio_below") or 0.2)
    if fr >= 0.999:
        return "filled"
    if fr < rej:
        return "rejected"
    return "partial"


def _requested_capital(position: Mapping[str, Any]) -> float:
    ac = _safe_float(position.get("allocated_capital"), None)
    if ac is not None and ac > 0:
        return float(ac)
    pc = _safe_float(position.get("probation_capital"), None)
    if pc is not None and pc > 0:
        return float(pc)
    return 0.0


def _is_watchlist_row(position: Mapping[str, Any]) -> bool:
    t = int(position.get("tier") or 1)
    st = str(position.get("strategy_type") or "").lower()
    return t == 3 or st == "watchlist"


def _is_probation_row(position: Mapping[str, Any]) -> bool:
    if bool(position.get("probation_selected")):
        return True
    eb = str(position.get("execution_bucket") or "").lower()
    return "probation" in eb


def apply_execution_realism_to_positions(
    positions: Sequence[Mapping[str, Any]],
    config: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Her pozisyona yürütme gerçekçiliği alanları ekler (kopya üzerinde)."""
    cfg = merge_execution_realism_config(config)
    spread_bps = float(cfg.get("spread_bps") or 0.0)
    out: List[Dict[str, Any]] = []

    for raw in positions:
        p = dict(raw)
        if not cfg.get("enabled", False):
            req = _requested_capital(p)
            for k in REALISM_OUTPUT_FIELDS:
                p.pop(k, None)
            p["execution_requested_capital"] = req
            p["execution_fill_ratio"] = 1.0
            p["execution_filled_capital"] = req
            p["execution_slippage_bps"] = 0.0
            p["execution_spread_bps"] = 0.0
            p["execution_total_cost_bps"] = 0.0
            p["execution_price_impact"] = 0.0
            p["execution_status"] = "filled"
            p["execution_notes"] = "Execution realism devre dışı."
            out.append(p)
            continue

        if _is_watchlist_row(p):
            p["execution_requested_capital"] = 0.0
            p["execution_fill_ratio"] = 1.0
            p["execution_filled_capital"] = 0.0
            p["execution_slippage_bps"] = 0.0
            p["execution_spread_bps"] = 0.0
            p["execution_total_cost_bps"] = 0.0
            p["execution_price_impact"] = 0.0
            p["execution_status"] = "filled"
            p["execution_notes"] = "Watchlist — yürütme simülasyonu dışı."
            out.append(p)
            continue

        is_prob = _is_probation_row(p)
        if is_prob and not bool(cfg.get("apply_to_probation", True)):
            req = _requested_capital(p)
            p["execution_requested_capital"] = req
            p["execution_fill_ratio"] = 1.0
            p["execution_filled_capital"] = req
            p["execution_slippage_bps"] = 0.0
            p["execution_spread_bps"] = 0.0
            p["execution_total_cost_bps"] = 0.0
            p["execution_price_impact"] = 0.0
            p["execution_status"] = "filled"
            p["execution_notes"] = "Probation için realism kapalı (apply_to_probation=false)."
            out.append(p)
            continue

        req = _requested_capital(p)
        if req <= 0:
            p["execution_requested_capital"] = 0.0
            p["execution_fill_ratio"] = 1.0
            p["execution_filled_capital"] = 0.0
            p["execution_slippage_bps"] = 0.0
            p["execution_spread_bps"] = 0.0
            p["execution_total_cost_bps"] = 0.0
            p["execution_price_impact"] = 0.0
            p["execution_status"] = "filled"
            p["execution_notes"] = "Tahsis yok; realism uygulanmadı."
            out.append(p)
            continue

        fill_ratio = compute_fill_ratio(p, cfg)
        if not bool(cfg.get("partial_fill_enabled", True)):
            if fill_ratio < 0.999:
                fill_ratio = 0.0

        status = derive_execution_status(fill_ratio, cfg)
        if status == "rejected":
            slip = compute_slippage_bps(p, fill_ratio, cfg)
            total_bps = slip + spread_bps
            p["execution_requested_capital"] = req
            p["execution_fill_ratio"] = float(fill_ratio)
            p["execution_filled_capital"] = 0.0
            p["execution_slippage_bps"] = slip
            p["execution_spread_bps"] = spread_bps
            p["execution_total_cost_bps"] = total_bps
            p["execution_price_impact"] = 0.0
            p["execution_status"] = "rejected"
            p["execution_notes"] = "İşlem reddedildi: fill oranı çok düşük."
            out.append(p)
            continue

        slip = compute_slippage_bps(p, fill_ratio, cfg)
        total_bps = slip + spread_bps
        filled = req * float(fill_ratio)
        impact = req * (total_bps / 10000.0)

        if status == "filled":
            note = "Likidite yeterli, tam fill."
        else:
            note = "Kısmi fill: düşük likidite."

        p["execution_requested_capital"] = req
        p["execution_fill_ratio"] = float(fill_ratio)
        p["execution_filled_capital"] = float(filled)
        p["execution_slippage_bps"] = float(slip)
        p["execution_spread_bps"] = float(spread_bps)
        p["execution_total_cost_bps"] = float(total_bps)
        p["execution_price_impact"] = float(impact)
        p["execution_status"] = status
        p["execution_notes"] = note
        out.append(p)

    return out


def summarize_execution_realism(
    positions: Sequence[Mapping[str, Any]],
    config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Özet; watchlist ve devre dışı probation passthrough satırları özet dışı bırakılabilir."""
    cfg = merge_execution_realism_config(config)
    if not cfg.get("enabled"):
        tradable = [x for x in positions if _requested_capital(x) > 0 and not _is_watchlist_row(x)]
        n = len(tradable)
        tr = float(sum(_requested_capital(r) for r in tradable))
        return {
            "requested_count": n,
            "filled_count": n,
            "partial_fill_count": 0,
            "rejected_count": 0,
            "avg_slippage_bps": 0.0,
            "avg_fill_ratio": 1.0,
            "total_requested_capital": tr,
            "total_filled_capital": tr,
            "fill_rate": 1.0,
            "mode": str(cfg.get("mode") or "simple"),
        }

    req_c = 0.0
    fill_c = 0.0
    ratios: List[float] = []
    slips: List[float] = []
    fc = pc = rc = 0
    for p in positions:
        if _is_watchlist_row(p):
            continue
        if _is_probation_row(p) and not bool(cfg.get("apply_to_probation", True)):
            continue
        note = str(p.get("execution_notes") or "")
        if "apply_to_probation=false" in note or "Tahsis yok" in note:
            continue
        rq = _safe_float(p.get("execution_requested_capital"), None)
        if rq is None or rq <= 0:
            continue
        req_c += float(rq)
        fill_c += float(_safe_float(p.get("execution_filled_capital"), 0.0) or 0.0)
        ratios.append(float(_safe_float(p.get("execution_fill_ratio"), 0.0) or 0.0))
        slips.append(float(_safe_float(p.get("execution_slippage_bps"), 0.0) or 0.0))
        st = str(p.get("execution_status") or "")
        if st == "filled":
            fc += 1
        elif st == "partial":
            pc += 1
        elif st == "rejected":
            rc += 1

    n_req = fc + pc + rc
    avg_fr = sum(ratios) / len(ratios) if ratios else 0.0
    avg_sl = sum(slips) / len(slips) if slips else 0.0
    fill_rate = (fill_c / req_c) if req_c > 0 else 0.0

    return {
        "requested_count": int(n_req),
        "filled_count": int(fc),
        "partial_fill_count": int(pc),
        "rejected_count": int(rc),
        "avg_slippage_bps": float(avg_sl),
        "avg_fill_ratio": float(avg_fr),
        "total_requested_capital": float(req_c),
        "total_filled_capital": float(fill_c),
        "fill_rate": float(fill_rate),
        "mode": str(cfg.get("mode") or "simple"),
    }


def simulate_execution_realism(
    *,
    positions: List[Dict[str, Any]],
    config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Pozisyon listesi üzerinde tam simülasyon çıktısı."""
    cfg = merge_execution_realism_config(config)
    out_pos = apply_execution_realism_to_positions(positions, cfg)
    summary = summarize_execution_realism(out_pos, cfg)
    return {"positions": out_pos, "summary": summary}


def append_execution_realism_log_csv(
    summary: Mapping[str, Any],
    *,
    run_id: str,
    signal_date: str,
    path: Optional[Path] = None,
) -> Path:
    pth = Path(path) if path else DEFAULT_REPORTS_DIR / "execution_realism_log.csv"
    pth.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "run_id": run_id,
        "signal_date": signal_date,
        "requested_count": summary.get("requested_count", ""),
        "filled_count": summary.get("filled_count", ""),
        "partial_fill_count": summary.get("partial_fill_count", ""),
        "rejected_count": summary.get("rejected_count", ""),
        "avg_slippage_bps": summary.get("avg_slippage_bps", ""),
        "avg_fill_ratio": summary.get("avg_fill_ratio", ""),
        "total_requested_capital": summary.get("total_requested_capital", ""),
        "total_filled_capital": summary.get("total_filled_capital", ""),
    }
    write_header = not pth.exists() or pth.stat().st_size == 0
    with pth.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(EXECUTION_REALISM_LOG_COLUMNS), extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in EXECUTION_REALISM_LOG_COLUMNS})
    return pth


def write_execution_realism_log_safe(
    summary: Mapping[str, Any],
    *,
    run_id: str,
    signal_date: str,
    reports_dir: Optional[Path] = None,
) -> None:
    try:
        base = Path(reports_dir) if reports_dir else DEFAULT_REPORTS_DIR
        append_execution_realism_log_csv(
            summary,
            run_id=run_id,
            signal_date=signal_date,
            path=base / "execution_realism_log.csv",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Execution realism log yazılamadı: %s", exc)
