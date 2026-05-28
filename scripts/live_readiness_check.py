# -*- coding: utf-8 -*-
"""
Live'a geçiş readiness kontrolü (advisory/gate).

Amaç:
- Trading kararını değiştirmeden, run sonrası artefaktları okuyup otomatik checklist değerlendirmesi yapmak.
- Tek sonuç üretmek: READY / PARTIALLY_READY / NOT_READY
- JSON + Markdown rapor yazmak.

Çalıştırma:
python scripts/live_readiness_check.py --reports-dir reports --state-dir outputs/paper_trading_pipeline
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd

_KOK = Path(__file__).resolve().parents[1]
if str(_KOK) not in sys.path:
    sys.path.insert(0, str(_KOK))
sys.path.insert(0, os.getcwd())


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_read_json(path: Path) -> Dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _to_float(x: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if x is None:
            return default
        v = float(x)
        if v != v:  # nan
            return default
        return v
    except (TypeError, ValueError):
        return default


def _to_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return default
        return int(x)
    except (TypeError, ValueError):
        return default


def _file_age_hours(path: Path) -> Optional[float]:
    try:
        if not path.exists():
            return None
        mtime = float(path.stat().st_mtime)
        now = datetime.now(timezone.utc).timestamp()
        return max(0.0, (now - mtime) / 3600.0)
    except Exception:  # noqa: BLE001
        return None


def _pick_newest(paths: List[Path]) -> Optional[Path]:
    existing = [p for p in paths if p.exists() and p.stat().st_size > 0]
    if not existing:
        return None
    existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return existing[0]


def _section_status_from_checks(checks: List[Mapping[str, Any]]) -> str:
    order = {"PASS": 0, "WARN": 1, "FAIL": 2}
    worst = 0
    for c in checks:
        st = str(c.get("status") or "PASS").upper()
        worst = max(worst, order.get(st, 1))
    inv = {0: "PASS", 1: "WARN", 2: "FAIL"}
    return inv[worst]


@dataclass(frozen=True)
class Esikler:
    # Execution quality
    execution_failed_rate_critical: float = 0.40
    execution_failed_rate_warn: float = 0.20
    # Coverage / lineage
    outcome_no_execution_rate_warn: float = 0.70
    outcome_no_execution_rate_critical: float = 0.90
    outcome_failed_rate_warn: float = 0.30
    outcome_failed_rate_critical: float = 0.50
    # Unified stability (history varsa)
    unified_block_rate_warn: float = 0.70
    unified_block_rate_critical: float = 0.90


def _check(
    *,
    check_id: str,
    status: str,
    baslik: str,
    neden: str,
    detay: Optional[Mapping[str, Any]] = None,
    critical: bool = False,
) -> Dict[str, Any]:
    return {
        "id": check_id,
        "status": status,
        "baslik": baslik,
        "neden": neden,
        "critical": bool(critical),
        "detay": dict(detay or {}),
    }


def _resolve_paths(
    *,
    reports_dir: Path,
    state_dir: Optional[Path],
) -> Dict[str, Path]:
    # Öncelik: reports_dir -> state_dir/reports -> state_dir
    candidates: List[Path] = [reports_dir]
    if state_dir is not None:
        candidates.append(state_dir / "reports")
        candidates.append(state_dir)

    def _p(name: str) -> Path:
        found = [c / name for c in candidates]
        pick = _pick_newest(found)
        return pick if pick is not None else found[0]

    paths: Dict[str, Path] = {
        # reports
        "unified_decision_json": _p("unified_decision.json"),
        "unified_position_csv": _p("unified_position_decisions.csv"),
        "monitoring_snapshot_json": _p("monitoring_snapshot.json"),
        "outcome_engine_summary_json": _p("outcome_engine_summary.json"),
        "adaptive_expand_state_json": _p("adaptive_expand_state.json"),
        # state
        "execution_log_csv": (state_dir / "execution_log.csv") if state_dir else Path(),
        "order_log_csv": (state_dir / "order_log.csv") if state_dir else Path(),
        "signal_outcomes_csv": (state_dir / "signal_outcomes.csv") if state_dir else Path(),
        "latest_signals_csv": (state_dir / "latest_signals.csv") if state_dir else Path(),
        "latest_risk_checks_csv": (state_dir / "latest_risk_checks.csv") if state_dir else Path(),
        "portfolio_candidate_signals_csv": (state_dir / "portfolio_candidate_signals.csv") if state_dir else Path(),
        "trade_history_csv": (state_dir / "trade_history.csv") if state_dir else Path(),
    }
    return paths


def _discover_history_files(
    *,
    reports_dir: Path,
    history_lookback_runs: int,
) -> Dict[str, List[Path]]:
    out: Dict[str, List[Path]] = {"unified_decision": [], "adaptive_expand_state": []}
    # Unified history: kullanıcı bazen unified_decision_YYYYMMDD.json kopyalıyor
    uj = sorted(reports_dir.glob("unified_decision_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    out["unified_decision"] = uj[: int(history_lookback_runs)]

    # Adaptive history: tercih edilen klasör
    ah_dir = reports_dir / "adaptive_expand_history"
    if ah_dir.exists():
        aj = sorted(ah_dir.glob("adaptive_expand_state_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        out["adaptive_expand_state"] = aj[: int(history_lookback_runs)]
    else:
        # Alternatif: reports altında timestampli kopyalar (farklı ad)
        aj2 = sorted(
            reports_dir.glob("adaptive_expand_state_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        out["adaptive_expand_state"] = aj2[: int(history_lookback_runs)]
    return out


def _evaluate_data_lineage(
    *,
    paths: Mapping[str, Path],
    outcome_summary: Mapping[str, Any],
    esikler: Esikler,
) -> Tuple[str, List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []

    ex_path = Path(paths["execution_log_csv"])
    so_path = Path(paths["signal_outcomes_csv"])

    if not ex_path.exists() or ex_path.stat().st_size == 0:
        checks.append(
            _check(
                check_id="data.execution_log.var_mi",
                status="FAIL",
                baslik="execution_log.csv mevcut mu?",
                neden="execution_log.csv yok veya boş.",
                detay={"path": str(ex_path)},
                critical=True,
            )
        )
    else:
        checks.append(
            _check(
                check_id="data.execution_log.var_mi",
                status="PASS",
                baslik="execution_log.csv mevcut mu?",
                neden="execution_log.csv mevcut ve boş değil.",
                detay={"path": str(ex_path)},
                critical=True,
            )
        )

    if not so_path.exists() or so_path.stat().st_size == 0:
        checks.append(
            _check(
                check_id="data.signal_outcomes.var_mi",
                status="FAIL",
                baslik="signal_outcomes.csv mevcut mu?",
                neden="signal_outcomes.csv yok veya boş.",
                detay={"path": str(so_path)},
                critical=True,
            )
        )
    else:
        checks.append(
            _check(
                check_id="data.signal_outcomes.var_mi",
                status="PASS",
                baslik="signal_outcomes.csv mevcut mu?",
                neden="signal_outcomes.csv mevcut ve boş değil.",
                detay={"path": str(so_path)},
                critical=True,
            )
        )

    total_rows = _to_int(outcome_summary.get("total_rows"), 0)
    failed_count = _to_int(outcome_summary.get("failed_count"), 0)
    noex_count = _to_int(outcome_summary.get("no_execution_count"), 0)

    if total_rows <= 0:
        checks.append(
            _check(
                check_id="data.outcome_total_rows.gt0",
                status="FAIL",
                baslik="Outcome satır sayısı > 0 mı?",
                neden="outcome_engine_summary total_rows=0 veya bulunamadı.",
                detay={"total_rows": total_rows, "summary_path": str(paths["outcome_engine_summary_json"])},
                critical=True,
            )
        )
        # Diğer oran kontrolleri anlamsız
        return _section_status_from_checks(checks), checks

    checks.append(
        _check(
            check_id="data.outcome_total_rows.gt0",
            status="PASS",
            baslik="Outcome satır sayısı > 0 mı?",
            neden="Outcome satır sayısı pozitif.",
            detay={"total_rows": total_rows},
            critical=True,
        )
    )

    failed_rate = float(failed_count) / float(total_rows) if total_rows else 0.0
    noex_rate = float(noex_count) / float(total_rows) if total_rows else 0.0

    if failed_rate >= esikler.outcome_failed_rate_critical:
        st, crit = "FAIL", True
    elif failed_rate >= esikler.outcome_failed_rate_warn:
        st, crit = "WARN", False
    else:
        st, crit = "PASS", False
    checks.append(
        _check(
            check_id="data.outcome_failed_rate",
            status=st,
            baslik="Outcome failed oranı",
            neden="failed_count / total_rows oranı değerlendirildi.",
            detay={"failed_count": failed_count, "total_rows": total_rows, "failed_rate": failed_rate},
            critical=crit,
        )
    )

    if noex_rate >= esikler.outcome_no_execution_rate_critical:
        st2, crit2 = "FAIL", True
    elif noex_rate >= esikler.outcome_no_execution_rate_warn:
        st2, crit2 = "WARN", False
    else:
        st2, crit2 = "PASS", False
    checks.append(
        _check(
            check_id="data.outcome_no_execution_rate",
            status=st2,
            baslik="Outcome no_execution oranı",
            neden="no_execution_count / total_rows oranı değerlendirildi.",
            detay={"no_execution_count": noex_count, "total_rows": total_rows, "no_execution_rate": noex_rate},
            critical=crit2,
        )
    )

    return _section_status_from_checks(checks), checks


def _evaluate_adaptive_expand(
    *,
    adaptive_state: Mapping[str, Any],
    history_paths: Mapping[str, List[Path]],
) -> Tuple[str, List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []

    # Mevcut run
    if not adaptive_state:
        checks.append(
            _check(
                check_id="adaptive.state.var_mi",
                status="WARN",
                baslik="adaptive_expand_state.json mevcut mu?",
                neden="adaptive_expand_state.json yok veya okunamadı.",
                detay={},
                critical=False,
            )
        )
        return _section_status_from_checks(checks), checks

    checks.append(
        _check(
            check_id="adaptive.state.var_mi",
            status="PASS",
            baslik="adaptive_expand_state.json mevcut mu?",
            neden="adaptive_expand_state.json okunabildi.",
            detay={},
            critical=False,
        )
    )

    st = str(adaptive_state.get("adaptive_state") or adaptive_state.get("state") or "").strip().lower()
    chosen = _to_float(adaptive_state.get("chosen_base_multiplier"), None)
    prev = _to_float(adaptive_state.get("previous_base_multiplier"), None)

    if st == "no_data":
        checks.append(
            _check(
                check_id="adaptive.state.no_data",
                status="WARN",
                baslik="Adaptive state no_data mı?",
                neden="Adaptive state no_data; learning etkisi sınırlı olabilir.",
                detay={"state": st, "chosen_base_multiplier": chosen, "previous_base_multiplier": prev},
                critical=False,
            )
        )
    else:
        checks.append(
            _check(
                check_id="adaptive.state.no_data",
                status="PASS",
                baslik="Adaptive state no_data mı?",
                neden="Adaptive state no_data değil.",
                detay={"state": st},
                critical=False,
            )
        )

    # Default dışına çıktı mı? (default'ı artefaktan net okuyamıyoruz; en azından değişim var mı)
    if chosen is None or prev is None:
        checks.append(
            _check(
                check_id="adaptive.multiplier.degisim",
                status="WARN",
                baslik="chosen_base_multiplier değişmiş mi?",
                neden="chosen/previous multiplier alanları eksik veya okunamadı.",
                detay={"chosen": chosen, "previous": prev},
                critical=False,
            )
        )
    else:
        if abs(float(chosen) - float(prev)) <= 1e-12:
            checks.append(
                _check(
                    check_id="adaptive.multiplier.degisim",
                    status="WARN",
                    baslik="chosen_base_multiplier değişmiş mi?",
                    neden="Multiplier değişmemiş; adaptif katman pasif kalıyor olabilir.",
                    detay={"chosen": chosen, "previous": prev},
                    critical=False,
                )
            )
        else:
            checks.append(
                _check(
                    check_id="adaptive.multiplier.degisim",
                    status="PASS",
                    baslik="chosen_base_multiplier değişmiş mi?",
                    neden="Multiplier değişmiş; adaptif katman etkisi var.",
                    detay={"chosen": chosen, "previous": prev},
                    critical=False,
                )
            )

    # History yoksa warn ama crash yok
    hist = list(history_paths.get("adaptive_expand_state") or [])
    if not hist:
        checks.append(
            _check(
                check_id="adaptive.history.var_mi",
                status="WARN",
                baslik="Adaptive history mevcut mu?",
                neden="Timestamp'li adaptive history bulunamadı; trend analizi sınırlı.",
                detay={},
                critical=False,
            )
        )
        return _section_status_from_checks(checks), checks

    # Son N koşuda no_data oranı
    no_data = 0
    total = 0
    for p in hist:
        d = _safe_read_json(p)
        if not d:
            continue
        total += 1
        st2 = str(d.get("adaptive_state") or d.get("state") or "").strip().lower()
        if st2 == "no_data":
            no_data += 1
    if total <= 0:
        checks.append(
            _check(
                check_id="adaptive.history.degerlendir",
                status="WARN",
                baslik="Adaptive history değerlendirilebilir mi?",
                neden="History dosyaları okunamadı veya boş.",
                detay={"history_count": len(hist)},
                critical=False,
            )
        )
    else:
        ratio = float(no_data) / float(total)
        if ratio >= 0.80:
            checks.append(
                _check(
                    check_id="adaptive.history.no_data_orani",
                    status="WARN",
                    baslik="Adaptive no_data oranı (history)",
                    neden="Son koşularda no_data çok yüksek; adaptif katman çoğunlukla veriyle beslenmiyor.",
                    detay={"no_data_runs": no_data, "total_runs": total, "no_data_rate": ratio},
                    critical=False,
                )
            )
        else:
            checks.append(
                _check(
                    check_id="adaptive.history.no_data_orani",
                    status="PASS",
                    baslik="Adaptive no_data oranı (history)",
                    neden="History içinde no_data oranı makul.",
                    detay={"no_data_runs": no_data, "total_runs": total, "no_data_rate": ratio},
                    critical=False,
                )
            )

    return _section_status_from_checks(checks), checks


def _evaluate_execution_quality(
    *,
    execution_log_df: pd.DataFrame,
    esikler: Esikler,
) -> Tuple[str, List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []
    if execution_log_df is None or execution_log_df.empty:
        checks.append(
            _check(
                check_id="exec.quality.bos",
                status="FAIL",
                baslik="execution_log.csv boş mu?",
                neden="Execution kalite metrikleri üretilemedi (dosya boş veya okunamadı).",
                detay={},
                critical=True,
            )
        )
        return _section_status_from_checks(checks), checks

    ex = execution_log_df.copy()
    status_col = ex["execution_status"] if "execution_status" in ex.columns else pd.Series([""] * len(ex))
    st = status_col.astype(str).str.upper().fillna("")
    total = int(len(ex))

    filled = int(st.eq("FILLED").sum())
    failed_data = int(st.eq("FAILED_DATA").sum())
    failed_liq = int(st.eq("FAILED_LIQUIDITY").sum()) if "FAILED_LIQUIDITY" in st.unique() else int(st.eq("FAILED_LIQUIDITY").sum())
    failed_any = int(st.str.startswith("FAILED").sum())

    # actual_execution_date coverage
    if "actual_execution_date" in ex.columns:
        cov = float(pd.to_datetime(ex["actual_execution_date"], errors="coerce").notna().mean())
    elif "execution_date" in ex.columns:
        cov = float(pd.to_datetime(ex["execution_date"], errors="coerce").notna().mean())
    else:
        cov = 0.0

    failed_rate = float(failed_any) / float(total) if total else 0.0
    filled_rate = float(filled) / float(total) if total else 0.0

    if failed_rate >= esikler.execution_failed_rate_critical:
        st1, crit1 = "FAIL", True
    elif failed_rate >= esikler.execution_failed_rate_warn:
        st1, crit1 = "WARN", False
    else:
        st1, crit1 = "PASS", False
    checks.append(
        _check(
            check_id="exec.failed_rate",
            status=st1,
            baslik="Execution FAILED oranı",
            neden="FAILED_* / toplam execution satırı oranı değerlendirildi.",
            detay={"total": total, "failed_any": failed_any, "failed_rate": failed_rate},
            critical=crit1,
        )
    )

    checks.append(
        _check(
            check_id="exec.filled_rate",
            status="PASS" if filled_rate >= 0.10 else "WARN",
            baslik="Execution FILLED oranı",
            neden="FILLED / toplam execution satırı oranı değerlendirildi.",
            detay={"total": total, "filled": filled, "filled_rate": filled_rate},
            critical=False,
        )
    )

    checks.append(
        _check(
            check_id="exec.actual_execution_date_coverage",
            status="PASS" if cov >= 0.90 else "WARN",
            baslik="actual_execution_date coverage",
            neden="Execution tarih alanlarının doluluk oranı değerlendirildi.",
            detay={"coverage": cov},
            critical=False,
        )
    )

    if failed_data > 0:
        checks.append(
            _check(
                check_id="exec.failed_data",
                status="WARN" if float(failed_data) / float(total) < 0.20 else "FAIL",
                baslik="FAILED_DATA oranı",
                neden="Veri kaynaklı başarısız yürütme oranı izlenmeli.",
                detay={"failed_data": failed_data, "total": total, "rate": float(failed_data) / float(total)},
                critical=float(failed_data) / float(total) >= 0.50,
            )
        )
    else:
        checks.append(
            _check(
                check_id="exec.failed_data",
                status="PASS",
                baslik="FAILED_DATA oranı",
                neden="FAILED_DATA yok.",
                detay={"failed_data": 0, "total": total},
                critical=False,
            )
        )

    if failed_liq > 0:
        checks.append(
            _check(
                check_id="exec.failed_liquidity",
                status="WARN",
                baslik="FAILED_LIQUIDITY oranı",
                neden="Likidite kaynaklı başarısız yürütmeler mevcut.",
                detay={"failed_liquidity": failed_liq, "total": total, "rate": float(failed_liq) / float(total)},
                critical=False,
            )
        )
    else:
        checks.append(
            _check(
                check_id="exec.failed_liquidity",
                status="PASS",
                baslik="FAILED_LIQUIDITY oranı",
                neden="FAILED_LIQUIDITY yok veya alan yok.",
                detay={"failed_liquidity": failed_liq, "total": total},
                critical=False,
            )
        )

    return _section_status_from_checks(checks), checks


def _evaluate_unified_stability(
    *,
    unified_decision: Mapping[str, Any],
    unified_history_paths: List[Path],
    pos_df: pd.DataFrame,
    esikler: Esikler,
) -> Tuple[str, List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []

    if not unified_decision:
        checks.append(
            _check(
                check_id="unified.var_mi",
                status="WARN",
                baslik="unified_decision.json mevcut mu?",
                neden="unified_decision.json yok veya okunamadı.",
                detay={},
                critical=False,
            )
        )
        return _section_status_from_checks(checks), checks

    final = unified_decision.get("final") if isinstance(unified_decision.get("final"), dict) else {}
    status = str(final.get("status") or "").strip().upper()
    mult = _to_float(final.get("capital_multiplier"), None)
    summ = unified_decision.get("summary") if isinstance(unified_decision.get("summary"), dict) else {}

    checks.append(
        _check(
            check_id="unified.final_status",
            status="PASS" if status in {"ALLOW", "REDUCE", "BLOCK"} else "WARN",
            baslik="Unified final status",
            neden="Final status okundu.",
            detay={"status": status, "capital_multiplier": mult},
            critical=False,
        )
    )

    # Pozisyon summary (unified_position_decisions üzerinden veya unified_decision.summary üzerinden)
    if summ:
        checks.append(
            _check(
                check_id="unified.summary.var_mi",
                status="PASS",
                baslik="Unified pozisyon özeti mevcut mu?",
                neden="unified_decision.summary mevcut.",
                detay={
                    "requested_positions": summ.get("requested_positions"),
                    "allowed_positions": summ.get("allowed_positions"),
                    "reduced_positions": summ.get("reduced_positions"),
                    "rejected_positions": summ.get("rejected_positions"),
                },
                critical=False,
            )
        )
    elif pos_df is not None and not pos_df.empty and "status" in pos_df.columns:
        st = pos_df["status"].astype(str).str.upper().fillna("")
        checks.append(
            _check(
                check_id="unified.summary.var_mi",
                status="PASS",
                baslik="Unified pozisyon özeti mevcut mu?",
                neden="unified_position_decisions.csv üzerinden sayıldı.",
                detay={
                    "rows": int(len(pos_df)),
                    "allow": int(st.eq("ALLOW").sum()),
                    "reduce": int(st.eq("REDUCE").sum()),
                    "reject": int(st.eq("REJECT").sum()),
                },
                critical=False,
            )
        )
    else:
        checks.append(
            _check(
                check_id="unified.summary.var_mi",
                status="WARN",
                baslik="Unified pozisyon özeti mevcut mu?",
                neden="Pozisyon özeti çıkarılamadı (summary yok, csv yok/boş).",
                detay={},
                critical=False,
            )
        )

    # History (BLOCK/REDUCE oranları)
    if not unified_history_paths:
        checks.append(
            _check(
                check_id="unified.history.var_mi",
                status="WARN",
                baslik="Unified history mevcut mu?",
                neden="unified_decision_*.json history dosyaları bulunamadı.",
                detay={},
                critical=False,
            )
        )
        return _section_status_from_checks(checks), checks

    counts = {"BLOCK": 0, "REDUCE": 0, "ALLOW": 0, "OTHER": 0}
    total = 0
    for p in unified_history_paths:
        d = _safe_read_json(p)
        if not d:
            continue
        final2 = d.get("final") if isinstance(d.get("final"), dict) else {}
        st2 = str(final2.get("status") or "").strip().upper()
        total += 1
        if st2 in counts:
            counts[st2] += 1
        else:
            counts["OTHER"] += 1
    if total <= 0:
        checks.append(
            _check(
                check_id="unified.history.oran",
                status="WARN",
                baslik="Unified history oranları",
                neden="History dosyaları okunamadı.",
                detay={"history_files": len(unified_history_paths)},
                critical=False,
            )
        )
        return _section_status_from_checks(checks), checks

    block_rate = float(counts["BLOCK"]) / float(total)
    if block_rate >= esikler.unified_block_rate_critical:
        st3, crit3 = "FAIL", True
        neden = "Son koşuların çok büyük kısmı BLOCK; trade akışı yok riski."
    elif block_rate >= esikler.unified_block_rate_warn:
        st3, crit3 = "WARN", False
        neden = "Son koşularda BLOCK oranı yüksek; nedenleri analiz edin."
    else:
        st3, crit3 = "PASS", False
        neden = "BLOCK oranı makul."

    checks.append(
        _check(
            check_id="unified.history.block_orani",
            status=st3,
            baslik="Unified BLOCK oranı (history)",
            neden=neden,
            detay={"counts": counts, "total": total, "block_rate": block_rate},
            critical=crit3,
        )
    )

    return _section_status_from_checks(checks), checks


def _evaluate_expand_behavior(
    *,
    pos_df: pd.DataFrame,
    signal_outcomes_df: pd.DataFrame,
) -> Tuple[str, List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []
    if pos_df is None or pos_df.empty:
        checks.append(
            _check(
                check_id="expand.pos_csv.var_mi",
                status="WARN",
                baslik="unified_position_decisions.csv mevcut mu?",
                neden="Pozisyon kararları bulunamadı; expand davranışı değerlendirilemedi.",
                detay={},
                critical=False,
            )
        )
        return _section_status_from_checks(checks), checks

    band = pos_df["signal_quality_band"].astype(str).str.lower().fillna("") if "signal_quality_band" in pos_df.columns else pd.Series([""] * len(pos_df))
    expand_df = pos_df.loc[band.eq("expand")].copy()
    exp_cnt = int(len(expand_df))
    checks.append(
        _check(
            check_id="expand.row_count",
            status="PASS" if exp_cnt > 0 else "WARN",
            baslik="Expand satır sayısı",
            neden="Expand bandı satır sayısı ölçüldü.",
            detay={"expand_rows": exp_cnt, "total_rows": int(len(pos_df))},
            critical=False,
        )
    )

    if exp_cnt <= 0:
        return _section_status_from_checks(checks), checks

    cm = pd.to_numeric(expand_df.get("capital_multiplier"), errors="coerce")
    avg_cm = float(cm.mean()) if cm.notna().any() else None
    checks.append(
        _check(
            check_id="expand.avg_capital_multiplier",
            status="PASS" if (avg_cm is not None and avg_cm > 0.0) else "WARN",
            baslik="Expand ortalama capital_multiplier",
            neden="Expand çarpan ortalaması hesaplandı.",
            detay={"avg_capital_multiplier": avg_cm},
            critical=False,
        )
    )

    fc = pd.to_numeric(expand_df.get("final_capital"), errors="coerce").fillna(0.0)
    pos_ratio = float((fc > 0.0).mean()) if len(fc) else 0.0
    checks.append(
        _check(
            check_id="expand.final_capital.gt0_orani",
            status="PASS" if pos_ratio >= 0.30 else "WARN",
            baslik="Expand final_capital > 0 oranı",
            neden="Expand satırlarında pozitif final sermaye oranı ölçüldü.",
            detay={"ratio": pos_ratio, "expand_rows": exp_cnt},
            critical=False,
        )
    )

    # Expand outcome üretiyor mu? (signal_outcomes üzerinden expand bandı)
    if signal_outcomes_df is None or signal_outcomes_df.empty or "signal_quality_band" not in signal_outcomes_df.columns:
        checks.append(
            _check(
                check_id="expand.outcome.coverage",
                status="WARN",
                baslik="Expand outcome coverage",
                neden="signal_outcomes üzerinden expand coverage ölçülemedi (dosya boş veya kolon yok).",
                detay={},
                critical=False,
            )
        )
        return _section_status_from_checks(checks), checks

    so_band = signal_outcomes_df["signal_quality_band"].astype(str).str.lower().fillna("")
    so_expand = signal_outcomes_df.loc[so_band.eq("expand")].copy()
    so_exp_cnt = int(len(so_expand))
    checks.append(
        _check(
            check_id="expand.outcome.expand_rows",
            status="PASS" if so_exp_cnt > 0 else "WARN",
            baslik="signal_outcomes içindeki expand satır sayısı",
            neden="Outcome tablosunda expand satırı sayıldı.",
            detay={"signal_outcomes_expand_rows": so_exp_cnt},
            critical=False,
        )
    )

    if "outcome_status" in so_expand.columns and so_exp_cnt > 0:
        osr = so_expand["outcome_status"].astype(str).str.lower().fillna("")
        realized_ratio = float(osr.eq("realized").mean())
        checks.append(
            _check(
                check_id="expand.outcome.realized_orani",
                status="PASS" if realized_ratio >= 0.05 else "WARN",
                baslik="Expand realized oranı (outcome)",
                neden="Expand outcome realized oranı ölçüldü.",
                detay={"realized_ratio": realized_ratio, "expand_rows": so_exp_cnt},
                critical=False,
            )
        )

    return _section_status_from_checks(checks), checks


def _evaluate_monitoring_visibility(
    *,
    monitoring_snapshot: Mapping[str, Any],
) -> Tuple[str, List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []
    if not monitoring_snapshot:
        checks.append(
            _check(
                check_id="mon.snapshot.var_mi",
                status="FAIL",
                baslik="monitoring_snapshot.json mevcut mu?",
                neden="monitoring_snapshot.json yok veya okunamadı.",
                detay={},
                critical=True,
            )
        )
        return _section_status_from_checks(checks), checks

    checks.append(
        _check(
            check_id="mon.snapshot.var_mi",
            status="PASS",
            baslik="monitoring_snapshot.json mevcut mu?",
            neden="monitoring_snapshot.json okunabildi.",
            detay={},
            critical=True,
        )
    )

    es = monitoring_snapshot.get("execution_summary") if isinstance(monitoring_snapshot.get("execution_summary"), dict) else {}
    has_unified = any(k in es for k in ("requested_position_count", "allowed_position_count", "reduced_position_count", "rejected_position_count"))
    has_outcome = any(k in es for k in ("outcome_total_rows", "outcome_realized_count", "outcome_failed_count"))

    checks.append(
        _check(
            check_id="mon.unified_fields",
            status="PASS" if has_unified else "WARN",
            baslik="Monitoring içinde unified özet alanları",
            neden="execution_summary içinde unified özet alanları kontrol edildi.",
            detay={"has_unified_summary_fields": has_unified},
            critical=False,
        )
    )
    checks.append(
        _check(
            check_id="mon.outcome_fields",
            status="PASS" if has_outcome else "WARN",
            baslik="Monitoring içinde outcome özet alanları",
            neden="execution_summary içinde outcome özet alanları kontrol edildi.",
            detay={"has_outcome_summary_fields": has_outcome},
            critical=False,
        )
    )

    return _section_status_from_checks(checks), checks


def _evaluate_stale_data_protection(
    *,
    project_root: Path,
    stale_threshold_hours: float,
) -> Tuple[str, List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []

    candidates = [
        ("stale.trading_control_state", project_root / "outputs/paper_trading/state/trading_control_state.json", True),
        ("stale.phase_decision_report", project_root / "outputs/phase_decision_report.json", True),
        ("stale.signal_quality_report", project_root / "outputs/signal_quality_report.json", False),
    ]
    for cid, p, critical in candidates:
        age = _file_age_hours(p)
        if age is None:
            checks.append(
                _check(
                    check_id=cid,
                    status="WARN",
                    baslik=f"Freshness kontrolü: {p.as_posix()}",
                    neden="Dosya yok; freshness kontrolü atlandı.",
                    detay={"path": str(p)},
                    critical=False,
                )
            )
            continue
        if age > float(stale_threshold_hours):
            checks.append(
                _check(
                    check_id=cid,
                    status="FAIL" if critical else "WARN",
                    baslik=f"Freshness kontrolü: {p.as_posix()}",
                    neden="Dosya bayat (stale).",
                    detay={"path": str(p), "age_hours": age, "threshold_hours": float(stale_threshold_hours)},
                    critical=bool(critical),
                )
            )
        else:
            checks.append(
                _check(
                    check_id=cid,
                    status="PASS",
                    baslik=f"Freshness kontrolü: {p.as_posix()}",
                    neden="Dosya güncel (threshold içinde).",
                    detay={"path": str(p), "age_hours": age, "threshold_hours": float(stale_threshold_hours)},
                    critical=False,
                )
            )

    return _section_status_from_checks(checks), checks


def _evaluate_idempotency_consistency(
    *,
    signal_outcomes_df: pd.DataFrame,
    unified_pos_df: pd.DataFrame,
) -> Tuple[str, List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []

    # signal_outcomes duplicate şüphesi
    if signal_outcomes_df is None or signal_outcomes_df.empty:
        checks.append(
            _check(
                check_id="idemp.signal_outcomes.bos",
                status="WARN",
                baslik="signal_outcomes duplicate kontrolü",
                neden="signal_outcomes boş; duplicate kontrolü yapılamadı.",
                detay={},
                critical=False,
            )
        )
    else:
        d = signal_outcomes_df.copy()
        sid = d["signal_id"].astype(str).fillna("") if "signal_id" in d.columns else pd.Series([""] * len(d))
        has_sid = bool((sid.str.strip() != "").any())
        if has_sid:
            dup = int(sid[sid.str.strip() != ""].duplicated(keep=False).sum())
            st = "WARN" if dup > 0 else "PASS"
            checks.append(
                _check(
                    check_id="idemp.signal_outcomes.dup_signal_id",
                    status=st,
                    baslik="signal_outcomes duplicate signal_id",
                    neden="signal_id üzerinden approximate duplicate kontrolü yapıldı.",
                    detay={"duplicate_count": dup, "rows": int(len(d))},
                    critical=False,
                )
            )
        else:
            # composite: ticker|signal_date|execution_date
            t = d.get("ticker", pd.Series([""] * len(d))).astype(str).str.upper().fillna("")
            sd = pd.to_datetime(d.get("signal_date", pd.Series([None] * len(d))), errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
            ed = pd.to_datetime(d.get("execution_date", pd.Series([None] * len(d))), errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
            k = (t + "|" + sd + "|" + ed).astype(str)
            dup = int(k.duplicated(keep=False).sum())
            st = "WARN" if dup > 0 else "PASS"
            checks.append(
                _check(
                    check_id="idemp.signal_outcomes.dup_composite",
                    status=st,
                    baslik="signal_outcomes duplicate composite key",
                    neden="ticker+signal_date+execution_date üzerinden approximate duplicate kontrolü yapıldı.",
                    detay={"duplicate_count": dup, "rows": int(len(d))},
                    critical=False,
                )
            )

    # unified_position_decisions duplicate şüphesi
    if unified_pos_df is None or unified_pos_df.empty:
        checks.append(
            _check(
                check_id="idemp.unified_pos.bos",
                status="WARN",
                baslik="unified_position_decisions duplicate kontrolü",
                neden="unified_position_decisions boş; duplicate kontrolü yapılamadı.",
                detay={},
                critical=False,
            )
        )
    else:
        u = unified_pos_df.copy()
        if "signal_id" in u.columns:
            sid2 = u["signal_id"].astype(str).fillna("")
            dup2 = int(sid2[sid2.str.strip() != ""].duplicated(keep=False).sum())
            st2 = "WARN" if dup2 > 0 else "PASS"
            checks.append(
                _check(
                    check_id="idemp.unified_pos.dup_signal_id",
                    status=st2,
                    baslik="unified_position_decisions duplicate signal_id",
                    neden="signal_id üzerinden approximate duplicate kontrolü yapıldı.",
                    detay={"duplicate_count": dup2, "rows": int(len(u))},
                    critical=False,
                )
            )
        else:
            t = u.get("ticker", pd.Series([""] * len(u))).astype(str).str.upper().fillna("")
            sd = pd.to_datetime(u.get("signal_date", pd.Series([None] * len(u))), errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
            k = (t + "|" + sd).astype(str)
            dup2 = int(k.duplicated(keep=False).sum())
            st2 = "WARN" if dup2 > 0 else "PASS"
            checks.append(
                _check(
                    check_id="idemp.unified_pos.dup_ticker_signal_date",
                    status=st2,
                    baslik="unified_position_decisions duplicate ticker+signal_date",
                    neden="ticker+signal_date üzerinden approximate duplicate kontrolü yapıldı.",
                    detay={"duplicate_count": dup2, "rows": int(len(u))},
                    critical=False,
                )
            )

    return _section_status_from_checks(checks), checks


def _evaluate_config_control(*, project_root: Path) -> Tuple[str, List[Dict[str, Any]]]:
    checks: List[Dict[str, Any]] = []

    expected = project_root / "configs" / "baseline.yaml"
    checks.append(
        _check(
            check_id="cfg.expected_path",
            status="PASS" if expected.exists() else "WARN",
            baslik="Beklenen aktif config yolu",
            neden="Beklenen path rapora not edildi.",
            detay={"expected_active_config_path": str(expected)},
            critical=False,
        )
    )

    cfg_dir = project_root / "config"
    cfgs_dir = project_root / "configs"
    if cfg_dir.exists() and cfgs_dir.exists():
        checks.append(
            _check(
                check_id="cfg.dual_dir",
                status="WARN",
                baslik="config/ ve configs/ birlikte mevcut",
                neden="İki ayrı config kökü kafa karışıklığı/yanlış config riski yaratır.",
                detay={"config_dir": str(cfg_dir), "configs_dir": str(cfgs_dir)},
                critical=False,
            )
        )
    else:
        checks.append(
            _check(
                check_id="cfg.dual_dir",
                status="PASS",
                baslik="config/ ve configs/ birlikte mevcut",
                neden="Tek config kökü görünümü.",
                detay={"config_dir_exists": cfg_dir.exists(), "configs_dir_exists": cfgs_dir.exists()},
                critical=False,
            )
        )

    return _section_status_from_checks(checks), checks


def build_live_readiness_report(
    *,
    reports_dir: Path,
    state_dir: Optional[Path],
    stale_threshold_hours: float,
    history_lookback_runs: int,
    esikler: Optional[Esikler] = None,
) -> Dict[str, Any]:
    es = esikler or Esikler()
    paths = _resolve_paths(reports_dir=reports_dir, state_dir=state_dir)

    # Okumalar (graceful)
    unified_decision = _safe_read_json(Path(paths["unified_decision_json"]))
    monitoring_snapshot = _safe_read_json(Path(paths["monitoring_snapshot_json"]))
    outcome_summary = _safe_read_json(Path(paths["outcome_engine_summary_json"]))
    adaptive_state = _safe_read_json(Path(paths["adaptive_expand_state_json"]))

    pos_df = _safe_read_csv(Path(paths["unified_position_csv"]))
    execution_df = _safe_read_csv(Path(paths["execution_log_csv"])) if state_dir else pd.DataFrame()
    signal_outcomes_df = _safe_read_csv(Path(paths["signal_outcomes_csv"])) if state_dir else pd.DataFrame()

    history = _discover_history_files(reports_dir=reports_dir, history_lookback_runs=history_lookback_runs)

    sections: Dict[str, Any] = {}

    s1, c1 = _evaluate_data_lineage(paths=paths, outcome_summary=outcome_summary, esikler=es)
    sections["data_lineage"] = {"status": s1, "checks": c1}

    s2, c2 = _evaluate_adaptive_expand(adaptive_state=adaptive_state, history_paths=history)
    sections["adaptive_expand"] = {"status": s2, "checks": c2}

    s3, c3 = _evaluate_execution_quality(execution_log_df=execution_df, esikler=es)
    sections["execution_quality"] = {"status": s3, "checks": c3}

    s4, c4 = _evaluate_unified_stability(
        unified_decision=unified_decision,
        unified_history_paths=list(history.get("unified_decision") or []),
        pos_df=pos_df,
        esikler=es,
    )
    sections["unified_decision_stability"] = {"status": s4, "checks": c4}

    s5, c5 = _evaluate_expand_behavior(pos_df=pos_df, signal_outcomes_df=signal_outcomes_df)
    sections["expand_behavior"] = {"status": s5, "checks": c5}

    s6, c6 = _evaluate_monitoring_visibility(monitoring_snapshot=monitoring_snapshot)
    sections["monitoring_visibility"] = {"status": s6, "checks": c6}

    s7, c7 = _evaluate_stale_data_protection(project_root=_KOK, stale_threshold_hours=float(stale_threshold_hours))
    sections["stale_data_protection"] = {"status": s7, "checks": c7}

    s8, c8 = _evaluate_idempotency_consistency(signal_outcomes_df=signal_outcomes_df, unified_pos_df=pos_df)
    sections["idempotency_consistency"] = {"status": s8, "checks": c8}

    s9, c9 = _evaluate_config_control(project_root=_KOK)
    sections["config_control"] = {"status": s9, "checks": c9}

    # Özet sayımlar
    pass_count = 0
    warn_count = 0
    fail_count = 0
    critical_fails: List[Dict[str, Any]] = []
    all_checks: List[Dict[str, Any]] = []
    for sec in sections.values():
        for chk in sec.get("checks", []):
            all_checks.append(chk)
            st = str(chk.get("status") or "").upper()
            if st == "PASS":
                pass_count += 1
            elif st == "WARN":
                warn_count += 1
            elif st == "FAIL":
                fail_count += 1
                if bool(chk.get("critical")):
                    critical_fails.append(chk)

    # Final gate
    if critical_fails:
        overall = "NOT_READY"
    elif fail_count > 0:
        overall = "PARTIALLY_READY"
    elif warn_count > 0:
        overall = "PARTIALLY_READY"
    else:
        overall = "READY"

    blocking_issues = [
        {
            "id": x.get("id"),
            "baslik": x.get("baslik"),
            "neden": x.get("neden"),
            "detay": x.get("detay"),
        }
        for x in critical_fails
    ]

    recommended_actions: List[str] = []
    # Kısa aksiyon önerileri (tamamen advisory)
    if any(x.get("id") == "data.execution_log.var_mi" and x.get("status") == "FAIL" for x in all_checks):
        recommended_actions.append("Pipeline yürütme adımı çalışmış mı kontrol edin; execution_log üretimi kritik.")
    if any(x.get("id") == "data.signal_outcomes.var_mi" and x.get("status") == "FAIL" for x in all_checks):
        recommended_actions.append("Outcome engine adımı çalışmış mı kontrol edin; signal_outcomes üretimi kritik.")
    if any(x.get("id") == "mon.snapshot.var_mi" and x.get("status") == "FAIL" for x in all_checks):
        recommended_actions.append("Monitoring snapshot üretimini kontrol edin; observability gate için kritik.")
    if any(str(x.get("id") or "").startswith("stale.") and x.get("status") == "FAIL" for x in all_checks):
        recommended_actions.append("Bayat (stale) kritik dosyaları yenileyin veya threshold'u gözden geçirin.")
    if any(x.get("id") == "idemp.signal_outcomes.dup_signal_id" and x.get("status") == "WARN" for x in all_checks) or any(
        x.get("id") == "idemp.signal_outcomes.dup_composite" and x.get("status") == "WARN" for x in all_checks
    ):
        recommended_actions.append("signal_outcomes duplicate şüphesini inceleyin; idempotent upsert ve kaynak tekrarları kontrol edin.")
    if any(x.get("id") == "adaptive.state.no_data" and x.get("status") == "WARN" for x in all_checks):
        recommended_actions.append("Adaptive no_data sık ise outcome coverage ve sufficient_trade_count/lookup penceresini gözden geçirin.")
    if any(x.get("id") == "expand.final_capital.gt0_orani" and x.get("status") == "WARN" for x in all_checks):
        recommended_actions.append("Expand satırları sürekli sıfırlanıyorsa dynamic/adaptive faktörleri ve risk baskısını doğrulayın.")

    report: Dict[str, Any] = {
        "generated_at_utc": _now_iso(),
        "overall_status": overall,
        "summary": {"pass_count": pass_count, "warn_count": warn_count, "fail_count": fail_count},
        "sections": sections,
        "blocking_issues": blocking_issues,
        "recommended_actions": recommended_actions,
        "resolved_paths": {k: str(v) for k, v in paths.items()},
        "history_paths": {k: [str(p) for p in v] for k, v in history.items()},
        "notes": {
            "expected_active_config_path": str(_KOK / "configs" / "baseline.yaml"),
        },
    }
    return report


def render_markdown_report(report: Mapping[str, Any]) -> str:
    def _v(x: Any) -> str:
        if x is None:
            return "—"
        if isinstance(x, float):
            return f"{x:.6g}"
        return str(x)

    lines: List[str] = []
    lines.append("# Live Readiness Raporu")
    lines.append("")
    lines.append("## Yönetici özeti")
    lines.append("")
    lines.append(f"- **overall_status:** {_v(report.get('overall_status'))}")
    summ = report.get("summary") or {}
    lines.append(f"- **pass_count:** {_v(summ.get('pass_count'))}")
    lines.append(f"- **warn_count:** {_v(summ.get('warn_count'))}")
    lines.append(f"- **fail_count:** {_v(summ.get('fail_count'))}")
    lines.append(f"- **generated_at_utc:** {_v(report.get('generated_at_utc'))}")
    lines.append("")

    bi = report.get("blocking_issues") or []
    lines.append("## Blocking issues (kritik FAIL)")
    lines.append("")
    if not bi:
        lines.append("*Yok.*")
    else:
        for x in bi:
            lines.append(f"- **{_v(x.get('id'))}**: {_v(x.get('baslik'))} — {_v(x.get('neden'))}")
    lines.append("")

    ra = report.get("recommended_actions") or []
    lines.append("## Önerilen aksiyonlar")
    lines.append("")
    if not ra:
        lines.append("*Yok.*")
    else:
        for a in ra:
            lines.append(f"- {a}")
    lines.append("")

    lines.append("## Bölümler")
    lines.append("")
    secs = report.get("sections") or {}
    for sec_name, sec in secs.items():
        lines.append(f"### {sec_name}")
        lines.append("")
        lines.append(f"- **status:** {_v((sec or {}).get('status'))}")
        lines.append("")
        checks = (sec or {}).get("checks") or []
        if not checks:
            lines.append("*Check yok.*")
            lines.append("")
            continue
        lines.append("| id | status | critical | başlık | neden |")
        lines.append("|---|---|---:|---|---|")
        for c in checks:
            lines.append(
                f"| {str(c.get('id') or '')} | {str(c.get('status') or '')} | {1 if c.get('critical') else 0} | {str(c.get('baslik') or '')} | {str(c.get('neden') or '')} |"
            )
        lines.append("")

    lines.append("## Path çözümleme")
    lines.append("")
    rp = report.get("resolved_paths") or {}
    for k, v in rp.items():
        lines.append(f"- **{k}:** `{_v(v)}`")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live readiness checklist değerlendirme aracı.")
    p.add_argument("--reports-dir", type=str, default="reports", help="Reports klasörü.")
    p.add_argument("--state-dir", type=str, default=None, help="State klasörü (örn. outputs/paper_trading_pipeline).")
    p.add_argument("--stale-threshold-hours", type=float, default=24.0, help="Bayat (stale) eşik saati.")
    p.add_argument("--history-lookback-runs", type=int, default=20, help="History analiz penceresi.")
    p.add_argument("--output-json", type=str, default=None, help="JSON çıktı yolu (varsayılan: reports/live_readiness_report.json).")
    p.add_argument("--output-md", type=str, default=None, help="MD çıktı yolu (varsayılan: reports/live_readiness_report.md).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    reports_dir = Path(args.reports_dir)
    state_dir = Path(args.state_dir) if args.state_dir else None
    reports_dir.mkdir(parents=True, exist_ok=True)

    report = build_live_readiness_report(
        reports_dir=reports_dir,
        state_dir=state_dir,
        stale_threshold_hours=float(args.stale_threshold_hours),
        history_lookback_runs=int(args.history_lookback_runs),
    )

    out_json = Path(args.output_json) if args.output_json else (reports_dir / "live_readiness_report.json")
    out_md = Path(args.output_md) if args.output_md else (reports_dir / "live_readiness_report.md")
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    out_md.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"Yazıldı: {out_json}")  # noqa: T201
    print(f"Yazıldı: {out_md}")  # noqa: T201
    print(f"Sonuç: {report.get('overall_status')}")  # noqa: T201


if __name__ == "__main__":
    main()

