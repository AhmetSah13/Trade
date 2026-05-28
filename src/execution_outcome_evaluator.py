# -*- coding: utf-8 -*-
"""
Execution → outcome değerlendirme dataseti (analytics).

Amaç:
- Sinyal özellikleri + risk + unified karar + execution + outcome katmanını tek bir tabloda birleştirmek
- Trading davranışını değiştirmeden, ML/evaluation için veri hazırlamak
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

BUNDLE_STATUS_HEALTHY = "healthy"
BUNDLE_STATUS_WARNING = "warning"
BUNDLE_STATUS_MIXED = "mixed_state_detected"
EVALUATOR_BUNDLE_MTIME_THRESHOLD_SECONDS = 60.0
EVALUATOR_BUNDLE_HEALTH_REPORT = "evaluator_bundle_health.json"
EVALUATOR_BUNDLE_SKIP_ON_MIXED_STATE_DEFAULT = False

_STATE_BUNDLE_FILES: Sequence[Tuple[str, str, str]] = (
    ("latest_signals", "state", "latest_signals.csv"),
    ("latest_risk_checks", "state", "latest_risk_checks.csv"),
    ("order_log", "state", "order_log.csv"),
    ("execution_log", "state", "execution_log.csv"),
    ("signal_outcomes", "state", "signal_outcomes.csv"),
    ("unified_decision", "reports", "unified_decision.json"),
    ("unified_position_decisions", "reports", "unified_position_decisions.csv"),
)


def load_optional_csv(path: Path) -> pd.DataFrame:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return pd.DataFrame()
    except OSError:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def load_optional_json(path: Path) -> Dict[str, Any]:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return {}
    except OSError:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _file_mtime_utc(path: Path) -> Optional[datetime]:
    try:
        if not path.exists():
            return None
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    except OSError:
        return None


def _iso_or_none(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value is not None else None


def _read_signal_dates_from_csv(path: Path) -> Tuple[List[str], bool]:
    df = load_optional_csv(path)
    if df.empty:
        return [], False
    if "signal_date" not in df.columns:
        return [], False
    dates = _safe_to_date_str_series(df["signal_date"]).dropna().astype(str)
    clean = sorted({d for d in dates.tolist() if d and d.lower() not in ("none", "nat", "nan")})
    return clean, True


def _add_bundle_issue(
    *,
    issues: List[Dict[str, Any]],
    file_issues: List[str],
    code: str,
    severity: str,
    path: Path,
    message: str,
) -> None:
    file_issues.append(code)
    issues.append(
        {
            "code": code,
            "severity": severity,
            "path": str(path),
            "message": message,
        }
    )


def _resolve_bundle_path(*, role: str, location: str, filename: str, state_dir: Path, reports_dir: Path) -> Path:
    del role
    base = state_dir if location == "state" else reports_dir
    return base / filename


def _status_from_issues(issues: Sequence[Mapping[str, Any]]) -> str:
    severities = {str(i.get("severity") or "") for i in issues}
    if "mixed" in severities:
        return BUNDLE_STATUS_MIXED
    if issues:
        return BUNDLE_STATUS_WARNING
    return BUNDLE_STATUS_HEALTHY


def _current_outcome_coverage(
    *,
    outcomes_path: Path,
    latest_signal_dates: Sequence[str],
) -> Tuple[int, int, float]:
    outcomes = load_optional_csv(outcomes_path)
    latest_set = {str(d) for d in latest_signal_dates if str(d)}
    if outcomes.empty or "signal_date" not in outcomes.columns or not latest_set:
        return 0, 0, 0.0
    date_series = _safe_to_date_str_series(outcomes["signal_date"])
    current_rows = int(date_series.isin(latest_set).sum())
    total_rows = int(len(outcomes))
    coverage = float(current_rows / total_rows) if total_rows > 0 else 0.0
    return current_rows, total_rows, coverage


def _bundle_recommendations(status: str, issues: Sequence[Mapping[str, Any]]) -> List[str]:
    if status == BUNDLE_STATUS_HEALTHY:
        return ["Bundle inputs look consistent enough for evaluator generation."]
    recs: List[str] = []
    codes = {str(i.get("code") or "") for i in issues}
    if any(c.startswith("stale_mtime") for c in codes):
        recs.append("Refresh risk/execution/outcome/unified artifacts in the same run as latest_signals before trusting evaluator metrics.")
    if any("date_mismatch" in c or "dataset_signal_date_mismatch" == c for c in codes):
        recs.append("Verify signal_date sets across latest_signals, execution artifacts, outcomes, and evaluator dataset.")
    if "missing_file" in codes:
        recs.append("Missing optional evaluator inputs are allowed, but downstream coverage metrics should be interpreted as partial.")
    if "lineage_weak_no_signal_date" in codes:
        recs.append("Add or preserve signal_date/run lineage in latest_risk_checks to make risk decisions auditable.")
    if not recs:
        recs.append("Review evaluator bundle health issues before using analytics for tuning decisions.")
    return recs


def build_evaluator_bundle_health(
    *,
    state_dir: Path | str,
    reports_dir: Path | str = "reports",
    mtime_threshold_seconds: float = EVALUATOR_BUNDLE_MTIME_THRESHOLD_SECONDS,
    evaluator_dataset_df: Optional[pd.DataFrame] = None,
    should_skip_on_mixed_state: bool = EVALUATOR_BUNDLE_SKIP_ON_MIXED_STATE_DEFAULT,
) -> Dict[str, Any]:
    """
    Evaluator input bundle'ının aynı run'a ait olma ihtimalini kontrol eder.

    Bu fonksiyon trading davranışını değiştirmez; sadece lineage/freshness riskini
    görünür kılan deterministik bir sağlık raporu üretir.
    """
    state_dir = Path(state_dir)
    reports_dir = Path(reports_dir)
    issues: List[Dict[str, Any]] = []
    checked_files: List[Dict[str, Any]] = []

    latest_path = state_dir / "latest_signals.csv"
    latest_mtime = _file_mtime_utc(latest_path)
    latest_signal_dates, latest_has_signal_date = _read_signal_dates_from_csv(latest_path)
    latest_signal_date_set = set(latest_signal_dates)

    for role, location, filename in _STATE_BUNDLE_FILES:
        path = _resolve_bundle_path(role=role, location=location, filename=filename, state_dir=state_dir, reports_dir=reports_dir)
        exists = path.exists()
        mtime = _file_mtime_utc(path)
        file_issues: List[str] = []
        signal_dates: List[str] = []
        has_signal_date = False

        if not exists:
            _add_bundle_issue(
                issues=issues,
                file_issues=file_issues,
                code="missing_file",
                severity="warning",
                path=path,
                message=f"{role} is missing; evaluator treats this input as optional/empty.",
            )
        else:
            suffix = path.suffix.lower()
            if suffix == ".csv":
                signal_dates, has_signal_date = _read_signal_dates_from_csv(path)
                if role == "latest_risk_checks":
                    if not has_signal_date:
                        _add_bundle_issue(
                            issues=issues,
                            file_issues=file_issues,
                            code="lineage_weak_no_signal_date",
                            severity="warning",
                            path=path,
                            message="latest_risk_checks.csv has no signal_date column, so risk rows cannot be strongly tied to latest_signals signal_date.",
                        )
                    elif latest_signal_date_set and set(signal_dates) != latest_signal_date_set:
                        _add_bundle_issue(
                            issues=issues,
                            file_issues=file_issues,
                            code="latest_risk_checks_signal_date_mismatch",
                            severity="warning",
                            path=path,
                            message=(
                                f"latest_risk_checks signal_dates={signal_dates} "
                                f"do not match latest_signals signal_dates={latest_signal_dates}."
                            ),
                        )
                elif role in {"order_log", "execution_log", "unified_position_decisions"} and latest_signal_date_set and has_signal_date:
                    if set(signal_dates) != latest_signal_date_set:
                        _add_bundle_issue(
                            issues=issues,
                            file_issues=file_issues,
                            code="signal_date_mismatch",
                            severity="mixed",
                            path=path,
                            message=f"{role} signal_dates={signal_dates} do not match latest_signals signal_dates={latest_signal_dates}.",
                        )
                elif role == "signal_outcomes" and latest_signal_date_set and has_signal_date:
                    overlap = set(signal_dates) & latest_signal_date_set
                    if not overlap:
                        _add_bundle_issue(
                            issues=issues,
                            file_issues=file_issues,
                            code="current_signal_outcome_coverage_missing",
                            severity="warning",
                            path=path,
                            message=f"signal_outcomes historical store has no rows for latest_signals signal_dates={latest_signal_dates}.",
                        )
                    elif set(signal_dates) != latest_signal_date_set:
                        _add_bundle_issue(
                            issues=issues,
                            file_issues=file_issues,
                            code="historical_signal_dates_present",
                            severity="warning",
                            path=path,
                            message=f"signal_outcomes is treated as a historical lookup store; historical signal_dates={signal_dates}.",
                        )
                        current_rows, total_rows, coverage = _current_outcome_coverage(
                            outcomes_path=path,
                            latest_signal_dates=latest_signal_dates,
                        )
                        if current_rows <= 0:
                            _add_bundle_issue(
                                issues=issues,
                                file_issues=file_issues,
                                code="current_signal_outcome_coverage_missing",
                                severity="warning",
                                path=path,
                                message="signal_outcomes has no current signal_date rows for evaluator lookup.",
                            )
                        elif coverage < 0.5:
                            _add_bundle_issue(
                                issues=issues,
                                file_issues=file_issues,
                                code="current_signal_outcome_coverage_low",
                                severity="warning",
                                path=path,
                                message=(
                                    f"signal_outcomes current-date row coverage is limited "
                                    f"(current_rows={current_rows}, total_rows={total_rows}, ratio={coverage:.3f})."
                                ),
                            )
            if latest_mtime is not None and mtime is not None and role != "latest_signals":
                age_seconds = (latest_mtime - mtime).total_seconds()
                if age_seconds > float(mtime_threshold_seconds):
                    if role == "signal_outcomes":
                        _add_bundle_issue(
                            issues=issues,
                            file_issues=file_issues,
                            code="historical_store_not_recent",
                            severity="warning",
                            path=path,
                            message=(
                                f"signal_outcomes is a historical lookup store and is older than latest_signals "
                                f"by {age_seconds:.3f}s (threshold={float(mtime_threshold_seconds):.3f}s)."
                            ),
                        )
                        continue
                    _add_bundle_issue(
                        issues=issues,
                        file_issues=file_issues,
                        code="stale_mtime_vs_latest_signals",
                        severity="mixed",
                        path=path,
                        message=(
                            f"{role} is older than latest_signals by {age_seconds:.3f}s "
                            f"(threshold={float(mtime_threshold_seconds):.3f}s)."
                        ),
                    )

        age_vs_latest: Optional[float] = None
        if latest_mtime is not None and mtime is not None:
            age_vs_latest = round((latest_mtime - mtime).total_seconds(), 3)

        checked_files.append(
            {
                "role": role,
                "path": str(path),
                "exists": bool(exists),
                "mtime": _iso_or_none(mtime),
                "age_seconds_vs_latest_signals": age_vs_latest,
                "signal_dates": signal_dates,
                "has_signal_date": bool(has_signal_date),
                "issues": file_issues,
            }
        )

    if latest_path.exists() and not latest_has_signal_date:
        _add_bundle_issue(
            issues=issues,
            file_issues=checked_files[0]["issues"],
            code="latest_signals_missing_signal_date",
            severity="mixed",
            path=latest_path,
            message="latest_signals.csv exists but has no signal_date column.",
        )

    if evaluator_dataset_df is not None and latest_signal_date_set:
        if evaluator_dataset_df.empty or "signal_date" not in evaluator_dataset_df.columns:
            dataset_dates: List[str] = []
        else:
            dataset_dates = sorted(
                {
                    d
                    for d in _safe_to_date_str_series(evaluator_dataset_df["signal_date"]).dropna().astype(str).tolist()
                    if d and d.lower() not in ("none", "nat", "nan")
                }
            )
        if set(dataset_dates) != latest_signal_date_set:
            issues.append(
                {
                    "code": "dataset_signal_date_mismatch",
                    "severity": "mixed",
                    "path": str(reports_dir / "execution_outcome_evaluation_dataset.csv"),
                    "message": f"Evaluator dataset signal_dates={dataset_dates} do not match latest_signals signal_dates={latest_signal_dates}.",
                }
            )

    status = _status_from_issues(issues)
    should_skip = bool(should_skip_on_mixed_state and status == BUNDLE_STATUS_MIXED)
    return {
        "status": status,
        "generated_at_utc": _now_utc_iso(),
        "state_dir": str(state_dir),
        "reports_dir": str(reports_dir),
        "latest_signals_mtime": _iso_or_none(latest_mtime),
        "mtime_threshold_seconds": float(mtime_threshold_seconds),
        "checked_files": checked_files,
        "issues": issues,
        "recommendations": _bundle_recommendations(status, issues),
        "should_skip_evaluator": should_skip,
    }


def write_evaluator_bundle_health_report(
    *,
    bundle_health: Mapping[str, Any],
    reports_dir: Path | str = "reports",
) -> Path:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / EVALUATOR_BUNDLE_HEALTH_REPORT
    out_path.write_text(json.dumps(dict(bundle_health), ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return out_path


def evaluator_bundle_summary_fields(
    *,
    bundle_health: Optional[Mapping[str, Any]],
    bundle_health_report_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    if not bundle_health:
        return {
            "bundle_health_status": "unknown",
            "bundle_health_issue_count": 0,
            "bundle_health_should_skip": False,
            "bundle_health_report_path": str(bundle_health_report_path) if bundle_health_report_path else None,
        }
    issues = bundle_health.get("issues") or []
    return {
        "bundle_health_status": bundle_health.get("status", "unknown"),
        "bundle_health_issue_count": int(len(issues)) if isinstance(issues, list) else 0,
        "bundle_health_should_skip": bool(bundle_health.get("should_skip_evaluator", False)),
        "bundle_health_report_path": str(bundle_health_report_path) if bundle_health_report_path else None,
    }


def _upper_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper()


def _safe_to_date_str_series(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(s, errors="coerce")
    out = dt.dt.date.astype(str)
    out = out.where(dt.notna(), None)
    return out


def _coerce_bool(v: Any) -> Optional[bool]:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    try:
        sv = str(v).strip().lower()
    except Exception:  # noqa: BLE001
        return None
    if sv in ("true", "1", "yes", "y", "t"):
        return True
    if sv in ("false", "0", "no", "n", "f"):
        return False
    return None


def _normalize_enum_upper(v: Any) -> Optional[str]:
    if v is None:
        return None
    try:
        s = str(v).strip()
    except Exception:  # noqa: BLE001
        return None
    if not s:
        return None
    return s.upper()


def normalize_text_value(v: Any, *, max_len: Optional[int] = None) -> Optional[str]:
    """
    - trim + lowercase
    - boş string -> None
    - çok uzun -> kırp
    """
    if v is None:
        return None
    try:
        s = str(v).strip()
    except Exception:  # noqa: BLE001
        return None
    if not s or s.lower() in ("nan", "none", "null"):
        return None
    s = s.lower()
    if max_len is not None and max_len > 0 and len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s


def _safe_numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    if df is None or df.empty or col not in df.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def bucket_ranking_score(v: Any) -> str:
    """
    ranking_score bucket:
    missing, <=20, 21-40, 41-60, 61-80, 81+
    """
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "missing"
        x = float(v)
    except Exception:  # noqa: BLE001
        return "missing"
    if x <= 20:
        return "<=20"
    if x <= 40:
        return "21-40"
    if x <= 60:
        return "41-60"
    if x <= 80:
        return "61-80"
    return "81+"


def bucket_capital_multiplier(v: Any) -> str:
    """
    capital_multiplier bucket:
    missing, 0, 0-0.25, 0.25-0.5, 0.5-1.0, 1.0+
    """
    try:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "missing"
        x = float(v)
    except Exception:  # noqa: BLE001
        return "missing"
    if abs(x) <= 1e-12:
        return "0"
    if x < 0.25:
        return "0-0.25"
    if x < 0.5:
        return "0.25-0.5"
    if x < 1.0:
        return "0.5-1.0"
    return "1.0+"


def compute_presence_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # has_execution: execution ile ilgili alanlardan en az biri doluysa
    exec_cols = ["execution_status", "execution_price", "filled_qty", "fill_ratio", "actual_execution_date"]
    has_exec = pd.Series(False, index=out.index)
    for c in exec_cols:
        if c in out.columns:
            has_exec = has_exec | out[c].notna()
    out["has_execution"] = has_exec.astype(bool)

    out_cols = ["outcome_status", "realized_return", "forward_return_1d", "forward_return_3d", "forward_return_5d"]
    has_out = pd.Series(False, index=out.index)
    for c in out_cols:
        if c in out.columns:
            has_out = has_out | out[c].notna()
    out["has_outcome"] = has_out.astype(bool)

    out["has_realized_return"] = _safe_numeric_series(out, "realized_return").notna() if "realized_return" in out.columns else False
    out["has_forward_return_5d"] = _safe_numeric_series(out, "forward_return_5d").notna() if "forward_return_5d" in out.columns else False
    return out


def compute_blocker_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    risk_dec = out.get("risk_decision")
    uni_st = out.get("unified_status")
    pos_st = out.get("position_decision_status")
    out_st = out.get("outcome_status")

    out["is_rejected_by_risk"] = (risk_dec.astype(str).str.upper() == "REJECT") if risk_dec is not None else False
    out["is_approved_by_risk"] = (risk_dec.astype(str).str.upper() == "APPROVE") if risk_dec is not None else False
    out["is_blocked_unified"] = (uni_st.astype(str).str.upper() == "BLOCK") if uni_st is not None else False
    out["is_reduced_unified"] = (uni_st.astype(str).str.upper() == "REDUCE") if uni_st is not None else False
    out["is_reduced_by_position"] = (pos_st.astype(str).str.upper() == "REDUCE") if pos_st is not None else False
    out["is_allowed_position"] = (pos_st.astype(str).str.upper() == "ALLOW") if pos_st is not None else False

    out["is_failed_outcome"] = (out_st.astype(str).str.lower() == "failed") if out_st is not None else False
    out["is_success_outcome"] = (out_st.astype(str).str.lower() == "success") if out_st is not None else False

    # Normalized reasons
    out["normalized_risk_reason"] = out.get("risk_reason").map(lambda x: normalize_text_value(x, max_len=160)) if "risk_reason" in out.columns else None
    out["normalized_unified_reason"] = out.get("unified_notes").map(lambda x: normalize_text_value(x, max_len=160)) if "unified_notes" in out.columns else None
    out["normalized_position_reason"] = out.get("position_decision_reason").map(lambda x: normalize_text_value(x, max_len=160)) if "position_decision_reason" in out.columns else None

    # Risk reject semantic relabel (analytics only)
    risk_reject_class: List[str] = []
    is_cap: List[bool] = []
    is_true: List[bool] = []
    for i in range(len(out)):
        rd = str(out.at[i, "risk_decision"]).strip().upper() if "risk_decision" in out.columns else ""
        rr = str(out.at[i, "normalized_risk_reason"]).strip().lower() if "normalized_risk_reason" in out.columns else ""
        if rd == "REJECT":
            if rr == "max_positions_reached":
                risk_reject_class.append("portfolio_capacity_reject")
                is_cap.append(True)
                is_true.append(False)
            else:
                risk_reject_class.append("true_risk_reject")
                is_cap.append(False)
                is_true.append(True)
        else:
            risk_reject_class.append("not_reject")
            is_cap.append(False)
            is_true.append(False)
    out["risk_reject_class"] = risk_reject_class
    out["is_portfolio_capacity_reject"] = [bool(x) for x in is_cap]
    out["is_true_risk_reject"] = [bool(x) for x in is_true]

    # Buckets
    out["ranking_score_bucket"] = out.get("ranking_score").map(bucket_ranking_score) if "ranking_score" in out.columns else "missing"
    out["capital_multiplier_bucket"] = out.get("capital_multiplier").map(bucket_capital_multiplier) if "capital_multiplier" in out.columns else "missing"

    # primary_blocker precedence
    primary: List[str] = []
    primary_detail: List[str] = []
    for i in range(len(out)):
        if bool(out.at[i, "is_blocked_unified"]) if "is_blocked_unified" in out.columns else False:
            primary.append("unified_block")
            primary_detail.append("unified_block")
            continue
        if bool(out.at[i, "is_rejected_by_risk"]) if "is_rejected_by_risk" in out.columns else False:
            primary.append("risk_reject")
            primary_detail.append(str(out.at[i, "risk_reject_class"]) if "risk_reject_class" in out.columns else "risk_reject")
            continue
        if bool(out.at[i, "is_reduced_by_position"]) if "is_reduced_by_position" in out.columns else False:
            primary.append("position_reduce")
            primary_detail.append("position_reduce")
            continue
        if not bool(out.at[i, "has_execution"]) if "has_execution" in out.columns else True:
            primary.append("no_execution_unknown_gate")
            primary_detail.append("no_execution_unknown_gate")
            continue
        primary.append("not_blocked")
        primary_detail.append("not_blocked")
    out["primary_blocker"] = primary
    out["primary_blocker_detail"] = primary_detail
    return out


def build_distribution_counts(df: pd.DataFrame, col: str) -> Dict[str, int]:
    if df is None or df.empty or col not in df.columns:
        return {}
    v = df[col].fillna("NA").astype(str).value_counts()
    return {str(k): int(vv) for k, vv in v.to_dict().items()}


def _safe_numeric_stats(series: pd.Series) -> Dict[str, Any]:
    s = pd.to_numeric(series, errors="coerce") if series is not None else pd.Series(dtype=float)
    s = s.dropna()
    if s.empty:
        return {"non_null_count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "non_null_count": int(len(s)),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "min": float(s.min()),
        "max": float(s.max()),
    }


def build_group_return_stats(df: pd.DataFrame, group_col: str, value_col: str) -> Dict[str, Any]:
    if df is None or df.empty or group_col not in df.columns or value_col not in df.columns:
        return {}
    out: Dict[str, Any] = {}
    for g, sub in df.groupby(df[group_col].fillna("NA").astype(str), dropna=False):
        out[str(g)] = {
            "count": int(len(sub)),
            **_safe_numeric_stats(sub[value_col]),
        }
    return out


def build_execution_rate_stats(df: pd.DataFrame, group_col: str) -> Dict[str, Any]:
    if df is None or df.empty or group_col not in df.columns or "has_execution" not in df.columns:
        return {}
    out: Dict[str, Any] = {}
    for g, sub in df.groupby(df[group_col].fillna("NA").astype(str), dropna=False):
        rc = int(len(sub))
        ex = int(sub["has_execution"].fillna(False).astype(bool).sum())
        out[str(g)] = {"row_count": rc, "executed_count": ex, "execution_rate": float(ex / rc) if rc > 0 else 0.0}
    return out


def build_top_value_counts(df: pd.DataFrame, col: str, *, top_n: int = 10, max_len: int = 160) -> List[Dict[str, Any]]:
    if df is None or df.empty or col not in df.columns:
        return []
    s = df[col].map(lambda x: normalize_text_value(x, max_len=max_len)).dropna()
    if s.empty:
        return []
    vc = s.value_counts().head(top_n)
    return [{"value": str(k), "count": int(v)} for k, v in vc.to_dict().items()]


def build_feature_coverage(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Any]:
    if df is None or df.empty:
        return {}
    out: Dict[str, Any] = {}
    total = int(len(df))
    for c in feature_cols:
        if c not in df.columns:
            continue
        nn = int(pd.to_numeric(df[c], errors="coerce").notna().sum())
        out[c] = {"non_null_count": nn, "coverage_ratio": float(nn / total) if total > 0 else 0.0}
    return out


def _dedupe_unified_position_decisions(df: pd.DataFrame) -> pd.DataFrame:
    """
    `unified_position_decisions.csv` ticker+signal_date bazında tekilleştirilir.
    Aynı ticker/gün birden fazla satır varsa (örn. aynı ticker farklı strateji), en yüksek final_capital seçilir.
    """
    if df.empty:
        return df
    out = df.copy()
    if "ticker" in out.columns:
        out["ticker"] = _upper_series(out["ticker"])
    if "signal_date" in out.columns:
        out["_signal_date_key"] = _safe_to_date_str_series(out["signal_date"])
    else:
        out["_signal_date_key"] = None

    if "final_capital" in out.columns:
        out["_final_capital_num"] = pd.to_numeric(out["final_capital"], errors="coerce").fillna(0.0)
    else:
        out["_final_capital_num"] = 0.0

    if "reasons" in out.columns:
        out["reasons"] = out["reasons"].astype(str)

    out = out.sort_values(["ticker", "_signal_date_key", "_final_capital_num"], ascending=[True, True, False])
    out = out.groupby(["ticker", "_signal_date_key"], dropna=False).head(1).reset_index(drop=True)
    out = out.drop(columns=["_final_capital_num"], errors="ignore")
    return out


def _extract_unified_globals(unified_payload: Mapping[str, Any]) -> Dict[str, Any]:
    final = unified_payload.get("final") if isinstance(unified_payload.get("final"), Mapping) else {}
    return {
        "unified_status": final.get("status"),
        "allow_new_trades": _coerce_bool(final.get("allow_new_trades")),
        "allow_position_increase": _coerce_bool(final.get("allow_position_increase")),
        "capital_multiplier": final.get("capital_multiplier"),
        "unified_notes": "; ".join(final.get("notes") or []) if isinstance(final.get("notes"), list) else final.get("notes"),
    }


def build_execution_outcome_evaluation_dataset(
    *,
    state_dir: Path | str,
    reports_dir: Path | str = "reports",
) -> pd.DataFrame:
    state_dir = Path(state_dir)
    reports_dir = Path(reports_dir)

    sig = load_optional_csv(state_dir / "latest_signals.csv")
    risk = load_optional_csv(state_dir / "latest_risk_checks.csv")
    uni_pos = load_optional_csv(reports_dir / "unified_position_decisions.csv")
    order = load_optional_csv(state_dir / "order_log.csv")
    exec_df = load_optional_csv(state_dir / "execution_log.csv")
    outcomes = load_optional_csv(state_dir / "signal_outcomes.csv")
    unified = load_optional_json(reports_dir / "unified_decision.json")

    globals_row = _extract_unified_globals(unified)

    # ---- Base dataframe (1 satır / sinyal adayı) ----
    if not sig.empty:
        base = sig.copy()
        if "ticker" in base.columns:
            base["ticker"] = _upper_series(base["ticker"])
        if "signal_date" in base.columns:
            base["_signal_date_key"] = _safe_to_date_str_series(base["signal_date"])
        else:
            base["_signal_date_key"] = None
    elif not uni_pos.empty:
        base = uni_pos.copy()
        if "ticker" in base.columns:
            base["ticker"] = _upper_series(base["ticker"])
        base["_signal_date_key"] = _safe_to_date_str_series(base["signal_date"]) if "signal_date" in base.columns else None
    elif not risk.empty:
        base = risk.copy()
        if "ticker" in base.columns:
            base["ticker"] = _upper_series(base["ticker"])
        base["_signal_date_key"] = None
    else:
        base = pd.DataFrame(columns=["signal_id", "ticker", "signal_date"])
        base["_signal_date_key"] = None

    # ---- Risk layer merge (ticker + strategy_name mümkünse) ----
    if not risk.empty and "ticker" in risk.columns:
        r = risk.copy()
        r["ticker"] = _upper_series(r["ticker"])
        risk_cols = {
            "decision": "risk_decision",
            "reason": "risk_reason",
            "position_weight_assumed": "position_weight_assumed",
        }
        for src, dst in risk_cols.items():
            if src in r.columns and dst != src:
                r[dst] = r[src]
        keys = ["ticker"]
        if "strategy_name" in r.columns and "strategy_name" in base.columns:
            keys = ["ticker", "strategy_name"]
        r = r.drop_duplicates(subset=keys)
        base = base.merge(r[keys + [c for c in ("risk_decision", "risk_reason", "position_weight_assumed") if c in r.columns]], on=keys, how="left")

    # ---- Unified position decisions merge (ticker + signal_date) ----
    if not uni_pos.empty and "ticker" in uni_pos.columns:
        up = _dedupe_unified_position_decisions(uni_pos)
        if "_signal_date_key" not in up.columns:
            up["_signal_date_key"] = _safe_to_date_str_series(up["signal_date"]) if "signal_date" in up.columns else None
        merge_cols = {}
        if "status" in up.columns:
            merge_cols["status"] = "position_decision_status"
        if "reasons" in up.columns:
            merge_cols["reasons"] = "position_decision_reason"
        if "capital_multiplier" in up.columns:
            merge_cols["capital_multiplier"] = "position_capital_multiplier"
        if "final_capital" in up.columns:
            merge_cols["final_capital"] = "final_capital"
        if "signal_quality_band" in up.columns:
            merge_cols["signal_quality_band"] = "signal_quality_band"

        keep = ["ticker", "_signal_date_key"] + [k for k in merge_cols.keys()]
        up2 = up[keep].copy()
        for src, dst in merge_cols.items():
            up2[dst] = up2[src]
        up2 = up2.drop(columns=list(merge_cols.keys()), errors="ignore")
        base = base.merge(up2, on=["ticker", "_signal_date_key"], how="left")

    # ---- Global unified fields ----
    for k, v in globals_row.items():
        base[k] = v

    # ---- Order / execution merge (ticker + signal_date + strategy_name) ----
    def _prep_exec_like(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        out = df.copy()
        if "ticker" in out.columns:
            out["ticker"] = _upper_series(out["ticker"])
        if "signal_date" in out.columns:
            out["_signal_date_key"] = _safe_to_date_str_series(out["signal_date"])
        else:
            out["_signal_date_key"] = None
        return out

    order_p = _prep_exec_like(order)
    exec_p = _prep_exec_like(exec_df)

    join_keys = ["ticker", "_signal_date_key"]
    if "strategy_name" in base.columns and "strategy_name" in order_p.columns and "strategy_name" in exec_p.columns:
        join_keys = ["ticker", "_signal_date_key", "strategy_name"]

    if not order_p.empty and all(k in order_p.columns for k in join_keys):
        o = order_p.drop_duplicates(subset=join_keys).copy()
        base = base.merge(o[join_keys + [c for c in o.columns if c in ("order_status", "order_type", "requested_shares", "estimated_notional")]], on=join_keys, how="left")
    if not exec_p.empty and all(k in exec_p.columns for k in join_keys):
        e = exec_p.drop_duplicates(subset=join_keys).copy()
        # normalize names
        if "fill_price" in e.columns:
            e["execution_price"] = e["fill_price"]
        elif "effective_fill_price" in e.columns:
            e["execution_price"] = e["effective_fill_price"]
        if "filled_shares" in e.columns:
            e["filled_qty"] = e["filled_shares"]
        if "filled_qty" in e.columns:
            e["filled_qty"] = pd.to_numeric(e["filled_qty"], errors="coerce")
        if "execution_fill_ratio" in e.columns:
            e["fill_ratio"] = pd.to_numeric(e["execution_fill_ratio"], errors="coerce")
        base = base.merge(
            e[join_keys + [c for c in ("execution_status", "execution_price", "filled_qty", "fill_ratio") if c in e.columns]],
            on=join_keys,
            how="left",
        )

    base["order_created"] = base["order_status"].notna() if "order_status" in base.columns else False
    base["execution_created"] = base["execution_status"].notna() if "execution_status" in base.columns else False

    # ---- Outcomes merge (signal_id öncelikli) ----
    if not outcomes.empty:
        outc = outcomes.copy()
        if "ticker" in outc.columns:
            outc["ticker"] = _upper_series(outc["ticker"])
        if "signal_date" in outc.columns:
            outc["_signal_date_key"] = _safe_to_date_str_series(outc["signal_date"])
        else:
            outc["_signal_date_key"] = None

        if "updated_at_utc" in outc.columns:
            outc["_updated_ts"] = pd.to_datetime(outc["updated_at_utc"], errors="coerce")
        else:
            outc["_updated_ts"] = pd.NaT

        # signal_id varsa tekilleştir
        if "signal_id" in outc.columns and outc["signal_id"].notna().any() and "signal_id" in base.columns:
            o2 = outc.sort_values("_updated_ts").groupby(["signal_id"], dropna=False).tail(1)
            base = base.merge(
                o2[
                    ["signal_id"]
                    + [
                        c
                        for c in (
                            "outcome_status",
                            "realized_return",
                            "forward_return_1d",
                            "forward_return_3d",
                            "forward_return_5d",
                            "mfe",
                            "mae",
                            "holding_days",
                            "close_reason",
                            "no_execution_reason",
                            "global_block_reason",
                            "edge_block_reason",
                        )
                        if c in o2.columns
                    ]
                ],
                on=["signal_id"],
                how="left",
            )
        else:
            o2 = outc.sort_values("_updated_ts").groupby(["ticker", "_signal_date_key"], dropna=False).tail(1)
            base = base.merge(
                o2[
                    ["ticker", "_signal_date_key"]
                    + [
                        c
                        for c in (
                            "outcome_status",
                            "realized_return",
                            "forward_return_1d",
                            "forward_return_3d",
                            "forward_return_5d",
                            "mfe",
                            "mae",
                            "holding_days",
                            "close_reason",
                            "no_execution_reason",
                            "global_block_reason",
                            "edge_block_reason",
                        )
                        if c in o2.columns
                    ]
                ],
                on=["ticker", "_signal_date_key"],
                how="left",
            )

    # ---- Normalize / required columns ----
    if "signal_date" not in base.columns and "_signal_date_key" in base.columns:
        base["signal_date"] = base["_signal_date_key"]

    # ---- V2 derived columns ----
    base["risk_decision"] = base.get("risk_decision").map(_normalize_enum_upper) if "risk_decision" in base.columns else base.get("risk_decision")
    base["unified_status"] = base.get("unified_status").map(_normalize_enum_upper) if "unified_status" in base.columns else base.get("unified_status")
    base["position_decision_status"] = base.get("position_decision_status").map(_normalize_enum_upper) if "position_decision_status" in base.columns else base.get("position_decision_status")
    base["execution_status"] = base.get("execution_status").map(_normalize_enum_upper) if "execution_status" in base.columns else base.get("execution_status")

    base = compute_presence_flags(base)
    base = compute_blocker_columns(base)

    # standard column order (best-effort)
    preferred = [
        "signal_id",
        "ticker",
        "signal_date",
        "strategy_name",
        "signal_quality_band",
        "ranking_score",
        "breakout_strength",
        "volume_ratio",
        "trend_strength",
        "volume_spike",
        "rs_score",
        "risk_decision",
        "risk_reason",
        "position_weight_assumed",
        "unified_status",
        "allow_new_trades",
        "allow_position_increase",
        "capital_multiplier",
        "position_decision_status",
        "position_decision_reason",
        "position_capital_multiplier",
        "final_capital",
        "order_created",
        "execution_created",
        "has_execution",
        "has_outcome",
        "has_realized_return",
        "has_forward_return_5d",
        "execution_status",
        "execution_price",
        "filled_qty",
        "fill_ratio",
        "outcome_status",
        "realized_return",
        "forward_return_1d",
        "forward_return_3d",
        "forward_return_5d",
        "mfe",
        "mae",
        "holding_days",
        "close_reason",
        "no_execution_reason",
        "global_block_reason",
        "edge_block_reason",
        "unified_notes",
        "is_rejected_by_risk",
        "is_approved_by_risk",
        "is_blocked_unified",
        "is_reduced_unified",
        "is_reduced_by_position",
        "is_allowed_position",
        "is_failed_outcome",
        "is_success_outcome",
        "ranking_score_bucket",
        "capital_multiplier_bucket",
        "normalized_risk_reason",
        "normalized_unified_reason",
        "normalized_position_reason",
        "primary_blocker",
        "risk_reject_class",
        "is_portfolio_capacity_reject",
        "is_true_risk_reject",
        "primary_blocker_detail",
    ]
    cols = [c for c in preferred if c in base.columns] + [c for c in base.columns if c not in preferred and not c.startswith("_")]
    base = base[cols].copy()
    return base


def _nested_counts(df: pd.DataFrame, row_col: str, col_col: str) -> Dict[str, Dict[str, int]]:
    if df is None or df.empty or row_col not in df.columns or col_col not in df.columns:
        return {}
    out: Dict[str, Dict[str, int]] = {}
    rr = df[row_col].fillna("NA").astype(str)
    cc = df[col_col].fillna("NA").astype(str)
    tmp = pd.DataFrame({"r": rr, "c": cc})
    for r, sub in tmp.groupby("r", dropna=False):
        vc = sub["c"].value_counts()
        out[str(r)] = {str(k): int(v) for k, v in vc.to_dict().items()}
    return out


def build_execution_outcome_evaluation_summary(
    df: pd.DataFrame,
    *,
    bundle_health: Optional[Mapping[str, Any]] = None,
    bundle_health_report_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    now = datetime.utcnow().replace(tzinfo=timezone.utc).isoformat()
    bundle_fields = evaluator_bundle_summary_fields(
        bundle_health=bundle_health,
        bundle_health_report_path=bundle_health_report_path,
    )
    if df is None or df.empty:
        return {
            "generated_at_utc": now,
            **bundle_fields,
            "total_rows": 0,
            "rows_with_execution": 0,
            "rows_with_outcomes": 0,
            "rows_with_realized_return": 0,
            "rows_with_forward_return_5d": 0,
            "signal_quality_band_counts": {},
            "risk_decision_counts": {},
            "position_decision_status_counts": {},
            "execution_status_counts": {},
            "outcome_status_counts": {},
            "non_null_feature_counts": {"ranking_score": 0, "breakout_strength": 0, "volume_ratio": 0, "trend_strength": 0},
            "coverage": {
                "total_rows": 0,
                "rows_with_execution": 0,
                "rows_without_execution": 0,
                "rows_with_outcomes": 0,
                "rows_with_realized_return": 0,
                "rows_with_forward_return_1d": 0,
                "rows_with_forward_return_3d": 0,
                "rows_with_forward_return_5d": 0,
            },
            "blocker_counts": {},
            "risk_reject_class_counts": {},
            "primary_blocker_detail_counts": {},
            "unified_status_counts": {},
            "ranking_score_bucket_counts": {},
            "capital_multiplier_bucket_counts": {},
            "risk_vs_unified_counts": {},
            "unified_vs_position_counts": {},
            "risk_vs_position_counts": {},
            "realized_return_by_risk_decision": {},
            "realized_return_by_unified_status": {},
            "realized_return_by_position_status": {},
            "realized_return_by_ranking_score_bucket": {},
            "forward_return_1d_by_ranking_score_bucket": {},
            "forward_return_3d_by_ranking_score_bucket": {},
            "forward_return_5d_by_ranking_score_bucket": {},
            "execution_rate_by_risk_decision": {},
            "execution_rate_by_unified_status": {},
            "execution_rate_by_position_status": {},
            "execution_rate_by_ranking_score_bucket": {},
            "top_unified_notes": [],
            "top_risk_reasons": [],
            "top_position_reasons": [],
            "feature_coverage": {},
        }

    d = df.copy()
    total = int(len(d))

    # Coverage
    rows_with_exec = int(d["has_execution"].fillna(False).astype(bool).sum()) if "has_execution" in d.columns else int(d.get("execution_created", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())
    rows_with_out = int(d["has_outcome"].fillna(False).astype(bool).sum()) if "has_outcome" in d.columns else int(d.get("outcome_status", pd.Series(dtype=object)).notna().sum())
    rows_with_rr = int(d.get("has_realized_return", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()) if "has_realized_return" in d.columns else int(_safe_numeric_series(d, "realized_return").notna().sum())
    rows_with_f1 = int(_safe_numeric_series(d, "forward_return_1d").notna().sum())
    rows_with_f3 = int(_safe_numeric_series(d, "forward_return_3d").notna().sum())
    rows_with_f5 = int(d.get("has_forward_return_5d", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()) if "has_forward_return_5d" in d.columns else int(_safe_numeric_series(d, "forward_return_5d").notna().sum())

    # Base non-null feature counts (backward compatible)
    nn = {}
    for c in ("ranking_score", "breakout_strength", "volume_ratio", "trend_strength"):
        nn[c] = int(_safe_numeric_series(d, c).notna().sum()) if c in d.columns else 0

    # Distributions
    risk_counts = build_distribution_counts(d, "risk_decision")
    unified_counts = build_distribution_counts(d, "unified_status")
    pos_counts = build_distribution_counts(d, "position_decision_status")
    outcome_counts = build_distribution_counts(d, "outcome_status")
    exec_status_counts = build_distribution_counts(d, "execution_status")
    rank_bucket_counts = build_distribution_counts(d, "ranking_score_bucket")
    cap_bucket_counts = build_distribution_counts(d, "capital_multiplier_bucket")

    # Blockers
    blocker_counts = build_distribution_counts(d, "primary_blocker")
    risk_reject_class_counts = build_distribution_counts(d, "risk_reject_class")
    primary_blocker_detail_counts = build_distribution_counts(d, "primary_blocker_detail")

    # Cross-tabs
    risk_vs_unified = _nested_counts(d, "risk_decision", "unified_status")
    unified_vs_position = _nested_counts(d, "unified_status", "position_decision_status")
    risk_vs_position = _nested_counts(d, "risk_decision", "position_decision_status")

    # Returns
    realized_by_risk = build_group_return_stats(d, "risk_decision", "realized_return")
    realized_by_unified = build_group_return_stats(d, "unified_status", "realized_return")
    realized_by_pos = build_group_return_stats(d, "position_decision_status", "realized_return")
    realized_by_rank = build_group_return_stats(d, "ranking_score_bucket", "realized_return")
    f1_by_rank = build_group_return_stats(d, "ranking_score_bucket", "forward_return_1d")
    f3_by_rank = build_group_return_stats(d, "ranking_score_bucket", "forward_return_3d")
    f5_by_rank = build_group_return_stats(d, "ranking_score_bucket", "forward_return_5d")

    # Execution conversion
    ex_by_risk = build_execution_rate_stats(d, "risk_decision")
    ex_by_unified = build_execution_rate_stats(d, "unified_status")
    ex_by_pos = build_execution_rate_stats(d, "position_decision_status")
    ex_by_rank = build_execution_rate_stats(d, "ranking_score_bucket")

    # Top notes/reasons
    top_unified_notes = build_top_value_counts(d, "normalized_unified_reason")
    top_risk_reasons = build_top_value_counts(d, "normalized_risk_reason")
    top_position_reasons = build_top_value_counts(d, "normalized_position_reason")

    # Feature coverage details
    feature_cols = [
        "ranking_score",
        "breakout_strength",
        "volume_ratio",
        "trend_strength",
        "rs_score",
        "atr_value",
        "market_regime",
        "capital_multiplier",
    ]
    feat_cov = build_feature_coverage(d, feature_cols)

    return {
        "generated_at_utc": now,
        **bundle_fields,
        # backward compatible top-level fields
        "total_rows": total,
        "rows_with_execution": rows_with_exec,
        "rows_with_outcomes": rows_with_out,
        "rows_with_realized_return": rows_with_rr,
        "rows_with_forward_return_5d": rows_with_f5,
        "signal_quality_band_counts": build_distribution_counts(d, "signal_quality_band"),
        "risk_decision_counts": risk_counts,
        "position_decision_status_counts": pos_counts,
        "execution_status_counts": exec_status_counts,
        "outcome_status_counts": outcome_counts,
        "non_null_feature_counts": nn,
        # v2 sections
        "coverage": {
            "total_rows": total,
            "rows_with_execution": rows_with_exec,
            "rows_without_execution": int(total - rows_with_exec),
            "rows_with_outcomes": rows_with_out,
            "rows_with_realized_return": rows_with_rr,
            "rows_with_forward_return_1d": rows_with_f1,
            "rows_with_forward_return_3d": rows_with_f3,
            "rows_with_forward_return_5d": rows_with_f5,
        },
        "blocker_counts": blocker_counts,
        "risk_reject_class_counts": risk_reject_class_counts,
        "primary_blocker_detail_counts": primary_blocker_detail_counts,
        "unified_status_counts": unified_counts,
        "ranking_score_bucket_counts": rank_bucket_counts,
        "capital_multiplier_bucket_counts": cap_bucket_counts,
        "risk_vs_unified_counts": risk_vs_unified,
        "unified_vs_position_counts": unified_vs_position,
        "risk_vs_position_counts": risk_vs_position,
        "realized_return_by_risk_decision": realized_by_risk,
        "realized_return_by_unified_status": realized_by_unified,
        "realized_return_by_position_status": realized_by_pos,
        "realized_return_by_ranking_score_bucket": realized_by_rank,
        "forward_return_1d_by_ranking_score_bucket": f1_by_rank,
        "forward_return_3d_by_ranking_score_bucket": f3_by_rank,
        "forward_return_5d_by_ranking_score_bucket": f5_by_rank,
        "execution_rate_by_risk_decision": ex_by_risk,
        "execution_rate_by_unified_status": ex_by_unified,
        "execution_rate_by_position_status": ex_by_pos,
        "execution_rate_by_ranking_score_bucket": ex_by_rank,
        "top_unified_notes": top_unified_notes,
        "top_risk_reasons": top_risk_reasons,
        "top_position_reasons": top_position_reasons,
        "feature_coverage": feat_cov,
    }


def write_execution_outcome_evaluation_artifacts(
    *,
    state_dir: Path | str,
    reports_dir: Path | str = "reports",
) -> Tuple[Path, Path]:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    df = build_execution_outcome_evaluation_dataset(state_dir=state_dir, reports_dir=reports_dir)
    out_csv = reports_dir / "execution_outcome_evaluation_dataset.csv"
    df.to_csv(out_csv, index=False)

    bundle_health = build_evaluator_bundle_health(
        state_dir=state_dir,
        reports_dir=reports_dir,
        evaluator_dataset_df=df,
    )
    health_report_path = write_evaluator_bundle_health_report(
        bundle_health=bundle_health,
        reports_dir=reports_dir,
    )

    summary = build_execution_outcome_evaluation_summary(
        df,
        bundle_health=bundle_health,
        bundle_health_report_path=health_report_path,
    )
    out_json = reports_dir / "execution_outcome_evaluation_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    if bundle_health.get("status") == BUNDLE_STATUS_MIXED:
        logger.warning(
            "Evaluator bundle mixed-state risk detected: %s (%s issues). Report: %s",
            bundle_health.get("status"),
            len(bundle_health.get("issues") or []),
            health_report_path,
        )
    logger.info("Evaluation dataset yazıldı: %s (satır=%s)", out_csv, len(df))
    logger.info("Evaluation summary yazıldı: %s", out_json)
    return out_csv, out_json


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Execution/outcome evaluation dataseti üretir (analytics).")
    p.add_argument("--state-dir", required=True, help="Örn: outputs/paper_trading_pipeline")
    p.add_argument("--reports-dir", default="reports", help="Örn: reports")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    write_execution_outcome_evaluation_artifacts(state_dir=args.state_dir, reports_dir=args.reports_dir)


if __name__ == "__main__":
    main()

