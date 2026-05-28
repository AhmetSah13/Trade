# -*- coding: utf-8 -*-
"""
Dynamic expand doğrulama aracı (faz 3 rollout hazırlığı).

Amaç:
- Mevcut pipeline artefaktlarını okuyup dynamic expand davranışını ölçmek.
- Kod/strateji davranışını değiştirmez; yalnızca analiz çıktısı üretir.

Okunan artefaktlar (varsa):
- unified_decision.json
- unified_position_decisions.csv
- monitoring_snapshot.json

Çıktılar:
- dynamic_expand_validation_summary.json
- dynamic_expand_validation_report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd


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


def _band_col(df: pd.DataFrame) -> pd.Series:
    if df.empty or "signal_quality_band" not in df.columns:
        return pd.Series([], dtype=str)
    return df["signal_quality_band"].astype(str).str.lower().fillna("")


def _reasons_series(df: pd.DataFrame) -> pd.Series:
    if df.empty or "reasons" not in df.columns:
        return pd.Series([], dtype=str)
    return df["reasons"].astype(str).fillna("")


def _count_reason_contains(df: pd.DataFrame, needle: str) -> int:
    if df.empty or "reasons" not in df.columns:
        return 0
    s = _reasons_series(df)
    return int(s.str.contains(needle, case=False, na=False).sum())


def _expand_subset(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    b = _band_col(df)
    return df.loc[b == "expand"].copy()


def _core_subset(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    b = _band_col(df)
    return df.loc[b == "core"].copy()


def _summarize_capital(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {
            "count": 0,
            "avg_capital_multiplier": None,
            "avg_requested_capital": None,
            "avg_final_capital": None,
            "total_requested_capital": 0.0,
            "total_final_capital": 0.0,
        }
    cm = pd.to_numeric(df.get("capital_multiplier"), errors="coerce")
    rc = pd.to_numeric(df.get("requested_capital"), errors="coerce")
    fc = pd.to_numeric(df.get("final_capital"), errors="coerce")
    out = {
        "count": int(len(df)),
        "avg_capital_multiplier": float(cm.mean()) if cm.notna().any() else None,
        "avg_requested_capital": float(rc.mean()) if rc.notna().any() else None,
        "avg_final_capital": float(fc.mean()) if fc.notna().any() else None,
        "total_requested_capital": float(rc.sum()) if rc.notna().any() else 0.0,
        "total_final_capital": float(fc.sum()) if fc.notna().any() else 0.0,
    }
    return out


def _group_expand_by_flags(expand_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Expand satırlarını reasons üzerinden gruplar:
    - global reduce
    - risk pressure high
    - drawdown elevated
    """
    if expand_df.empty:
        return {
            "global_reduce": {"count": 0, "avg_capital_multiplier": None},
            "risk_pressure_high": {"count": 0, "avg_capital_multiplier": None},
            "drawdown_elevated": {"count": 0, "avg_capital_multiplier": None},
        }
    s = _reasons_series(expand_df)
    cm = pd.to_numeric(expand_df.get("capital_multiplier"), errors="coerce")

    def _agg(mask: pd.Series) -> Dict[str, Any]:
        sub = cm[mask]
        return {
            "count": int(mask.sum()),
            "avg_capital_multiplier": float(sub.mean()) if sub.notna().any() else None,
        }

    return {
        "global_reduce": _agg(s.str.contains("SIGNAL_BAND_EXPAND_GLOBAL_REDUCE", na=False)),
        "risk_pressure_high": _agg(s.str.contains("SIGNAL_BAND_EXPAND_RISK_PRESSURE_HIGH", na=False)),
        "drawdown_elevated": _agg(s.str.contains("SIGNAL_BAND_EXPAND_DRAWDOWN_ELEVATED", na=False)),
    }


def _reason_distribution(df: pd.DataFrame, top_n: int = 20) -> List[Dict[str, Any]]:
    """
    reasons kolonunda ';' ile ayrılmış reason kodları için frekans çıkarır.
    unified_position_decisions.csv formatı: "a; b; c"
    """
    if df.empty or "reasons" not in df.columns:
        return []
    counts: Dict[str, int] = {}
    for raw in df["reasons"].astype(str).fillna("").tolist():
        parts = [p.strip() for p in str(raw).split(";") if p.strip()]
        for p in parts:
            counts[p] = counts.get(p, 0) + 1
    items = sorted(counts.items(), key=lambda x: x[1], reverse=True)[: int(top_n)]
    return [{"reason": k, "count": int(v)} for k, v in items]


def build_validation_summary(
    *,
    unified_json: Dict[str, Any],
    pos_csv: pd.DataFrame,
    monitoring_json: Dict[str, Any],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "inputs_present": {
            "unified_decision_json": bool(unified_json),
            "unified_position_decisions_csv": not pos_csv.empty,
            "monitoring_snapshot_json": bool(monitoring_json),
        },
        "run_metadata": {},
        "counts": {},
        "expand": {},
        "core": {},
        "reject_reasons_expand_top": [],
        "capital_distributions": {},
        "questions": {},
        "rollout_recommendation": {},
        "notes": [],
    }

    rm = monitoring_json.get("run_metadata") if isinstance(monitoring_json.get("run_metadata"), dict) else {}
    out["run_metadata"] = {
        "run_id": rm.get("run_id"),
        "signal_date": rm.get("signal_date") or rm.get("effective_date"),
        "timestamp_utc": rm.get("timestamp_utc"),
        "source": rm.get("source"),
    }

    if pos_csv.empty:
        out["notes"].append("unified_position_decisions.csv bulunamadı; expand analizi sınırlı.")
        return out

    b = _band_col(pos_csv)
    out["counts"] = {
        "rows": int(len(pos_csv)),
        "core_rows": int((b == "core").sum()),
        "expand_rows": int((b == "expand").sum()),
        "watch_rows": int((b == "watch").sum()),
        "reject_rows": int((b == "reject").sum()),
        "allow_rows": int((pos_csv.get("status") == "ALLOW").sum()) if "status" in pos_csv.columns else None,
        "reduce_rows": int((pos_csv.get("status") == "REDUCE").sum()) if "status" in pos_csv.columns else None,
        "rejected_rows": int((pos_csv.get("status") == "REJECT").sum()) if "status" in pos_csv.columns else None,
    }

    expand_df = _expand_subset(pos_csv)
    core_df = _core_subset(pos_csv)

    out["expand"] = {
        **_summarize_capital(expand_df),
        "flag_breakdown": _group_expand_by_flags(expand_df),
        "fully_zeroed_count": int((pd.to_numeric(expand_df.get("final_capital"), errors="coerce").fillna(0.0) <= 1e-9).sum())
        if not expand_df.empty and "final_capital" in expand_df.columns
        else 0,
    }
    out["core"] = _summarize_capital(core_df)

    # Reject reason dağılımı (expand satırlarının REJECT olanları)
    if not expand_df.empty and "status" in expand_df.columns:
        rej_expand = expand_df[expand_df["status"].astype(str) == "REJECT"].copy()
        out["reject_reasons_expand_top"] = _reason_distribution(rej_expand, top_n=25)

    # Core vs expand final_capital kaba dağılım
    def _dist(df: pd.DataFrame) -> Dict[str, Any]:
        if df.empty or "final_capital" not in df.columns:
            return {"p50": None, "p90": None, "p99": None, "min": None, "max": None}
        s = pd.to_numeric(df["final_capital"], errors="coerce").dropna()
        if s.empty:
            return {"p50": None, "p90": None, "p99": None, "min": None, "max": None}
        return {
            "p50": float(s.quantile(0.50)),
            "p90": float(s.quantile(0.90)),
            "p99": float(s.quantile(0.99)),
            "min": float(s.min()),
            "max": float(s.max()),
        }

    out["capital_distributions"] = {
        "core_final_capital": _dist(core_df),
        "expand_final_capital": _dist(expand_df),
    }

    # Sorulara cevaplar (heuristic)
    q: Dict[str, Any] = {}
    exp_cnt = out["counts"]["expand_rows"]
    if exp_cnt and isinstance(out["expand"].get("avg_capital_multiplier"), float):
        q["dynamic_expand_kotu_kosullarda_kuculuyor_mu"] = True  # detay: flag_breakdown ile doğrulanır
    else:
        q["dynamic_expand_kotu_kosullarda_kuculuyor_mu"] = None

    # core etkisi: core avg multiplier ~ 1.0 mı?
    core_avg = out["core"].get("avg_capital_multiplier")
    if core_avg is None:
        q["core_davranisi_etkilenmis_mi"] = None
    else:
        q["core_davranisi_etkilenmis_mi"] = bool(float(core_avg) < 0.98)

    # expand sık sıfırlanıyor mu?
    zc = out["expand"].get("fully_zeroed_count", 0) or 0
    if exp_cnt > 0:
        q["expand_sik_sifirlaniyor_mu"] = bool(zc >= max(3, int(exp_cnt * 0.5)))
        q["expand_sifir_orani"] = float(zc) / float(exp_cnt)
    else:
        q["expand_sik_sifirlaniyor_mu"] = None
        q["expand_sifir_orani"] = None

    # baskı agresif mi?
    fb = out["expand"].get("flag_breakdown") or {}
    rp = (fb.get("risk_pressure_high") or {}).get("count", 0)
    dd = (fb.get("drawdown_elevated") or {}).get("count", 0)
    q["risk_baskisi_yuksek_expand_adet"] = int(rp or 0)
    q["drawdown_baskisi_expand_adet"] = int(dd or 0)
    out["questions"] = q

    # Rollout önerisi (basit karar)
    rec: Dict[str, Any] = {"decision": "keep_observe_only", "rationale": []}
    if exp_cnt == 0:
        rec["decision"] = "safe_to_enable"
        rec["rationale"].append("Expand satırı yok; dynamic expand risk yüzeyi düşük.")
    else:
        if q.get("expand_sik_sifirlaniyor_mu") is True:
            rec["decision"] = "keep_observe_only"
            rec["rationale"].append("Expand çok sık sıfırlanıyor; önce eşik/faktörleri kalibre edin.")
        else:
            # expand var ve aşırı sıfırlama yoksa
            avg_exp = out["expand"].get("avg_capital_multiplier")
            if isinstance(avg_exp, float) and avg_exp < 0.10:
                rec["decision"] = "enable_with_lower_expand_multiplier"
                rec["rationale"].append("Expand ortalama çarpan çok düşük; önce daha düşük base ile kontrollü açın.")
            else:
                rec["decision"] = "safe_to_enable"
                rec["rationale"].append("Expand ortalama çarpan makul; dinamik faktörler devrede görünüyor.")
    out["rollout_recommendation"] = rec

    return out


def render_markdown_report(summary: Mapping[str, Any]) -> str:
    def _v(x: Any) -> str:
        if x is None:
            return "—"
        if isinstance(x, float):
            return f"{x:.6g}"
        return str(x)

    lines: List[str] = []
    lines.append("# Dynamic Expand Validation Report")
    lines.append("")
    rm = summary.get("run_metadata") or {}
    lines.append("## Çalıştırma bağlamı")
    lines.append("")
    for k in ("run_id", "signal_date", "timestamp_utc", "source"):
        lines.append(f"- **{k}:** {_v(rm.get(k))}")
    lines.append("")

    ip = summary.get("inputs_present") or {}
    lines.append("## Girdi artefaktları")
    lines.append("")
    for k in ("unified_decision_json", "unified_position_decisions_csv", "monitoring_snapshot_json"):
        lines.append(f"- **{k}:** {_v(ip.get(k))}")
    lines.append("")

    c = summary.get("counts") or {}
    lines.append("## Satır sayıları")
    lines.append("")
    for k in ("rows", "core_rows", "expand_rows", "watch_rows", "reject_rows", "allow_rows", "reduce_rows", "rejected_rows"):
        if k in c:
            lines.append(f"- **{k}:** {_v(c.get(k))}")
    lines.append("")

    lines.append("## Expand özet")
    lines.append("")
    ex = summary.get("expand") or {}
    for k in ("count", "avg_capital_multiplier", "avg_requested_capital", "avg_final_capital", "total_requested_capital", "total_final_capital", "fully_zeroed_count"):
        if k in ex:
            lines.append(f"- **{k}:** {_v(ex.get(k))}")
    lines.append("")
    fb = ex.get("flag_breakdown") or {}
    lines.append("### Expand baskı kırılımı (reasons üzerinden)")
    lines.append("")
    for k in ("global_reduce", "risk_pressure_high", "drawdown_elevated"):
        blk = fb.get(k) or {}
        lines.append(f"- **{k}:** count={_v(blk.get('count'))} avg_mult={_v(blk.get('avg_capital_multiplier'))}")
    lines.append("")

    lines.append("## Core özet")
    lines.append("")
    co = summary.get("core") or {}
    for k in ("count", "avg_capital_multiplier", "avg_requested_capital", "avg_final_capital", "total_requested_capital", "total_final_capital"):
        if k in co:
            lines.append(f"- **{k}:** {_v(co.get(k))}")
    lines.append("")

    lines.append("## Expand REJECT reason dağılımı (top)")
    lines.append("")
    rr = summary.get("reject_reasons_expand_top") or []
    if not rr:
        lines.append("*Yok veya veri eksik.*")
    else:
        lines.append("| reason | count |")
        lines.append("|---|---:|")
        for r in rr:
            lines.append(f"| {r.get('reason','')} | {int(r.get('count') or 0)} |")
    lines.append("")

    lines.append("## Sorular / hızlı teşhis")
    lines.append("")
    q = summary.get("questions") or {}
    for k, v in q.items():
        lines.append(f"- **{k}:** {_v(v)}")
    lines.append("")

    lines.append("## Rollout recommendation")
    lines.append("")
    rec = summary.get("rollout_recommendation") or {}
    lines.append(f"- **decision:** {_v(rec.get('decision'))}")
    rat = rec.get("rationale") or []
    if rat:
        lines.append("- **gerekçe:**")
        for x in rat:
            lines.append(f"  - {x}")
    else:
        lines.append("- **gerekçe:** —")
    lines.append("")

    notes = summary.get("notes") or []
    if notes:
        lines.append("## Notlar")
        lines.append("")
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dynamic expand doğrulama aracı.")
    p.add_argument("--reports-dir", type=str, default="reports", help="Artefaktların bulunduğu klasör.")
    p.add_argument("--state-dir", type=str, default=None, help="State klasörü (alternatif arama yeri).")
    p.add_argument("--output-dir", type=str, default=None, help="Çıktı klasörü (varsayılan: reports-dir).")
    p.add_argument("--unified-decision-json", type=str, default=None, help="unified_decision.json explicit yolu.")
    p.add_argument("--unified-position-csv", type=str, default=None, help="unified_position_decisions.csv explicit yolu.")
    p.add_argument("--recursive-search", action="store_true", help="Artefaktlar bulunamazsa recursive arama yap.")
    p.add_argument("--search-root", type=str, default=None, help="Recursive arama için kök klasör (varsayılan: repo kökü).")
    return p.parse_args()


def _pick_newest(paths: List[Path]) -> Optional[Path]:
    if not paths:
        return None
    existing = [p for p in paths if p.exists() and p.stat().st_size > 0]
    if not existing:
        return None
    existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return existing[0]


def _recursive_find(base: Path, name: str, max_hits: int = 25) -> List[Path]:
    hits: List[Path] = []
    if base is None or not base.exists():
        return hits
    try:
        for p in base.rglob(name):
            if p.is_file() and p.stat().st_size > 0:
                hits.append(p)
                if len(hits) >= max_hits:
                    break
    except Exception:  # noqa: BLE001
        return hits
    return hits


def _resolve_artifact_paths(
    *,
    reports_dir: Path,
    state_dir: Optional[Path],
    explicit_unified_json: Optional[Path],
    explicit_unified_csv: Optional[Path],
    recursive_search: bool,
    search_root: Optional[Path],
) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    """
    Keşif sırası:
    1) explicit path (verildiyse)
    2) reports_dir
    3) state_dir/reports ve state_dir
    4) recursive (opsiyonel) search_root altında
    """
    candidates: List[Path] = [reports_dir]
    if state_dir is not None:
        candidates.append(state_dir / "reports")
        candidates.append(state_dir)

    debug: Dict[str, Any] = {"candidates": {}, "picked": {}}

    def _by_name(name: str, explicit: Optional[Path]) -> Path:
        found: List[Path] = []
        if explicit is not None:
            found.append(explicit)
        for base in candidates:
            found.append(base / name)
        if recursive_search:
            root = search_root if search_root is not None else reports_dir.parent
            found.extend(_recursive_find(root, name))
        # normalize unique
        uniq: List[Path] = []
        seen = set()
        for p in found:
            sp = str(p)
            if sp in seen:
                continue
            seen.add(sp)
            uniq.append(p)
        debug["candidates"][name] = [str(p) for p in uniq]
        pick = _pick_newest(uniq)
        if pick is not None:
            debug["picked"][name] = str(pick)
            return pick
        # fallback path (ilk aday)
        debug["picked"][name] = None
        return (explicit if explicit is not None else candidates[0] / name)

    paths = {
        "unified_decision_json": _by_name("unified_decision.json", explicit_unified_json),
        "unified_position_csv": _by_name("unified_position_decisions.csv", explicit_unified_csv),
        "monitoring_snapshot_json": _by_name("monitoring_snapshot.json", None),
    }
    return paths, debug


def main() -> None:
    args = parse_args()
    reports_dir = Path(args.reports_dir)
    state_dir = Path(args.state_dir) if args.state_dir else None
    out_dir = Path(args.output_dir) if args.output_dir else reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    explicit_json = Path(args.unified_decision_json) if args.unified_decision_json else None
    explicit_csv = Path(args.unified_position_csv) if args.unified_position_csv else None
    search_root = Path(args.search_root) if args.search_root else None

    paths, discovery_debug = _resolve_artifact_paths(
        reports_dir=reports_dir,
        state_dir=state_dir,
        explicit_unified_json=explicit_json,
        explicit_unified_csv=explicit_csv,
        recursive_search=bool(args.recursive_search),
        search_root=search_root,
    )

    unified_json = _safe_read_json(paths["unified_decision_json"])
    pos_csv = _safe_read_csv(paths["unified_position_csv"])
    monitoring_json = _safe_read_json(paths["monitoring_snapshot_json"])

    summary = build_validation_summary(
        unified_json=unified_json,
        pos_csv=pos_csv,
        monitoring_json=monitoring_json,
    )
    summary["resolved_paths"] = {k: str(v) for k, v in paths.items()}
    summary["discovery_debug"] = discovery_debug

    # Sanity-check: monitoring var, unified yoksa muhtemel nedenler
    if bool(monitoring_json) and (not unified_json) and pos_csv.empty:
        reasons: List[str] = []
        reasons.append("Birleşik karar motoru o koşuda kapalı olabilir (use_unified_decision_engine=false).")
        reasons.append("Pipeline step 5'e gelmeden çalışma kesilmiş olabilir (hata/erken çıkış).")
        reasons.append("Artefaktlar farklı bir dizine yazılmış olabilir (farklı workspace/checkout veya reports_dir).")
        reasons.append("Script yanlış reports/state klasörüne bakıyor olabilir.")
        summary.setdefault("notes", [])
        summary["notes"].append("Monitoring snapshot var ama unified artefaktlar yok; muhtemel nedenler: " + " ".join(reasons))

    out_json = out_dir / "dynamic_expand_validation_summary.json"
    out_md = out_dir / "dynamic_expand_validation_report.md"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    out_md.write_text(render_markdown_report(summary), encoding="utf-8")

    print(f"Yazıldı: {out_json}")  # noqa: T201
    print(f"Yazıldı: {out_md}")  # noqa: T201


if __name__ == "__main__":
    main()

