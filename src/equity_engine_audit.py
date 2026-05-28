# -*- coding: utf-8 -*-
"""
Equity Engine Sanity Audit.

Portföy özsermaye evrimi, kümülatif getiri, trade uygulaması ve drawdown hesaplarının
iç tutarlılığını doğrular. Araştırma/doğrulama aracıdır; tüm downstream araştırma
bu motor doğrulanmadan güvenilir değildir.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .utils import setup_logging

logger = logging.getLogger(__name__)

# Toleranslar: float karşılaştırma ve mimari farklar
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-9
WEIGHT_TOLERANCE = 1e-6
TRADE_IMPACT_TOLERANCE = 1e-5

STATUS_PASS = "PASS"
STATUS_WARN = "WARN"
STATUS_FAIL = "FAIL"


def _safe_float(val: Any, default: float = float("nan")) -> float:
    """None veya geçersiz değeri default'a çevirir."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def load_experiment_files(
    experiment_dir: Path,
    trade_log_path: Optional[Path] = None,
    equity_curve_path: Optional[Path] = None,
    summary_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """
    Deney klasöründen trade_log, equity_curve, summary ve metadata yükler.
    Override path'ler verilmişse onları kullanır; yoksa experiment_dir altında
    standart dosya adlarını arar.
    """
    base = Path(experiment_dir)
    trade_path = Path(trade_log_path) if trade_log_path else base / "trade_log.csv"
    equity_path = Path(equity_curve_path) if equity_curve_path else base / "equity_curve.csv"
    sum_path = Path(summary_path) if summary_path else None
    meta_path = Path(metadata_path) if metadata_path else base / "metadata.json"

    if sum_path is None:
        if (base / "summary.json").exists():
            sum_path = base / "summary.json"
        else:
            sum_path = base / "summary.csv"

    trade_log = pd.DataFrame()
    if trade_path.exists():
        trade_log = pd.read_csv(trade_path)
        if "entry_date" in trade_log.columns:
            trade_log["entry_date"] = pd.to_datetime(trade_log["entry_date"])
        if "exit_date" in trade_log.columns:
            trade_log["exit_date"] = pd.to_datetime(trade_log["exit_date"])

    equity_curve = pd.DataFrame()
    if equity_path.exists():
        equity_curve = pd.read_csv(equity_path)
        if "date" in equity_curve.columns:
            equity_curve["date"] = pd.to_datetime(equity_curve["date"])

    summary: Dict[str, Any] = {}
    if sum_path.exists():
        if sum_path.suffix.lower() == ".json":
            with sum_path.open("r", encoding="utf-8") as f:
                summary = json.load(f)
        else:
            df = pd.read_csv(sum_path)
            if not df.empty:
                summary = df.iloc[0].to_dict()

    metadata: Dict[str, Any] = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

    return trade_log, equity_curve, summary, metadata


def check_file_presence(
    experiment_dir: Path,
    trade_log_path: Optional[Path],
    equity_curve_path: Optional[Path],
    summary_path: Optional[Path],
    metadata_path: Optional[Path],
) -> List[Dict[str, Any]]:
    """Gerekli dosyaların varlığını kontrol eder."""
    base = Path(experiment_dir)
    results = []
    files_to_check = [
        ("trade_log", trade_log_path or base / "trade_log.csv"),
        ("equity_curve", equity_curve_path or base / "equity_curve.csv"),
        ("summary", summary_path or (base / "summary.json" if (base / "summary.json").exists() else base / "summary.csv")),
        ("metadata", metadata_path or base / "metadata.json"),
    ]
    for name, path in files_to_check:
        exists = Path(path).exists()
        results.append({
            "check_name": f"file_presence_{name}",
            "status": STATUS_PASS if exists else STATUS_FAIL,
            "reported_value": str(path),
            "derived_value": None,
            "absolute_difference": None,
            "relative_difference": None,
            "notes": "Dosya mevcut" if exists else "Dosya bulunamadı",
        })
    return results


def audit_cumulative_return(
    equity_curve: pd.DataFrame,
    summary: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Kümülatif getirinin equity curve'den türetildiğini doğrular: final/initial - 1."""
    results = []
    if equity_curve.empty or "equity" not in equity_curve.columns:
        results.append({
            "check_name": "cumulative_return_sanity",
            "status": STATUS_FAIL,
            "reported_value": summary.get("cumulative_return"),
            "derived_value": None,
            "absolute_difference": None,
            "relative_difference": None,
            "notes": "Equity curve boş veya equity kolonu yok",
        })
        return results

    initial = _safe_float(equity_curve["equity"].iloc[0], 1.0)
    final = _safe_float(equity_curve["equity"].iloc[-1])
    derived = (final / initial - 1.0) if initial and initial > 0 else float("nan")
    reported = _safe_float(summary.get("cumulative_return"))

    if pd.isna(derived) or pd.isna(reported):
        results.append({
            "check_name": "cumulative_return_sanity",
            "status": STATUS_WARN,
            "reported_value": reported,
            "derived_value": derived,
            "absolute_difference": None,
            "relative_difference": None,
            "notes": "Eksik değer; karşılaştırılamadı",
        })
        return results

    abs_diff = abs(derived - reported)
    rel_diff = abs_diff / (abs(reported) + 1e-12)
    ok = abs_diff <= ABSOLUTE_TOLERANCE or rel_diff <= RELATIVE_TOLERANCE
    results.append({
        "check_name": "cumulative_return_sanity",
        "status": STATUS_PASS if ok else STATUS_FAIL,
        "reported_value": reported,
        "derived_value": derived,
        "absolute_difference": abs_diff,
        "relative_difference": rel_diff,
        "notes": "Equity curve'den türetilen getiri ile özet eşleşiyor" if ok else "Fark tespit edildi",
    })
    return results


def audit_drawdown(
    equity_curve: pd.DataFrame,
    summary: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Max drawdown'ı equity curve'den yeniden hesaplayıp özet ile karşılaştırır."""
    results = []
    if equity_curve.empty or "equity" not in equity_curve.columns:
        results.append({
            "check_name": "drawdown_sanity",
            "status": STATUS_FAIL,
            "reported_value": summary.get("max_drawdown"),
            "derived_value": None,
            "absolute_difference": None,
            "relative_difference": None,
            "notes": "Equity curve yok",
        })
        return results

    eq = equity_curve["equity"].astype(float)
    running_max = eq.cummax()
    dd = (eq - running_max) / running_max.replace(0, float("nan"))
    derived_dd = float(dd.min()) if len(dd) else 0.0
    reported_dd = _safe_float(summary.get("max_drawdown"))

    abs_diff = abs(derived_dd - reported_dd)
    rel_diff = abs_diff / (abs(reported_dd) + 1e-12) if reported_dd != 0 else (abs_diff if abs_diff > 0 else 0)
    ok = abs_diff <= ABSOLUTE_TOLERANCE or rel_diff <= RELATIVE_TOLERANCE
    results.append({
        "check_name": "drawdown_sanity",
        "status": STATUS_PASS if ok else STATUS_FAIL,
        "reported_value": reported_dd,
        "derived_value": derived_dd,
        "absolute_difference": abs_diff,
        "relative_difference": rel_diff,
        "notes": "Equity curve'den hesaplanan max drawdown ile özet eşleşiyor" if ok else "Fark tespit edildi",
    })
    return results


def audit_equity_reconstruction(
    trade_log: pd.DataFrame,
    equity_curve: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """
    Trade log'dan formülle (equity *= 1 + w * r) özsermaye yolunu yeniden kurar;
    son özsermaye ile equity curve son değerini karşılaştırır.
    """
    results = []
    required = ["position_weight", "return_pct", "portfolio_equity_at_entry", "portfolio_equity_at_exit"]
    missing = [c for c in required if c not in trade_log.columns]
    if missing:
        results.append({
            "check_name": "equity_reconstruction",
            "status": STATUS_WARN,
            "reported_value": float(equity_curve["equity"].iloc[-1]) if not equity_curve.empty and "equity" in equity_curve.columns else None,
            "derived_value": None,
            "absolute_difference": None,
            "relative_difference": None,
            "notes": f"Trade log'da gerekli kolonlar yok: {missing}",
        })
        return results

    if trade_log.empty:
        reported_final = float(equity_curve["equity"].iloc[-1]) if not equity_curve.empty else None
        results.append({
            "check_name": "equity_reconstruction",
            "status": STATUS_PASS if reported_final == 1.0 else STATUS_WARN,
            "reported_value": reported_final,
            "derived_value": 1.0,
            "absolute_difference": None,
            "relative_difference": None,
            "notes": "Trade log boş; başlangıç özsermayesi 1.0",
        })
        return results

    equity = 1.0
    for _, row in trade_log.iterrows():
        w = _safe_float(row.get("position_weight"), 0.0)
        r = _safe_float(row.get("return_pct"), 0.0)
        equity = equity * (1.0 + w * r)
    reconstructed_final = equity

    if equity_curve.empty or "equity" not in equity_curve.columns:
        results.append({
            "check_name": "equity_reconstruction",
            "status": STATUS_WARN,
            "reported_value": None,
            "derived_value": reconstructed_final,
            "absolute_difference": None,
            "relative_difference": None,
            "notes": "Equity curve yok; karşılaştırılamadı",
        })
        return results

    reported_final = _safe_float(equity_curve["equity"].iloc[-1])
    abs_diff = abs(reconstructed_final - reported_final)
    rel_diff = abs_diff / (reported_final + 1e-12)
    ok = abs_diff <= TRADE_IMPACT_TOLERANCE or rel_diff <= RELATIVE_TOLERANCE
    results.append({
        "check_name": "equity_reconstruction",
        "status": STATUS_PASS if ok else STATUS_FAIL,
        "reported_value": reported_final,
        "derived_value": reconstructed_final,
        "absolute_difference": abs_diff,
        "relative_difference": rel_diff,
        "notes": "Trade log ile yeniden kurulan son özsermaye, equity curve ile uyumlu" if ok else "Fark: trade sırası veya formül farkı olabilir",
    })
    return results


def audit_weight_allocation(trade_log: pd.DataFrame) -> List[Dict[str, Any]]:
    """Ağırlık ve sermaye alanlarında imkansız değer arar."""
    results = []
    if trade_log.empty:
        results.append({
            "check_name": "weight_allocation_sanity",
            "status": STATUS_PASS,
            "reported_value": None,
            "derived_value": None,
            "absolute_difference": None,
            "relative_difference": None,
            "notes": "Trade log boş",
        })
        return results

    violations = []
    if "position_weight" in trade_log.columns:
        w = trade_log["position_weight"].astype(float)
        if (w < -WEIGHT_TOLERANCE).any():
            violations.append("position_weight < 0")
        if (w > 1.0 + WEIGHT_TOLERANCE).any():
            violations.append("position_weight > 1")

    if "allocated_capital_at_entry" in trade_log.columns and "portfolio_equity_at_entry" in trade_log.columns:
        alloc = trade_log["allocated_capital_at_entry"].astype(float)
        eq_entry = trade_log["portfolio_equity_at_entry"].astype(float)
        # allocated <= equity * (1 + tol) kabul edilebilir (yuvarlama)
        over = alloc > eq_entry * (1.0 + 0.01)
        if over.any():
            violations.append("allocated_capital_at_entry > portfolio_equity_at_entry")

    status = STATUS_FAIL if violations else STATUS_PASS
    notes = "; ".join(violations) if violations else "Tüm ağırlık/sermaye değerleri makul aralıkta"
    results.append({
        "check_name": "weight_allocation_sanity",
        "status": status,
        "reported_value": len(violations),
        "derived_value": 0,
        "absolute_difference": None,
        "relative_difference": None,
        "notes": notes,
    })
    return results


def audit_trade_level_consistency(
    trade_log: pd.DataFrame,
    sample_size: int = 20,
) -> List[Dict[str, Any]]:
    """
    Örnek trade'larda: portfolio_equity_at_exit ≈ portfolio_equity_at_entry * (1 + w * return_pct).
    Overlapping pozisyonlar nedeniyle tam eşitlik beklenmeyebilir; bariz imkansız sonuçları işaretler.
    """
    results = []
    required = ["position_weight", "return_pct", "portfolio_equity_at_entry", "portfolio_equity_at_exit"]
    if not all(c in trade_log.columns for c in required) or trade_log.empty:
        results.append({
            "check_name": "trade_level_consistency",
            "status": STATUS_WARN,
            "reported_value": None,
            "derived_value": None,
            "absolute_difference": None,
            "relative_difference": None,
            "notes": "Trade log kolonları eksik veya boş",
        })
        return results

    n = min(sample_size, len(trade_log))
    sample = trade_log.sample(n=n, random_state=42) if len(trade_log) >= n else trade_log
    max_rel_err = 0.0
    for _, row in sample.iterrows():
        eq_in = _safe_float(row["portfolio_equity_at_entry"])
        eq_out = _safe_float(row["portfolio_equity_at_exit"])
        w = _safe_float(row["position_weight"])
        r = _safe_float(row["return_pct"])
        expected_out = eq_in * (1.0 + w * r)
        if eq_in and expected_out:
            rel_err = abs(eq_out - expected_out) / abs(expected_out)
            max_rel_err = max(max_rel_err, rel_err)

    # Motor tek trade izole modeli kullanıyor: equity_at_exit = equity_at_entry * (1 + w*r). Bu yüzden eşleşmesi gerekir.
    ok = max_rel_err <= RELATIVE_TOLERANCE or max_rel_err <= 1e-4
    results.append({
        "check_name": "trade_level_consistency",
        "status": STATUS_PASS if ok else STATUS_WARN,
        "reported_value": None,
        "derived_value": max_rel_err,
        "absolute_difference": None,
        "relative_difference": max_rel_err,
        "notes": f"Örnek {n} trade'da max bağıl fark {max_rel_err:.2e}; tek pozisyon formülü ile uyum beklenir" if ok else f"Bazı trade'larda beklenen çıkış özsermayesi ile log farkı yüksek (max rel={max_rel_err:.2e})",
    })
    return results


def audit_extreme_result_flags(summary: Dict[str, Any], period_str: str = "5y") -> List[Dict[str, Any]]:
    """Aşırı sonuçlar için heuristic uyarı bayrakları."""
    results = []
    cum = _safe_float(summary.get("cumulative_return"))
    dd = _safe_float(summary.get("max_drawdown"))
    excess = _safe_float(summary.get("excess_vs_spy"))
    avg_ret = _safe_float(summary.get("average_return_per_trade"))
    n_trades = int(summary.get("total_trades", 0) or 0)
    util = _safe_float(summary.get("utilization_ratio"))

    flags = []
    if cum > 10.0:
        flags.append("cumulative_return > 10 (1000%+)")
    if dd < -0.95:
        flags.append("max_drawdown < -95%")
    if not pd.isna(excess) and abs(excess) > 2.0:
        flags.append("|excess_vs_spy| > 2.0")
    if n_trades > 0 and not pd.isna(cum) and not pd.isna(avg_ret):
        naive_sum = n_trades * avg_ret
        # İmkansız: getiri pozitif ama trade toplamı strong negative (veya tersi)
        if (cum > 0.1 and naive_sum < -0.5) or (cum < -0.1 and naive_sum > 0.5):
            flags.append("cumulative_return ile (n * avg_return_per_trade) işaret tutarsızlığı")
    if util < 0.2 and cum > 1.0 and n_trades < 50:
        flags.append("Düşük utilization ve az trade ile çok yüksek getiri; şüpheli olabilir")

    status = STATUS_WARN if flags else STATUS_PASS
    notes = "; ".join(flags) if flags else "Aşırı sonuç uyarısı yok"
    results.append({
        "check_name": "extreme_result_flags",
        "status": status,
        "reported_value": cum,
        "derived_value": len(flags),
        "absolute_difference": None,
        "relative_difference": None,
        "notes": notes,
    })
    return results


def run_audit(
    experiment_dir: Path,
    trade_log_path: Optional[Path] = None,
    equity_curve_path: Optional[Path] = None,
    summary_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Tüm audit kontrollerini çalıştırır; sonuç listesi, trade_log, equity_curve, summary, metadata döner.
    """
    trade_log, equity_curve, summary, metadata = load_experiment_files(
        experiment_dir,
        trade_log_path=trade_log_path,
        equity_curve_path=equity_curve_path,
        summary_path=summary_path,
        metadata_path=metadata_path,
    )

    experiment_name = summary.get("experiment_name") or metadata.get("experiment_name") or Path(experiment_dir).name
    all_results: List[Dict[str, Any]] = []

    for row in check_file_presence(
        experiment_dir, trade_log_path, equity_curve_path, summary_path, metadata_path
    ):
        row["experiment_name"] = experiment_name
        all_results.append(row)

    if not equity_curve.empty and summary:
        for row in audit_cumulative_return(equity_curve, summary):
            row["experiment_name"] = experiment_name
            all_results.append(row)
        for row in audit_drawdown(equity_curve, summary):
            row["experiment_name"] = experiment_name
            all_results.append(row)

    for row in audit_equity_reconstruction(trade_log, equity_curve):
        row["experiment_name"] = experiment_name
        all_results.append(row)

    for row in audit_weight_allocation(trade_log):
        row["experiment_name"] = experiment_name
        all_results.append(row)

    for row in audit_trade_level_consistency(trade_log):
        row["experiment_name"] = experiment_name
        all_results.append(row)

    if summary:
        for row in audit_extreme_result_flags(summary):
            row["experiment_name"] = experiment_name
            all_results.append(row)

    return all_results, trade_log, equity_curve, summary, metadata


def generate_report(
    results: List[Dict[str, Any]],
    trade_log: pd.DataFrame,
    equity_curve: pd.DataFrame,
    summary: Dict[str, Any],
    metadata: Dict[str, Any],
    experiment_name: str,
    output_path: Path,
) -> None:
    """Markdown rapor üretir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _v(v: Any) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        if isinstance(v, float):
            return f"{v:.6g}"
        return str(v)

    lines = [
        "# Equity Engine Audit Raporu",
        "",
        "## 1. Deney bağlamı",
        "",
        f"- **Deney adı:** {experiment_name}",
        f"- **Ticker / evren:** {metadata.get('ticker_file') or summary.get('ticker_file') or '—'}",
        f"- **Periyot:** {metadata.get('period') or summary.get('period') or '—'}",
        f"- **strategy_mode:** {metadata.get('strategy_mode') or summary.get('strategy_mode') or '—'}",
        f"- **max_positions:** {metadata.get('max_positions') or summary.get('max_positions') or '—'}",
        f"- **position_sizing:** {metadata.get('position_sizing') or summary.get('position_sizing') or '—'}",
        "",
        "## 2. Audit özeti",
        "",
        "| check_name | status | reported_value | derived_value | notes |",
        "|------------|--------|----------------|---------------|-------|",
    ]
    for r in results:
        cn = r.get("check_name", "")
        st = r.get("status", "")
        rv = _v(r.get("reported_value"))
        dv = _v(r.get("derived_value"))
        nt = (r.get("notes") or "")[:80]
        lines.append(f"| {cn} | {st} | {rv} | {dv} | {nt} |")

    lines.extend([
        "",
        "## 3. Özsermaye tutarlılık kontrolleri",
        "",
    ])
    cum_row = next((x for x in results if x.get("check_name") == "cumulative_return_sanity"), None)
    recon_row = next((x for x in results if x.get("check_name") == "equity_reconstruction"), None)
    dd_row = next((x for x in results if x.get("check_name") == "drawdown_sanity"), None)
    if cum_row:
        lines.append(f"- **Kümülatif getiri:** reported={_v(cum_row.get('reported_value'))}, derived (equity curve)={_v(cum_row.get('derived_value'))}, fark={_v(cum_row.get('absolute_difference'))}")
        lines.append("")
    if recon_row:
        lines.append(f"- **Özsermaye yeniden kurulumu:** reported_final_equity={_v(recon_row.get('reported_value'))}, reconstructed={_v(recon_row.get('derived_value'))}")
        lines.append("")
    if dd_row:
        lines.append(f"- **Max drawdown:** reported={_v(dd_row.get('reported_value'))}, equity curve'den hesaplanan={_v(dd_row.get('derived_value'))}")
        lines.append("")

    lines.extend([
        "## 4. Ağırlık / sermaye kontrolleri",
        "",
    ])
    wrow = next((x for x in results if x.get("check_name") == "weight_allocation_sanity"), None)
    if wrow:
        lines.append(f"- **Sonuç:** {wrow.get('status')}. {wrow.get('notes', '')}")
    lines.append("")

    lines.extend([
        "## 5. Trade log tutarlılık notları",
        "",
    ])
    trow = next((x for x in results if x.get("check_name") == "trade_level_consistency"), None)
    if trow:
        lines.append(f"- **Trade seviyesi formül:** equity_at_exit = equity_at_entry * (1 + position_weight * return_pct). Örnek trade'larda max bağıl fark: {_v(trow.get('derived_value'))}. {trow.get('notes', '')}")
    else:
        lines.append("- Trade log kolonları veya veri eksikliği nedeniyle tam yeniden kurulum mümkün olmayabilir; mevcut motor tek pozisyon formülü kullanıyor.")
    lines.append("")

    lines.extend([
        "## 6. Aşırı sonuç uyarıları",
        "",
    ])
    erow = next((x for x in results if x.get("check_name") == "extreme_result_flags"), None)
    if erow and erow.get("notes"):
        lines.append(f"- {erow['notes']}")
    else:
        lines.append("- Aşırı sonuç bayrağı tetiklenmedi.")
    lines.append("")

    lines.append("## 7. Nihai audit kararı")
    lines.append("")
    fails = [r for r in results if r.get("status") == STATUS_FAIL]
    warns = [r for r in results if r.get("status") == STATUS_WARN]
    if fails:
        lines.append("**Olası metrik veya tahsis hatası.** En az bir kontrol FAIL. Özellikle cumulative_return, drawdown veya equity_reconstruction FAIL ise equity motorunda tutarsızlık olası.")
    elif warns:
        lines.append("**Genel olarak tutarlı; bazı uyarılar var.** WARN'ları inceleyin (eksik dosya, aşırı sonuç bayrağı, vb.).")
    else:
        lines.append("**Equity motoru iç tutarlı görünüyor.** Tüm kontroller PASS.")
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Equity audit raporu yazıldı: %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Equity engine sanity audit: özsermaye, getiri ve drawdown hesaplarının tutarlılığını doğrular.",
    )
    parser.add_argument("--experiment", type=str, required=True, help="Deney klasörü (örn. outputs/experiments/portfolio_test_nasdaq100)")
    parser.add_argument("--trade-log", type=str, default=None)
    parser.add_argument("--equity-curve", type=str, default=None)
    parser.add_argument("--summary", type=str, default=None)
    parser.add_argument("--metadata", type=str, default=None)
    parser.add_argument("--output-csv", type=str, default="outputs/equity_engine_audit.csv")
    parser.add_argument("--output-report", type=str, default="outputs/reports/equity_engine_audit_report.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    experiment_dir = Path(args.experiment)
    if not experiment_dir.exists():
        logger.error("Deney klasörü bulunamadı: %s", experiment_dir)
        return

    results, trade_log, equity_curve, summary, metadata = run_audit(
        experiment_dir,
        trade_log_path=Path(args.trade_log) if args.trade_log else None,
        equity_curve_path=Path(args.equity_curve) if args.equity_curve else None,
        summary_path=Path(args.summary) if args.summary else None,
        metadata_path=Path(args.metadata) if args.metadata else None,
    )

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    cols = ["experiment_name", "check_name", "status", "reported_value", "derived_value", "absolute_difference", "relative_difference", "notes"]
    df = df[[c for c in cols if c in df.columns]]
    df.to_csv(out_csv, index=False)
    logger.info("Audit CSV yazıldı: %s", out_csv)

    experiment_name = summary.get("experiment_name") or metadata.get("experiment_name") or experiment_dir.name
    generate_report(
        results,
        trade_log,
        equity_curve,
        summary,
        metadata,
        experiment_name,
        Path(args.output_report),
    )


if __name__ == "__main__":
    main()
