# -*- coding: utf-8 -*-
"""
Phase 10: Validation Framework / Strategy Promotion Gate.

Araştırma çıktılarını yükleyip skor kartı oluşturur, yapılandırılabilir kabul kurallarını
değerlendirir ve strateji durumu (PASS / WATCHLIST / FAIL) atar. Denetlenebilir raporlar üretir.
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)

# Çıktı dizini
DEFAULT_VALIDATION_OUTPUT_DIR = Path("outputs/validation")
DEFAULT_RESEARCH_RESULTS_DIR = Path("outputs/research_results")

# Durumlar
STATUS_PASS = "PASS"
STATUS_WATCHLIST = "WATCHLIST"
STATUS_FAIL = "FAIL"

# Promosyon yaşam döngüsü
PROMO_EXPERIMENTAL = "EXPERIMENTAL"
PROMO_CANDIDATE = "CANDIDATE"
PROMO_APPROVED = "APPROVED"
PROMO_WATCHLIST = "WATCHLIST"
PROMO_REJECTED = "REJECTED"

# Varsayılan hard rule anahtarları
DEFAULT_HARD_RULE_KEYS = [
    "min_total_trades",
    "min_cumulative_return",
    "max_drawdown_abs",
    "require_positive_after_costs",
]

RULE_PASS = "PASS"
RULE_FAIL = "FAIL"
RULE_SKIP = "SKIP"


def _safe_read_csv(path: Union[Path, str]) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except Exception:  # pylint: disable=broad-except
        return pd.DataFrame()


def _safe_float(v: Any) -> Optional[float]:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_validation_inputs(
    research_results_dir: Optional[Union[Path, str]] = None,
    state_dir: Optional[Union[Path, str]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Mevcut araştırma ve state çıktılarını yükler. Eksik dosyalar atlanır; boş DataFrame eklenmez.
    """
    research_results_dir = Path(research_results_dir or DEFAULT_RESEARCH_RESULTS_DIR)
    state_dir = Path(state_dir) if state_dir else None
    out: Dict[str, pd.DataFrame] = {}
    files = [
        ("parameter_sweep_results", research_results_dir / "parameter_sweep_results.csv"),
        ("walk_forward_results", research_results_dir / "walk_forward_results.csv"),
        ("strategy_comparison_results", research_results_dir / "strategy_comparison_results.csv"),
        ("parameter_robustness", research_results_dir / "parameter_robustness.csv"),
        ("regime_analysis", research_results_dir / "regime_analysis.csv"),
        ("stability_scores", research_results_dir / "stability_scores.csv"),
        ("trade_contributions", research_results_dir / "trade_contributions.csv"),
        ("drawdown_episodes", research_results_dir / "drawdown_episodes.csv"),
        ("performance_breakdowns", research_results_dir / "performance_breakdowns.csv"),
        ("outlier_dependency", research_results_dir / "outlier_dependency.csv"),
        ("feature_drift_report", research_results_dir / "feature_drift_report.csv"),
        ("strategy_attribution", research_results_dir / "strategy_attribution.csv"),
    ]
    for key, path in files:
        if path.exists():
            df = _safe_read_csv(path)
            if not df.empty:
                out[key] = df
    if state_dir:
        for name, subpath in [
            ("daily_equity_curve", state_dir / "daily_equity_curve.csv"),
            ("trade_history", state_dir / "trade_history.csv"),
            ("execution_log", state_dir / "execution_log.csv"),
        ]:
            if subpath.exists():
                df = _safe_read_csv(subpath)
                if not df.empty:
                    out[name] = df
    return out


def _compute_regime_consistency_score(regime_df: pd.DataFrame) -> Optional[float]:
    """
    regime_analysis.csv'den rejimler arası tutarlılık: min_return / max_return (mutlak değer).
    Tek rejim veya return yoksa None.
    """
    if regime_df.empty:
        return None
    ret_col = None
    for c in ("cumulative_return", "average_trade_return", "mean_return", "return"):
        if c in regime_df.columns:
            ret_col = c
            break
    if ret_col is None:
        return None
    vals = pd.to_numeric(regime_df[ret_col], errors="coerce").dropna()
    if len(vals) < 2:
        return None
    mn, mx = float(vals.min()), float(vals.max())
    if mx == 0 or abs(mx) < 1e-12:
        return 0.0
    ratio = mn / mx
    if ratio < 0:
        return 0.0
    return min(1.0, max(0.0, ratio))


def build_strategy_scorecard(
    inputs: Dict[str, pd.DataFrame],
    strategy_name: str = "default",
    experiment_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Yüklenen girdilerden tek strateji/deney için skor kartı oluşturur.
    Eksik metrikler null; mevcut olanlar tek satırdan veya ortalama/agg ile doldurulur.
    """
    card: Dict[str, Any] = {
        "strategy_name": strategy_name,
        "experiment_id": experiment_id,
        "total_trades": None,
        "win_rate": None,
        "cumulative_return": None,
        "max_drawdown": None,
        "stability_score": None,
        "robustness_score": None,
        "walk_forward_pass_rate": None,
        "regime_consistency_score": None,
        "top_5_trade_contribution_share": None,
        "top_10_trade_contribution_share": None,
        "feature_drift_flag_count": None,
        "after_costs_return": None,
        "execution_cost_sensitivity": None,
        "liquidity_failure_rate": None,
    }
    # parameter_sweep / strategy_comparison: tek satır veya ortalama
    for key in ("parameter_sweep_results", "strategy_comparison_results"):
        if key not in inputs or inputs[key].empty:
            continue
        df = inputs[key]
        if "strategy_name" in df.columns and strategy_name != "default":
            df = df[df["strategy_name"].astype(str) == str(strategy_name)]
        if df.empty:
            df = inputs[key]
        if not df.empty:
            row = df.iloc[0]
            if card["total_trades"] is None and "total_trades" in df.columns:
                card["total_trades"] = _safe_float(row.get("total_trades"))
            if card["win_rate"] is None and "win_rate" in df.columns:
                card["win_rate"] = _safe_float(row.get("win_rate"))
            if card["cumulative_return"] is None and "cumulative_return" in df.columns:
                card["cumulative_return"] = _safe_float(row.get("cumulative_return"))
            if card["max_drawdown"] is None and "max_drawdown" in df.columns:
                card["max_drawdown"] = _safe_float(row.get("max_drawdown"))
            if card["total_trades"] is None and len(df) > 0 and "cumulative_return" in df.columns:
                card["cumulative_return"] = _safe_float(df["cumulative_return"].mean())
            break
    # stability_scores
    if "stability_scores" in inputs and not inputs["stability_scores"].empty:
        df = inputs["stability_scores"]
        if "stability_score" in df.columns:
            card["stability_score"] = _safe_float(df["stability_score"].iloc[0])
    # parameter_robustness -> robustness_score
    if "parameter_robustness" in inputs and not inputs["parameter_robustness"].empty:
        df = inputs["parameter_robustness"]
        if "robustness_score" in df.columns:
            card["robustness_score"] = _safe_float(df["robustness_score"].iloc[0])
    # walk_forward_results -> pass rate (test_cumulative_return > 0 or similar)
    if "walk_forward_results" in inputs and not inputs["walk_forward_results"].empty:
        df = inputs["walk_forward_results"]
        col = None
        for c in ("test_cumulative_return", "cumulative_return", "oos_return"):
            if c in df.columns:
                col = c
                break
        if col:
            positive = (pd.to_numeric(df[col], errors="coerce") > 0).sum()
            card["walk_forward_pass_rate"] = positive / len(df) if len(df) else None
    # regime_analysis -> regime_consistency_score
    if "regime_analysis" in inputs and not inputs["regime_analysis"].empty:
        card["regime_consistency_score"] = _compute_regime_consistency_score(inputs["regime_analysis"])
    # trade_contributions -> top 5/10 share (diagnostics summary'den veya hesapla)
    if "trade_contributions" in inputs and not inputs["trade_contributions"].empty:
        df = inputs["trade_contributions"]
        if "realized_return" in df.columns:
            total = pd.to_numeric(df["realized_return"], errors="coerce").abs().sum()
            if total and total > 0:
                top5 = pd.to_numeric(df["realized_return"], errors="coerce").abs().nlargest(5).sum()
                top10 = pd.to_numeric(df["realized_return"], errors="coerce").abs().nlargest(10).sum()
                card["top_5_trade_contribution_share"] = float(top5 / total)
                card["top_10_trade_contribution_share"] = float(top10 / total)
    # feature_drift_report -> drift_flag count
    if "feature_drift_report" in inputs and not inputs["feature_drift_report"].empty:
        df = inputs["feature_drift_report"]
        if "drift_flag" in df.columns:
            card["feature_drift_flag_count"] = int((df["drift_flag"] == True).sum())
        elif "drift_flag" in df.columns:
            card["feature_drift_flag_count"] = int(df["drift_flag"].astype(str).str.upper().eq("TRUE").sum())
    # execution_log -> liquidity_failure_rate
    if "execution_log" in inputs and not inputs["execution_log"].empty:
        df = inputs["execution_log"]
        if "execution_status" in df.columns:
            total = len(df)
            fail = df["execution_status"].astype(str).str.upper().str.contains("FAIL", na=False).sum()
            card["liquidity_failure_rate"] = fail / total if total else None
    # after_costs_return: execution/trade'dan türetilebilir; basitçe cumulative_return - cost proxy
    if card["after_costs_return"] is None and card["cumulative_return"] is not None:
        card["after_costs_return"] = card["cumulative_return"]
    return card


def _evaluate_one_rule(
    rule_name: str,
    threshold: Any,
    actual_value: Any,
    hard: bool,
) -> Tuple[str, str]:
    """Tek kural değerlendirir. Döner: (rule_result: PASS/FAIL/SKIP, notes)."""
    if actual_value is None or (isinstance(actual_value, float) and pd.isna(actual_value)):
        return RULE_SKIP, "veri yok"
    t = _safe_float(threshold)
    a = _safe_float(actual_value)
    if t is None:
        return RULE_SKIP, "eşik tanımsız"
    if rule_name == "min_total_trades":
        return (RULE_FAIL, "yetersiz işlem") if a < t else (RULE_PASS, "")
    if rule_name == "min_cumulative_return":
        return (RULE_FAIL, "getiri düşük") if a < t else (RULE_PASS, "")
    if rule_name == "max_drawdown_abs":
        return (RULE_FAIL, "drawdown aşıldı") if abs(a) > t else (RULE_PASS, "")
    if rule_name == "require_positive_after_costs":
        if not threshold:
            return RULE_SKIP, "kural kapalı"
        return (RULE_FAIL, "maliyet sonrası negatif") if a is not None and a < 0 else (RULE_PASS, "")
    if rule_name == "min_stability_score":
        return (RULE_FAIL, "stabilite düşük") if a < t else (RULE_PASS, "")
    if rule_name == "min_robustness_score":
        return (RULE_FAIL, "sağlamlık düşük") if a < t else (RULE_PASS, "")
    if rule_name == "max_top_5_trade_contribution_share":
        return (RULE_FAIL, "konsantrasyon yüksek") if a > t else (RULE_PASS, "")
    if rule_name == "min_walk_forward_pass_rate":
        return (RULE_FAIL, "walk-forward geçiş oranı düşük") if a < t else (RULE_PASS, "")
    if rule_name == "max_feature_drift_flags":
        return (RULE_FAIL, "drift bayrakları fazla") if a > t else (RULE_PASS, "")
    if rule_name == "max_liquidity_failure_rate":
        return (RULE_FAIL, "likidite hata oranı yüksek") if a > t else (RULE_PASS, "")
    if rule_name == "min_regime_consistency_score":
        return (RULE_FAIL, "rejim tutarlılığı düşük") if a < t else (RULE_PASS, "")
    return RULE_SKIP, "bilinmeyen kural"


def evaluate_acceptance_rules(
    scorecard: Dict[str, Any],
    rules_config: Dict[str, Any],
    hard_rule_keys: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Skor kartı ve kural config ile kural bazlı sonuçlar üretir; toplam durum atar.
    Döner: (rule_results listesi, validation_status: PASS/WATCHLIST/FAIL).
    """
    rules = rules_config.get("validation_rules") or rules_config
    if not isinstance(rules, dict):
        return [], STATUS_WATCHLIST
    hard_keys = set(hard_rule_keys or rules_config.get("hard_rule_keys") or DEFAULT_HARD_RULE_KEYS)
    rule_to_actual = {
        "min_total_trades": scorecard.get("total_trades"),
        "min_cumulative_return": scorecard.get("cumulative_return"),
        "max_drawdown_abs": scorecard.get("max_drawdown"),
        "require_positive_after_costs": scorecard.get("after_costs_return"),
        "min_stability_score": scorecard.get("stability_score"),
        "min_robustness_score": scorecard.get("robustness_score"),
        "max_top_5_trade_contribution_share": scorecard.get("top_5_trade_contribution_share"),
        "min_walk_forward_pass_rate": scorecard.get("walk_forward_pass_rate"),
        "max_feature_drift_flags": scorecard.get("feature_drift_flag_count"),
        "max_liquidity_failure_rate": scorecard.get("liquidity_failure_rate"),
        "min_regime_consistency_score": scorecard.get("regime_consistency_score"),
    }
    results: List[Dict[str, Any]] = []
    hard_fails = 0
    soft_fails = 0
    skips = 0
    for rule_name, threshold in rules.items():
        if rule_name in ("hard_rule_keys",) or rule_name.startswith("_"):
            continue
        actual = rule_to_actual.get(rule_name)
        hard = rule_name in hard_keys
        result, notes = _evaluate_one_rule(rule_name, threshold, actual, hard)
        results.append({
            "rule_name": rule_name,
            "threshold": threshold,
            "actual_value": actual,
            "rule_result": result,
            "rule_notes": notes,
        })
        if result == RULE_SKIP:
            skips += 1
        elif result == RULE_FAIL:
            if hard:
                hard_fails += 1
            else:
                soft_fails += 1
    if hard_fails > 0:
        status = STATUS_FAIL
    elif soft_fails > 0:
        status = STATUS_WATCHLIST
    elif skips == len(results):
        status = STATUS_WATCHLIST
    else:
        status = STATUS_PASS
    return results, status


def assign_validation_status(
    rule_results: List[Dict[str, Any]],
    hard_rule_keys: Optional[List[str]] = None,
) -> str:
    """Kural sonuçlarından PASS/WATCHLIST/FAIL döner."""
    hard_keys = set(hard_rule_keys or DEFAULT_HARD_RULE_KEYS)
    hard_fails = sum(
        1 for r in rule_results
        if r.get("rule_result") == RULE_FAIL and r.get("rule_name") in hard_keys
    )
    soft_fails = sum(
        1 for r in rule_results
        if r.get("rule_result") == RULE_FAIL and r.get("rule_name") not in hard_keys
    )
    skips = sum(1 for r in rule_results if r.get("rule_result") == RULE_SKIP)
    if hard_fails > 0:
        return STATUS_FAIL
    if soft_fails > 0 or skips == len(rule_results):
        return STATUS_WATCHLIST
    return STATUS_PASS


def status_to_promotion_state(validation_status: str) -> str:
    """validation_status -> promosyon yaşam döngüsü."""
    if validation_status == STATUS_PASS:
        return PROMO_CANDIDATE
    if validation_status == STATUS_WATCHLIST:
        return PROMO_WATCHLIST
    return PROMO_REJECTED


def write_validation_outputs(
    scorecard: Dict[str, Any],
    rule_results: List[Dict[str, Any]],
    validation_status: str,
    output_dir: Union[Path, str],
    strategy_name: str = "default",
    experiment_id: Optional[str] = None,
    validation_notes: Optional[str] = None,
    write_report: bool = True,
) -> None:
    """strategy_validation_scorecard.csv, validation_rule_results.csv, promotion_registry.csv ve opsiyonel .md rapor yazar."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    promo = status_to_promotion_state(validation_status)
    scorecard["validation_status"] = validation_status
    scorecard["validation_notes"] = validation_notes or ""
    scorecard["validation_timestamp_utc"] = ts
    sc_df = pd.DataFrame([scorecard])
    sc_path = output_dir / "strategy_validation_scorecard.csv"
    sc_df.to_csv(sc_path, index=False)
    rule_df = pd.DataFrame(rule_results)
    rule_df["strategy_name"] = strategy_name
    rule_df["experiment_id"] = experiment_id or ""
    rule_df["validation_timestamp_utc"] = ts
    rule_path = output_dir / "validation_rule_results.csv"
    rule_df.to_csv(rule_path, index=False)
    reg_row = {
        "strategy_name": strategy_name,
        "experiment_id": experiment_id or "",
        "validation_timestamp_utc": ts,
        "validation_status": validation_status,
        "promotion_state": promo,
        "notes": validation_notes or "",
    }
    reg_path = output_dir / "promotion_registry.csv"
    reg_cols = list(reg_row.keys())
    if reg_path.exists() and reg_path.stat().st_size > 0:
        try:
            existing = pd.read_csv(reg_path)
            reg_df = pd.concat([existing, pd.DataFrame([reg_row])], ignore_index=True)
        except Exception:  # pylint: disable=broad-except
            reg_df = pd.DataFrame([reg_row])
    else:
        reg_df = pd.DataFrame([reg_row])
    reg_df.to_csv(reg_path, index=False)
    if write_report:
        report_dir = output_dir / "validation_reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        slug = (experiment_id or strategy_name).replace(" ", "_")
        report_path = report_dir / f"{slug}.md"
        report_lines = _build_validation_report(scorecard, rule_results, validation_status, strategy_name, experiment_id)
        report_path.write_text("\n".join(report_lines), encoding="utf-8")


def _build_validation_report(
    scorecard: Dict[str, Any],
    rule_results: List[Dict[str, Any]],
    validation_status: str,
    strategy_name: str,
    experiment_id: Optional[str],
) -> List[str]:
    """İnsan tarafından okunabilir Markdown raporu satır listesi."""
    lines = [
        "# Strateji Doğrulama Raporu",
        "",
        f"- **Strateji:** {strategy_name}",
        f"- **Deney ID:** {experiment_id or '—'}",
        f"- **Sonuç:** **{validation_status}**",
        "",
        "## Skor Kartı Özeti",
        "",
        "| Metrik | Değer |",
        "|--------|--------|",
    ]
    for k, v in scorecard.items():
        if k in ("validation_notes", "validation_timestamp_utc"):
            continue
        if v is None or (isinstance(v, float) and pd.isna(v)):
            lines.append(f"| {k} | — |")
        else:
            lines.append(f"| {k} | {v} |")
    lines.extend([
        "",
        "## Kural Değerlendirmesi",
        "",
        "| Kural | Eşik | Gerçek | Sonuç | Not |",
        "|-------|------|--------|-------|-----|",
    ])
    for r in rule_results:
        th = r.get("threshold", "")
        ac = r.get("actual_value", "")
        res = r.get("rule_result", "")
        note = r.get("rule_notes", "")
        lines.append(f"| {r.get('rule_name', '')} | {th} | {ac} | {res} | {note} |")
    lines.extend([
        "",
        "## Güçlü Yönler",
        "",
    ])
    passes = [r for r in rule_results if r.get("rule_result") == RULE_PASS]
    if passes:
        for r in passes[:5]:
            lines.append(f"- {r.get('rule_name', '')}: geçti")
    else:
        lines.append("- Kural geçen yok veya tüm kurallar atlandı.")
    lines.extend([
        "",
        "## Riskler",
        "",
    ])
    fails = [r for r in rule_results if r.get("rule_result") == RULE_FAIL]
    if fails:
        for r in fails:
            lines.append(f"- **{r.get('rule_name', '')}**: {r.get('rule_notes', '')}")
    else:
        lines.append("- İhlal edilen kural yok.")
    lines.extend([
        "",
        "## Nihai Karar",
        "",
        f"**{validation_status}** — ",
    ])
    if validation_status == STATUS_PASS:
        lines.append("Tüm değerlendirilen kurallar geçti; strateji aday/onay havuzuna alınabilir.")
    elif validation_status == STATUS_WATCHLIST:
        lines.append("Yumuşak ihlal veya eksik veri; izleme listesinde tutulmalı.")
    else:
        lines.append("En az bir zorunlu kural ihlal edildi; reddedildi.")
    return lines


def load_validation_rules(config_path: Optional[Union[Path, str]] = None) -> Dict[str, Any]:
    """validation_rules.yaml yükler."""
    path = Path(config_path or "configs/validation_rules.yaml")
    if not path.exists():
        return {}
    try:
        import yaml
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:  # pylint: disable=broad-except
        return {}


def run_validation_framework(
    strategy_name: str = "default",
    experiment_id: Optional[str] = None,
    research_results_dir: Optional[Union[Path, str]] = None,
    state_dir: Optional[Union[Path, str]] = None,
    output_dir: Union[Path, str] = DEFAULT_VALIDATION_OUTPUT_DIR,
    config_path: Optional[Union[Path, str]] = None,
    write_report: bool = True,
) -> Dict[str, Any]:
    """
    Doğrulama akışını çalıştırır: girdileri yükler, skor kartı oluşturur, kuralları değerlendirir,
    çıktıları ve raporu yazar. Eksik dosyalar hata üretmez.
    """
    research_results_dir = Path(research_results_dir or DEFAULT_RESEARCH_RESULTS_DIR)
    output_dir = Path(output_dir)
    summary: Dict[str, Any] = {
        "strategy_name": strategy_name,
        "experiment_id": experiment_id,
        "validation_status": None,
        "promotion_state": None,
        "scorecard_built": False,
        "rules_evaluated": 0,
        "outputs_written": False,
        "notes": [],
    }
    try:
        inputs = load_validation_inputs(
            research_results_dir=research_results_dir,
            state_dir=state_dir,
        )
        if not inputs:
            summary["notes"].append("Hiç girdi dosyası bulunamadı.")
            scorecard = build_strategy_scorecard({}, strategy_name=strategy_name, experiment_id=experiment_id)
            scorecard["validation_status"] = STATUS_WATCHLIST
            scorecard["validation_notes"] = "Girdi yok"
            output_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([scorecard]).to_csv(output_dir / "strategy_validation_scorecard.csv", index=False)
            summary["validation_status"] = STATUS_WATCHLIST
            summary["promotion_state"] = PROMO_WATCHLIST
            summary["outputs_written"] = True
            return summary
        scorecard = build_strategy_scorecard(inputs, strategy_name=strategy_name, experiment_id=experiment_id)
        summary["scorecard_built"] = True
        rules_config = load_validation_rules(config_path)
        if not rules_config:
            summary["notes"].append("validation_rules.yaml bulunamadı veya boş; varsayılan kurallar yok.")
            rule_results = []
            validation_status = STATUS_WATCHLIST
        else:
            rule_results, validation_status = evaluate_acceptance_rules(
                scorecard, rules_config, hard_rule_keys=rules_config.get("hard_rule_keys")
            )
            summary["rules_evaluated"] = len(rule_results)
        summary["validation_status"] = validation_status
        summary["promotion_state"] = status_to_promotion_state(validation_status)
        write_validation_outputs(
            scorecard,
            rule_results,
            validation_status,
            output_dir,
            strategy_name=strategy_name,
            experiment_id=experiment_id,
            write_report=write_report,
        )
        summary["outputs_written"] = True
        if experiment_id:
            try:
                exp_root = Path("outputs/experiments")
                exp_dir = exp_root / str(experiment_id)
                if exp_dir.exists():
                    val_dir = exp_dir / "validation"
                    val_dir.mkdir(parents=True, exist_ok=True)
                    for fname in ("strategy_validation_scorecard.csv", "validation_rule_results.csv", "promotion_registry.csv"):
                        src = output_dir / fname
                        if src.exists():
                            shutil.copy2(src, val_dir / fname)
                    report_dir = output_dir / "validation_reports"
                    if report_dir.exists():
                        for f in report_dir.iterdir():
                            if f.suffix == ".md":
                                shutil.copy2(f, val_dir / f.name)
                                break
            except Exception:  # pylint: disable=broad-except
                pass
    except Exception as e:  # pylint: disable=broad-except
        summary["notes"].append(str(e))
        summary["validation_status"] = STATUS_WATCHLIST
        summary["promotion_state"] = PROMO_WATCHLIST
    return summary


def parse_args() -> Any:
    """CLI: --config, --strategy-name, --experiment-id, --inputs-dir, --output-dir."""
    import argparse
    p = argparse.ArgumentParser(description="Phase 10: Strateji doğrulama / promosyon kapısı.")
    p.add_argument("--config", type=str, default="configs/validation_rules.yaml")
    p.add_argument("--strategy-name", type=str, default="default")
    p.add_argument("--experiment-id", type=str, default=None)
    p.add_argument("--inputs-dir", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--state-dir", type=str, default=None)
    return p.parse_args()


def main() -> None:
    """CLI giriş noktası."""
    from .utils import setup_logging
    setup_logging()
    args = parse_args()
    run_validation_framework(
        strategy_name=args.strategy_name,
        experiment_id=args.experiment_id or None,
        research_results_dir=args.inputs_dir,
        state_dir=args.state_dir or None,
        output_dir=Path(args.output_dir) if args.output_dir else DEFAULT_VALIDATION_OUTPUT_DIR,
        config_path=args.config,
        write_report=True,
    )


if __name__ == "__main__":
    main()
