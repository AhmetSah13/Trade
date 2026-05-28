from __future__ import annotations

"""
Preflight / Environment Validation Engine (v1).

Amaç:
- Günlük orkestrasyon veya büyük pipeline adımlarından önce ortam ve repo hazırlığını
  deterministik şekilde doğrulamak.
- Eksik paket, eksik dosya/klasör, boş data store, eksik benchmark gibi sorunları
  "run" başlamadan görünür hale getirmek.

Özellikler:
- Missing import durumunda crash etmez; FAIL/WARN üretir.
- Opsiyonel kontroller WARN; kritik bağımlılıklar FAIL.
"""

import argparse
import csv
import importlib.util
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


STATUS_PASS = "PASS"
STATUS_WARN = "WARN"
STATUS_FAIL = "FAIL"

OVERALL_READY = "READY"
OVERALL_NOT_READY = "NOT_READY"
OVERALL_READY_WITH_WARNINGS = "READY_WITH_WARNINGS"


@dataclass
class PreflightConfig:
    # Kategori bazlı kontroller
    check_python_packages: bool = True
    check_file_readiness: bool = True
    check_data_store: bool = True
    check_pipeline_readiness: bool = True
    check_data_integrity_guard: bool = True
    check_project_relocation: bool = True

    # Pipeline bağlamı
    ticker_file: str = "data/tickers_nasdaq100.txt"
    universe: str = "nasdaq100"
    paper_state_dir: str = "outputs/paper_trading_pipeline"
    output_dir: str = "outputs/daily_run"

    # Strategy promotion kanıtları
    run_strategy_promotion: bool = False
    scenario_summary_csv: str = "outputs/experiments/scenario_runs_summary.csv"
    edge_ranking_csv: Optional[str] = None

    # Adım bazlı enable (preflight bunları kullanarak prerequisite doğrular)
    run_signal_generation: bool = True
    run_paper_trading: bool = True
    run_monitoring: bool = True
    run_data_update: bool = False

    # Paket kontrol listesi (min)
    required_packages: Tuple[str, ...] = ("pandas",)
    optional_packages: Tuple[str, ...] = ("numpy", "yfinance")

    # Data integrity guard seçenekleri
    data_integrity_full_scan_mode: bool = False
    data_integrity_sample_size: int = 15
    data_integrity_max_staleness_days: int = 5


@dataclass
class PreflightCheckResult:
    check_name: str
    category: str
    status: str
    message: str
    suggested_fix: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pkg_installed(pkg: str) -> bool:
    return importlib.util.find_spec(pkg) is not None


def validate_environment(cfg: PreflightConfig) -> List[PreflightCheckResult]:
    results: List[PreflightCheckResult] = []
    if not cfg.check_python_packages:
        return results

    # Required packages
    for pkg in cfg.required_packages:
        ok = _pkg_installed(pkg)
        results.append(
            PreflightCheckResult(
                check_name=f"package:{pkg}",
                category="python_environment",
                status=STATUS_PASS if ok else STATUS_FAIL,
                message=("Paket kurulu." if ok else "Paket eksik."),
                suggested_fix=("" if ok else f"`pip install {pkg}`"),
            )
        )

    # Optional packages (WARN)
    for pkg in cfg.optional_packages:
        ok = _pkg_installed(pkg)
        results.append(
            PreflightCheckResult(
                check_name=f"optional_package:{pkg}",
                category="python_environment",
                status=STATUS_PASS if ok else STATUS_WARN,
                message=("Opsiyonel paket kurulu." if ok else "Opsiyonel paket eksik (bazı modüller etkilenebilir)."),
                suggested_fix=("" if ok else f"`pip install {pkg}` (ihtiyaç varsa)"),
            )
        )

    return results


_VENV_COMMAND_RE = re.compile(r"^\s*command\s*=\s*.+-m\s+venv\s+(.+)\s*$", re.IGNORECASE | re.MULTILINE)
_ACTIVE_REPORT_FILES = (
    "reports/daily_decision_report.json",
    "reports/unified_decision.json",
    "reports/evaluator_bundle_health.json",
    "reports/execution_outcome_evaluation_summary.json",
)


def _read_text_if_exists(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def validate_project_relocation(cfg: PreflightConfig, repo_root: Path) -> List[PreflightCheckResult]:
    """Proje taşındıktan sonra kırık venv ve eski mutlak yolları tespit eder."""
    results: List[PreflightCheckResult] = []
    if not cfg.check_project_relocation:
        return results

    root = repo_root.resolve()
    try:
        from config.paths import PROJECT_ROOT

        paths_root = PROJECT_ROOT.resolve()
        if paths_root == root:
            results.append(
                PreflightCheckResult(
                    check_name="project_root_consistent",
                    category="relocation",
                    status=STATUS_PASS,
                    message=f"config.paths.PROJECT_ROOT repo ile uyumlu: {root}",
                )
            )
        else:
            results.append(
                PreflightCheckResult(
                    check_name="project_root_consistent",
                    category="relocation",
                    status=STATUS_FAIL,
                    message=(
                        f"config.paths.PROJECT_ROOT ({paths_root}) çalışma dizini ({root}) ile uyuşmuyor."
                    ),
                    suggested_fix="Komutları proje kökünden çalıştırın: cd D:\\Projectzz\\Trade",
                )
            )
    except Exception as exc:  # noqa: BLE001
        results.append(
            PreflightCheckResult(
                check_name="project_root_consistent",
                category="relocation",
                status=STATUS_WARN,
                message=f"PROJECT_ROOT doğrulanamadı: {exc}",
            )
        )

    venv_python = root / "venv" / "Scripts" / "python.exe"
    if not venv_python.exists():
        results.append(
            PreflightCheckResult(
                check_name="venv_present",
                category="relocation",
                status=STATUS_WARN,
                message="venv\\Scripts\\python.exe bulunamadı (run_daily.bat ve bazı scriptler venv bekler).",
                suggested_fix="PowerShell: .\\scripts\\recreate_venv.ps1",
            )
        )
    else:
        results.append(
            PreflightCheckResult(
                check_name="venv_present",
                category="relocation",
                status=STATUS_PASS,
                message=f"venv mevcut: {venv_python}",
            )
        )
        cfg_text = _read_text_if_exists(root / "venv" / "pyvenv.cfg")
        match = _VENV_COMMAND_RE.search(cfg_text)
        if match:
            recorded = Path(match.group(1).strip()).resolve()
            expected = (root / "venv").resolve()
            if recorded != expected:
                results.append(
                    PreflightCheckResult(
                        check_name="venv_creation_path",
                        category="relocation",
                        status=STATUS_FAIL,
                        message=f"venv eski konumda oluşturulmuş görünüyor: {recorded} (beklenen: {expected})",
                        suggested_fix="PowerShell: .\\scripts\\recreate_venv.ps1",
                        details={"recorded_venv_path": str(recorded), "expected_venv_path": str(expected)},
                    )
                )
            else:
                results.append(
                    PreflightCheckResult(
                        check_name="venv_creation_path",
                        category="relocation",
                        status=STATUS_PASS,
                        message="venv pyvenv.cfg yolu güncel repo ile uyumlu.",
                    )
                )

        exe = Path(sys.executable).resolve()
        if exe != venv_python.resolve() and str(root).lower() in str(exe).lower():
            results.append(
                PreflightCheckResult(
                    check_name="active_python_is_project_venv",
                    category="relocation",
                    status=STATUS_WARN,
                    message=f"Aktif Python proje venv'i değil: {exe}",
                    suggested_fix="venv\\Scripts\\activate veya scripts\\recreate_venv.ps1 sonrası tekrar deneyin.",
                )
            )
        elif exe == venv_python.resolve():
            results.append(
                PreflightCheckResult(
                    check_name="active_python_is_project_venv",
                    category="relocation",
                    status=STATUS_PASS,
                    message="Aktif Python proje venv'i kullanıyor.",
                )
            )

    stale_hits: List[str] = []
    for rel in _ACTIVE_REPORT_FILES:
        path = root / rel
        if not path.is_file():
            continue
        text = _read_text_if_exists(path)
        if "OneDrive" in text and "Desktop\\Trade" in text.replace("/", "\\"):
            stale_hits.append(rel)
        for line in text.splitlines():
            if ":\\" not in line and ":/" not in line:
                continue
            for token in re.findall(r"[A-Za-z]:[\\/][^\s\"',}\]]+", line):
                p = Path(token.strip().strip('"').strip("'"))
                if p.is_absolute() and not p.exists():
                    rel_token = str(p)
                    if rel_token not in stale_hits and str(root) not in rel_token:
                        stale_hits.append(f"{rel}: {rel_token}")

    if stale_hits:
        results.append(
            PreflightCheckResult(
                check_name="active_reports_stale_paths",
                category="relocation",
                status=STATUS_WARN,
                message="Aktif raporlarda var olmayan veya eski konum yolları bulundu.",
                suggested_fix="Pipeline'ı yeniden çalıştırın; gerekirse reports/*.json güncellenir.",
                details={"hits": stale_hits[:20]},
            )
        )
    else:
        results.append(
            PreflightCheckResult(
                check_name="active_reports_stale_paths",
                category="relocation",
                status=STATUS_PASS,
                message="Aktif rapor dosyalarında belirgin eski mutlak yol sorunu yok.",
            )
        )

    return results


def validate_file_readiness(cfg: PreflightConfig, repo_root: Path) -> List[PreflightCheckResult]:
    results: List[PreflightCheckResult] = []
    if not cfg.check_file_readiness:
        return results

    # Ticker file
    tf = repo_root / cfg.ticker_file
    if cfg.run_signal_generation or cfg.run_paper_trading or cfg.run_data_update:
        if tf.exists() and tf.stat().st_size > 0:
            results.append(
                PreflightCheckResult(
                    check_name="ticker_file_exists",
                    category="files",
                    status=STATUS_PASS,
                    message=f"Ticker dosyası mevcut: {tf}",
                )
            )
        else:
            results.append(
                PreflightCheckResult(
                    check_name="ticker_file_exists",
                    category="files",
                    status=STATUS_FAIL,
                    message=f"Ticker dosyası yok veya boş: {tf}",
                    suggested_fix="Ticker dosyasını oluşturun/doldurun (örn. data/tickers_nasdaq100.txt).",
                )
            )

    # Output directories creatable
    out_dir = repo_root / cfg.output_dir
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        results.append(
            PreflightCheckResult(
                check_name="output_dir_writable",
                category="files",
                status=STATUS_PASS,
                message=f"Output dizini hazır: {out_dir}",
            )
        )
    except Exception as exc:  # noqa: BLE001
        results.append(
            PreflightCheckResult(
                check_name="output_dir_writable",
                category="files",
                status=STATUS_FAIL,
                message=f"Output dizini oluşturulamıyor: {out_dir} ({exc})",
                suggested_fix="Yazma izinlerini ve path'i kontrol edin.",
            )
        )

    # Paper state dir (create if paper trading enabled)
    ps = repo_root / cfg.paper_state_dir
    if cfg.run_paper_trading or cfg.run_monitoring:
        try:
            ps.mkdir(parents=True, exist_ok=True)
            results.append(
                PreflightCheckResult(
                    check_name="paper_state_dir_ready",
                    category="files",
                    status=STATUS_PASS,
                    message=f"Paper state dizini hazır: {ps}",
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                PreflightCheckResult(
                    check_name="paper_state_dir_ready",
                    category="files",
                    status=STATUS_FAIL,
                    message=f"Paper state dizini oluşturulamıyor: {ps} ({exc})",
                    suggested_fix="Yazma izinlerini ve path'i kontrol edin.",
                )
            )

    # Strategy promotion evidence files (if enabled)
    if cfg.run_strategy_promotion:
        ss = repo_root / cfg.scenario_summary_csv
        if ss.exists() and ss.stat().st_size > 0:
            results.append(
                PreflightCheckResult(
                    check_name="scenario_summary_ready",
                    category="files",
                    status=STATUS_PASS,
                    message=f"Scenario summary mevcut: {ss}",
                )
            )
        else:
            results.append(
                PreflightCheckResult(
                    check_name="scenario_summary_ready",
                    category="files",
                    status=STATUS_FAIL,
                    message=f"Scenario summary yok/boş: {ss}",
                    suggested_fix="Önce senaryo/deney çalıştırıp scenario_runs_summary.csv üretin.",
                )
            )
        if cfg.edge_ranking_csv:
            er = repo_root / cfg.edge_ranking_csv
            if er.exists() and er.stat().st_size > 0:
                results.append(
                    PreflightCheckResult(
                        check_name="edge_ranking_ready",
                        category="files",
                        status=STATUS_PASS,
                        message=f"Edge ranking mevcut: {er}",
                    )
                )
            else:
                results.append(
                    PreflightCheckResult(
                        check_name="edge_ranking_ready",
                        category="files",
                        status=STATUS_WARN,
                        message=f"Edge ranking yok/boş: {er} (fallback kullanılacak)",
                        suggested_fix="İsterseniz edge_discovery_engine çalıştırıp edge_ranking.csv üretin.",
                    )
                )

    return results


def validate_data_store(cfg: PreflightConfig, repo_root: Path) -> List[PreflightCheckResult]:
    results: List[PreflightCheckResult] = []
    if not cfg.check_data_store:
        return results

    # Data root
    data_root = repo_root / "data" / "market_data"
    if not data_root.exists():
        results.append(
            PreflightCheckResult(
                check_name="data_store_root_exists",
                category="data",
                status=STATUS_FAIL,
                message=f"Data store root yok: {data_root}",
                suggested_fix="Önce `python -m src.data_pipeline.daily_data_updater ...` ile store'u doldurun.",
            )
        )
        return results

    results.append(
        PreflightCheckResult(
            check_name="data_store_root_exists",
            category="data",
            status=STATUS_PASS,
            message=f"Data store root mevcut: {data_root}",
        )
    )

    # Universe dir existence (WARN if data_update enabled it will be created; FAIL if running signals/paper but missing)
    uni_dir = data_root / cfg.universe
    if (cfg.run_signal_generation or cfg.run_paper_trading) and not uni_dir.exists():
        results.append(
            PreflightCheckResult(
                check_name="universe_dir_exists",
                category="data",
                status=STATUS_FAIL,
                message=f"Universe dizini yok: {uni_dir}",
                suggested_fix=f"`python -m src.data_pipeline.daily_data_updater --ticker-file {cfg.ticker_file} --universe {cfg.universe} --initial-period {cfg.initial_period}`",
            )
        )
    else:
        status = STATUS_PASS if uni_dir.exists() else STATUS_WARN
        msg = f"Universe dizini {'mevcut' if uni_dir.exists() else 'yok'}: {uni_dir}"
        fix = "" if uni_dir.exists() else "Signal/paper çalıştırmadan önce universe verisini doldurun."
        results.append(
            PreflightCheckResult(
                check_name="universe_dir_exists",
                category="data",
                status=status,
                message=msg,
                suggested_fix=fix,
            )
        )

    # Benchmarks existence (SPY/QQQ)
    bench_dir = data_root / "benchmarks"
    spy = bench_dir / "SPY.csv"
    qqq = bench_dir / "QQQ.csv"
    if (cfg.run_signal_generation or cfg.run_paper_trading) and (not spy.exists() or not qqq.exists()):
        results.append(
            PreflightCheckResult(
                check_name="benchmarks_exist",
                category="data",
                status=STATUS_FAIL,
                message=f"Benchmark eksik: SPY={spy.exists()}, QQQ={qqq.exists()}",
                suggested_fix="daily_data_updater çalıştırırken benchmarks indirilmiş olmalı; gerekirse updater'ı yeniden çalıştırın.",
            )
        )
    else:
        results.append(
            PreflightCheckResult(
                check_name="benchmarks_exist",
                category="data",
                status=STATUS_PASS if (spy.exists() and qqq.exists()) else STATUS_WARN,
                message=f"Benchmark durumu: SPY={spy.exists()}, QQQ={qqq.exists()}",
            )
        )

    # Detect obviously empty store state (WARN)
    # Eğer universe dizini var ama içinde .csv yoksa veya çok azsa.
    if uni_dir.exists():
        csvs = list(uni_dir.glob("*.csv"))
        if len(csvs) == 0:
            results.append(
                PreflightCheckResult(
                    check_name="universe_not_empty",
                    category="data",
                    status=STATUS_FAIL if (cfg.run_signal_generation or cfg.run_paper_trading) else STATUS_WARN,
                    message=f"Universe dizini boş: {uni_dir}",
                    suggested_fix="Ticker'lar için veri indirip store'a yazın (daily_data_updater).",
                )
            )
        elif len(csvs) < 5:
            results.append(
                PreflightCheckResult(
                    check_name="universe_not_empty",
                    category="data",
                    status=STATUS_WARN,
                    message=f"Universe dizininde az sayıda CSV var: {len(csvs)}",
                    suggested_fix="Evrendeki ticker sayısı beklenenden fazlaysa store'u tamamlayın.",
                )
            )
        else:
            results.append(
                PreflightCheckResult(
                    check_name="universe_not_empty",
                    category="data",
                    status=STATUS_PASS,
                    message=f"Universe CSV sayısı: {len(csvs)}",
                )
            )

    return results


def validate_pipeline_readiness(cfg: PreflightConfig, repo_root: Path) -> List[PreflightCheckResult]:
    results: List[PreflightCheckResult] = []
    if not cfg.check_pipeline_readiness:
        return results

    # Signal generation prerequisites: pandas + store + ticker file
    if cfg.run_signal_generation:
        pandas_ok = _pkg_installed("pandas")
        results.append(
            PreflightCheckResult(
                check_name="signal_generation_requires_pandas",
                category="pipeline",
                status=STATUS_PASS if pandas_ok else STATUS_FAIL,
                message=("Signal generation için pandas hazır." if pandas_ok else "Signal generation pandas olmadan çalışmaz."),
                suggested_fix=("" if pandas_ok else "`pip install pandas`"),
            )
        )

    # Paper trading prerequisites: pandas + store + benchmark + state dir
    if cfg.run_paper_trading:
        pandas_ok = _pkg_installed("pandas")
        results.append(
            PreflightCheckResult(
                check_name="paper_trading_requires_pandas",
                category="pipeline",
                status=STATUS_PASS if pandas_ok else STATUS_FAIL,
                message=("Paper trading için pandas hazır." if pandas_ok else "Paper trading pandas olmadan çalışmaz."),
                suggested_fix=("" if pandas_ok else "`pip install pandas`"),
            )
        )

    # Monitoring prerequisites: paper trading state outputs exist (WARN if missing because run may produce them)
    if cfg.run_monitoring and not cfg.run_paper_trading:
        # Sadece monitoring çalışacaksa, beklenen raporlar zaten olmalı
        state_dir = repo_root / cfg.paper_state_dir
        md = state_dir / "daily_monitor_report.md"
        js = state_dir / "daily_monitor_report.json"
        ok = md.exists() and md.stat().st_size > 0 and js.exists() and js.stat().st_size > 0
        results.append(
            PreflightCheckResult(
                check_name="monitoring_outputs_present",
                category="pipeline",
                status=STATUS_PASS if ok else STATUS_WARN,
                message=("Monitoring çıktıları mevcut." if ok else "Monitoring çıktıları yok/boş (paper_trading çalışmadan normal olabilir)."),
                suggested_fix=("—" if ok else "Önce paper_trading çalıştırın veya monitor'u yeniden üretin."),
            )
        )

    # Strategy promotion prerequisites: research evidence must exist
    if cfg.run_strategy_promotion:
        ss = repo_root / cfg.scenario_summary_csv
        ok = ss.exists() and ss.stat().st_size > 0
        results.append(
            PreflightCheckResult(
                check_name="strategy_promotion_requires_research_evidence",
                category="pipeline",
                status=STATUS_PASS if ok else STATUS_FAIL,
                message=("Strategy promotion için research kanıtı hazır." if ok else "Strategy promotion için scenario summary yok/boş."),
                suggested_fix=("" if ok else "Önce senaryo/deney çalıştırıp `scenario_runs_summary.csv` üretin."),
            )
        )

    return results


def validate_data_integrity_guard(cfg: PreflightConfig, repo_root: Path) -> List[PreflightCheckResult]:
    """
    Data integrity guard'ı çalıştırır ve BROKEN/WARNING durumunu preflight'e yansıtır.
    Bu kontrol pandas gerektirmez.
    """
    results: List[PreflightCheckResult] = []
    if not cfg.check_data_integrity_guard:
        return results

    try:
        from .data_pipeline.data_integrity_guard import DataIntegrityConfig, validate_market_data_store
    except Exception as exc:  # noqa: BLE001
        results.append(
            PreflightCheckResult(
                check_name="data_integrity_guard_import",
                category="data_integrity",
                status=STATUS_FAIL,
                message=f"Data integrity guard import edilemedi: {exc}",
                suggested_fix="Modül dosyasının varlığını ve import yollarını kontrol edin.",
            )
        )
        return results

    icfg = DataIntegrityConfig(
        market_data_root="data/market_data",
        universe=cfg.universe,
        ticker_file=cfg.ticker_file,
        full_scan_mode=cfg.data_integrity_full_scan_mode,
        sample_size=int(cfg.data_integrity_sample_size),
        max_staleness_days=int(cfg.data_integrity_max_staleness_days),
    )
    report = validate_market_data_store(icfg, repo_root=repo_root)
    overall = (report.get("summary", {}) or {}).get("overall_status")

    if overall == "BROKEN":
        results.append(
            PreflightCheckResult(
                check_name="data_integrity_overall",
                category="data_integrity",
                status=STATUS_FAIL,
                message="Market data store BROKEN (stale/bozuk veri tespit edildi).",
                suggested_fix="data_integrity_report.md inceleyin ve daily_data_updater ile veriyi düzeltin.",
                details={"summary": report.get("summary")},
            )
        )
    elif overall == "WARNING":
        results.append(
            PreflightCheckResult(
                check_name="data_integrity_overall",
                category="data_integrity",
                status=STATUS_WARN,
                message="Market data store WARNING (uyarılar var).",
                suggested_fix="data_integrity_report.md inceleyin; gerekiyorsa veriyi yenileyin.",
                details={"summary": report.get("summary")},
            )
        )
    else:
        results.append(
            PreflightCheckResult(
                check_name="data_integrity_overall",
                category="data_integrity",
                status=STATUS_PASS,
                message="Market data store HEALTHY.",
                details={"summary": report.get("summary")},
            )
        )

    return results


def summarize_preflight_status(results: List[PreflightCheckResult]) -> Dict[str, Any]:
    fails = [r for r in results if r.status == STATUS_FAIL]
    warns = [r for r in results if r.status == STATUS_WARN]
    if fails:
        overall = OVERALL_NOT_READY
    elif warns:
        overall = OVERALL_READY_WITH_WARNINGS
    else:
        overall = OVERALL_READY
    return {
        "overall_status": overall,
        "failed_checks": [asdict(r) for r in fails],
        "warnings": [asdict(r) for r in warns],
        "all_checks": [asdict(r) for r in results],
    }


def run_preflight_checks(
    cfg: Optional[PreflightConfig] = None,
    repo_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    cfg = cfg or PreflightConfig()
    root = Path(repo_root) if repo_root is not None else Path.cwd()

    results: List[PreflightCheckResult] = []
    results.extend(validate_environment(cfg))
    results.extend(validate_project_relocation(cfg, root))
    results.extend(validate_file_readiness(cfg, root))
    results.extend(validate_data_store(cfg, root))
    results.extend(validate_data_integrity_guard(cfg, root))
    results.extend(validate_pipeline_readiness(cfg, root))

    summary = summarize_preflight_status(results)
    summary["timestamp_utc"] = _now_utc_iso()
    summary["config"] = asdict(cfg)
    return summary


def _write_preflight_outputs(
    preflight: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "preflight_report.md"
    json_path = output_dir / "preflight_report.json"
    hist_path = output_dir / "preflight_history.csv"

    # JSON
    json_path.write_text(json.dumps(preflight, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown
    overall = preflight.get("overall_status")
    lines: List[str] = [
        "# Preflight Report (v1)",
        "",
        f"- **timestamp_utc:** {preflight.get('timestamp_utc')}",
        f"- **overall_status:** {overall}",
        "",
        "## 1. Failed checks",
        "",
    ]
    failed = preflight.get("failed_checks", []) or []
    if not failed:
        lines.append("- Yok.")
    else:
        for r in failed:
            lines.append(f"- **{r['check_name']}** ({r['category']}): {r['message']}")
            if r.get("suggested_fix"):
                lines.append(f"  - fix: {r['suggested_fix']}")
    lines.append("")

    lines.append("## 2. Warnings")
    lines.append("")
    warns = preflight.get("warnings", []) or []
    if not warns:
        lines.append("- Yok.")
    else:
        for r in warns:
            lines.append(f"- **{r['check_name']}** ({r['category']}): {r['message']}")
            if r.get("suggested_fix"):
                lines.append(f"  - fix: {r['suggested_fix']}")
    lines.append("")

    lines.append("## 3. All checks")
    lines.append("")
    lines.append("| category | check | status | message |")
    lines.append("|---|---|---|---|")
    for r in preflight.get("all_checks", []) or []:
        lines.append(f"| {r['category']} | {r['check_name']} | {r['status']} | {str(r['message']).replace('|', ' ')} |")
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")

    # History CSV (append)
    fieldnames = ["timestamp_utc", "overall_status", "fail_count", "warn_count"]
    row = {
        "timestamp_utc": preflight.get("timestamp_utc"),
        "overall_status": overall,
        "fail_count": len(failed),
        "warn_count": len(warns),
    }
    write_header = not hist_path.exists() or hist_path.stat().st_size == 0
    with hist_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(row)

    return {"md": str(md_path), "json": str(json_path), "csv": str(hist_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight check engine (v1).")
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--universe", type=str, default="nasdaq100")
    parser.add_argument("--paper-state-dir", type=str, default="outputs/paper_trading_pipeline")
    parser.add_argument("--output-dir", type=str, default="outputs/daily_run")

    parser.add_argument("--run-signal-generation", action="store_true")
    parser.add_argument("--run-paper-trading", action="store_true")
    parser.add_argument("--run-monitoring", action="store_true")
    parser.add_argument("--run-data-update", action="store_true")
    parser.add_argument("--run-strategy-promotion", action="store_true")
    parser.add_argument("--scenario-summary-csv", type=str, default="outputs/experiments/scenario_runs_summary.csv")
    parser.add_argument("--edge-ranking-csv", type=str, default=None)
    args = parser.parse_args()

    any_step = any([args.run_signal_generation, args.run_paper_trading, args.run_monitoring, args.run_data_update, args.run_strategy_promotion])
    if not any_step:
        run_signal = True
        run_paper = True
        run_monitor = True
        run_update = False
        run_promo = False
    else:
        run_signal = args.run_signal_generation
        run_paper = args.run_paper_trading
        run_monitor = args.run_monitoring
        run_update = args.run_data_update
        run_promo = args.run_strategy_promotion

    cfg = PreflightConfig(
        ticker_file=args.ticker_file,
        universe=args.universe,
        paper_state_dir=args.paper_state_dir,
        output_dir=args.output_dir,
        run_signal_generation=run_signal,
        run_paper_trading=run_paper,
        run_monitoring=run_monitor,
        run_data_update=run_update,
        run_strategy_promotion=run_promo,
        scenario_summary_csv=args.scenario_summary_csv,
        edge_ranking_csv=args.edge_ranking_csv,
    )
    preflight = run_preflight_checks(cfg)
    out_paths = _write_preflight_outputs(preflight, Path(args.output_dir))
    print(f"Preflight overall_status: {preflight.get('overall_status')}")
    print(f"Preflight report (md): {out_paths['md']}")
    print(f"Preflight report (json): {out_paths['json']}")


if __name__ == "__main__":
    main()

