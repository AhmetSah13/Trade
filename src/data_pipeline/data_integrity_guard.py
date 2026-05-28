from __future__ import annotations

"""
Data Freshness / Integrity Guard (v1).

Amaç:
- Canonical OHLCV CSV store'un sadece var olmasını değil, kullanılabilir ve güncel olmasını doğrulamak.
- Stale, bozuk, boş, şeması hatalı, bariz anomali içeren verilerle pipeline'ın çalışmasını engellemek
  veya en azından açıkça WARN/FAIL olarak raporlamak.

Not:
- Bu modül, ortamda pandas yokken de çalışabilsin diye stdlib (csv/datetime) ile yazılmıştır.
"""

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


FILE_PASS = "PASS"
FILE_WARN = "WARN"
FILE_FAIL = "FAIL"

HEALTHY = "HEALTHY"
WARNING = "WARNING"
BROKEN = "BROKEN"

REQUIRED_COLUMNS = ("Date", "Open", "High", "Low", "Close", "Volume")


@dataclass
class DataIntegrityConfig:
    market_data_root: str = "data/market_data"
    universe: str = "nasdaq100"
    ticker_file: str = "data/tickers_nasdaq100.txt"
    benchmark_tickers: Tuple[str, ...] = ("SPY", "QQQ")

    # Freshness
    max_staleness_days: int = 5  # hafta sonu + tatil toleransı için geniş bırakılır
    max_benchmark_universe_date_gap_days: int = 3

    # Structural integrity
    min_rows_per_file: int = 50
    fail_on_duplicate_dates: bool = True
    fail_on_missing_columns: bool = True

    # Sanity toleransları
    fail_on_negative_or_zero_prices: bool = True
    fail_on_negative_volume: bool = True
    max_null_ratio_warn: float = 0.01

    # Scan mode
    full_scan_mode: bool = False
    sample_size: int = 15
    random_seed: int = 42


@dataclass
class FileIntegrityResult:
    file_path: str
    ticker: str
    category: str  # benchmark | universe
    status: str
    latest_date: Optional[str] = None
    row_count: int = 0
    issues: List[str] = field(default_factory=list)
    suggested_fix: str = ""


def _today_utc_date() -> date:
    return datetime.now(timezone.utc).date()


def _parse_date(s: str) -> Optional[date]:
    s = (s or "").strip()
    if not s:
        return None
    # YFinance/store genellikle YYYY-MM-DD
    fmts = ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d")
    for fmt in fmts:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    # ISO datetime gibi gelirse
    try:
        return datetime.fromisoformat(s).date()
    except Exception:  # noqa: BLE001
        return None


def _safe_float(s: str) -> Optional[float]:
    try:
        s = (s or "").strip()
        if s == "" or s.upper() == "NAN":
            return None
        return float(s)
    except Exception:  # noqa: BLE001
        return None


def _null_ratio(nulls: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return nulls / total


def _status_from_issues(issues: List[str]) -> str:
    if any(i.startswith("FAIL:") for i in issues):
        return FILE_FAIL
    if issues:
        return FILE_WARN
    return FILE_PASS


def inspect_ohlcv_csv(
    path: Path,
    ticker: str,
    category: str,
    cfg: DataIntegrityConfig,
) -> FileIntegrityResult:
    issues: List[str] = []

    if not path.exists() or path.stat().st_size == 0:
        issues.append("FAIL:dosya_yok_veya_bos")
        return FileIntegrityResult(
            file_path=str(path),
            ticker=ticker,
            category=category,
            status=_status_from_issues(issues),
            latest_date=None,
            row_count=0,
            issues=issues,
            suggested_fix="daily_data_updater ile dosyayı yeniden oluşturun/indirin.",
        )

    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []

            missing = [c for c in REQUIRED_COLUMNS if c not in cols]
            if missing:
                msg = f"eksik_kolonlar:{','.join(missing)}"
                issues.append(("FAIL:" if cfg.fail_on_missing_columns else "WARN:") + msg)

            # Satır tarama
            row_count = 0
            latest: Optional[date] = None
            prev_d: Optional[date] = None
            dates_seen: set[date] = set()
            dup_dates = 0
            unsorted = 0

            bad_ohlc = 0
            bad_volume = 0
            null_cells = 0
            total_cells = 0

            for row in reader:
                row_count += 1
                d = _parse_date(row.get("Date", ""))
                if d is None:
                    issues.append("FAIL:tarih_parse_edilemedi")
                    # parse edilemeyen tarih çok kritik; ama taramaya devam et
                else:
                    if latest is None or d > latest:
                        latest = d
                    if prev_d is not None and d < prev_d:
                        unsorted += 1
                    if d in dates_seen:
                        dup_dates += 1
                    dates_seen.add(d)
                    prev_d = d

                # OHLCV sanity
                o = _safe_float(row.get("Open", ""))
                h = _safe_float(row.get("High", ""))
                l = _safe_float(row.get("Low", ""))
                c = _safe_float(row.get("Close", ""))
                v = _safe_float(row.get("Volume", ""))

                for x in (o, h, l, c, v):
                    total_cells += 1
                    if x is None or (isinstance(x, float) and math.isnan(x)):
                        null_cells += 1

                if cfg.fail_on_negative_or_zero_prices:
                    for name, x in (("Open", o), ("High", h), ("Low", l), ("Close", c)):
                        if x is not None and x <= 0:
                            bad_ohlc += 1
                            issues.append(f"FAIL:{name.lower()}_negatif_veya_sifir")
                            break

                if o is not None and h is not None and l is not None and c is not None:
                    if h < l:
                        bad_ohlc += 1
                        issues.append("FAIL:high_low_tutarsiz")
                    if not (l <= c <= h):
                        bad_ohlc += 1
                        issues.append("WARN:close_ohl_araligi_disinda")
                    if o < l - 1e-9 or o > h + 1e-9:
                        bad_ohlc += 1
                        issues.append("WARN:open_ohl_araligi_disinda")

                if cfg.fail_on_negative_volume and v is not None and v < 0:
                    bad_volume += 1
                    issues.append("FAIL:negatif_volume")

            # Yapısal/coverage kontroller
            if row_count < cfg.min_rows_per_file:
                issues.append("WARN:cok_az_satir")

            if unsorted > 0:
                issues.append("WARN:tarih_sirali_degildir")

            if dup_dates > 0:
                issues.append(("FAIL:" if cfg.fail_on_duplicate_dates else "WARN:") + "duplicate_tarih")

            nr = _null_ratio(null_cells, total_cells)
            if nr > cfg.max_null_ratio_warn:
                issues.append(f"WARN:yuksek_null_orani:{nr:.2%}")

            latest_str = latest.isoformat() if latest else None
            status = _status_from_issues(list(dict.fromkeys(issues)))  # uniq
            fix = ""
            if status == FILE_FAIL:
                fix = "Dosyayı yeniden indirip normalize edin (daily_data_updater) veya bozuk CSV'yi silip yeniden üretin."
            elif status == FILE_WARN:
                fix = "Uyarıları inceleyin; gerekiyorsa daily_data_updater ile düzeltin."

            return FileIntegrityResult(
                file_path=str(path),
                ticker=ticker,
                category=category,
                status=status,
                latest_date=latest_str,
                row_count=row_count,
                issues=sorted(set(issues)),
                suggested_fix=fix,
            )

    except Exception as exc:  # noqa: BLE001
        issues.append(f"FAIL:csv_okunamadi:{exc}")
        return FileIntegrityResult(
            file_path=str(path),
            ticker=ticker,
            category=category,
            status=_status_from_issues(issues),
            latest_date=None,
            row_count=0,
            issues=issues,
            suggested_fix="Dosyayı yeniden üretin; bozuk encoding/format olabilir.",
        )


def _read_tickers_file(path: Path) -> List[str]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    tickers: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.strip().upper()
        if not t or t.startswith("#"):
            continue
        tickers.append(t)
    # unique, preserve order
    seen = set()
    out = []
    for t in tickers:
        if t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def validate_benchmark_data(cfg: DataIntegrityConfig, root: Path) -> List[FileIntegrityResult]:
    results: List[FileIntegrityResult] = []
    bench_dir = root / cfg.market_data_root / "benchmarks"
    for t in cfg.benchmark_tickers:
        p = bench_dir / f"{t}.csv"
        results.append(inspect_ohlcv_csv(p, t, "benchmark", cfg))
    return results


def validate_universe_data(cfg: DataIntegrityConfig, root: Path) -> List[FileIntegrityResult]:
    results: List[FileIntegrityResult] = []
    uni_dir = root / cfg.market_data_root / cfg.universe

    if not uni_dir.exists():
        results.append(
            FileIntegrityResult(
                file_path=str(uni_dir),
                ticker="__universe_dir__",
                category="universe",
                status=FILE_FAIL,
                issues=["FAIL:universe_dizini_yok"],
                suggested_fix="daily_data_updater ile ilgili universe'i oluşturup doldurun.",
            )
        )
        return results

    # Hangi dosyaları kontrol edeceğiz?
    csv_files = sorted(uni_dir.glob("*.csv"))
    if cfg.full_scan_mode:
        chosen = csv_files
    else:
        tickers = _read_tickers_file(root / cfg.ticker_file)
        # ticker file varsa ondan örnekle; yoksa klasörden örnekle
        candidates: List[Path] = []
        if tickers:
            for t in tickers:
                candidates.append(uni_dir / f"{t}.csv")
        else:
            candidates = csv_files
        rnd = random.Random(cfg.random_seed)
        if len(candidates) <= cfg.sample_size:
            chosen = candidates
        else:
            chosen = rnd.sample(candidates, k=cfg.sample_size)

    for p in chosen:
        t = p.stem.upper() if p.suffix.lower() == ".csv" else p.name
        results.append(inspect_ohlcv_csv(p, t, "universe", cfg))
    return results


def _freshness_assessment(
    benchmark_results: List[FileIntegrityResult],
    universe_results: List[FileIntegrityResult],
    cfg: DataIntegrityConfig,
) -> Tuple[str, List[str]]:
    """
    Freshness + gap kontrollerini overall issue listesine indirger.
    """
    issues: List[str] = []
    today = _today_utc_date()

    def _latest_from(results: List[FileIntegrityResult]) -> Optional[date]:
        latest: Optional[date] = None
        for r in results:
            if r.latest_date:
                d = _parse_date(r.latest_date)
                if d and (latest is None or d > latest):
                    latest = d
        return latest

    bench_latest = _latest_from(benchmark_results)
    uni_latest = _latest_from(universe_results)

    if bench_latest is None:
        issues.append("FAIL:benchmark_latest_date_yok")
    else:
        staleness = (today - bench_latest).days
        if staleness > cfg.max_staleness_days:
            issues.append(f"FAIL:benchmark_stale:{staleness}g")
        elif staleness > max(1, cfg.max_staleness_days - 2):
            issues.append(f"WARN:benchmark_biraz_eski:{staleness}g")

    if uni_latest is None:
        issues.append("FAIL:universe_latest_date_yok")
    else:
        staleness = (today - uni_latest).days
        if staleness > cfg.max_staleness_days:
            issues.append(f"FAIL:universe_stale:{staleness}g")
        elif staleness > max(1, cfg.max_staleness_days - 2):
            issues.append(f"WARN:universe_biraz_eski:{staleness}g")

    if bench_latest and uni_latest:
        gap = abs((bench_latest - uni_latest).days)
        if gap > cfg.max_benchmark_universe_date_gap_days:
            issues.append(f"WARN:benchmark_universe_tarih_gap:{gap}g")

    # Overall status
    if any(i.startswith("FAIL:") for i in issues):
        return BROKEN, issues
    if issues:
        return WARNING, issues
    return HEALTHY, issues


def summarize_data_integrity(
    benchmark_results: List[FileIntegrityResult],
    universe_results: List[FileIntegrityResult],
    cfg: DataIntegrityConfig,
) -> Dict[str, Any]:
    health, freshness_issues = _freshness_assessment(benchmark_results, universe_results, cfg)

    file_results = benchmark_results + universe_results
    fail_files = [r for r in file_results if r.status == FILE_FAIL]
    warn_files = [r for r in file_results if r.status == FILE_WARN]

    # BROKEN eğer herhangi bir file FAIL veya freshness FAIL
    overall = health
    if fail_files:
        overall = BROKEN
    elif overall == HEALTHY and warn_files:
        overall = WARNING

    return {
        "overall_status": overall,
        "freshness_health": health,
        "freshness_issues": freshness_issues,
        "benchmarks_checked": len(benchmark_results),
        "universe_files_checked": len(universe_results),
        "fail_count": len(fail_files),
        "warn_count": len(warn_files),
        "fail_files": [asdict(r) for r in fail_files[:50]],
        "warn_files": [asdict(r) for r in warn_files[:50]],
    }


def validate_market_data_store(
    cfg: Optional[DataIntegrityConfig] = None,
    repo_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    cfg = cfg or DataIntegrityConfig()
    root = Path(repo_root) if repo_root is not None else Path.cwd()

    benchmark_results = validate_benchmark_data(cfg, root)
    universe_results = validate_universe_data(cfg, root)
    summary = summarize_data_integrity(benchmark_results, universe_results, cfg)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(cfg),
        "summary": summary,
        "benchmarks": [asdict(r) for r in benchmark_results],
        "universe": [asdict(r) for r in universe_results],
    }


def _write_outputs(report: Dict[str, Any], output_dir: Path) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "data_integrity_report.md"
    json_path = output_dir / "data_integrity_report.json"
    csv_path = output_dir / "data_integrity_summary.csv"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report.get("summary", {}) or {}
    lines: List[str] = [
        "# Data Integrity Report (v1)",
        "",
        f"- **timestamp_utc:** {report.get('timestamp_utc')}",
        f"- **overall_status:** {s.get('overall_status')}",
        f"- **freshness_health:** {s.get('freshness_health')}",
        "",
        "## 1. Freshness",
        "",
    ]
    fis = s.get("freshness_issues", []) or []
    if not fis:
        lines.append("- Sorun yok.")
    else:
        for i in fis:
            lines.append(f"- {i}")
    lines.append("")

    lines.append("## 2. Dosya sonuçları (FAIL/WARN)")
    lines.append("")
    fail_files = s.get("fail_files", []) or []
    warn_files = s.get("warn_files", []) or []
    if not fail_files and not warn_files:
        lines.append("- Sorunlu dosya yok.")
    else:
        for section, items in (("FAIL", fail_files), ("WARN", warn_files)):
            if not items:
                continue
            lines.append(f"### {section}")
            lines.append("")
            lines.append("| category | ticker | latest_date | rows | issues | file |")
            lines.append("|---|---|---|---:|---|---|")
            for r in items[:25]:
                issues = ",".join((r.get("issues") or [])[:5])
                lines.append(
                    "| {cat} | {t} | {d} | {n} | {iss} | {fp} |".format(
                        cat=r.get("category"),
                        t=r.get("ticker"),
                        d=r.get("latest_date") or "—",
                        n=int(r.get("row_count") or 0),
                        iss=issues.replace("|", " "),
                        fp=str(r.get("file_path")).replace("|", " "),
                    )
                )
            lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")

    # CSV summary (flat)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "category",
                "ticker",
                "status",
                "latest_date",
                "row_count",
                "issues",
                "file_path",
            ],
        )
        w.writeheader()
        for r in (report.get("benchmarks") or []) + (report.get("universe") or []):
            w.writerow(
                {
                    "category": r.get("category"),
                    "ticker": r.get("ticker"),
                    "status": r.get("status"),
                    "latest_date": r.get("latest_date"),
                    "row_count": r.get("row_count"),
                    "issues": ";".join(r.get("issues") or []),
                    "file_path": r.get("file_path"),
                }
            )

    return {"md": str(md_path), "json": str(json_path), "csv": str(csv_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Data integrity guard (v1).")
    parser.add_argument("--market-data-root", type=str, default="data/market_data")
    parser.add_argument("--universe", type=str, default="nasdaq100")
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--full-scan", action="store_true")
    parser.add_argument("--sample-size", type=int, default=15)
    parser.add_argument("--max-staleness-days", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default="outputs/daily_run")
    args = parser.parse_args()

    cfg = DataIntegrityConfig(
        market_data_root=args.market_data_root,
        universe=args.universe,
        ticker_file=args.ticker_file,
        full_scan_mode=bool(args.full_scan),
        sample_size=int(args.sample_size),
        max_staleness_days=int(args.max_staleness_days),
    )
    report = validate_market_data_store(cfg)
    out_paths = _write_outputs(report, Path(args.output_dir))
    print(f"Data integrity overall_status: {report.get('summary', {}).get('overall_status')}")
    print(f"Rapor (md): {out_paths['md']}")
    print(f"Rapor (json): {out_paths['json']}")


if __name__ == "__main__":
    main()

