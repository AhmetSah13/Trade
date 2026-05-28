# -*- coding: utf-8 -*-
"""
Experiment Registry + Reproducibility Layer.

Her deney ve önemli pipeline çalıştırması için benzersiz experiment_id, manifest,
çıktı snapshot'ı ve arama indeksi sağlar. Mevcut çıktı konumları değişmez; registry ek katman olarak çalışır.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

# Varsayılan registry kökü
DEFAULT_EXPERIMENTS_ROOT = Path("outputs/experiments")
DEFAULT_INDEX_FILE = "experiment_index.csv"

# Desteklenen pipeline modları
PIPELINE_MODE_DAILY = "daily_pipeline"
PIPELINE_MODE_PARAMETER_SWEEP = "research_parameter_sweep"
PIPELINE_MODE_WALK_FORWARD = "walk_forward"
PIPELINE_MODE_STRATEGY_COMPARISON = "strategy_comparison"
PIPELINE_MODE_DIAGNOSTICS = "diagnostics"
PIPELINE_MODE_ROBUSTNESS = "robustness_analysis"
PIPELINE_MODE_RESEARCH_AUTOMATION = "research_automation"

PIPELINE_MODES = (
    PIPELINE_MODE_DAILY,
    PIPELINE_MODE_PARAMETER_SWEEP,
    PIPELINE_MODE_WALK_FORWARD,
    PIPELINE_MODE_STRATEGY_COMPARISON,
    PIPELINE_MODE_DIAGNOSTICS,
    PIPELINE_MODE_ROBUSTNESS,
    PIPELINE_MODE_RESEARCH_AUTOMATION,
)

# Günlük pipeline için snapshot alınacak dosyalar (state_dir altında)
DAILY_PIPELINE_SNAPSHOT_FILES = [
    "latest_signals.csv",
    "latest_risk_checks.csv",
    "portfolio_guardrail_checks.csv",
    "order_log.csv",
    "execution_log.csv",
    "open_positions.csv",
    "trade_history.csv",
    "portfolio_state.csv",
    "position_pnl_snapshot.csv",
    "daily_equity_curve.csv",
    "daily_pipeline_summary.csv",
    "daily_pipeline_report.md",
    "strategy_equity_curve.csv",
    "latest_signal_features.csv",
    "signal_feature_snapshots.csv",
    "signal_outcome_links.csv",
]

# Research/diagnostics için snapshot alınacak dosyalar (research_results veya state_dir)
RESEARCH_SNAPSHOT_FILES = [
    "parameter_sweep_results.csv",
    "walk_forward_results.csv",
    "strategy_comparison_results.csv",
    "parameter_robustness.csv",
    "regime_analysis.csv",
    "stability_scores.csv",
    "trade_contributions.csv",
    "drawdown_episodes.csv",
    "performance_breakdowns.csv",
    "outlier_dependency.csv",
    "strategy_attribution.csv",
    "diagnostics_summary.csv",
]

# İndeks CSV kolonları
INDEX_COLUMNS = [
    "experiment_id",
    "run_timestamp_utc",
    "pipeline_mode",
    "strategy_name",
    "config_path",
    "as_of_date",
    "date_range_start",
    "date_range_end",
    "git_commit_hash",
    "status",
    "output_path",
]


def generate_experiment_id() -> str:
    """
    Benzersiz deney kimliği üretir.
    Format: YYYYMMDD_HHMMSS_<8 karakter hash>
    Örnek: 20260316_214500_a1b2c3d4
    """
    now = datetime.now(timezone.utc)
    prefix = now.strftime("%Y%m%d_%H%M%S")
    seed = f"{prefix}_{os.getpid()}_{id(now)}"
    h = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{h}"


def _get_git_commit_hash() -> Optional[str]:
    """Git rev-parse HEAD ile commit hash döner; yoksa None."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            cwd=Path.cwd(),
        )
        if out.returncode == 0 and out.stdout and out.stdout.strip():
            return out.stdout.strip()[:40]
    except (FileNotFoundError, subprocess.TimeoutExpired, Exception):  # pylint: disable=broad-except
        pass
    return None


def compute_file_fingerprint(
    path: Union[Path, str],
    max_size_mb: float = 5.0,
) -> Optional[Dict[str, Any]]:
    """
    Küçük metin dosyaları için reproducibility parmak izi.
    path, sha256, size_bytes, modified_time_utc döner.
    Dosya yoksa veya max_size_mb'tan büyükse None.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    try:
        size = p.stat().st_size
        if size > int(max_size_mb * 1024 * 1024):
            return {
                "path": str(p.resolve()),
                "size_bytes": size,
                "modified_time_utc": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(),
                "sha256": None,
                "note": "file_too_large_to_hash",
            }
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        return {
            "path": str(p.resolve()),
            "sha256": sha,
            "size_bytes": size,
            "modified_time_utc": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(),
        }
    except (OSError, IOError):  # pylint: disable=broad-except
        return None


def collect_run_metadata(
    pipeline_mode: str,
    *,
    experiment_id: Optional[str] = None,
    strategy_name: Optional[str] = None,
    strategy_set_name: Optional[str] = None,
    config_path: Optional[Union[Path, str]] = None,
    parameters: Optional[Dict[str, Any]] = None,
    date_range: Optional[Dict[str, Any]] = None,
    as_of_date: Optional[str] = None,
    ticker_files: Optional[List[str]] = None,
    state_dir: Optional[Union[Path, str]] = None,
    output_dir: Optional[Union[Path, str]] = None,
    notes: Optional[str] = None,
    input_fingerprints: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Tek bir çalıştırma için manifest metadata toplar.
    Eksik alanlar null; hata durumunda graceful (git vb. null kalabilir).
    """
    exp_id = experiment_id or generate_experiment_id()
    run_ts = datetime.now(timezone.utc).isoformat()
    git_hash = _get_git_commit_hash()
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    plat = f"{platform.system()} {platform.release()}"

    strategy_label = strategy_name or strategy_set_name

    return {
        "experiment_id": exp_id,
        "run_timestamp_utc": run_ts,
        "pipeline_mode": pipeline_mode if pipeline_mode in PIPELINE_MODES else pipeline_mode,
        "strategy_name": strategy_label,
        "strategy_set_name": strategy_set_name,
        "config_path": str(config_path) if config_path else None,
        "parameters": parameters,
        "date_range": date_range,
        "as_of_date": as_of_date,
        "ticker_files": ticker_files,
        "state_dir": str(state_dir) if state_dir else None,
        "output_dir": str(output_dir) if output_dir else None,
        "git_commit_hash": git_hash,
        "python_version": py_ver,
        "platform": plat,
        "notes": notes,
        "input_fingerprints": input_fingerprints or [],
    }


def create_experiment_output_dir(
    experiment_id: str,
    experiments_root: Union[Path, str] = DEFAULT_EXPERIMENTS_ROOT,
) -> Path:
    """
    outputs/experiments/{experiment_id}/ altında config, outputs, reports, artifacts oluşturur.
    """
    root = Path(experiments_root)
    exp_dir = root / experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("config", "outputs", "reports", "artifacts"):
        (exp_dir / sub).mkdir(exist_ok=True)
    return exp_dir


def write_experiment_manifest(
    manifest_data: Dict[str, Any],
    experiment_dir: Path,
) -> Path:
    """manifest.json dosyasını experiment_dir altına yazar."""
    path = experiment_dir / "manifest.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2, ensure_ascii=False)
    logger.debug("Manifest yazıldı: %s", path)
    return path


def copy_or_snapshot_key_outputs(
    experiment_dir: Path,
    state_dir: Optional[Path] = None,
    research_results_dir: Optional[Path] = None,
    pipeline_mode: str = PIPELINE_MODE_DAILY,
    config_paths: Optional[List[Union[Path, str]]] = None,
) -> int:
    """
    Önemli çıktı dosyalarını experiment_dir/outputs (ve config) altına kopyalar.
    Eksik dosyalar atlanır; hata durumunda log ve devam. Dönen değer: kopyalanan dosya sayısı.
    """
    import shutil

    copied = 0
    out_sub = experiment_dir / "outputs"
    config_sub = experiment_dir / "config"
    out_sub.mkdir(parents=True, exist_ok=True)
    config_sub.mkdir(parents=True, exist_ok=True)

    files_to_try: List[Tuple[Path, Path]] = []

    if pipeline_mode == PIPELINE_MODE_DAILY and state_dir:
        state_dir = Path(state_dir)
        for name in DAILY_PIPELINE_SNAPSHOT_FILES:
            src = state_dir / name
            files_to_try.append((src, out_sub / name))
    elif pipeline_mode in (
        PIPELINE_MODE_PARAMETER_SWEEP,
        PIPELINE_MODE_WALK_FORWARD,
        PIPELINE_MODE_STRATEGY_COMPARISON,
        PIPELINE_MODE_DIAGNOSTICS,
        PIPELINE_MODE_ROBUSTNESS,
    ):
        if research_results_dir:
            research_results_dir = Path(research_results_dir)
            for name in RESEARCH_SNAPSHOT_FILES:
                src = research_results_dir / name
                files_to_try.append((src, out_sub / name))
        if state_dir:
            state_dir = Path(state_dir)
            for name in DAILY_PIPELINE_SNAPSHOT_FILES:
                src = state_dir / name
                files_to_try.append((src, out_sub / name))

    for src, dst in files_to_try:
        if not src.exists() or not src.is_file():
            continue
        try:
            shutil.copy2(src, dst)
            copied += 1
        except Exception as e:  # pylint: disable=broad-except
            logger.warning("Çıktı kopyalanamadı %s: %s", src, e)

    if config_paths:
        for cp in config_paths:
            p = Path(cp)
            if not p.exists() or not p.is_file():
                continue
            try:
                dst = config_sub / p.name
                shutil.copy2(p, dst)
                copied += 1
            except Exception as e:  # pylint: disable=broad-except
                logger.warning("Config kopyalanamadı %s: %s", p, e)

    return copied


def _ensure_index_file(experiments_root: Path) -> Path:
    index_path = experiments_root / DEFAULT_INDEX_FILE
    if not index_path.exists() or index_path.stat().st_size == 0:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        with index_path.open("w", encoding="utf-8") as f:
            f.write(",".join(INDEX_COLUMNS) + "\n")
    return index_path


def append_to_experiment_index(
    index_row: Dict[str, Any],
    experiments_root: Union[Path, str] = DEFAULT_EXPERIMENTS_ROOT,
) -> None:
    """experiment_index.csv dosyasına tek satır ekler (APPEND)."""
    root = Path(experiments_root)
    index_path = _ensure_index_file(root)
    import csv
    with index_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLUMNS, extrasaction="ignore")
        row = {k: (index_row.get(k) if k in index_row else "") for k in INDEX_COLUMNS}
        w.writerow(row)


def register_experiment(
    pipeline_mode: str,
    *,
    experiment_id: Optional[str] = None,
    strategy_name: Optional[str] = None,
    strategy_set_name: Optional[str] = None,
    config_path: Optional[Union[Path, str]] = None,
    parameters: Optional[Dict[str, Any]] = None,
    date_range: Optional[Dict[str, Any]] = None,
    as_of_date: Optional[str] = None,
    ticker_files: Optional[List[str]] = None,
    state_dir: Optional[Union[Path, str]] = None,
    research_results_dir: Optional[Union[Path, str]] = None,
    notes: Optional[str] = None,
    experiments_root: Union[Path, str] = DEFAULT_EXPERIMENTS_ROOT,
    config_paths_to_snapshot: Optional[List[Union[Path, str]]] = None,
    register_on_failure: bool = False,
) -> Optional[str]:
    """
    Bir çalıştırmayı kaydeder: experiment_id üretir, dizin açar, manifest yazar,
    çıktıları kopyalar, indekse ekler. Hata durumunda log + None döner (register_on_failure=False).
    Başarılıda experiment_id döner.
    """
    try:
        exp_id = experiment_id or generate_experiment_id()
        root = Path(experiments_root)
        exp_dir = create_experiment_output_dir(exp_id, root)

        # Config fingerprint'leri (küçük config dosyaları)
        input_fingerprints: List[Dict[str, Any]] = []
        if config_path:
            fp = compute_file_fingerprint(config_path)
            if fp:
                input_fingerprints.append(fp)
        for cp in config_paths_to_snapshot or []:
            fp = compute_file_fingerprint(cp)
            if fp and fp not in input_fingerprints:
                input_fingerprints.append(fp)

        metadata = collect_run_metadata(
            pipeline_mode,
            experiment_id=exp_id,
            strategy_name=strategy_name,
            strategy_set_name=strategy_set_name,
            config_path=config_path,
            parameters=parameters,
            date_range=date_range,
            as_of_date=as_of_date,
            ticker_files=ticker_files,
            state_dir=state_dir,
            output_dir=str(exp_dir),
            notes=notes,
            input_fingerprints=input_fingerprints,
        )
        write_experiment_manifest(metadata, exp_dir)
        copy_or_snapshot_key_outputs(
            exp_dir,
            state_dir=Path(state_dir) if state_dir else None,
            research_results_dir=Path(research_results_dir) if research_results_dir else None,
            pipeline_mode=pipeline_mode,
            config_paths=config_paths_to_snapshot,
        )
        date_range_start = date_range.get("start") if isinstance(date_range, dict) else None
        date_range_end = date_range.get("end") if isinstance(date_range, dict) else None
        index_row = {
            "experiment_id": exp_id,
            "run_timestamp_utc": metadata["run_timestamp_utc"],
            "pipeline_mode": pipeline_mode,
            "strategy_name": strategy_name or strategy_set_name or "",
            "config_path": str(config_path) if config_path else "",
            "as_of_date": as_of_date or "",
            "date_range_start": date_range_start,
            "date_range_end": date_range_end,
            "git_commit_hash": metadata.get("git_commit_hash") or "",
            "status": "success",
            "output_path": str(exp_dir),
        }
        append_to_experiment_index(index_row, root)
        logger.info("Deney kaydedildi: %s → %s", exp_id, exp_dir)
        return exp_id
    except Exception as e:  # pylint: disable=broad-except
        logger.warning("Experiment registry kaydı atlandı: %s", e)
        if register_on_failure:
            try:
                exp_id = experiment_id or generate_experiment_id()
                root = Path(experiments_root)
                exp_dir = create_experiment_output_dir(exp_id, root)
                metadata = collect_run_metadata(
                    pipeline_mode,
                    experiment_id=exp_id,
                    strategy_name=strategy_name,
                    strategy_set_name=strategy_set_name,
                    config_path=config_path,
                    as_of_date=as_of_date,
                    state_dir=state_dir,
                    output_dir=str(exp_dir),
                    notes=(notes or "") + f"; registry_error={e!s}",
                )
                write_experiment_manifest(metadata, exp_dir)
                index_row = {
                    "experiment_id": exp_id,
                    "run_timestamp_utc": metadata["run_timestamp_utc"],
                    "pipeline_mode": pipeline_mode,
                    "strategy_name": strategy_name or "",
                    "config_path": str(config_path) if config_path else "",
                    "as_of_date": as_of_date or "",
                    "date_range_start": "",
                    "date_range_end": "",
                    "git_commit_hash": metadata.get("git_commit_hash") or "",
                    "status": "failure",
                    "output_path": str(exp_dir),
                }
                append_to_experiment_index(index_row, root)
                return exp_id
            except Exception:  # pylint: disable=broad-except
                pass
        return None


def load_experiment_manifest(
    experiment_id: str,
    experiments_root: Union[Path, str] = DEFAULT_EXPERIMENTS_ROOT,
) -> Optional[Dict[str, Any]]:
    """Kayıtlı bir deneyin manifest.json içeriğini döner."""
    path = Path(experiments_root) / experiment_id / "manifest.json"
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # pylint: disable=broad-except
        return None


def list_registered_experiments(
    experiments_root: Union[Path, str] = DEFAULT_EXPERIMENTS_ROOT,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """experiment_index.csv'den kayıtlı deneyleri okur; limit varsa son N satır."""
    index_path = Path(experiments_root) / DEFAULT_INDEX_FILE
    if not index_path.exists():
        return []
    try:
        import csv
        rows: List[Dict[str, Any]] = []
        with index_path.open("r", encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                rows.append(dict(row))
        if limit is not None and limit > 0:
            rows = rows[-limit:]
        return rows
    except Exception:  # pylint: disable=broad-except
        return []


def find_experiments_by_mode(
    pipeline_mode: str,
    experiments_root: Union[Path, str] = DEFAULT_EXPERIMENTS_ROOT,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Belirli pipeline_mode ile kayıtlı deneyleri döner."""
    all_rows = list_registered_experiments(experiments_root, limit=None)
    filtered = [r for r in all_rows if r.get("pipeline_mode") == pipeline_mode]
    if limit is not None and limit > 0:
        filtered = filtered[-limit:]
    return filtered


def find_experiments_by_strategy(
    strategy_name: str,
    experiments_root: Union[Path, str] = DEFAULT_EXPERIMENTS_ROOT,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """strategy_name (veya strategy_set_name) içeren kayıtları döner."""
    all_rows = list_registered_experiments(experiments_root, limit=None)
    filtered = [
        r for r in all_rows
        if strategy_name in (r.get("strategy_name") or "") or strategy_name in (r.get("strategy_set_name") or "")
    ]
    if limit is not None and limit > 0:
        filtered = filtered[-limit:]
    return filtered


def parse_args() -> Any:
    """CLI: --list, --show <experiment_id>."""
    import argparse
    parser = argparse.ArgumentParser(description="Experiment registry: listeleme ve manifest görüntüleme.")
    parser.add_argument("--list", action="store_true", help="Kayıtlı deneyleri listele")
    parser.add_argument("--show", type=str, metavar="EXPERIMENT_ID", help="Belirtilen deneyin manifest'ini göster")
    parser.add_argument("--limit", type=int, default=20, help="Liste limiti (varsayılan 20)")
    parser.add_argument("--experiments-root", type=str, default=str(DEFAULT_EXPERIMENTS_ROOT))
    return parser.parse_args()


def main() -> None:
    """Registry CLI giriş noktası."""
    from .utils import setup_logging
    setup_logging()
    args = parse_args()
    root = Path(args.experiments_root)
    if args.list:
        rows = list_registered_experiments(root, limit=args.limit)
        if not rows:
            print("Kayıtlı deney yok.")
            return
        for r in rows:
            print(f"  {r.get('experiment_id', '')}  {r.get('run_timestamp_utc', '')}  {r.get('pipeline_mode', '')}  {r.get('strategy_name', '')}")
    elif args.show:
        manifest = load_experiment_manifest(args.show, root)
        if manifest is None:
            print(f"Deney bulunamadı: {args.show}")
            return
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        print("Kullanım: --list veya --show <experiment_id>")
