"""
Tez listeleme CLI.

Aktif tezi ve history (theses/history/) altındaki arşiv tezleri terminale özetler.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .thesis_registry import (
    get_default_thesis_path,
    get_history_dir,
    list_thesis_history,
    load_active_thesis,
    load_thesis_file,
)


def _format_row(label: str, thesis: Dict[str, Any], path: Path, verbose: bool) -> str:
    parts = [
        f"[{label}]",
        f"name={thesis.get('thesis_name')}",
        f"ts={thesis.get('promotion_timestamp')}",
        f"universe={thesis.get('universe')}",
        f"mode={thesis.get('strategy_mode')}",
        f"h={thesis.get('holding_days')}",
        f"sl={thesis.get('stop_loss')}",
    ]
    if verbose:
        parts.append(f"source={thesis.get('source_experiment_file')}")
        if thesis.get("source_config_file"):
            parts.append(f"config={thesis.get('source_config_file')}")
        parts.append(f"file={path}")
    else:
        parts.append(f"file={path.name}")
    return " | ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aktif tez ve history tezlerini listeler.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Daha fazla alan yazdırır (source, config, tam dosya yolu).",
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Theses kök klasörü (varsayılan: <proje>/theses). Test/özel kullanım için.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = Path(args.dir) if args.dir else None

    active_path = (base_dir / "active_thesis.yaml") if base_dir else get_default_thesis_path()
    history_dir = get_history_dir(base_dir=base_dir) if base_dir else get_history_dir()

    # Aktif tez
    try:
        active = load_active_thesis(path=active_path)
    except Exception as e:
        print(f"Aktif tez okunamadı: {e}", file=sys.stderr)
        active = None

    print("\n=== Thesis List ===\n")
    if active is None:
        print(f"[ACTIVE] (yok) -> {active_path}")
    else:
        print(_format_row("ACTIVE", active, active_path, args.verbose))

    # History
    hist_files = list_thesis_history(history_dir=history_dir)
    if not hist_files:
        print("\n[HISTORY] (boş)")
        return 0

    print(f"\n[HISTORY] {len(hist_files)} kayıt:\n")
    for p in hist_files:
        try:
            thesis = load_thesis_file(p)
        except Exception as e:
            print(f"[HISTORY] okunamadı: {p.name} | hata={e}", file=sys.stderr)
            continue
        print(_format_row("HISTORY", thesis, p, args.verbose))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

