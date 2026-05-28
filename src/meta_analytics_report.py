"""
Meta analytics raporu CLI.

research_memory/runs ve research_memory/decisions altındaki verilerden
meta-level bir araştırma analitiği raporu üretir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .meta_analytics import generate_meta_analytics_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research memory üzerinden meta analytics raporu üretir.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Raporun yazılacağı yol (varsayılan: research_memory/reports/meta_analytics_report.md).",
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Research memory kök klasörü (varsayılan: <proje>/research_memory).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = Path(args.dir) if args.dir else None
    out_path = Path(args.output) if args.output else None
    path = generate_meta_analytics_report(base_dir=base_dir, output_path=out_path)
    print(f"Meta analytics raporu üretildi: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

