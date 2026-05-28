"""
Research memory raporu CLI.

Kayıtlı research run JSON dosyalarını okuyup Markdown formatında özet rapor üretir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .research_memory import generate_research_summary, get_research_memory_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research memory kayıtlarından özet Markdown raporu üretir.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Raporun yazılacağı yol (varsayılan: research_memory/reports/research_memory_report.md).",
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
    path = generate_research_summary(base_dir=base_dir, output_path=out_path)
    print(f"Research memory raporu üretildi: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

