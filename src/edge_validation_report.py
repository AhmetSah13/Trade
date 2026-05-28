"""
Edge validation / edge robustness raporu CLI.

Deney özet CSV dosyalarından (örn. scenario_runs_summary.csv) edge sağlamlık
raporu üretir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .edge_validation import generate_edge_validation_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deney özet CSV çıktılarından edge robustness raporu üretir.",
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Analiz edilecek deney özet CSV dosyası (örn. outputs/experiments/scenario_runs_summary.csv).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/reports/edge/edge_validation_report.md",
        help="Raporun yazılacağı Markdown dosyası (varsayılan: outputs/reports/edge/edge_validation_report.md).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    inp = Path(args.input)
    out = Path(args.output) if args.output else None
    path, msg = generate_edge_validation_report(inp, out)
    if path is None:
        print(msg)
        return 1
    print(f"{msg} Çıktı: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

