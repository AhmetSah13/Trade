"""Dashboard import dogrulama — Streamlit oncesi calistirin."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODULES = [
    "dashboard.ui_labels",
    "dashboard.loaders",
    "dashboard.views.benchmark",
    "dashboard.views.model_metadata",
    "dashboard.views.summary",
    "dashboard.app",
]


def main() -> int:
    for name in MODULES:
        importlib.import_module(name)
        print(f"OK  {name}")
    print("\nTum importlar basarili. Streamlit baslatabilirsiniz.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
