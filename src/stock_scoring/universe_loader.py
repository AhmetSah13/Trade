from __future__ import annotations

from pathlib import Path


def load_universe(ticker_file: Path | None, data_dir: Path) -> list[str]:
    if ticker_file and ticker_file.exists():
        tickers = [
            line.strip().upper()
            for line in ticker_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    else:
        tickers = [path.stem.upper() for path in data_dir.glob("*.csv")]
    return sorted(dict.fromkeys(tickers))

