# -*- coding: utf-8 -*-
"""
Proje geneli yardımcılar (ticker okuma, log, trade log yolu).
Araştırma YAML yükleyici: utils.config_loader modülünde.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

# Trade log / deney girdisi için standart hata metni (tüm araştırma modüllerinde aynı)
TRADE_LOG_NOT_FOUND_HINT = (
    "Deney klasörü için: --experiment outputs/experiments/BIR_DENEY_ADI  "
    "veya dosya için: --input path/to/trade_log.csv  kullanın. "
    "Örnek: outputs/experiments/sanity_check_semis_tickers_semiconductors_5y_breakout_volume_momentum_exit_h20_s0p06"
)


def setup_logging() -> None:
    """
    Basit ve okunabilir bir logging konfigürasyonu kurar.
    Hem terminale hem de outputs klasörüne log yazılabilir.
    """
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    log_file = outputs_dir / "scanner.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )


def resolve_trade_log_path(path: str | Path) -> Path:
    """
    Verilen yol deney klasörü veya doğrudan trade_log.csv dosyası olabilir.
    Asla '.../trade_log.csv/trade_log.csv' gibi yanlış yol üretmez.
    Dosya/klasör yoksa açıklayıcı FileNotFoundError fırlatır.
    """
    p = Path(path)
    if p.exists():
        if p.is_file():
            csv_path = p
        else:
            csv_path = p / "trade_log.csv"
    else:
        if p.suffix.lower() == ".csv" or p.name == "trade_log.csv":
            csv_path = p
        else:
            csv_path = p / "trade_log.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Trade log bulunamadı: {csv_path}\n{TRADE_LOG_NOT_FOUND_HINT}"
        )
    return csv_path


def read_tickers_file(path: str | Path) -> List[str]:
    """
    Ticker dosyasını okuyup, geçerli sembolleri döndürür.
    Boş satırlar ve # ile başlayan satırlar yok sayılır.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Ticker dosyası bulunamadı: {file_path}")

    tickers: List[str] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            tickers.append(stripped.upper())

    if not tickers:
        raise ValueError(f"Ticker dosyası boş veya geçersiz: {file_path}")

    return tickers


def load_ticker_categories(path: str | Path = "data/ticker_categories.csv") -> Dict[str, str]:
    """
    Ticker -> kategori eşlemesini okur.
    Bilinmeyen veya eksik ticker'lar için kategori 'unknown' olarak ele alınmalıdır.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Ticker kategori dosyası bulunamadı: {file_path}")

    df = pd.read_csv(file_path, comment="#")
    mapping: Dict[str, str] = {}
    for _, row in df.iterrows():
        ticker = str(row["ticker"]).strip().upper()
        category = str(row["category"]).strip().lower()
        if ticker:
            mapping[ticker] = category

    return mapping
