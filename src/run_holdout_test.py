"""
Holdout testi — final promotion kararı için.

Kullanım:
    python -m src.run_holdout_test

Bu script:
1. En iyi walk-forward config'ini (qqq_rs6m) kullanır.
2. Veriyi yükler (tickers_nasdaq100.txt veya tickers.txt).
3. evaluate_on_holdout fonksiyonunu çağırır (son %15 veri).
4. Sonuçları hem terminale hem outputs/holdout_result.json dosyasına yazar.

Bu test yalnızca bir kez çalıştırılmalıdır. Sonuçlara bakıp parametre
değiştirip tekrar çalıştırmak multiple testing riskine yol açar.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .utils import setup_logging
from .walk_forward_validation import evaluate_on_holdout
from .portfolio_backtest_runner import load_strategy_data

logger = logging.getLogger(__name__)

# En iyi walk-forward config (qqq_rs6m — 2 fold'da da OOS excess pozitif)
BEST_CONFIG = {
    "breakout_lookback": 10,
    "volume_spike_multiplier": 1.2,
    "holding_days": 20,
    "stop_loss": 0.06,
    "market_regime_filter": "qqq_above_sma200",
    "relative_strength_filter": "rs_6m_positive",
    "trend_quality_filter": "none",
}

MAX_POSITIONS = 5

# Ticker dosyası — önce nasdaq100, yoksa genel listeye düş
TICKER_FILES = [
    Path("data/tickers_nasdaq100.txt"),
    Path("data/tickers_sp500.txt"),
    Path("data/tickers.txt"),
]

OUTPUT_PATH = Path("outputs/holdout_result.json")


def _load_tickers(ticker_files: list) -> list:
    for path in ticker_files:
        if path.exists():
            tickers = [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")
            ]
            logger.info("Ticker dosyası: %s (%d ticker)", path, len(tickers))
            return tickers
    raise FileNotFoundError(
        f"Hiçbir ticker dosyası bulunamadı: {[str(f) for f in ticker_files]}"
    )


def main() -> None:
    setup_logging()
    logger.info("=" * 60)
    logger.info("HOLDOUT TESTİ BAŞLIYOR")
    logger.info("Config: %s", BEST_CONFIG)
    logger.info("=" * 60)

    # Ticker listesini yükle (sadece log amaçlı)
    tickers = _load_tickers(TICKER_FILES)
    ticker_file_path = next((p for p in TICKER_FILES if p.exists()), None)
    if ticker_file_path is None:
        raise FileNotFoundError(
            f"Ticker dosyası bulunamadı: {[str(f) for f in TICKER_FILES]}"
        )

    # Piyasa verisini yükle
    logger.info("Veri yükleniyor (%d ticker)...", len(tickers))
    try:
        data_by_ticker = load_strategy_data(
            ticker_file=str(ticker_file_path),
            breakout_lookback=BEST_CONFIG["breakout_lookback"],
            volume_spike_multiplier=BEST_CONFIG["volume_spike_multiplier"],
        )
    except Exception as e:
        logger.error("Veri yüklenemedi: %s", e)
        raise

    logger.info(
        "Veri yüklendi: %d ticker için data mevcut.", len(data_by_ticker)
    )

    # Holdout testini çalıştır
    logger.info("Holdout testi çalıştırılıyor...")
    result = evaluate_on_holdout(
        data_by_ticker=data_by_ticker,
        best_config=BEST_CONFIG,
        max_positions=MAX_POSITIONS,
    )

    # Sonuçları terminale yaz
    logger.info("=" * 60)
    logger.info("HOLDOUT SONUÇLARI")
    logger.info("Dönem        : %s → %s", result.get("holdout_start"), result.get("holdout_end"))
    logger.info("Ticker sayısı: %d", result.get("ticker_count", 0))
    logger.info("Trade sayısı : %d", result.get("total_trades", 0))
    logger.info("Win rate     : %.1f%%", (result.get("win_rate") or 0) * 100)
    logger.info("Ort. getiri  : %.2f%%", (result.get("average_return") or 0) * 100)
    logger.info("Max drawdown : %.2f%%", (result.get("max_drawdown") or 0) * 100)
    logger.info("Kümülatif    : %.2f%%", (result.get("cumulative_return") or 0) * 100)
    logger.info("=" * 60)

    if result.get("total_trades", 0) < 30:
        logger.warning(
            "DİKKAT: Trade sayısı %d — istatistiksel anlamlılık için yetersiz (min 30).",
            result.get("total_trades", 0),
        )

    # Sonuçları JSON'a yaz
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    logger.info("Sonuçlar kaydedildi: %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()

