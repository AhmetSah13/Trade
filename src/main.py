from __future__ import annotations

"""
Komut satırı giriş noktası.
Veri indirme, indikatör hesaplama, sinyal tarama, skor hesaplama,
raporlama ve isteğe bağlı backtest adımlarını orkestre eder.
"""

import argparse
import logging
from typing import Dict

import pandas as pd

from config.settings import DATA_SETTINGS, BACKTEST_SETTINGS
from .backtest import run_portfolio_backtest, run_simple_strategy_backtest
from .data_pipeline.market_data_store import (
    load_benchmark_tickers_from_store,
    load_universe_from_store,
    period_to_date_range,
    _dataframe_to_datetime_index,
)
from .indicators import enrich_with_indicators
from .reporter import (
    build_category_summary,
    build_category_trade_summary,
    print_pretty_summary,
    report_signal_contribution,
    results_to_dataframe,
    save_category_summary,
    save_category_trade_summary,
    save_results_to_csv,
)
from .scanner import TickerScanResult, evaluate_signals_for_dataframe
from .utils import load_ticker_categories, read_tickers_file, setup_logging


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """
    Komut satırı argümanlarını okur.
    """
    parser = argparse.ArgumentParser(
        description="ABD hisse piyasası için basit fırsat tarayıcısı.",
    )
    parser.add_argument(
        "--tickers-file",
        type=str,
        default="data/tickers.txt",
        help="Hisse sembollerinin bulunduğu metin dosyası yolu.",
    )
    parser.add_argument(
        "--period",
        type=str,
        default=DATA_SETTINGS.default_period,
        help="yfinance period parametresi (örn. 3mo, 6mo, 1y).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/experiments/results.csv",
        help="Sonuçların yazılacağı CSV dosyası.",
    )
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Verilen dönem için basit strateji backtest'i çalıştır.",
    )
    parser.add_argument(
        "--portfolio-backtest",
        action="store_true",
        help="Aynı strateji için basit portföy backtest'i çalıştır.",
    )
    parser.add_argument(
        "--backtest-holding-days",
        type=int,
        default=BACKTEST_SETTINGS.holding_days,
        help="Pozisyonu elde tutma süresi (gün).",
    )
    parser.add_argument(
        "--backtest-stop-loss",
        type=float,
        default=BACKTEST_SETTINGS.stop_loss,
        help="Zarar durdurma yüzdesi (orn. 0.05 = %%5).",
    )
    parser.add_argument(
        "--strategy-mode",
        type=str,
        default=BACKTEST_SETTINGS.strategy_mode,
        help="Giriş kuralı varyantı: breakout_only, breakout_and_trend, breakout_and_volume, volume_and_trend, breakout_volume_trend.",
    )

    return parser.parse_args()


def compute_spy_benchmark_return(
    period: str,
    provider=None,
) -> float | None:
    """
    Verilen period için SPY benchmark getirisi hesaplar.
    Veri data store (benchmarks) üzerinden yüklenir. provider argümanı geriye uyumluluk için kabul edilir ama kullanılmaz.
    """
    bench = load_benchmark_tickers_from_store(["SPY"], period=period)
    df = bench.get("SPY")
    if df is None or df.empty or "Close" not in df.columns or len(df) < 2:
        logger.warning("SPY benchmark verisi store'da yok veya yetersiz, benchmark hesaplanamayacak.")
        return None

    first_close = float(df["Close"].iloc[0])
    last_close = float(df["Close"].iloc[-1])
    if first_close <= 0:
        logger.warning("SPY benchmark için ilk kapanış fiyatı geçersiz: %.4f", first_close)
        return None

    return (last_close / first_close) - 1.0


def compute_spy_benchmark_return_for_walk_forward(
    period: str,
    split_date: pd.Timestamp | None = None,
    provider=None,
) -> tuple[float | None, float | None]:
    """
    Walk-forward için SPY getirisini keşif ve doğrulama segmentlerinde hesaplar.
    SPY verisi data store (benchmarks) üzerinden yüklenir.
    """
    bench = load_benchmark_tickers_from_store(["SPY"], period=period)
    df = bench.get("SPY")
    if df is None or df.empty:
        logger.warning("SPY walk-forward segment verisi store'da yok.")
        return (None, None)
    if "Close" not in df.columns or len(df) < 2:
        return (None, None)

    # Ortak bölme tarihi verilmemişse, SPY'ın kendi tarih aralığı üzerinden
    # satır sayısına göre yaklaşık %70 noktasını seçiyoruz.
    if split_date is None:
        all_dates = df.index.sort_values().unique()
        if len(all_dates) < 3:
            return (None, None)
        idx = int(len(all_dates) * 0.70)
        idx = max(1, min(idx, len(all_dates) - 1))
        split_date = all_dates[idx]

    # split_date, SPY veri aralığının tamamen dışında ise, anlamlı bir bölme
    # yapılamayacağı için None döndürüyoruz.
    first_date = df.index.min()
    last_date = df.index.max()
    if split_date <= first_date or split_date >= last_date:
        logger.warning(
            "SPY walk-forward için split_date veri aralığının dışında kaldı: %s (start=%s, end=%s)",
            split_date,
            first_date,
            last_date,
        )
        return (None, None)

    discovery_df = df[df.index < split_date]
    validation_df = df[df.index >= split_date]

    discovery_ret = None
    if len(discovery_df) >= 2:
        first = float(discovery_df["Close"].iloc[0])
        last = float(discovery_df["Close"].iloc[-1])
        if first > 0:
            discovery_ret = (last / first) - 1.0

    validation_ret = None
    if len(validation_df) >= 2:
        first = float(validation_df["Close"].iloc[0])
        last = float(validation_df["Close"].iloc[-1])
        if first > 0:
            validation_ret = (last / first) - 1.0

    return (discovery_ret, validation_ret)


def compute_spy_return_for_date_range(
    spy_df: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> float | None:
    """
    Verilen SPY DataFrame üzerinde [start_date, end_date] aralığındaki getiriyi hesaplar.
    (son kapanış / ilk kapanış) - 1. Walk-forward test penceresi için kullanılır.
    """
    if spy_df is None or spy_df.empty or "Close" not in spy_df.columns:
        return None
    idx = spy_df.index
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    if hasattr(start_ts, "normalize"):
        start_ts = start_ts.normalize()
        end_ts = end_ts.normalize()
    if getattr(idx, "tz", None) is not None and start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize(idx.tz)
        end_ts = end_ts.tz_localize(idx.tz)
    df = spy_df[(spy_df.index >= start_ts) & (spy_df.index <= end_ts)]
    if df.empty or len(df) < 2:
        return None
    first_close = float(df["Close"].iloc[0])
    last_close = float(df["Close"].iloc[-1])
    if first_close <= 0:
        return None
    return (last_close / first_close) - 1.0


def main() -> None:
    """
    Ana çalışma akışını yürütür.
    """
    setup_logging()
    args = parse_args()

    logger.info("Tickers dosyası: %s", args.tickers_file)
    logger.info("Period: %s", args.period)

    # 1) Ticker listesini oku.
    tickers = read_tickers_file(args.tickers_file)
    total_requested = len(tickers)
    logger.info("Toplam %d ticker okunudu.", total_requested)

    # 2) Veriyi data store'dan yükle.
    universe = "nasdaq100" if "nasdaq100" in args.tickers_file.lower() else "sp500" if "sp500" in args.tickers_file.lower() else "nasdaq100"
    start_date, end_date = period_to_date_range(args.period)
    fetch_data = load_universe_from_store(universe, tickers, start_date=start_date, end_date=end_date)

    # Kategori eşlemesi
    category_map = load_ticker_categories()

    data_with_indicators: Dict[str, pd.DataFrame] = {}
    scan_results: list[TickerScanResult] = []

    total_successful_downloads = 0

    # 3) İndikatörleri hesapla ve sinyalleri tara.
    for ticker in tickers:
        df_raw = fetch_data.get(ticker)
        if df_raw is None or df_raw.empty:
            logger.warning(
                "Ticker %s için veri store'da yok veya boş.",
                ticker,
            )
            scan_results.append(
                TickerScanResult(
                    ticker=ticker,
                    last_date=pd.NaT,
                    last_close=float("nan"),
                    sma20=None,
                    sma50=None,
                    rsi14=None,
                    avg_volume20=None,
                    signals={
                        "breakout": False,
                        "volume_spike": False,
                        "rsi_oversold": False,
                        "trend_confirmation": False,
                    },
                    score=0,
                    data_status="download_failed",
                )
            )
            continue

        total_successful_downloads += 1
        df = enrich_with_indicators(_dataframe_to_datetime_index(df_raw))
        data_with_indicators[ticker] = df

        try:
            scan_result = evaluate_signals_for_dataframe(ticker, df)
        except Exception as exc:  # pylint: disable=broad-except
            logger.exception(
                "Ticker %s için sinyal hesaplanırken beklenmeyen hata: %s. Ticker atlanacak.",
                ticker,
                exc,
            )
            scan_result = TickerScanResult(
                ticker=ticker,
                last_date=pd.NaT,
                last_close=float("nan"),
                sma20=None,
                sma50=None,
                rsi14=None,
                avg_volume20=None,
                signals={
                    "breakout": False,
                    "volume_spike": False,
                    "rsi_oversold": False,
                    "trend_confirmation": False,
                },
                score=0,
                data_status="download_failed",
            )

        scan_results.append(scan_result)

    if not scan_results:
        logger.warning("Hiçbir ticker için geçerli tarama sonucu elde edilemedi.")
        return

    total_failed_downloads = total_requested - total_successful_downloads
    total_with_enough_data = sum(1 for r in scan_results if r.data_status == "ok")
    total_insufficient_data = sum(1 for r in scan_results if r.data_status == "insufficient_data")
    total_evaluated = total_with_enough_data + total_insufficient_data
    total_non_zero_score = sum(1 for r in scan_results if r.data_status == "ok" and r.score > 0)

    logger.info("Tarama özeti:")
    logger.info("  İstenen toplam ticker sayısı: %d", total_requested)
    logger.info("  Başarılı indirme sayısı: %d", total_successful_downloads)
    logger.info("  Başarısız indirme sayısı: %d", total_failed_downloads)
    logger.info("  Yetersiz veriye sahip ticker sayısı: %d", total_insufficient_data)
    logger.info("  Değerlendirilen ticker sayısı (veri var, sinyal denenmiş): %d", total_evaluated)
    logger.info("  Yeterli veriye sahip ticker sayısı: %d", total_with_enough_data)
    logger.info("  Sıfırdan büyük skora sahip ticker sayısı: %d", total_non_zero_score)

    # 4) Sonuçları tabloya çevir, sırala ve yazdır.
    results_df = results_to_dataframe(scan_results, category_map=category_map)
    print_pretty_summary(results_df, top_n=20)

    # 5) CSV çıktısı kaydet.
    save_results_to_csv(results_df, args.output)

    # 6) İsteğe bağlı: basit backtest çalıştır.
    if args.backtest:
        logger.info(
            "Basit strateji backtest'i başlatılıyor (holding_days=%d, stop_loss=%.3f).",
            args.backtest_holding_days,
            args.backtest_stop_loss,
        )
        summary = run_simple_strategy_backtest(
            data_by_ticker=data_with_indicators,
            holding_days=args.backtest_holding_days,
            stop_loss=args.backtest_stop_loss,
            strategy_mode=args.strategy_mode,
            trade_log_path="outputs/experiments/trade_log.csv",
        )

        logger.info("Toplam trade sayısı: %d", summary.total_trades)
        logger.info("Kazanma oranı: %.2f", summary.win_rate)
        logger.info("Ortalama getiri (trade başına): %.4f", summary.average_return)
        logger.info("Maksimum çekilme (drawdown): %.4f", summary.max_drawdown)
        logger.info("Kümülatif getiri: %.4f", summary.cumulative_return)

        # Basit SPY benchmark karşılaştırması
        spy_return = compute_spy_benchmark_return(args.period, provider=provider)
        if spy_return is not None:
            diff_vs_spy = summary.cumulative_return - spy_return
            logger.info("Benchmark (SPY) kümülatif getiri (aynı period): %.4f", spy_return)
            logger.info(
                "Benchmark farkı (strateji - SPY): %.4f",
                diff_vs_spy,
            )
        else:
            logger.warning("SPY benchmark getirisi hesaplanamadığı için kıyaslama yapılmadı.")

        # Sinyal katkı özeti
        report_signal_contribution(
            scan_results,
            trades_triggered=summary.total_trades,
            output_path="outputs/experiments/signal_contribution.csv",
        )

        # Kategori bazlı tarama özeti
        category_summary_df = build_category_summary(scan_results, category_map)
        save_category_summary(category_summary_df, "outputs/experiments/category_summary.csv")

        # Trade log'u kategori ile zenginleştir ve kategori trade özeti üret.
        try:
            trade_log_df = pd.read_csv("outputs/experiments/trade_log.csv")
        except FileNotFoundError:
            logger.warning("Trade log dosyası bulunamadı, kategori trade özeti oluşturulamadı.")
            return

        if "ticker" in trade_log_df.columns:
            trade_log_df["category"] = trade_log_df["ticker"].astype(str).str.upper().map(
                lambda t: category_map.get(t, "unknown")
            )

        category_trade_summary_df = build_category_trade_summary(trade_log_df)
        save_category_trade_summary(category_trade_summary_df, "outputs/experiments/category_trade_summary.csv")

    # 7) İsteğe bağlı: portföy backtest çalıştır.
    if args.portfolio_backtest:
        logger.info(
            "Portföy backtest'i başlatılıyor (holding_days=%d, stop_loss=%.3f).",
            args.backtest_holding_days,
            args.backtest_stop_loss,
        )
        portfolio_summary = run_portfolio_backtest(
            data_by_ticker=data_with_indicators,
            holding_days=args.backtest_holding_days,
            stop_loss=args.backtest_stop_loss,
            max_positions=3,
            strategy_mode=args.strategy_mode,
            trade_log_path="outputs/experiments/portfolio_trade_log.csv",
            rng=None,
        )

        logger.info("Portföy - toplam trade sayısı: %d", portfolio_summary.total_trades)
        logger.info("Portföy - kazanma oranı: %.2f", portfolio_summary.win_rate)
        logger.info("Portföy - ortalama getiri (trade başına): %.4f", portfolio_summary.average_return)
        logger.info("Portföy - maksimum çekilme (drawdown): %.4f", portfolio_summary.max_drawdown)
        logger.info("Portföy - kümülatif getiri: %.4f", portfolio_summary.cumulative_return)

        spy_return = compute_spy_benchmark_return(args.period, provider=provider)
        if spy_return is not None:
            diff_vs_spy = portfolio_summary.cumulative_return - spy_return
            logger.info("Portföy - Benchmark (SPY) kümülatif getiri (aynı period): %.4f", spy_return)
            logger.info(
                "Portföy - Benchmark farkı (strateji - SPY): %.4f",
                diff_vs_spy,
            )
        else:
            logger.warning("Portföy için SPY benchmark getirisi hesaplanamadığı için kıyaslama yapılmadı.")

        # Portföy trade log'una kategori ekle.
        try:
            portfolio_trade_log_df = pd.read_csv("outputs/experiments/portfolio_trade_log.csv")
        except FileNotFoundError:
            logger.warning("Portföy trade log dosyası bulunamadı, kategori bilgisi eklenemedi.")
            return

        if "ticker" in portfolio_trade_log_df.columns:
            portfolio_trade_log_df["category"] = portfolio_trade_log_df["ticker"].astype(str).str.upper().map(
                lambda t: category_map.get(t, "unknown")
            )
            portfolio_trade_log_df.to_csv("outputs/experiments/portfolio_trade_log.csv", index=False)


if __name__ == "__main__":
    main()

