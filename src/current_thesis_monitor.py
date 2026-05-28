from __future__ import annotations

"""
Güncel en güçlü araştırma tezini basit bir "şu an" monitörü olarak çalıştıran modül.

Amaç:
- Canlı işlem veya emir entegrasyonu eklemeden,
- Sadece **bugünkü veriyle** hangi hisselerin tez giriş koşulunu sağladığını görmek.

Bu modül:
- Aktif tezi `thesis_registry.load_active_thesis()` ile theses/active_thesis.yaml'dan okur,
- Tezin ticker evreni için son dönem verisini indirir,
- Var olan indikatör/sinyal mantığını kullanarak son satırı değerlendirir,
- Tez giriş koşuluna uyan sembolleri basitçe raporlar.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import argparse
import logging

import pandas as pd

from config.settings import DATA_SETTINGS
from .data_pipeline.market_data_store import (
    load_universe_from_store,
    period_to_date_range,
    _dataframe_to_datetime_index,
)
from .indicators import enrich_with_indicators
from .scanner import TickerScanResult, evaluate_signals_for_dataframe
from .signals import entry_condition_met
from .thesis_registry import load_active_thesis, get_default_thesis_path
from .strategy_version import get_version_bundle
from .utils import read_tickers_file, setup_logging


logger = logging.getLogger(__name__)


DEFAULT_OUTPUT_PATH = "outputs/reports/monitor/current_thesis_signals.csv"
HISTORY_OUTPUT_PATH = "outputs/reports/monitor/current_thesis_monitor_history.csv"


def _thesis_entry_match(result: TickerScanResult, strategy_mode: str) -> bool:
    """
    Tezin giriş koşulunun sağlanıp sağlanmadığını kontrol eder.
    Tek kaynak: signals.entry_condition_met.
    """
    signals = result.signals or {}
    return entry_condition_met(
        breakout=bool(signals.get("breakout")),
        volume_spike=bool(signals.get("volume_spike")),
        trend_confirmation=bool(signals.get("trend_confirmation")),
        strategy_mode=strategy_mode,
    )


def _near_miss_reason(
    breakout: bool,
    volume_spike: bool,
    trend_confirmation: bool,
    score: int,
    thesis_match: bool,
) -> str:
    """
    Tez girişi tetiklenmeyen ticker'lar için "yakın kaçırma" sebebini döndürür.
    Strateji kuralları değiştirilmez; sadece tanısal bilgi.
    """
    if thesis_match:
        return "none"
    if breakout and not volume_spike:
        return "breakout_without_volume"
    if not breakout and volume_spike:
        return "volume_without_breakout"
    if trend_confirmation and score >= 3:
        return "trend_but_no_trigger"
    return "none"


def _scan_current_signals(
    thesis: Dict[str, object],
    period: str,
    output_path: str | Path,
) -> pd.DataFrame:
    """
    Güncel tez için:
    - ticker dosyasını okur,
    - son dönem verisini indirir,
    - indikatörleri ekler,
    - her ticker için son satır sinyalini hesaplar,
    - sonuçları CSV'ye yazar ve DataFrame olarak döndürür.
    """
    ticker_file = thesis["ticker_file"]
    strategy_mode = thesis["strategy_mode"]
    holding_days = thesis["holding_days"]
    stop_loss = thesis["stop_loss"]

    tickers: List[str] = read_tickers_file(ticker_file)
    logger.info(
        "Güncel tez monitörü başlıyor: thesis_name=%s, universe=%s, strategy_mode=%s, holding_days=%s, stop_loss=%s, period=%s, tickers=%d",
        thesis.get("thesis_name"),
        thesis["universe"],
        strategy_mode,
        holding_days,
        stop_loss,
        period,
        len(tickers),
    )

    store_universe = "nasdaq100" if thesis.get("universe") == "nasdaq100" else "sp500" if thesis.get("universe") == "sp500" else "nasdaq100"
    start_date, end_date = period_to_date_range(period)
    fetch_data = load_universe_from_store(store_universe, tickers, start_date=start_date, end_date=end_date)

    rows: List[dict] = []
    timestamp = datetime.now(timezone.utc).isoformat()

    for ticker in tickers:
        df_raw = fetch_data.get(ticker)
        if df_raw is None or df_raw.empty:
            rows.append(
                {
                    "monitor_run_timestamp": timestamp,
                    "thesis_name": thesis["thesis_name"],
                    "universe": thesis["universe"],
                    "ticker": ticker,
                    "period": period,
                    "close": float("nan"),
                    "breakout": False,
                    "volume_spike": False,
                    "trend_confirmation": False,
                    "score": 0,
                    "data_status": "download_failed",
                    "thesis_match": False,
                    "near_miss_flag": False,
                    "near_miss_reason": "none",
                    "strategy_mode": strategy_mode,
                    "holding_days": holding_days,
                    "stop_loss": stop_loss,
                }
            )
            continue

        df_enriched = enrich_with_indicators(_dataframe_to_datetime_index(df_raw))
        scan_result: TickerScanResult = evaluate_signals_for_dataframe(
            ticker=ticker,
            df=df_enriched,
        )

        signals = scan_result.signals or {}
        thesis_match = (
            _thesis_entry_match(scan_result, strategy_mode)
            if scan_result.data_status == "ok"
            else False
        )
        breakout = bool(signals.get("breakout"))
        volume_spike = bool(signals.get("volume_spike"))
        trend_confirmation = bool(signals.get("trend_confirmation"))
        score = int(scan_result.score)
        near_miss_reason = _near_miss_reason(
            breakout=breakout,
            volume_spike=volume_spike,
            trend_confirmation=trend_confirmation,
            score=score,
            thesis_match=thesis_match,
        )
        near_miss_flag = near_miss_reason != "none"

        rows.append(
            {
                "monitor_run_timestamp": timestamp,
                "thesis_name": thesis["thesis_name"],
                "universe": thesis["universe"],
                "ticker": scan_result.ticker,
                "period": period,
                "close": scan_result.last_close,
                "breakout": breakout,
                "volume_spike": volume_spike,
                "trend_confirmation": trend_confirmation,
                "score": score,
                "data_status": scan_result.data_status,
                "thesis_match": thesis_match,
                "near_miss_flag": near_miss_flag,
                "near_miss_reason": near_miss_reason,
                "strategy_mode": strategy_mode,
                "holding_days": holding_days,
                "stop_loss": stop_loss,
            }
        )

    df = pd.DataFrame.from_records(rows)
    if not df.empty:
        df = df.sort_values(by=["thesis_match", "score"], ascending=[False, False])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Güncel tez sinyalleri CSV olarak kaydedildi: %s", output_path)

    # Tarihsel monitör logu (append-only)
    history_path = Path(HISTORY_OUTPUT_PATH)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    if history_path.exists():
        df.to_csv(history_path, mode="a", header=False, index=False)
    else:
        df.to_csv(history_path, index=False)
    logger.info("Güncel tez sinyalleri tarihsel loga eklendi: %s", history_path)

    return df


def _print_summary(thesis: Dict[str, object], df: pd.DataFrame) -> None:
    """
    Terminale kısa ve okunabilir bir özet yazar.
    Eşleşme yoksa near-miss tablosu gösterir.
    """
    total_tickers = len(df) if not df.empty else 0
    matches = (
        df[(df["thesis_match"] == True) & (df["data_status"] == "ok")]  # noqa: E712
        if not df.empty
        else pd.DataFrame()
    )
    num_matches = len(matches)

    print("\n=== Current Research Thesis Monitor ===\n")
    print(f"Thesis name       : {thesis['thesis_name']}")
    print(f"Universe          : {thesis['universe']}")
    print(
        "Strategy params   : "
        f"mode={thesis['strategy_mode']}, holding_days={thesis['holding_days']}, stop_loss={thesis['stop_loss']}"
    )
    print(f"Ticker file       : {thesis['ticker_file']}")
    print(f"Tickers scanned   : {total_tickers}")
    print(f"Current thesis matches : {num_matches}")
    print("")

    if num_matches > 0:
        cols = [
            "ticker",
            "close",
            "breakout",
            "volume_spike",
            "trend_confirmation",
            "score",
            "data_status",
        ]
        cols = [c for c in cols if c in matches.columns]
        top = matches.sort_values(by="score", ascending=False).head(10)
        print("Current thesis matches:\n")
        if not top.empty and cols:
            print(top[cols].to_string(index=False))
        print("")
        _print_history_summary()
        return

    print("No exact thesis matches today.\n")

    near_misses = (
        df[(df["near_miss_flag"] == True) & (df["data_status"] == "ok")]  # noqa: E712
        if not df.empty and "near_miss_flag" in df.columns
        else pd.DataFrame()
    )
    if not near_misses.empty:
        sort_df = near_misses.sort_values(
            by=["breakout", "volume_spike", "score"],
            ascending=[False, False, False],
        ).head(5)
        cols_nm = [
            "ticker",
            "close",
            "breakout",
            "volume_spike",
            "trend_confirmation",
            "score",
            "near_miss_reason",
        ]
        cols_nm = [c for c in cols_nm if c in sort_df.columns]
        print("Tickers closest to triggering the thesis:\n")
        if cols_nm:
            print(sort_df[cols_nm].to_string(index=False))
    else:
        print("Tickers closest to triggering the thesis:\n")
        print("(No near-miss tickers with valid data.)")
    print("")

    _print_history_summary()


def _print_history_summary() -> None:
    """
    Eğer tarihsel monitör CSV'si varsa, küçük bir özet basar.
    """
    history_path = Path(HISTORY_OUTPUT_PATH)
    if not history_path.exists():
        return

    try:
        hist_df = pd.read_csv(history_path)
    except Exception:  # pragma: no cover - güvenlik için geniş yakalama
        print("History summary: CSV okunurken hata oluştu.")
        return

    if hist_df.empty:
        print("History summary: henüz kayıt yok.")
        return

    total_rows = len(hist_df)
    total_runs = hist_df["monitor_run_timestamp"].nunique() if "monitor_run_timestamp" in hist_df.columns else 0
    print("History summary:")
    print(f"- Toplam satır           : {total_rows}")
    print(f"- Toplam monitor run     : {total_runs}")

    if "monitor_run_timestamp" in hist_df.columns:
        unique_ts = sorted(hist_df["monitor_run_timestamp"].dropna().unique())
        last_three = unique_ts[-3:]
        if last_three:
            print(f"- Son 3 run timestamp    : {', '.join(last_three)}")

    exact_mask = (
        (hist_df.get("thesis_match") == True)  # noqa: E712
        & (hist_df.get("data_status") == "ok")
    )
    exact_total = int(exact_mask.sum()) if "thesis_match" in hist_df.columns else 0
    print(f"- Tarihsel exact matches : {exact_total}")

    if "period" in hist_df.columns and "thesis_match" in hist_df.columns:
        try:
            by_period = (
                hist_df[exact_mask]
                .groupby("period")["thesis_match"]
                .count()
                .sort_index()
            )
            if not by_period.empty:
                print("- Historical thesis match count by period:")
                for period, cnt in by_period.items():
                    print(f"  - {period}: {cnt}")
        except Exception:
            pass

    print("")


def parse_args() -> argparse.Namespace:
    """
    Güncel tez monitörü için basit CLI.

    Örnek kullanım:
    - python -m src.current_thesis_monitor
    """
    parser = argparse.ArgumentParser(
        description="Güncel en güçlü araştırma tezini kullanarak basit bir günlük/şu an monitörü çalıştır.",
    )
    parser.add_argument(
        "--period",
        type=str,
        default=DATA_SETTINGS.default_period,
        help="yfinance period parametresi (varsayılan: config.settings.DATA_SETTINGS.default_period).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help="Güncel tez sinyallerinin yazılacağı CSV yolu (varsayılan: outputs/current_thesis_signals.csv).",
    )

    return parser.parse_args()


def main() -> None:
    """
    Güncel en güçlü teze göre basit bir sinyal monitörü çalıştırır.
    Aktif tez thesis_registry üzerinden (theses/active_thesis.yaml) okunur.
    """
    setup_logging()
    args = parse_args()

    thesis = load_active_thesis()
    if thesis is None:
        default_path = get_default_thesis_path()
        print(
            f"Aktif tez dosyası bulunamadı: {default_path}\n"
            "Önce bir tez terfi ettirin: python -m src.promote_thesis --input outputs/experiments/scenario_runs_summary.csv",
            file=sys.stderr,
        )
        sys.exit(1)

    logger.info("Aktif tez yüklendi: %s", thesis.get("thesis_name"))

    # Versiyon bilgilerini terminal loguna yaz
    versions = {
        "strategy_version": thesis.get("strategy_version"),
        "signal_schema_version": thesis.get("signal_schema_version"),
        "backtest_engine_version": thesis.get("backtest_engine_version"),
    }
    # Eğer tezde yoksa global bundle'dan doldur (geri uyum)
    if not all(versions.values()):
        versions.update(get_version_bundle())
    logger.info(
        "Strateji versiyonları: strategy=%s, signal_schema=%s, backtest=%s",
        versions["strategy_version"],
        versions["signal_schema_version"],
        versions["backtest_engine_version"],
    )

    df = _scan_current_signals(thesis=thesis, period=args.period, output_path=args.output)
    _print_summary(thesis, df)


if __name__ == "__main__":
    main()

