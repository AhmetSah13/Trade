from __future__ import annotations

"""
Tarama sonuçlarını tabloya dönüştürmek, sıralamak ve çıktı üretmekten sorumlu modül.
"""

import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .scanner import TickerScanResult


logger = logging.getLogger(__name__)


def results_to_dataframe(
    results: List[TickerScanResult],
    category_map: Dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    TickerScanResult listesini, kolay sıralanabilir bir DataFrame'e dönüştürür.
    """
    records = []
    for r in results:
        category = None
        if category_map is not None:
            category = category_map.get(r.ticker.upper(), "unknown")
        records.append(
            {
                "Ticker": r.ticker,
                "Category": category,
                "Date": r.last_date,
                "Close": r.last_close,
                "SMA20": r.sma20,
                "SMA50": r.sma50,
                "RSI14": r.rsi14,
                "AvgVolume20": r.avg_volume20,
                "Breakout": r.signals.get("breakout", False),
                "VolumeSpike": r.signals.get("volume_spike", False),
                "RSIOversold": r.signals.get("rsi_oversold", False),
                "TrendConfirmation": r.signals.get("trend_confirmation", False),
                "Score": r.score,
                "DataStatus": r.data_status,
            }
        )

    df = pd.DataFrame.from_records(records)
    df = df.sort_values(by="Score", ascending=False).reset_index(drop=True)
    return df


def save_results_to_csv(df: pd.DataFrame, output_path: str | Path) -> Path:
    """
    Sonuç DataFrame'ini verilen yola CSV olarak kaydeder.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Sonuçlar CSV olarak kaydedildi: %s", output_path)
    return output_path


def print_pretty_summary(df: pd.DataFrame, top_n: int = 20) -> None:
    """
    İlk N sonucu, okunabilir bir tablo formatında terminale yazdırır.
    """
    if df.empty:
        logger.info("Gösterilecek sonuç bulunamadı.")
        return

    display_df = df.head(top_n).copy()
    # Tarih kolonu okunabilirlik için stringe çevrilir.
    if "Date" in display_df.columns:
        display_df["Date"] = display_df["Date"].astype(str)

    logger.info("En yüksek skora sahip ilk %d hisse:", min(top_n, len(display_df)))
    print(display_df.to_string(index=False))


def report_signal_contribution(
    results: List[TickerScanResult],
    trades_triggered: int,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Basit sinyal katkı özetini hesaplar, terminale yazdırır
    ve istenirse CSV olarak kaydeder.
    Yalnızca data_status == "ok" olan satırlar dikkate alınır.
    """
    valid_results = [r for r in results if r.data_status == "ok"]

    breakout_count = sum(1 for r in valid_results if r.signals.get("breakout"))
    volume_spike_count = sum(1 for r in valid_results if r.signals.get("volume_spike"))
    rsi_oversold_count = sum(1 for r in valid_results if r.signals.get("rsi_oversold"))
    trend_conf_count = sum(1 for r in valid_results if r.signals.get("trend_confirmation"))

    breakout_only = sum(
        1
        for r in valid_results
        if r.signals.get("breakout")
        and not r.signals.get("volume_spike")
        and not r.signals.get("trend_confirmation")
    )

    breakout_and_volume = sum(
        1
        for r in valid_results
        if r.signals.get("breakout")
        and r.signals.get("volume_spike")
        and not r.signals.get("trend_confirmation")
    )

    breakout_and_trend = sum(
        1
        for r in valid_results
        if r.signals.get("breakout")
        and not r.signals.get("volume_spike")
        and r.signals.get("trend_confirmation")
    )

    breakout_volume_trend = sum(
        1
        for r in valid_results
        if r.signals.get("breakout")
        and r.signals.get("volume_spike")
        and r.signals.get("trend_confirmation")
    )

    data = {
        "breakout_count": breakout_count,
        "volume_spike_count": volume_spike_count,
        "rsi_oversold_count": rsi_oversold_count,
        "trend_confirmation_count": trend_conf_count,
        "breakout_only": breakout_only,
        "breakout_and_volume": breakout_and_volume,
        "breakout_and_trend": breakout_and_trend,
        "breakout_volume_trend": breakout_volume_trend,
        "trades_triggered": trades_triggered,
        "total_valid_results": len(valid_results),
    }

    df = pd.DataFrame([data])

    logger.info("Sinyal katkı özeti:")
    print(df.to_string(index=False))

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info("Sinyal katkı özeti CSV olarak kaydedildi: %s", output_path)

    return df


def build_category_summary(
    results: List[TickerScanResult],
    category_map: Dict[str, str],
) -> pd.DataFrame:
    """
    Kategori bazında temel özet metrikleri hesaplar.
    """
    records = []
    for r in results:
        category = category_map.get(r.ticker.upper(), "unknown")
        records.append(
            {
                "ticker": r.ticker,
                "category": category,
                "data_status": r.data_status,
                "score": r.score,
                "breakout": bool(r.signals.get("breakout")),
                "volume_spike": bool(r.signals.get("volume_spike")),
                "trend_confirmation": bool(r.signals.get("trend_confirmation")),
            }
        )

    df = pd.DataFrame.from_records(records)

    groups = df.groupby("category", dropna=False)

    summary = pd.DataFrame(
        {
            "total_tickers": groups["ticker"].nunique(),
            "successful_downloads": groups.apply(
                lambda g: (g["data_status"] != "download_failed").sum()
            ),
            "evaluated_tickers": groups.apply(
                lambda g: g["data_status"].isin(["ok", "insufficient_data"]).sum()
            ),
            "non_zero_score_tickers": groups.apply(
                lambda g: ((g["data_status"] == "ok") & (g["score"] > 0)).sum()
            ),
            "average_score": groups.apply(
                lambda g: g.loc[g["data_status"] == "ok", "score"].mean()
            ),
            "breakout_count": groups["breakout"].sum(),
            "volume_spike_count": groups["volume_spike"].sum(),
            "trend_confirmation_count": groups["trend_confirmation"].sum(),
        }
    ).reset_index()

    return summary


def save_category_summary(df: pd.DataFrame, output_path: str | Path) -> Path:
    """
    Kategori bazlı tarama özetini CSV olarak kaydeder ve kısa bir terminal özeti yazdırır.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Kategori özeti CSV olarak kaydedildi: %s", output_path)

    if not df.empty:
        top_by_score = df.sort_values(by="average_score", ascending=False).head(3)
        bottom_by_score = df.sort_values(by="average_score", ascending=True).head(3)

        logger.info("Ortalama skor bazında en iyi kategoriler:")
        print(top_by_score[["category", "average_score", "non_zero_score_tickers"]].to_string(index=False))

        logger.info("Ortalama skor bazında en zayıf kategoriler:")
        print(bottom_by_score[["category", "average_score", "non_zero_score_tickers"]].to_string(index=False))

    return output_path


def build_category_trade_summary(trades_df: pd.DataFrame) -> pd.DataFrame:
    """
    Trade log DataFrame'inden kategori bazlı özet metrikleri hesaplar.
    Beklenen kolonlar:
    - category
    - return_pct
    - max_drawdown_trade
    - exit_reason
    """
    if trades_df.empty:
        return pd.DataFrame(
            columns=[
                "category",
                "total_trades",
                "average_return",
                "win_rate",
                "average_max_drawdown_trade",
                "stop_loss_count",
                "time_exit_count",
                "end_of_data_count",
            ]
        )

    groups = trades_df.groupby("category", dropna=False)

    def win_rate_func(g: pd.DataFrame) -> float:
        total = len(g)
        if total == 0:
            return 0.0
        wins = (g["return_pct"] > 0).sum()
        return wins / total

    summary = pd.DataFrame(
        {
            "total_trades": groups.size(),
            "average_return": groups["return_pct"].mean(),
            "win_rate": groups.apply(win_rate_func),
            "average_max_drawdown_trade": groups["max_drawdown_trade"].mean(),
            "stop_loss_count": groups.apply(
                lambda g: (g["exit_reason"] == "stop_loss").sum()
            ),
            "time_exit_count": groups.apply(
                lambda g: (g["exit_reason"] == "time_exit").sum()
            ),
            "end_of_data_count": groups.apply(
                lambda g: (g["exit_reason"] == "end_of_data").sum()
            ),
        }
    ).reset_index()

    return summary


def save_category_trade_summary(df: pd.DataFrame, output_path: str | Path) -> Path:
    """
    Kategori bazlı trade özetini CSV olarak kaydeder ve kısa bir terminal özeti yazdırır.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Kategori trade özeti CSV olarak kaydedildi: %s", output_path)

    if not df.empty:
        top_by_return = df.sort_values(by="average_return", ascending=False).head(3)
        bottom_by_return = df.sort_values(by="average_return", ascending=True).head(3)

        logger.info("Ortalama getiri bazında en iyi kategoriler:")
        print(
            top_by_return[
                ["category", "average_return", "total_trades", "win_rate"]
            ].to_string(index=False)
        )

        logger.info("Ortalama getiri bazında en zayıf kategoriler:")
        print(
            bottom_by_return[
                ["category", "average_return", "total_trades", "win_rate"]
            ].to_string(index=False)
        )

    return output_path

