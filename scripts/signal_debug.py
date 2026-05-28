# -*- coding: utf-8 -*-
"""Aday trade tanısı — proje kökünden: python scripts/signal_debug.py"""

from __future__ import annotations

import sys
from pathlib import Path

_KOK = Path(__file__).resolve().parents[1]
if str(_KOK) not in sys.path:
    sys.path.insert(0, str(_KOK))

from src.portfolio_backtest_runner import load_strategy_data
from src.backtest import get_all_candidate_trades

import pandas as pd
import logging

logging.disable(logging.CRITICAL)

data = load_strategy_data(
    ticker_file="data/tickers_nasdaq100.txt",
    breakout_lookback=10,
    volume_spike_multiplier=1.2,
    period="10y",
)

print(f"Yuklenen ticker: {len(data)}")

# Son 3 ay icin aday trade tara
all_trades = []
for ticker, df in data.items():
    df2 = df.copy()
    df2.index = pd.to_datetime(df2.index)
    recent = df2[df2.index >= "2026-01-01"].copy()
    if len(recent) < 20:
        continue
    try:
        # get_all_candidate_trades tek argüman olarak ticker->df sözlüğü bekler
        trades = get_all_candidate_trades(
            {ticker: recent},
            holding_days=20,
            stop_loss=0.06,
            volume_spike_multiplier=1.2,
        )
        for t in trades:
            all_trades.append(
                {
                    "ticker": ticker,
                    "entry_date": t.entry_date,
                    "return_pct": t.return_pct,
                }
            )
    except Exception as e:
        print(f"{ticker} HATA: {e}")

print(f"Toplam aday trade (2026 basından): {len(all_trades)}")

if all_trades:
    df_t = pd.DataFrame(all_trades)
    df_t["entry_date"] = pd.to_datetime(df_t["entry_date"])
    print(f"Tarih araligi: {df_t.entry_date.min().date()} -> {df_t.entry_date.max().date()}")
    print(f"Unique ticker: {df_t.ticker.nunique()}")
    print("Son 10 sinyal:")
    print(df_t.sort_values("entry_date").tail(10).to_string())
else:
    print("HIC sinyal uretilmedi - sebep arastiriliyor...")
    ticker = next(iter(data))
    df = data[ticker].copy()
    df.index = pd.to_datetime(df.index)
    recent = df[df.index >= "2026-01-01"]
    print(f"{ticker}: {len(recent)} gun veri mevcut")
    print(f"Mevcut kolonlar: {list(recent.columns)}")
    for col in ["PrevHigh20", "PrevAvgVolume20", "SMA20", "SMA50", "Close", "Volume"]:
        if col in recent.columns:
            print(f"{col}: son deger = {recent[col].iloc[-1]:.4f}")
        else:
            print(f"{col}: KOLON YOK")
    if "PrevHigh20" in recent.columns:
        breakouts = (recent["Close"] > recent["PrevHigh20"]).sum()
        print(f"Breakout kosulu saglayan gun sayisi: {breakouts}")
    if "PrevAvgVolume20" in recent.columns:
        vol_spikes = (recent["Volume"] > 1.2 * recent["PrevAvgVolume20"]).sum()
        print(f"Hacim spike saglayan gun sayisi: {vol_spikes}")
