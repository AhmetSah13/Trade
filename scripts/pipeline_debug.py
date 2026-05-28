# -*- coding: utf-8 -*-
"""Pipeline ve paper çıktıları tanı — proje kökünden: python scripts/pipeline_debug.py"""

from __future__ import annotations

import datetime
import logging
import os
import sys
import traceback
from pathlib import Path

_KOK = Path(__file__).resolve().parents[1]
if str(_KOK) not in sys.path:
    sys.path.insert(0, str(_KOK))
sys.path.insert(0, os.getcwd())

import pandas as pd

logging.disable(logging.CRITICAL)

# 1. Paper pipeline en son ne zaman calistirildi?
output_dirs = [
    "outputs/paper_trading_pipeline",
    "outputs/paper_trading",
    "outputs/daily_run",
]
print("=== PIPELINE CALISMA GECMISI ===")
for d in output_dirs:
    p = Path(d)
    if p.exists():
        files = list(p.rglob("*.csv")) + list(p.rglob("*.json"))
        if files:
            latest = max(files, key=lambda f: f.stat().st_mtime)
            mtime = datetime.datetime.fromtimestamp(latest.stat().st_mtime)
            print(f"{d}: son dosya = {latest.name}, tarih = {mtime.strftime('%Y-%m-%d %H:%M')}")
        else:
            print(f"{d}: bos")
    else:
        print(f"{d}: klasor yok")

# 2. Trade history ne var?
print()
print("=== TRADE HISTORY ===")
for d in output_dirs:
    th = Path(d) / "trade_history.csv"
    if th.exists():
        df = pd.read_csv(th)
        print(f"{th}: {len(df)} trade")
        if not df.empty:
            print(df.tail(5).to_string())

# 3. Signals_today var mi?
print()
print("=== SON SINYALLER ===")
for d in output_dirs:
    sig = Path(d) / "signals_today.csv"
    if sig.exists():
        df = pd.read_csv(sig)
        print(f"{sig}: {len(df)} sinyal")
        if not df.empty:
            print(df.to_string())

# 4. Rejim serisi var mi ve son deger ne?
print()
print("=== REJiM SERiSi ===")
regime_paths = [
    "outputs/research_results/market_regime_series.csv",
    "outputs/market_regime_series.csv",
]
for rp in regime_paths:
    p = Path(rp)
    if p.exists():
        df = pd.read_csv(p)
        print(f"{rp}: {len(df)} satir")
        print(f"Kolonlar: {list(df.columns)}")
        print("Son 5 satir:")
        print(df.tail(5).to_string())
        break
else:
    print("Rejim serisi bulunamadi")

# 5. Paper pipeline manual test - bugun calistir
print()
print("=== PAPER PIPELINE MANUAL TEST ===")
try:
    from src.paper_trading_pipeline import run_paper_trading_pipeline

    today = datetime.date.today()
    print(f"Pipeline calistiriliyor: {today}")
    # run_paper_trading_pipeline as_of_date (str) kullanir; effective_date parametresi yok
    result = run_paper_trading_pipeline(
        as_of_date=today.strftime("%Y-%m-%d"),
        output_dir=Path("outputs/paper_trading_pipeline"),
    )
    print(f"Sonuc: {result}")
except Exception as e:
    print(f"HATA: {type(e).__name__}: {e}")
    traceback.print_exc()
