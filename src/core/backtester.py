# -*- coding: utf-8 -*-
"""
Tek sembol, tek pozisyon: sinyal=1 giriş; ATR tabanlı veya yüzde TP/SL; max_hold.
İsteğe bağlı: giriş tarihinin belirli bir [entry_start, entry_end] aralığında olması.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class Backtester:
    """ATR tabanlı risk birimi veya sabit yüzde TP/SL."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.max_hold = int(config.get("max_hold", 30))
        self.take_profit_pct = float(config.get("take_profit_pct", 0.02))
        self.stop_loss_pct = float(config.get("stop_loss_pct", 0.02))
        self.atr_k = float(config.get("atr_k", 1.5))
        self.reward_r = float(config.get("R", config.get("reward_R", 2.0)))
        self.use_atr_exit = bool(config.get("use_atr_exit", True))
        es, ee = config.get("entry_start"), config.get("entry_end")
        self.entry_start = pd.Timestamp(es) if es else None
        self.entry_end = pd.Timestamp(ee) if ee else None

    def _tp_sl_fiyatlari(self, entry_price: float, atr_entry: float) -> Tuple[float, float]:
        """TP ve SL kapanış seviyeleri (long)."""
        if self.use_atr_exit and np.isfinite(atr_entry) and atr_entry > 0:
            risk_birimi = atr_entry * self.atr_k
            tp = entry_price + risk_birimi * self.reward_r
            sl = entry_price - risk_birimi
            return tp, sl
        tp = entry_price * (1.0 + self.take_profit_pct)
        sl = entry_price * (1.0 - self.stop_loss_pct)
        return tp, sl

    def _giris_izinli(self, entry_ts: pd.Timestamp) -> bool:
        ts = pd.Timestamp(entry_ts).normalize()
        if self.entry_start is not None and ts < pd.Timestamp(self.entry_start).normalize():
            return False
        if self.entry_end is not None and ts > pd.Timestamp(self.entry_end).normalize():
            return False
        return True

    def run(self, df: pd.DataFrame, ticker: str = "") -> List[Dict[str, Any]]:
        """
        signal kolonu 1 olan satırlarda giriş; sonraki günlerde TP/SL veya süre sonu.
        Aynı anda tek açık işlem (sembol içi).
        """
        trades: List[Dict[str, Any]] = []
        if df is None or df.empty or "signal" not in df.columns:
            return trades

        n = len(df)
        i = 0
        while i < n:
            sig = df.iloc[i].get("signal")
            if sig != 1 and not (isinstance(sig, (float, np.floating)) and sig == 1.0):
                i += 1
                continue

            entry_ts = df.index[i]
            if not self._giris_izinli(pd.Timestamp(entry_ts)):
                i += 1
                continue

            entry_price = float(df.iloc[i]["Close"])
            if not np.isfinite(entry_price) or entry_price <= 0:
                i += 1
                continue

            atr_entry = float(df.iloc[i].get("ATR14", float("nan")))
            tp, sl = self._tp_sl_fiyatlari(entry_price, atr_entry)
            if self.use_atr_exit and (not np.isfinite(atr_entry) or atr_entry <= 0):
                i += 1
                continue

            score_val = df.iloc[i].get("score")
            if isinstance(score_val, (float, np.floating)) and np.isnan(score_val):
                score_val = None

            j_last = min(i + self.max_hold, n - 1)
            if j_last <= i:
                j_last = min(i + 1, n - 1) if i + 1 < n else i

            exit_price: Optional[float] = None
            exit_ts = None
            exit_reason = "max_hold"
            cikis_indeks = j_last

            for j in range(i + 1, j_last + 1):
                px = float(df.iloc[j]["Close"])
                if px >= tp:
                    exit_price = px
                    exit_ts = df.index[j]
                    exit_reason = "take_profit"
                    cikis_indeks = j
                    break
                if px <= sl:
                    exit_price = px
                    exit_ts = df.index[j]
                    exit_reason = "stop_loss"
                    cikis_indeks = j
                    break

            if exit_price is None:
                cikis_indeks = j_last
                exit_price = float(df.iloc[cikis_indeks]["Close"])
                exit_ts = df.index[cikis_indeks]
                exit_reason = "max_hold"

            ret = exit_price / entry_price - 1.0
            trades.append(
                {
                    "ticker": ticker,
                    "entry_date": str(entry_ts.date()) if hasattr(entry_ts, "date") else str(entry_ts),
                    "exit_date": str(exit_ts.date()) if exit_ts is not None and hasattr(exit_ts, "date") else str(exit_ts),
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "return_pct": ret,
                    "exit_reason": exit_reason,
                    "score_at_entry": score_val,
                    "atr_entry": atr_entry if np.isfinite(atr_entry) else None,
                    "tp_seviye": tp,
                    "sl_seviye": sl,
                }
            )
            i = cikis_indeks + 1

        return trades
