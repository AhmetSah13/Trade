# -*- coding: utf-8 -*-
"""
Tier 2 / Tier 3 (ve isteğe bağlı Tier 1) adayları için ileriye dönük outcome metrikleri.

Gerçek zamanlı pipeline’da kapalı tutulur; tarihsel / analiz modunda açılır.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

FORWARD_OUTCOME_KEYS: Tuple[str, ...] = (
    "ret_1d",
    "ret_2d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "max_upside_3d",
    "max_drawdown_3d",
    "max_upside_5d",
    "max_drawdown_5d",
    "max_upside_10d",
    "max_drawdown_10d",
)


def empty_forward_outcome_dict() -> Dict[str, Any]:
    """Tüm outcome alanları None."""
    return {k: None for k in FORWARD_OUTCOME_KEYS}


def _resolve_ohlcv_columns(df: pd.DataFrame, entry_price_col: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Kolon adlarını büyük/küçük harfe duyarsız eşle."""
    lower_map = {str(c).lower(): c for c in df.columns}
    close_c = lower_map.get(entry_price_col.lower()) or lower_map.get("close")
    high_c = lower_map.get("high")
    low_c = lower_map.get("low")
    return close_c, high_c, low_c


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        x = float(v)
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    except (TypeError, ValueError):
        return None


def _normalize_signal_ts(signal_date: Any) -> Optional[pd.Timestamp]:
    try:
        ts = pd.Timestamp(signal_date)
        if getattr(ts, "tzinfo", None) is not None:
            ts = ts.tz_convert("UTC")
        return pd.Timestamp(ts.normalize().date())
    except Exception:  # noqa: BLE001
        return None


def _find_bar_index(df: pd.DataFrame, bar_naive: pd.Timestamp) -> Optional[int]:
    idx = df.index
    if getattr(idx, "tz", None) is not None:
        try:
            lookup = pd.Timestamp(bar_naive.date()).tz_localize(idx.tz)
        except Exception:  # noqa: BLE001
            lookup = bar_naive
    else:
        lookup = bar_naive
    if lookup not in df.index:
        return None
    loc = df.index.get_loc(lookup)
    if isinstance(loc, slice):
        _start, stop, _step = loc.indices(len(df))
        return int(stop - 1)
    if isinstance(loc, (int, np.integer)):
        return int(loc)
    nz = np.flatnonzero(np.asarray(loc, dtype=bool))
    if nz.size == 0:
        return None
    return int(nz[-1])


def evaluate_candidate_forward_outcomes(
    *,
    signal_date: Any,
    ticker: str,
    df: Optional[pd.DataFrame],
    entry_price_col: str = "close",
    horizons: Tuple[int, ...] = (1, 2, 3, 5, 10),
) -> Dict[str, Any]:
    """
    Sinyal barından sonraki getiri ve N günlük max yukarı / aşağı hareket.

    Eksik veri veya hata durumunda ilgili alanlar None; exception fırlatılmaz.
    ticker yalnızca API uyumu içindir (log/analiz).
    """
    _ = ticker
    out = empty_forward_outcome_dict()
    if df is None or df.empty:
        return out
    try:
        bar_naive = _normalize_signal_ts(signal_date)
        if bar_naive is None:
            return out
        close_c, high_c, low_c = _resolve_ohlcv_columns(df, entry_price_col)
        if close_c is None or high_c is None or low_c is None:
            return out
        i = _find_bar_index(df, bar_naive)
        if i is None:
            return out
        entry = _safe_float(df.iloc[i][close_c])
        if entry is None or entry <= 0:
            return out

        for h in horizons:
            key = f"ret_{h}d"
            j = i + h
            if j >= len(df):
                out[key] = None
                continue
            fut_close = _safe_float(df.iloc[j][close_c])
            if fut_close is None:
                out[key] = None
            else:
                out[key] = float(fut_close / entry - 1.0)

        for n in (3, 5, 10):
            up_k = f"max_upside_{n}d"
            dn_k = f"max_drawdown_{n}d"
            start = i + 1
            end = i + n
            if end >= len(df):
                out[up_k] = None
                out[dn_k] = None
                continue
            window = df.iloc[start : end + 1]
            if window.empty:
                out[up_k] = None
                out[dn_k] = None
                continue
            highs = window[high_c].apply(_safe_float)
            lows = window[low_c].apply(_safe_float)
            if highs.isna().all() or lows.isna().all():
                out[up_k] = None
                out[dn_k] = None
                continue
            mx = highs.max()
            mn = lows.min()
            if mx is None or mn is None or pd.isna(mx) or pd.isna(mn):
                out[up_k] = None
                out[dn_k] = None
            else:
                out[up_k] = float(float(mx) / entry - 1.0)
                out[dn_k] = float(float(mn) / entry - 1.0)
    except Exception:  # noqa: BLE001
        return empty_forward_outcome_dict()
    return out


def merge_forward_outcomes_into_signal(
    signal: Mapping[str, Any],
    df: Optional[pd.DataFrame],
    *,
    entry_price_col: str = "close",
    horizons: Tuple[int, ...] = (1, 2, 3, 5, 10),
) -> Dict[str, Any]:
    """Sinyal sözlüğünü kopyalayıp outcome alanlarını ekler (dict döner)."""
    sig = dict(signal)
    ext = evaluate_candidate_forward_outcomes(
        signal_date=sig.get("signal_date"),
        ticker=str(sig.get("ticker", "")),
        df=df,
        entry_price_col=entry_price_col,
        horizons=horizons,
    )
    sig.update(ext)
    return sig
