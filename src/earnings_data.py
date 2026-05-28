# -*- coding: utf-8 -*-
"""
Earnings verisi için minimal yardımcı modül.

- get_earnings_surprise(ticker, date) -> float|None
- get_recent_earnings(ticker, lookback_days=90) -> DataFrame|None

Not:
- Hata durumunda exception fırlatmaz, None döner.
- Gün bazlı JSON cache kullanır: outputs/cache/earnings/
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yfinance as yf

CACHE_DIR = Path("outputs") / "cache" / "earnings"


def _today_key() -> str:
    return datetime.utcnow().strftime("%Y%m%d")


def _cache_path(ticker: str) -> Path:
    safe = str(ticker).upper().strip().replace("/", "_")
    return CACHE_DIR / f"{_today_key()}_{safe}_earnings.json"


def _normalize_surprise(v: Any) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if not pd.notna(x):
        return None
    # Bazı kaynaklarda yüzde puan (7.2), bazılarında oran (0.072)
    if -1.0 <= x <= 1.0 and x != 0.0:
        return x * 100.0
    return x


def _df_to_json_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if df is None or df.empty:
        return rows
    sc = None
    for c in df.columns:
        if "surprise" in str(c).lower().replace(" ", ""):
            sc = c
            break
    est_col = rep_col = None
    for c in df.columns:
        s = str(c).lower()
        if "estimate" in s and "eps" in s:
            est_col = c
        if "reported" in s and "eps" in s:
            rep_col = c

    for idx, row in df.iterrows():
        try:
            d = pd.Timestamp(idx).tz_localize(None).normalize()
        except Exception:
            continue
        sur = _normalize_surprise(row.get(sc) if sc else None)
        if sur is None and est_col and rep_col:
            try:
                est = float(row.get(est_col))
                rep = float(row.get(rep_col))
                if pd.notna(est) and abs(est) > 1e-12 and pd.notna(rep):
                    sur = _normalize_surprise((rep - est) / abs(est))
            except Exception:
                sur = None
        rows.append({"date": str(d.date()), "surprise_pct": sur})
    return rows


def _write_cache(ticker: str, rows: list[dict[str, Any]]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(ticker).write_text(
            json.dumps({"ticker": str(ticker).upper(), "rows": rows}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        return


def _read_cache(ticker: str) -> Optional[pd.DataFrame]:
    p = _cache_path(ticker)
    if not p.exists():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        rows = obj.get("rows") or []
        if not isinstance(rows, list) or not rows:
            return None
        df = pd.DataFrame(rows)
        if "date" not in df.columns:
            return None
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).copy()
        if df.empty:
            return None
        df = df.set_index("date").sort_index()
        return df
    except Exception:
        return None


def _fetch_earnings_df(ticker: str) -> Optional[pd.DataFrame]:
    try:
        t = yf.Ticker(str(ticker).upper().strip())
    except Exception:
        return None

    d = None
    try:
        d = t.get_earnings_dates(limit=100)
    except Exception:
        d = None
    if d is not None and not d.empty:
        return d
    try:
        fn = getattr(t, "_get_earnings_dates_using_screener", None)
        if callable(fn):
            d = fn(limit=100)
    except Exception:
        d = None
    if d is None or d.empty:
        return None
    return d


def get_recent_earnings(ticker: str, lookback_days: int = 90) -> Optional[pd.DataFrame]:
    """
    Son earnings eventlerini döndürür.
    Kolonlar: surprise_pct (yüzde birimi).
    """
    try:
        today = pd.Timestamp(date.today())
        start = today - pd.Timedelta(days=int(lookback_days))
    except Exception:
        return None

    cached = _read_cache(ticker)
    if cached is None:
        raw = _fetch_earnings_df(ticker)
        if raw is None or raw.empty:
            return None
        rows = _df_to_json_rows(raw)
        _write_cache(ticker, rows)
        cached = _read_cache(ticker)
        if cached is None:
            return None

    out = cached.copy()
    if "surprise_pct" not in out.columns:
        out["surprise_pct"] = None
    out = out[(out.index >= start.normalize()) & (out.index <= today.normalize())]
    return out if not out.empty else None


def get_earnings_surprise(ticker: str, signal_date: date) -> Optional[float]:
    """
    Verilen güne karşılık gelen earnings surprise yüzdesini döndürür.
    Eşleşme yoksa None.
    """
    try:
        d = pd.Timestamp(signal_date).normalize()
    except Exception:
        return None

    df = get_recent_earnings(ticker, lookback_days=365)
    if df is None or df.empty:
        return None
    if d not in df.index:
        return None
    try:
        v = df.loc[d, "surprise_pct"]
        if isinstance(v, pd.Series):
            v = v.iloc[-1]
        return _normalize_surprise(v)
    except Exception:
        return None
