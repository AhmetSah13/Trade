# -*- coding: utf-8 -*-
"""
Çoklu sembol işlem listesini birleştirir; basit portföy özetine dönüştürür.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd


def trades_to_dataframe(trades: List[Dict[str, Any]]) -> pd.DataFrame:
    """İşlem sözlük listesini DataFrame yapar."""
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame(trades)


def combine_ticker_trades(per_ticker: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """{sembol: işlemler} sözlüğünü tek düz liste yapar."""
    out: List[Dict[str, Any]] = []
    for _sym, lst in sorted(per_ticker.items()):
        out.extend(lst)
    return out
