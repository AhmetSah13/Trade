# -*- coding: utf-8 -*-
"""İşlem getiri listesi üzerinde özet metrikler ve equity eğrisi."""

from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np


def equity_curve(returns: Iterable[float]) -> List[float]:
    """Bileşik equity: başlangıç 1, her getiri sonrası çarpımsal güncelleme."""
    eq = [1.0]
    for r in returns:
        eq.append(eq[-1] * (1.0 + float(r)))
    return eq


def ortalama_kazanc_kayip(returns: List[float]) -> Tuple[float, float]:
    """Kazanan ve kaybeden işlemlerin ortalama getirisi (yoksa nan)."""
    arr = np.array(returns, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    kaz = arr[arr > 0]
    kay = arr[arr < 0]
    ow = float(np.mean(kaz)) if kaz.size > 0 else float("nan")
    ol = float(np.mean(kay)) if kay.size > 0 else float("nan")
    return ow, ol


def sharpe(returns: Iterable[float], rf: float = 0.0) -> float:
    """Basit günlük/işlem bazlı Sharpe yaklaşımı (yıllıklandırma yok)."""
    arr = np.array(list(returns), dtype=float)
    if arr.size == 0:
        return 0.0
    ex = arr - rf
    s = ex.std(ddof=0)
    if s < 1e-12:
        return 0.0
    return float(ex.mean() / s)


def max_drawdown_from_equity(equity: Iterable[float]) -> float:
    """Equity serisinden maksimum drawdown (0..1 pozitif oran)."""
    eq = list(equity)
    if not eq:
        return 0.0
    peak = eq[0]
    max_dd = 0.0
    for x in eq:
        peak = max(peak, x)
        if peak > 0:
            dd = (peak - x) / peak
            max_dd = max(max_dd, dd)
    return float(max_dd)


def max_drawdown_from_returns(returns: Iterable[float]) -> float:
    """Bileşik equity 1, (1+r1), ... üzerinden drawdown."""
    return max_drawdown_from_equity(equity_curve(returns))


def win_rate(returns: Iterable[float]) -> float:
    arr = np.array(list(returns), dtype=float)
    if arr.size == 0:
        return 0.0
    return float((arr > 0).mean())


def cumulative_return(returns: Iterable[float]) -> float:
    arr = np.array(list(returns), dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.prod(1.0 + arr) - 1.0)


def summarize_returns(returns: List[float]) -> dict:
    """Rapor için tek sözlük (equity eğrisi ve kazanç/kayıp ortalamaları dahil)."""
    ec = equity_curve(returns)
    ow, ol = ortalama_kazanc_kayip(returns)
    return {
        "islem_sayisi": len(returns),
        "kazanma_orani": win_rate(returns),
        "ortalama_getiri": float(np.mean(returns)) if returns else 0.0,
        "bilesik_getiri": cumulative_return(returns),
        "sharpe_orani": sharpe(returns),
        "max_drawdown": max_drawdown_from_equity(ec),
        "ortalama_kazanc": ow,
        "ortalama_kayip": ol,
        "equity_son": float(ec[-1]) if ec else 1.0,
    }
