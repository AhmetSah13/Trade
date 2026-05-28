# -*- coding: utf-8 -*-
"""
Equity eğrisi ve işlem getiri geçmişi (risk throttle için hafif kalıcılık).
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

logger = logging.getLogger(__name__)

__all__ = [
    "PortfolioEquityState",
    "merge_portfolio_state_config",
    "save_portfolio_equity_state",
    "load_portfolio_equity_state",
]


def merge_portfolio_state_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "enabled": False,
        "state_path": "data/portfolio_equity_state.json",
        "max_points": 500,
    }
    if isinstance(user, Mapping):
        out.update(dict(user))
    return out


class PortfolioEquityState:
    """Equity noktaları ve işlem getirileri (son N throttle penceresi için)."""

    def __init__(self, max_points: int = 500) -> None:
        self.equity_curve: List[float] = []
        self.trade_returns: List[float] = []
        self.max_points = max(1, int(max_points))

    def add_equity_point(self, value: float) -> None:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        if math_is_bad(v):
            return
        self.equity_curve.append(v)
        self._trim_equity()

    def add_trade_return(self, ret: float) -> None:
        try:
            r = float(ret)
        except (TypeError, ValueError):
            return
        if math_is_bad(r):
            return
        self.trade_returns.append(r)
        self._trim_returns()

    def _trim_equity(self) -> None:
        if len(self.equity_curve) > self.max_points:
            self.equity_curve = self.equity_curve[-self.max_points :]

    def _trim_returns(self) -> None:
        if len(self.trade_returns) > self.max_points:
            self.trade_returns = self.trade_returns[-self.max_points :]

    def get_recent_returns(self, n: int) -> List[float]:
        if n <= 0 or not self.trade_returns:
            return []
        return list(self.trade_returns[-min(n, len(self.trade_returns)) :])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "equity_curve": list(self.equity_curve),
            "trade_returns": list(self.trade_returns),
            "max_points": self.max_points,
        }

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "PortfolioEquityState":
        mp = int((data or {}).get("max_points", 500)) if isinstance(data, Mapping) else 500
        st = cls(max_points=mp)
        if not isinstance(data, Mapping):
            return st
        ec = data.get("equity_curve")
        if isinstance(ec, list):
            out_ec: List[float] = []
            for x in ec:
                try:
                    fx = float(x)
                    if not math_is_bad(fx):
                        out_ec.append(fx)
                except (TypeError, ValueError):
                    continue
            st.equity_curve = out_ec[-st.max_points :]
        tr = data.get("trade_returns")
        if isinstance(tr, list):
            out_tr: List[float] = []
            for x in tr:
                try:
                    fx = float(x)
                    if not math_is_bad(fx):
                        out_tr.append(fx)
                except (TypeError, ValueError):
                    continue
            st.trade_returns = out_tr[-st.max_points :]
        return st


def math_is_bad(x: float) -> bool:
    return math.isnan(x) or math.isinf(x)


def save_portfolio_equity_state(state: PortfolioEquityState, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(state.to_dict(), f, ensure_ascii=False, indent=2)


def load_portfolio_equity_state(path: Path) -> PortfolioEquityState:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return PortfolioEquityState()
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return PortfolioEquityState()
        return PortfolioEquityState.from_dict(data)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as e:
        logger.warning("portfolio_equity_state yüklenemedi, boş state: %s", e)
        return PortfolioEquityState()
