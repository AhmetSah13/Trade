# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class ShadowTracker:
    def __init__(self):
        self.trades: List[Dict[str, Any]] = []

    def log_trade(
        self,
        ticker,
        entry_date,
        expected_return=None,
        strategy_type=None,
        confidence_level=None,
    ):
        kayit: Dict[str, Any] = {
            "ticker": ticker,
            "entry_date": str(entry_date),
            "expected_return": expected_return,
            "realized_return": None,
            "status": "open",
        }
        if strategy_type is not None:
            kayit["strategy_type"] = strategy_type
        if confidence_level is not None:
            kayit["confidence_level"] = confidence_level
        self.trades.append(kayit)

    def close_trade(self, ticker, exit_date, realized_return):
        for t in self.trades:
            if t["ticker"] == ticker and t["status"] == "open":
                t["status"] = "closed"
                t["exit_date"] = str(exit_date)
                t["realized_return"] = realized_return
                break

    @staticmethod
    def compute_metrics_from_trades(trades):
        closed = [t for t in trades if t.get("status") == "closed" and t.get("realized_return") is not None]
        open_trades = [t for t in trades if t.get("status") == "open"]
        if not closed:
            return {
                "total_trades": len(trades),
                "win_rate": 0.0,
                "avg_return": 0.0,
                "avg_realized": 0.0,
                "avg_expected": None,
                "alpha_spread": None,
                "open_trades": len(open_trades),
                "closed_trades": 0,
            }
        realized = [float(t["realized_return"]) for t in closed]
        expected = [float(t["expected_return"]) for t in closed if t.get("expected_return") is not None]
        wins = sum(1 for r in realized if r > 0)
        avg_realized = float(sum(realized)) / float(len(realized))
        avg_expected = (float(sum(expected)) / float(len(expected))) if expected else None
        spread = (avg_realized - avg_expected) if avg_expected is not None else None
        return {
            "total_trades": len(trades),
            "win_rate": float(wins) / float(len(realized)),
            "avg_return": avg_realized,
            "avg_realized": avg_realized,
            "avg_expected": avg_expected,
            "alpha_spread": spread,
            "open_trades": len(open_trades),
            "closed_trades": len(closed),
        }

    def compute_metrics(self):
        closed = [t for t in self.trades if t.get("status") == "closed" and t.get("realized_return") is not None]
        if not closed:
            return {}
        realized = [float(t["realized_return"]) for t in closed]
        expected = [float(t["expected_return"]) for t in closed if t.get("expected_return") is not None]
        avg_realized = float(sum(realized)) / float(len(realized))
        avg_expected = (float(sum(expected)) / float(len(expected))) if expected else None
        spread = (avg_realized - avg_expected) if avg_expected is not None else None
        return {
            "count": len(closed),
            "win_rate": float(sum(1 for r in realized if r > 0)) / float(len(realized)),
            "avg_realized": avg_realized,
            "avg_expected": avg_expected,
            "alpha_spread": spread,
        }

    @staticmethod
    def _breakdown_grup_anahtari(trade: Dict[str, Any]) -> str:
        """PEAD / price_action: strategy_type + confidence -> pead_* / price_*."""
        st = str(trade.get("strategy_type") or "unknown")
        cl = trade.get("confidence_level")
        if st == "pead" and cl is not None and str(cl).strip() != "":
            return f"pead_{str(cl).strip()}"
        if st == "price_action" and cl is not None and str(cl).strip() != "":
            return f"price_{str(cl).strip()}"
        return st

    def compute_strategy_breakdown(self):
        """
        Strateji bazında kapalı işlemler için metrikler (PEAD: güven katmanına göre ayrılır).
        """
        result: Dict[str, Dict[str, List[float]]] = {}
        for t in self.trades:
            if t.get("status") != "closed":
                continue
            if t.get("realized_return") is None:
                continue
            grup = self._breakdown_grup_anahtari(t)
            if grup not in result:
                result[grup] = {"returns": [], "expected": []}
            result[grup]["returns"].append(float(t["realized_return"]))
            if t.get("expected_return") is not None:
                result[grup]["expected"].append(float(t["expected_return"]))

        output: Dict[str, Dict[str, Any]] = {}
        for st, data in result.items():
            returns = data["returns"]
            expected = data["expected"]
            if not returns:
                continue
            avg_realized = float(sum(returns)) / float(len(returns))
            avg_expected = (float(sum(expected)) / float(len(expected))) if expected else None
            spread = (avg_realized - avg_expected) if avg_expected is not None else None
            win_rate = float(sum(1 for r in returns if r > 0)) / float(len(returns))
            output[st] = {
                "count": len(returns),
                "win_rate": win_rate,
                "avg_realized": avg_realized,
                "avg_expected": avg_expected,
                "alpha_spread": spread,
            }
        return output

    @classmethod
    def from_json(cls, path: Path) -> "ShadowTracker":
        inst = cls()
        if path.exists() and path.stat().st_size > 0:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                trades = payload.get("trades", [])
                if isinstance(trades, list):
                    inst.trades = trades
            except Exception:
                inst.trades = []
        return inst

    def to_report(self) -> Dict[str, Any]:
        metrics = self.compute_metrics_from_trades(self.trades)
        expected_vs_realized = self.compute_metrics()
        strategy_breakdown = self.compute_strategy_breakdown()
        return {
            **metrics,
            **expected_vs_realized,
            "strategy_breakdown": strategy_breakdown,
            "trades": self.trades,
        }

    def save_report(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_report()
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
