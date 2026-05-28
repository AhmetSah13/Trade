from __future__ import annotations

"""
Paper Equity Backfill (trade_history.csv → daily_equity_curve.csv)

Amaç:
- outputs/paper_trading/state/trade_history.csv içindeki kapanmış işlemlerden
  geriye dönük basit ama kullanılabilir bir equity curve üretmek.
- pandas gerektirmez; yalnızca stdlib csv/datetime kullanır.

Çıktı:
- outputs/paper_trading/state/daily_equity_curve.csv
  (mevcut dosya ÜZERİNE YAZILIR; önceki tek satırlık snapshot yerine backfilled seri gelir)
"""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, date
from pathlib import Path
from typing import Dict, List, Tuple


DEFAULT_STATE_DIR = Path("outputs/paper_trading/state")
DEFAULT_EQUITY_PATH = DEFAULT_STATE_DIR / "daily_equity_curve.csv"
DEFAULT_TRADE_HISTORY = DEFAULT_STATE_DIR / "trade_history.csv"


@dataclass
class BackfillConfig:
    initial_capital: float = 100_000.0
    fixed_notional_per_trade: float = 10_000.0


def _safe_float(x: object) -> float | None:
    try:
        s = str(x).strip()
        if not s:
            return None
        v = float(s)
        if v != v:  # NaN kontrolü
            return None
        return v
    except Exception:
        return None


def _read_trade_history(path: Path) -> List[Dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f)
            return [dict(r) for r in rd]
    except Exception:
        return []


def _group_pnl_by_exit_date(
    rows: List[Dict[str, str]],
    cfg: BackfillConfig,
) -> Dict[date, float]:
    """
    Her exit_date için toplam realized PnL (fixed_notional * realized_return) toplar.
    """
    by_date: Dict[date, float] = {}
    for r in rows:
        d_raw = (r.get("exit_date") or "").strip()
        if not d_raw:
            continue
        try:
            d = datetime.strptime(d_raw[:10], "%Y-%m-%d").date()
        except Exception:
            continue
        ret = _safe_float(r.get("realized_return") or r.get("return_pct"))
        if ret is None:
            continue
        pnl = cfg.fixed_notional_per_trade * ret
        by_date[d] = by_date.get(d, 0.0) + pnl
    return by_date


def backfill_daily_equity_curve(
    state_dir: Path = DEFAULT_STATE_DIR,
    cfg: BackfillConfig | None = None,
    out_path: Path | None = None,
) -> Tuple[int, Path]:
    """
    trade_history.csv'den tarih bazlı realized PnL serisi üretip
    daily_equity_curve.csv dosyasını baştan yazar.
    Döndürür: (satır_sayısı, out_path)
    """
    cfg = cfg or BackfillConfig()
    state_dir = Path(state_dir)
    trade_path = state_dir / "trade_history.csv"
    out_path = out_path or (state_dir / "daily_equity_curve.csv")

    rows = _read_trade_history(trade_path)
    if not rows:
        # trade_history yoksa boş ama şemalı bir dosya yazalım
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "date",
                    "equity",
                    "cash",
                    "invested",
                    "open_market_value",
                    "realized_pnl_cumul",
                    "unrealized_pnl",
                    "positions_count",
                    "notes",
                    "gross_exposure",
                    "invested_ratio",
                    "cash_ratio",
                    "utilization_ratio",
                    "largest_position_value",
                    "largest_position_weight",
                    "average_position_value",
                ]
            )
        return 0, out_path

    by_date = _group_pnl_by_exit_date(rows, cfg)
    if not by_date:
        # Hiç geçerli exit yoksa yine yalnızca header yaz
        return backfill_daily_equity_curve(state_dir=state_dir, cfg=cfg, out_path=out_path)

    # Tarihe göre sıralı cumulative PnL ve equity
    dates_sorted = sorted(by_date.keys())
    equity = cfg.initial_capital
    realized_cumul = 0.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "date",
                "equity",
                "cash",
                "invested",
                "open_market_value",
                "realized_pnl_cumul",
                "unrealized_pnl",
                "positions_count",
                "notes",
                "gross_exposure",
                "invested_ratio",
                "cash_ratio",
                "utilization_ratio",
                "largest_position_value",
                "largest_position_weight",
                "average_position_value",
            ]
        )
        for d in dates_sorted:
            pnl_today = by_date[d]
            realized_cumul += pnl_today
            equity = cfg.initial_capital + realized_cumul
            # Backfilled olduğu belli olsun
            w.writerow(
                [
                    d.isoformat(),
                    f"{equity:.6f}",
                    f"{equity:.6f}",  # cash = equity varsayımı
                    "0.0",
                    "0.0",
                    f"{realized_cumul:.6f}",
                    "0.0",
                    "0",
                    "backfilled_from_trade_history_v1",
                    "0.0",
                    "0.0",
                    "0.0",
                    "0.0",
                    "0.0",
                    "0.0",
                    "0.0",
                ]
            )
    return len(dates_sorted), out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="trade_history.csv'den daily_equity_curve.csv backfill eder.")
    p.add_argument("--state-dir", type=str, default=str(DEFAULT_STATE_DIR))
    p.add_argument("--initial-capital", type=float, default=100_000.0)
    p.add_argument("--fixed-notional", type=float, default=10_000.0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = BackfillConfig(initial_capital=args.initial_capital, fixed_notional_per_trade=args.fixed_notional)
    n, path = backfill_daily_equity_curve(state_dir=Path(args.state_dir), cfg=cfg)
    print(f"Backfill tamamlandı: {n} satır -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

