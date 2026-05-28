# -*- coding: utf-8 -*-
"""
Portfolio Guardrails (Phase 3.6).

Risk onayı almış aday işlemleri portföy kısıtlarına göre ALLOW/BLOCK eder.
Politika katmanı; execution_simulator'dan önce çalışır.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .position_sizer import (
    DEFAULT_FIXED_NOTIONAL,
    DEFAULT_SIZING_MODE,
    compute_position_size,
)

logger = logging.getLogger(__name__)

# Karar / sebep sabitleri
DECISION_ALLOW = "ALLOW"
DECISION_BLOCK = "BLOCK"
REASON_OK = "OK"
REASON_MAX_POSITIONS_REACHED = "MAX_POSITIONS_REACHED"
REASON_MAX_UTILIZATION_EXCEEDED = "MAX_UTILIZATION_EXCEEDED"
REASON_MAX_SINGLE_POSITION_WEIGHT_EXCEEDED = "MAX_SINGLE_POSITION_WEIGHT_EXCEEDED"
REASON_MAX_GROSS_EXPOSURE_EXCEEDED = "MAX_GROSS_EXPOSURE_EXCEEDED"
REASON_MINIMUM_CASH_BREACH = "MINIMUM_CASH_BREACH"

# Varsayılan eşikler
DEFAULT_MAX_UTILIZATION_RATIO = 1.0
DEFAULT_MAX_SINGLE_POSITION_WEIGHT = 0.25
DEFAULT_MAX_GROSS_EXPOSURE_RATIO = 1.0
DEFAULT_MINIMUM_CASH_RATIO = 0.0

# Kural öncelik sırası (ilk tetiklenen döner)
GUARDRAIL_PRIORITY = [
    REASON_MAX_POSITIONS_REACHED,
    REASON_MAX_UTILIZATION_EXCEEDED,
    REASON_MAX_SINGLE_POSITION_WEIGHT_EXCEEDED,
    REASON_MAX_GROSS_EXPOSURE_EXCEEDED,
    REASON_MINIMUM_CASH_BREACH,
]


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # pylint: disable=broad-except
        return pd.DataFrame()


def load_guardrail_inputs(
    state_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[Dict[str, Any]], pd.DataFrame, pd.DataFrame, bool]:
    """
    Guardrail girişlerini yükler.
    Döndürür: (open_positions_df, risk_checks_df, portfolio_state_row, position_snapshot_df, signals_df, used_portfolio_candidates).
    portfolio_state_row: portfolio_state.csv tek satır dict veya None.
    used_portfolio_candidates: True ise sig_df portfolio_candidate_signals.csv'den gelir (risk zaten uygulanmış).
    """
    state_dir = Path(state_dir)
    open_df = _safe_read_csv(state_dir / "open_positions.csv")
    risk_df = _safe_read_csv(state_dir / "latest_risk_checks.csv")
    candidate_path = state_dir / "portfolio_candidate_signals.csv"
    if candidate_path.exists() and candidate_path.stat().st_size > 0:
        sig_df = _safe_read_csv(candidate_path)
        used_portfolio_candidates = True
    else:
        sig_df = _safe_read_csv(state_dir / "latest_signals.csv")
        used_portfolio_candidates = False
    state_df = _safe_read_csv(state_dir / "portfolio_state.csv")
    snap_df = _safe_read_csv(state_dir / "position_pnl_snapshot.csv")

    portfolio_state_row: Optional[Dict[str, Any]] = None
    if not state_df.empty and len(state_df) >= 1:
        portfolio_state_row = state_df.iloc[0].to_dict()

    return open_df, risk_df, portfolio_state_row, snap_df, sig_df, used_portfolio_candidates


def _float_or(val: Any, default: float) -> float:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def build_portfolio_state_from_open_positions(
    open_positions_df: pd.DataFrame,
    initial_capital: float,
    max_positions: int,
    sizing_mode: str = DEFAULT_SIZING_MODE,
    fixed_notional: Optional[float] = None,
) -> Dict[str, Any]:
    """
    portfolio_state.csv yoksa açık pozisyonlardan minimal state üretir.
    equity = initial_capital (basit proxy; gerçek equity portfolio_engine'den gelir).
    """
    n_open = len(open_positions_df) if not open_positions_df.empty else 0
    if n_open == 0:
        return {
            "open_positions_count": 0,
            "total_equity": initial_capital,
            "cash_balance": initial_capital,
            "gross_exposure": 0.0,
            "utilization_ratio": 0.0,
            "largest_position_value": 0.0,
            "largest_position_weight": 0.0,
        }
    invested = 0.0
    for _, r in open_positions_df.iterrows():
        entry_price = _float_or(r.get("entry_price"), 0.0)
        if entry_price <= 0:
            continue
        pos_weight = r.get("position_weight")
        try:
            pos_weight = float(pos_weight) if pos_weight is not None else None
        except (TypeError, ValueError):
            pos_weight = None
        out = compute_position_size(
            entry_price=entry_price,
            current_equity=initial_capital,
            sizing_mode=sizing_mode,
            max_positions=max_positions,
            current_open_positions=n_open,
            position_weight=pos_weight,
            fixed_notional=fixed_notional,
        )
        invested += out["allocation"]
    equity = initial_capital
    cash = initial_capital - invested
    util = n_open / max_positions if max_positions > 0 else 0.0
    largest_val = invested / n_open if n_open else 0.0
    largest_w = (invested / n_open) / equity if equity > 0 and n_open else 0.0
    return {
        "open_positions_count": n_open,
        "total_equity": equity,
        "cash_balance": cash,
        "gross_exposure": invested,
        "utilization_ratio": util,
        "largest_position_value": largest_val,
        "largest_position_weight": largest_w,
    }


def estimate_candidate_allocation(
    entry_price: float,
    current_equity: float,
    sizing_mode: str,
    max_positions: int,
    current_open_positions: int,
    position_weight: Optional[float] = None,
    fixed_notional: Optional[float] = None,
) -> float:
    """Aday pozisyon için allocation (dolar) tahmini; position_sizer ile uyumlu."""
    if entry_price <= 0:
        return 0.0
    out = compute_position_size(
        entry_price=entry_price,
        current_equity=current_equity,
        sizing_mode=sizing_mode,
        max_positions=max_positions,
        current_open_positions=current_open_positions,
        position_weight=position_weight,
        fixed_notional=fixed_notional,
    )
    return out["allocation"]


def evaluate_candidate_trade_guardrails(
    candidate_ticker: str,
    candidate_signal_date: Any,
    candidate_position_weight: Optional[float],
    candidate_entry_price_estimate: float,
    portfolio_state: Dict[str, Any],
    open_positions_count: int,
    sizing_mode: str,
    max_positions: int,
    fixed_notional: Optional[float],
    max_utilization_ratio: float,
    max_single_position_weight: float,
    max_gross_exposure_ratio: float,
    minimum_cash_ratio: Optional[float] = None,
) -> Tuple[str, str, float, float, float, float]:
    """
    Tek aday için guardrail değerlendirmesi.
    Öncelik sırası: MAX_POSITIONS -> MAX_UTILIZATION -> MAX_SINGLE_POSITION_WEIGHT -> MAX_GROSS_EXPOSURE -> MINIMUM_CASH.
    Döndürür: (decision, reason, projected_allocation, projected_position_weight, projected_gross_exposure_ratio, projected_utilization_ratio).
    """
    equity = _float_or(portfolio_state.get("total_equity"), 0.0)
    cash = _float_or(portfolio_state.get("cash_balance"), 0.0)
    gross_exposure = _float_or(portfolio_state.get("gross_exposure"), 0.0)
    current_util = _float_or(portfolio_state.get("utilization_ratio"), 0.0)
    current_largest_weight = _float_or(portfolio_state.get("largest_position_weight"), 0.0)

    entry_price = candidate_entry_price_estimate if candidate_entry_price_estimate > 0 else 1.0
    projected_allocation = estimate_candidate_allocation(
        entry_price=entry_price,
        current_equity=equity,
        sizing_mode=sizing_mode,
        max_positions=max_positions,
        current_open_positions=open_positions_count,
        position_weight=candidate_position_weight,
        fixed_notional=fixed_notional,
    )
    projected_positions = open_positions_count + 1
    projected_util = projected_positions / max_positions if max_positions > 0 else 0.0
    projected_gross = gross_exposure + projected_allocation
    projected_gross_ratio = projected_gross / equity if equity > 0 else 0.0
    projected_position_weight = projected_allocation / equity if equity > 0 else 0.0
    projected_cash = cash - projected_allocation
    projected_cash_ratio = projected_cash / equity if equity > 0 else 0.0

    min_cash = minimum_cash_ratio if minimum_cash_ratio is not None else DEFAULT_MINIMUM_CASH_RATIO

    # 1) Max positions
    if open_positions_count >= max_positions:
        return (
            DECISION_BLOCK,
            REASON_MAX_POSITIONS_REACHED,
            projected_allocation,
            projected_position_weight,
            projected_gross_ratio,
            projected_util,
        )
    # 2) Max utilization (mevcut utilization zaten dolu mu - yeni eklenince aşar mı kontrol ediyoruz; spec: block if current >= max)
    if current_util >= max_utilization_ratio:
        return (
            DECISION_BLOCK,
            REASON_MAX_UTILIZATION_EXCEEDED,
            projected_allocation,
            projected_position_weight,
            projected_gross_ratio,
            projected_util,
        )
    # 3) Post-trade utilization
    if projected_util > max_utilization_ratio:
        return (
            DECISION_BLOCK,
            REASON_MAX_UTILIZATION_EXCEEDED,
            projected_allocation,
            projected_position_weight,
            projected_gross_ratio,
            projected_util,
        )
    # 4) Max single position weight (post-trade en büyük pozisyon ağırlığı)
    post_trade_largest_weight = max(current_largest_weight, projected_position_weight)
    if post_trade_largest_weight > max_single_position_weight:
        return (
            DECISION_BLOCK,
            REASON_MAX_SINGLE_POSITION_WEIGHT_EXCEEDED,
            projected_allocation,
            projected_position_weight,
            projected_gross_ratio,
            projected_util,
        )
    # 5) Max gross exposure ratio
    if projected_gross_ratio > max_gross_exposure_ratio:
        return (
            DECISION_BLOCK,
            REASON_MAX_GROSS_EXPOSURE_EXCEEDED,
            projected_allocation,
            projected_position_weight,
            projected_gross_ratio,
            projected_util,
        )
    # 6) Minimum cash
    if min_cash > 0 and projected_cash_ratio < min_cash:
        return (
            DECISION_BLOCK,
            REASON_MINIMUM_CASH_BREACH,
            projected_allocation,
            projected_position_weight,
            projected_gross_ratio,
            projected_util,
        )

    return (
        DECISION_ALLOW,
        REASON_OK,
        projected_allocation,
        projected_position_weight,
        projected_gross_ratio,
        projected_util,
    )


def evaluate_guardrails_for_candidates(
    candidates_df: pd.DataFrame,
    portfolio_state: Dict[str, Any],
    open_positions_df: pd.DataFrame,
    sizing_mode: str = DEFAULT_SIZING_MODE,
    max_positions: int = 5,
    fixed_notional: Optional[float] = None,
    max_utilization_ratio: float = DEFAULT_MAX_UTILIZATION_RATIO,
    max_single_position_weight: float = DEFAULT_MAX_SINGLE_POSITION_WEIGHT,
    max_gross_exposure_ratio: float = DEFAULT_MAX_GROSS_EXPOSURE_RATIO,
    minimum_cash_ratio: Optional[float] = None,
) -> pd.DataFrame:
    """
    Risk ile onaylanmış adaylar için guardrail sonuçları DataFrame döndürür.
    candidates_df: ticker, signal_date, position_weight_assumed (opsiyonel) kolonları içermeli.
    """
    n_open = len(open_positions_df) if not open_positions_df.empty else 0
    rows: List[Dict[str, Any]] = []
    for _, r in candidates_df.iterrows():
        ticker = str(r.get("ticker", ""))
        signal_date = r.get("signal_date")
        pos_weight = r.get("position_weight_assumed")
        if pos_weight is not None:
            try:
                pos_weight = float(pos_weight)
            except (TypeError, ValueError):
                pos_weight = None
        entry_estimate = _float_or(r.get("entry_price_estimate"), 1.0)
        if entry_estimate <= 0:
            entry_estimate = 1.0

        decision, reason, proj_alloc, proj_weight, proj_gross_ratio, proj_util = evaluate_candidate_trade_guardrails(
            candidate_ticker=ticker,
            candidate_signal_date=signal_date,
            candidate_position_weight=pos_weight,
            candidate_entry_price_estimate=entry_estimate,
            portfolio_state=portfolio_state,
            open_positions_count=n_open,
            sizing_mode=sizing_mode,
            max_positions=max_positions,
            fixed_notional=fixed_notional,
            max_utilization_ratio=max_utilization_ratio,
            max_single_position_weight=max_single_position_weight,
            max_gross_exposure_ratio=max_gross_exposure_ratio,
            minimum_cash_ratio=minimum_cash_ratio,
        )
        projected_cash_ratio = (
            (portfolio_state.get("cash_balance") - proj_alloc) / portfolio_state["total_equity"]
            if portfolio_state.get("total_equity") and float(portfolio_state["total_equity"]) > 0
            else 0.0
        )
        try:
            projected_cash_ratio = float(projected_cash_ratio)
        except (TypeError, ValueError):
            projected_cash_ratio = 0.0

        rows.append({
            "ticker": ticker,
            "signal_date": signal_date,
            "guardrail_decision": decision,
            "guardrail_reason": reason,
            "projected_allocation": proj_alloc,
            "projected_position_weight": proj_weight,
            "projected_gross_exposure_ratio": proj_gross_ratio,
            "projected_utilization_ratio": proj_util,
            "projected_cash_ratio": projected_cash_ratio,
        })
    return pd.DataFrame(rows)


def run_portfolio_guardrails(
    state_dir: Path,
    initial_capital: float = 100_000.0,
    max_positions: int = 5,
    sizing_mode: str = DEFAULT_SIZING_MODE,
    fixed_notional: Optional[float] = None,
    max_utilization_ratio: float = DEFAULT_MAX_UTILIZATION_RATIO,
    max_single_position_weight: float = DEFAULT_MAX_SINGLE_POSITION_WEIGHT,
    max_gross_exposure_ratio: float = DEFAULT_MAX_GROSS_EXPOSURE_RATIO,
    minimum_cash_ratio: Optional[float] = None,
) -> pd.DataFrame:
    """
    risk_engine çıktısı ve portföy state ile guardrail kontrollerini çalıştırır;
    portfolio_guardrail_checks.csv yazar (OVERWRITE).
    Sadece risk APPROVE ve açık pozisyonda olmayan adaylar değerlendirilir.
    Döndürür: guardrail sonuçları DataFrame.
    """
    state_dir = Path(state_dir)
    open_df, risk_df, state_row, snap_df, sig_df, used_portfolio_candidates = load_guardrail_inputs(state_dir)

    if (risk_df.empty or "decision" not in risk_df.columns) and not used_portfolio_candidates:
        out_df = pd.DataFrame(columns=[
            "ticker", "signal_date", "guardrail_decision", "guardrail_reason",
            "projected_allocation", "projected_position_weight",
            "projected_gross_exposure_ratio", "projected_utilization_ratio", "projected_cash_ratio",
        ])
        state_dir.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(state_dir / "portfolio_guardrail_checks.csv", index=False)
        logger.info("Guardrails: risk çıktısı yok, boş guardrail checks yazıldı.")
        return out_df

    open_tickers = set()
    if not open_df.empty and "ticker" in open_df.columns:
        open_tickers = set(open_df["ticker"].astype(str).tolist())

    if used_portfolio_candidates:
        # Adaylar portfolio_construction çıktısı; açık pozisyonda olanları çıkar
        candidates_list: List[Dict[str, Any]] = []
        for _, r in sig_df.iterrows():
            ticker = str(r.get("ticker", ""))
            if ticker in open_tickers:
                continue
            candidates_list.append({
                "ticker": ticker,
                "signal_date": r.get("signal_date"),
                "position_weight_assumed": r.get("position_weight_assumed") if "position_weight_assumed" in r else None,
            })
        candidates_df = pd.DataFrame(candidates_list)
    else:
        approved = risk_df[risk_df["decision"].astype(str).str.strip().str.upper() == "APPROVE"]
        if approved.empty:
            out_df = pd.DataFrame(columns=[
                "ticker", "signal_date", "guardrail_decision", "guardrail_reason",
                "projected_allocation", "projected_position_weight",
                "projected_gross_exposure_ratio", "projected_utilization_ratio", "projected_cash_ratio",
            ])
            state_dir.mkdir(parents=True, exist_ok=True)
            out_df.to_csv(state_dir / "portfolio_guardrail_checks.csv", index=False)
            return out_df
        candidates_list = []
        for _, r in approved.iterrows():
            ticker = str(r.get("ticker", ""))
            if ticker in open_tickers:
                continue
            sig_match = sig_df[sig_df["ticker"].astype(str) == ticker] if not sig_df.empty else pd.DataFrame()
            signal_date = None
            if not sig_match.empty and "signal_date" in sig_match.columns:
                signal_date = sig_match.iloc[0].get("signal_date")
            candidates_list.append({
                "ticker": ticker,
                "signal_date": signal_date,
                "position_weight_assumed": r.get("position_weight_assumed"),
            })
        candidates_df = pd.DataFrame(candidates_list)

    if candidates_df.empty:
        out_df = pd.DataFrame(columns=[
            "ticker", "signal_date", "guardrail_decision", "guardrail_reason",
            "projected_allocation", "projected_position_weight",
            "projected_gross_exposure_ratio", "projected_utilization_ratio", "projected_cash_ratio",
        ])
        state_dir.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(state_dir / "portfolio_guardrail_checks.csv", index=False)
        return out_df

    if state_row is None:
        state_row = build_portfolio_state_from_open_positions(
            open_df, initial_capital, max_positions, sizing_mode, fixed_notional
        )

    out_df = evaluate_guardrails_for_candidates(
        candidates_df,
        state_row,
        open_df,
        sizing_mode=sizing_mode,
        max_positions=max_positions,
        fixed_notional=fixed_notional,
        max_utilization_ratio=max_utilization_ratio,
        max_single_position_weight=max_single_position_weight,
        max_gross_exposure_ratio=max_gross_exposure_ratio,
        minimum_cash_ratio=minimum_cash_ratio,
    )
    state_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(state_dir / "portfolio_guardrail_checks.csv", index=False)
    allowed = int((out_df["guardrail_decision"] == DECISION_ALLOW).sum())
    blocked = int((out_df["guardrail_decision"] == DECISION_BLOCK).sum())
    logger.info("Guardrails: %d aday değerlendirildi, ALLOW=%d, BLOCK=%d", len(out_df), allowed, blocked)
    return out_df
