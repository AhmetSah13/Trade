# -*- coding: utf-8 -*-
"""
Execution Simulator.

Risk engine tarafından onaylanan sinyaller için kağıt emir ve dolum simülasyonu yapar.
Gerçek broker entegrasyonu yok; onaylanan sinyaller → simüle emirler → simüle dolum kayıtları.

Phase 6: Commission, slippage, liquidity (participation cap), execution log şeması genişletmesi.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .data_pipeline.market_data_store import (
    load_universe_from_store,
    period_to_date_range,
    _dataframe_to_datetime_index,
)
from .position_sizer import compute_position_size, compute_shares_from_allocation
from .utils import setup_logging
from .execution_policy import get_order_type

logger = logging.getLogger(__name__)

ORDER_TYPE = get_order_type()
EXECUTION_MODEL_VERSION = "v1"

# Execution realism defaults (Phase 6)
DEFAULT_COMMISSION_FIXED = 0.0
DEFAULT_COMMISSION_BPS = 0.0
DEFAULT_SLIPPAGE_BPS = 0.0
DEFAULT_MAX_PARTICIPATION_RATE = 0.1
DEFAULT_LIQUIDITY_POLICY = "fail"
LIQUIDITY_POLICY_FAIL = "fail"
LIQUIDITY_POLICY_PARTIAL = "partial"

STATUS_FILLED = "FILLED"
STATUS_FAILED_DATA = "FAILED_DATA"
STATUS_FAILED_LIQUIDITY = "FAILED_LIQUIDITY"
STATUS_PARTIAL_FILL = "PARTIAL_FILL"
STATUS_PENDING_NEXT_BAR = "PENDING_NEXT_BAR"
STATUS_SKIPPED = "SKIPPED"


def _safe_read_csv(path: Path) -> pd.DataFrame:
    """CSV dosyası yoksa veya boşsa boş DataFrame döndürür."""
    if not path.exists():
        return pd.DataFrame()
    if path.stat().st_size == 0:
        logger.debug("Boş CSV: %s", path)
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        logger.debug("CSV içeriği boş: %s", path)
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Phase 6: Execution realism helpers (saf, test edilebilir)
# ---------------------------------------------------------------------------


def compute_commission_cost(
    notional: float,
    commission_fixed: float = 0.0,
    commission_bps: float = 0.0,
) -> float:
    """
    Komisyon maliyeti: sabit + notional üzerinden bps.
    notional = shares * raw_fill_price (veya effective_fill_price).
    Dolum yoksa 0 döndürülür (çağıran tarafında kontrol).
    """
    if notional <= 0:
        return 0.0
    fixed = float(commission_fixed) if commission_fixed is not None else 0.0
    bps = float(commission_bps) if commission_bps is not None else 0.0
    return fixed + (bps / 10_000.0) * notional


def compute_slippage_adjusted_price(
    raw_fill_price: float,
    slippage_bps: float,
    side: str = "buy",
) -> float:
    """
    Slippage uygulanmış fiyat. Long alımda: effective = raw * (1 + slippage_bps/10000).
    side="sell" ileride kısa için: effective = raw * (1 - slippage_bps/10000).
    """
    if raw_fill_price is None or raw_fill_price <= 0:
        return raw_fill_price
    raw = float(raw_fill_price)
    bps = float(slippage_bps) if slippage_bps is not None else 0.0
    if side == "sell":
        return raw * (1.0 - bps / 10_000.0)
    return raw * (1.0 + bps / 10_000.0)


def evaluate_liquidity(
    requested_shares: float,
    daily_volume: Optional[float],
    max_participation_rate: float,
    policy: str = LIQUIDITY_POLICY_FAIL,
) -> Tuple[str, float, str]:
    """
    Likidite kısıtı değerlendirmesi.
    Döndürür: (status, allowed_shares, note).
    status: "ok" | "FAILED_LIQUIDITY" | "PARTIAL_FILL"
    allowed_shares: izin verilen hisse sayısı (partial için floor(volume * rate)).
    """
    if daily_volume is None or daily_volume <= 0:
        return "ok", requested_shares, "volume_unavailable"
    max_allowed = daily_volume * max_participation_rate
    if requested_shares <= max_allowed:
        return "ok", requested_shares, ""
    if policy == LIQUIDITY_POLICY_PARTIAL:
        import math
        allowed = math.floor(max_allowed)
        if allowed <= 0:
            return STATUS_FAILED_LIQUIDITY, 0.0, "max_participation_cap_zero"
        return STATUS_PARTIAL_FILL, allowed, "partial_cap"
    return STATUS_FAILED_LIQUIDITY, 0.0, "exceeds_participation_cap"


def load_execution_inputs(
    state_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Paper trading state dosyalarından risk checks, sinyaller, açık pozisyonlar ve guardrail checks yükler.
    Döndürür: (risk_checks_df, signals_df, open_positions_df, guardrail_checks_df).
    guardrail_checks_df yoksa boş DataFrame; execution yine de risk APPROVE ile çalışır (geriye uyumluluk).
    """
    risk_path = state_dir / "latest_risk_checks.csv"
    sig_path = state_dir / "latest_signals.csv"
    open_path = state_dir / "open_positions.csv"
    guard_path = state_dir / "portfolio_guardrail_checks.csv"

    risk_df = _safe_read_csv(risk_path)
    sig_df = _safe_read_csv(sig_path)
    open_df = _safe_read_csv(open_path)
    guard_df = _safe_read_csv(guard_path)

    return risk_df, sig_df, open_df, guard_df


def get_approved_signals(
    risk_df: pd.DataFrame,
    open_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    guardrail_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    decision == APPROVE olan sinyalleri döndürür; açık pozisyonda olan ticker'ları atlar.
    guardrail_df verilmiş ve guardrail_decision kolonu varsa sadece ALLOW olanlar alınır (Phase 3.6).
    risk_checks ile latest_signals'ı ticker üzerinden birleştirir; eşleşmeyenlere FAILED_DATA notu düşer.
    """
    if risk_df.empty or "decision" not in risk_df.columns:
        return pd.DataFrame()

    approved = risk_df[risk_df["decision"].astype(str).str.strip().str.upper() == "APPROVE"].copy()
    if approved.empty:
        return pd.DataFrame()

    if guardrail_df is not None and not guardrail_df.empty and "guardrail_decision" in guardrail_df.columns:
        allow_tickers = set(
            guardrail_df[guardrail_df["guardrail_decision"].astype(str).str.strip().str.upper() == "ALLOW"]["ticker"].astype(str).tolist()
        )
        if allow_tickers:
            approved = approved[approved["ticker"].astype(str).isin(allow_tickers)].copy()
        else:
            approved = approved.iloc[0:0].copy()

    open_tickers = set()
    if not open_df.empty and "ticker" in open_df.columns:
        open_tickers = set(open_df["ticker"].astype(str).tolist())

    # Sinyal meta: signal_date, ranking_score, breakout_strength, volume_ratio, trend_strength, suggested_priority_rank
    rows: List[Dict[str, Any]] = []
    for _, r in approved.iterrows():
        ticker = str(r.get("ticker", ""))
        if ticker in open_tickers:
            logger.info("Onaylı sinyal zaten açık pozisyonda, atlanıyor: %s", ticker)
            continue

        # latest_signals ile eşleştir (ticker + mümkünse signal_date)
        sig_match = sig_df[sig_df["ticker"].astype(str) == ticker] if not sig_df.empty else pd.DataFrame()
        strategy_name = r.get("strategy_name", "default")
        if sig_match.empty:
            rows.append(
                {
                    "ticker": ticker,
                    "signal_date": None,
                    "ranking_score": r.get("ranking_score"),
                    "position_weight_assumed": r.get("position_weight_assumed"),
                    "breakout_strength": None,
                    "volume_ratio": None,
                    "trend_strength": None,
                    "suggested_priority_rank": None,
                    "match_notes": "FAILED_DATA: sinyal meta bulunamadı",
                    "strategy_name": strategy_name,
                }
            )
            continue

        # İlk eşleşen sinyal satırını kullan (aynı gün tek sinyal varsayımı)
        s = sig_match.iloc[0]
        raw_date = s.get("signal_date")
        try:
            signal_date = pd.to_datetime(raw_date) if raw_date is not None and pd.notna(raw_date) else None
        except Exception:  # pylint: disable=broad-except
            signal_date = None

        rows.append(
            {
                "ticker": ticker,
                "signal_date": signal_date,
                "ranking_score": r.get("ranking_score"),
                "position_weight_assumed": r.get("position_weight_assumed"),
                "breakout_strength": s.get("breakout_strength"),
                "volume_ratio": s.get("volume_ratio"),
                "trend_strength": s.get("trend_strength"),
                "suggested_priority_rank": s.get("suggested_priority_rank"),
                "match_notes": None,
                "strategy_name": s.get("strategy_name", strategy_name),
            }
        )

    return pd.DataFrame(rows)


def resolve_next_execution_date(
    signal_date: Optional[pd.Timestamp],
    all_trading_dates: pd.DatetimeIndex,
) -> Optional[pd.Timestamp]:
    """
    signal_date'ten sonraki ilk işlem gününü döndürür.
    all_trading_dates sıralı ve unique olmalı.
    """
    if signal_date is None or pd.isna(signal_date) or not len(all_trading_dates):
        return None
    later = all_trading_dates[all_trading_dates > signal_date]
    if len(later) == 0:
        return None
    return pd.Timestamp(later[0])


def classify_next_bar_availability(
    ticker: str,
    signal_date: Optional[pd.Timestamp],
    data_by_ticker: Dict[str, pd.DataFrame],
) -> Tuple[str, str, Optional[pd.Timestamp]]:
    """
    Ticker bazında bir sonraki bar uygunluğunu sınıflandırır.

    Döndürür:
    - ("ok", "", next_execution_date)
    - ("pending_next_bar", msg, None)
    - ("failed_data", msg, None)
    """
    df = data_by_ticker.get(ticker)
    if df is None or df.empty:
        return "failed_data", "Fiyat verisi yok", None
    if signal_date is None or pd.isna(signal_date):
        return "failed_data", "sinyal tarihi yok", None

    ticker_dates = pd.DatetimeIndex(sorted(set(pd.to_datetime(df.index, errors="coerce").dropna().tolist())))
    if len(ticker_dates) == 0:
        return "failed_data", "Fiyat verisi yok", None

    later = ticker_dates[ticker_dates > signal_date]
    if len(later) > 0:
        return "ok", "", pd.Timestamp(later[0])

    last_date = pd.Timestamp(ticker_dates[-1])
    if last_date < signal_date:
        return "failed_data", "Ticker verisi signal_date oncesinde bitiyor", None

    if signal_date in ticker_dates:
        return "pending_next_bar", "Signal_date mevcut ancak sonraki islem bar'i henuz yok", None

    return "failed_data", "Sinyal tarihi ticker veri takviminde bulunamadi", None


def lookup_execution_price(
    ticker: str,
    execution_date: pd.Timestamp,
    data_by_ticker: Dict[str, pd.DataFrame],
) -> Tuple[Optional[float], str]:
    """
    Verilen tarihte Open varsa Open, yoksa Close kullanır.
    Döndürür: (fill_price, execution_price_source) veya (None, "FAILED_DATA").
    """
    df = data_by_ticker.get(ticker)
    if df is None or df.empty or execution_date not in df.index:
        return None, "FAILED_DATA"

    row = df.loc[execution_date]
    open_val = row.get("Open")
    close_val = row.get("Close")
    if pd.notna(open_val):
        return float(open_val), "next_day_Open"
    if pd.notna(close_val):
        return float(close_val), "next_day_Close"
    return None, "FAILED_DATA"


def get_volume_on_date(
    ticker: str,
    execution_date: pd.Timestamp,
    data_by_ticker: Dict[str, pd.DataFrame],
) -> Optional[float]:
    """Verilen tarihte Volume varsa döndürür; yoksa None (likidite notu için)."""
    df = data_by_ticker.get(ticker)
    if df is None or df.empty or execution_date not in df.index:
        return None
    row = df.loc[execution_date]
    vol = row.get("Volume")
    if pd.notna(vol) and float(vol) >= 0:
        return float(vol)
    return None


def _fetch_price_data_for_tickers(
    tickers: List[str],
    period: str,
    universe: str = "nasdaq100",
) -> Dict[str, pd.DataFrame]:
    """Onaylı ticker'lar için OHLCV verisini data store'dan yükler; başarılı olanları döndürür."""
    if not tickers:
        return {}
    start_date, end_date = period_to_date_range(period)
    raw = load_universe_from_store(universe, tickers, start_date=start_date, end_date=end_date)
    data: Dict[str, pd.DataFrame] = {}
    for t, df in raw.items():
        if df is not None and not df.empty:
            data[t] = _dataframe_to_datetime_index(df)
        else:
            logger.warning("Fiyat verisi store'da yok: %s", t)
    return data


def build_order_log(approved_df: pd.DataFrame) -> pd.DataFrame:
    """Onaylanan sinyallerden order_log DataFrame üretir (Phase 6: requested_shares, target_allocation, sizing_mode, estimated_notional)."""
    base_cols = [
        "ticker", "signal_date", "strategy_name", "intended_execution_date", "order_type",
        "target_weight", "ranking_score", "order_status", "notes",
    ]
    phase6_cols = ["requested_shares", "target_allocation", "sizing_mode", "estimated_notional"]
    if approved_df.empty:
        return pd.DataFrame(columns=base_cols + phase6_cols)

    orders: List[Dict[str, Any]] = []
    for _, r in approved_df.iterrows():
        o = {
            "ticker": r["ticker"],
            "signal_date": r.get("signal_date"),
            "strategy_name": r.get("strategy_name", "default"),
            "intended_execution_date": r.get("intended_execution_date"),
            "order_type": ORDER_TYPE,
            "target_weight": r.get("position_weight_assumed"),
            "ranking_score": r.get("ranking_score"),
            "order_status": r.get("order_status", "PLACED"),
            "notes": r.get("order_notes") or "",
        }
        for k in phase6_cols:
            o[k] = r.get(k)
        orders.append(o)
    return pd.DataFrame(orders)


def build_execution_log(approved_df: pd.DataFrame) -> pd.DataFrame:
    """Simüle dolum sonuçlarından execution_log DataFrame üretir (Phase 6: raw_fill_price, effective_fill_price, commission, liquidity alanları)."""
    base_cols = [
        "ticker", "signal_date", "strategy_name", "intended_execution_date", "actual_execution_date",
        "execution_status", "fill_price", "target_weight", "ranking_score",
        "execution_price_source", "notes",
    ]
    phase6_cols = [
        "raw_fill_price", "effective_fill_price", "commission_cost", "slippage_bps",
        "notional", "requested_shares", "filled_shares", "liquidity_status",
        "execution_cost_model", "volume_on_execution_date", "max_participation_rate",
    ]
    if approved_df.empty:
        return pd.DataFrame(columns=base_cols + phase6_cols)

    execs: List[Dict[str, Any]] = []
    for _, r in approved_df.iterrows():
        rec = {
            "ticker": r["ticker"],
            "signal_date": r.get("signal_date"),
            "strategy_name": r.get("strategy_name", "default"),
            "intended_execution_date": r.get("intended_execution_date"),
            "actual_execution_date": r.get("actual_execution_date"),
            "execution_status": r.get("execution_status", STATUS_FAILED_DATA),
            "fill_price": r.get("fill_price"),  # backward compat: effective_fill_price ile aynı
            "target_weight": r.get("position_weight_assumed"),
            "ranking_score": r.get("ranking_score"),
            "execution_price_source": r.get("execution_price_source", ""),
            "notes": r.get("execution_notes") or "",
        }
        for k in phase6_cols:
            rec[k] = r.get(k)
        execs.append(rec)
    return pd.DataFrame(execs)


def run_execution_simulation(
    state_dir: Path,
    ticker_file: Optional[Path] = None,
    period: str = "2mo",
    *,
    commission_fixed: float = DEFAULT_COMMISSION_FIXED,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    max_participation_rate: float = DEFAULT_MAX_PARTICIPATION_RATE,
    liquidity_policy: str = DEFAULT_LIQUIDITY_POLICY,
    initial_capital: float = 100_000.0,
    max_positions: int = 5,
    sizing_mode: str = "equal_weight",
    fixed_notional: Optional[float] = None,
    capital_multiplier: float = 1.0,
    approved_override: Optional[pd.DataFrame] = None,
    unified_position_mode: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Onaylı sinyalleri yükler (risk APPROVE + guardrail ALLOW), bir sonraki işlem günü fiyatını bulur,
    komisyon/slippage/likidite uygular, order ve execution log üretir.
    Döndürür: (order_log_df, execution_log_df, approved_with_execution_df, metadata).

    capital_multiplier: birleşik karar motorundan (0–1) sermaye ölçeği; tahsis ve notional buna göre daraltılır.
    approved_override: birleşik pozisyon kararından önceden gelmiş filtreli satırlar; verilirse guardrail/risk
    tekrar seçimi yapılmaz (gizli ikinci otorite yok).
    unified_position_mode: satır bazında position_final_capital ile boyutlandırma (global çarpan satıra gömülü).
    """
    cap_m = max(0.0, min(1.0, float(capital_multiplier)))
    if unified_position_mode:
        initial_capital_use = float(initial_capital)
        fixed_notional_use = float(fixed_notional) if fixed_notional is not None else None
    else:
        initial_capital_use = float(initial_capital) * cap_m
        fixed_notional_use = (float(fixed_notional) * cap_m) if fixed_notional is not None else None

    risk_df, sig_df, open_df, guard_df = load_execution_inputs(state_dir)
    if approved_override is not None:
        approved = approved_override.copy()
    else:
        approved = get_approved_signals(risk_df, open_df, sig_df, guardrail_df=guard_df)

    metadata: Dict[str, Any] = {
        "canonical_strategy_version": "v2",
        "execution_model": ORDER_TYPE,
        "evaluation_date": None,
        "total_approved": len(approved),
        "total_filled": 0,
        "total_skipped": 0,
        "total_failed_data": 0,
        "total_failed_liquidity": 0,
        "total_partial_fill": 0,
        "total_pending_next_bar": 0,
        "simulated_commission_total": 0.0,
        "simulated_notional_total": 0.0,
        "notes": [],
        "capital_multiplier": 1.0 if unified_position_mode else cap_m,
        "unified_position_mode": bool(unified_position_mode),
        "approved_override_used": approved_override is not None,
    }
    if not unified_position_mode and cap_m < 1.0 - 1e-9:
        metadata["notes"].append(f"Birleşik karar: sermaye çarpanı={cap_m:.4f}")
    if unified_position_mode:
        metadata["notes"].append("Birleşik pozisyon modu: satır bazlı position_final_capital.")

    if approved.empty:
        if not sig_df.empty and "signal_date" in sig_df.columns:
            try:
                metadata["evaluation_date"] = str(pd.to_datetime(sig_df["signal_date"].iloc[0]).date())
            except Exception:  # pylint: disable=broad-except
                pass
        metadata["notes"].append("Bugün için onaylı sinyal yok.")
        order_log = build_order_log(approved)
        execution_log = build_execution_log(approved)
        return order_log, execution_log, approved, metadata

    signal_dates = approved["signal_date"].dropna()
    if not signal_dates.empty:
        try:
            metadata["evaluation_date"] = str(pd.to_datetime(signal_dates.iloc[0]).date())
        except Exception:  # pylint: disable=broad-except
            pass

    tickers_to_fetch = approved["ticker"].astype(str).unique().tolist()
    data_by_ticker = _fetch_price_data_for_tickers(tickers_to_fetch, period)

    all_dates: List[pd.Timestamp] = []
    for df in data_by_ticker.values():
        all_dates.extend(df.index.tolist())
    if not all_dates:
        metadata["notes"].append("Hiç fiyat verisi alınamadı; tüm emirler FAILED_DATA.")
        for idx in approved.index:
            _set_failed_row(approved, idx, "Fiyat verisi yok", row=approved.loc[idx])
        status_counts = approved["execution_status"].value_counts()
        metadata["total_failed_data"] = int(status_counts.get(STATUS_FAILED_DATA, 0))
        return build_order_log(approved), build_execution_log(approved), approved, metadata
    n_approved = len(approved)
    cost_model = f"commission_fixed={commission_fixed}_bps={commission_bps}_slippage_bps={slippage_bps}"

    for idx, row in approved.iterrows():
        ticker = row["ticker"]
        raw_sd = row.get("signal_date")
        try:
            signal_date = pd.Timestamp(raw_sd) if raw_sd is not None and pd.notna(raw_sd) else None
        except (TypeError, ValueError):  # pylint: disable=broad-except
            signal_date = None
        if signal_date is None or pd.isna(signal_date):
            _set_failed_row(approved, idx, row.get("match_notes") or "sinyal tarihi yok", row=row)
            continue

        next_bar_status, next_bar_msg, intended = classify_next_bar_availability(
            ticker=ticker,
            signal_date=signal_date,
            data_by_ticker=data_by_ticker,
        )
        approved.at[idx, "intended_execution_date"] = intended

        if next_bar_status == "pending_next_bar":
            _set_pending_row(approved, idx, next_bar_msg, row=row)
            continue

        if intended is None:
            _set_failed_row(approved, idx, next_bar_msg or "Sinyal tarihinden sonra işlem günü bulunamadı", row=row)
            continue

        raw_fill_price, price_source = lookup_execution_price(ticker, intended, data_by_ticker)
        approved.at[idx, "actual_execution_date"] = intended
        approved.at[idx, "execution_price_source"] = price_source
        approved.at[idx, "raw_fill_price"] = raw_fill_price
        approved.at[idx, "volume_on_execution_date"] = get_volume_on_date(ticker, intended, data_by_ticker)
        approved.at[idx, "max_participation_rate"] = max_participation_rate
        approved.at[idx, "execution_cost_model"] = cost_model
        approved.at[idx, "slippage_bps"] = slippage_bps

        if raw_fill_price is None or raw_fill_price <= 0:
            _set_failed_row(approved, idx, "Fiyat bulunamadı", row=row)
            continue

        pos_weight = row.get("position_weight_assumed")
        try:
            pos_weight = float(pos_weight) if pos_weight is not None else None
        except (TypeError, ValueError):
            pos_weight = None

        if unified_position_mode and pd.notna(row.get("position_final_capital")):
            try:
                pfc = float(row.get("position_final_capital"))
            except (TypeError, ValueError):
                pfc = 0.0
            if pfc <= 1e-9:
                _set_failed_row(approved, idx, "birlesik_pozisyon_sermayesi_sifir", row=row)
                continue
            allocation = pfc
            requested_shares = compute_shares_from_allocation(allocation, raw_fill_price)
            approved.at[idx, "requested_shares"] = requested_shares
            approved.at[idx, "target_allocation"] = allocation
            approved.at[idx, "sizing_mode"] = "unified_position_final_capital"
            approved.at[idx, "estimated_notional"] = allocation
        else:
            size_out = compute_position_size(
                entry_price=raw_fill_price,
                current_equity=initial_capital_use,
                sizing_mode=sizing_mode,
                max_positions=max_positions,
                current_open_positions=n_approved,
                position_weight=pos_weight,
                fixed_notional=fixed_notional_use,
            )
            requested_shares = size_out["shares"]
            allocation = size_out["allocation"]
            approved.at[idx, "requested_shares"] = requested_shares
            approved.at[idx, "target_allocation"] = allocation
            approved.at[idx, "sizing_mode"] = sizing_mode
            approved.at[idx, "estimated_notional"] = allocation if allocation else (requested_shares * raw_fill_price)

        daily_volume = approved.at[idx, "volume_on_execution_date"]
        liq_status, allowed_shares, liq_note = evaluate_liquidity(
            requested_shares, daily_volume, max_participation_rate, liquidity_policy
        )
        approved.at[idx, "liquidity_status"] = liq_note or ("ok" if liq_status == "ok" else liq_status)

        if liq_status == STATUS_FAILED_LIQUIDITY:
            approved.at[idx, "execution_status"] = STATUS_FAILED_LIQUIDITY
            approved.at[idx, "fill_price"] = None
            approved.at[idx, "effective_fill_price"] = None
            approved.at[idx, "filled_shares"] = 0.0
            approved.at[idx, "notional"] = None
            approved.at[idx, "commission_cost"] = 0.0
            approved.at[idx, "order_status"] = "FAILED"
            approved.at[idx, "order_notes"] = liq_note or "FAILED_LIQUIDITY"
            approved.at[idx, "execution_notes"] = approved.at[idx, "order_notes"]
            continue

        if liq_status == STATUS_PARTIAL_FILL:
            filled_shares = allowed_shares
        else:
            filled_shares = requested_shares

        effective_price = compute_slippage_adjusted_price(raw_fill_price, slippage_bps, side="buy")
        notional = filled_shares * effective_price
        commission_cost = compute_commission_cost(notional, commission_fixed, commission_bps)

        approved.at[idx, "effective_fill_price"] = effective_price
        approved.at[idx, "fill_price"] = effective_price
        approved.at[idx, "filled_shares"] = filled_shares
        approved.at[idx, "notional"] = notional
        approved.at[idx, "commission_cost"] = commission_cost
        approved.at[idx, "execution_status"] = STATUS_PARTIAL_FILL if liq_status == STATUS_PARTIAL_FILL else STATUS_FILLED
        approved.at[idx, "order_status"] = "FILLED"
        approved.at[idx, "order_notes"] = ""
        approved.at[idx, "execution_notes"] = "next_day_Open/Close" + (" (partial)" if liq_status == STATUS_PARTIAL_FILL else "")

    status_counts = approved["execution_status"].value_counts()
    metadata["total_filled"] = int(status_counts.get(STATUS_FILLED, 0))
    metadata["total_skipped"] = int(status_counts.get(STATUS_SKIPPED, 0))
    metadata["total_failed_data"] = int(status_counts.get(STATUS_FAILED_DATA, 0))
    metadata["total_failed_liquidity"] = int(status_counts.get(STATUS_FAILED_LIQUIDITY, 0))
    metadata["total_partial_fill"] = int(status_counts.get(STATUS_PARTIAL_FILL, 0))
    metadata["total_pending_next_bar"] = int(status_counts.get(STATUS_PENDING_NEXT_BAR, 0))
    filled_mask = approved["execution_status"].isin([STATUS_FILLED, STATUS_PARTIAL_FILL])
    metadata["simulated_commission_total"] = float(approved.loc[filled_mask, "commission_cost"].sum()) if filled_mask.any() else 0.0
    metadata["simulated_notional_total"] = float(approved.loc[filled_mask, "notional"].sum()) if filled_mask.any() else 0.0
    if metadata["total_filled"] or metadata["total_partial_fill"]:
        metadata["notes"].append("Bir sonraki işlem günü Open/Close ile simüle dolum; komisyon/slippage uygulandı.")
    if metadata["total_failed_data"]:
        metadata["notes"].append("Bazı emirler veri eksikliği nedeniyle FAILED_DATA.")
    if metadata["total_failed_liquidity"]:
        metadata["notes"].append("Bazı emirler likidite kısıtı nedeniyle FAILED_LIQUIDITY.")
    if metadata["total_pending_next_bar"]:
        metadata["notes"].append("Bazı emirler sonraki işlem bar'i henuz olusmadigi icin PENDING_NEXT_BAR.")

    order_log = build_order_log(approved)
    execution_log = build_execution_log(approved)
    return order_log, execution_log, approved, metadata


def _set_failed_row(
    approved: pd.DataFrame,
    idx: Any,
    msg: str,
    row: Optional[pd.Series] = None,
) -> None:
    """Tek satırı FAILED_DATA olarak işaretler; Phase 6 alanlarını null/0 yapar."""
    approved.at[idx, "intended_execution_date"] = None
    approved.at[idx, "actual_execution_date"] = None
    approved.at[idx, "execution_status"] = STATUS_FAILED_DATA
    approved.at[idx, "fill_price"] = None
    approved.at[idx, "raw_fill_price"] = None
    approved.at[idx, "effective_fill_price"] = None
    approved.at[idx, "commission_cost"] = 0.0
    approved.at[idx, "notional"] = None
    approved.at[idx, "requested_shares"] = None
    approved.at[idx, "filled_shares"] = 0.0
    approved.at[idx, "liquidity_status"] = None
    approved.at[idx, "execution_price_source"] = STATUS_FAILED_DATA
    approved.at[idx, "order_status"] = "FAILED"
    approved.at[idx, "order_notes"] = msg
    approved.at[idx, "execution_notes"] = msg


def _set_pending_row(
    approved: pd.DataFrame,
    idx: Any,
    msg: str,
    row: Optional[pd.Series] = None,
) -> None:
    """Tek satırı PENDING_NEXT_BAR olarak işaretler; dolum uydurmaz."""
    approved.at[idx, "actual_execution_date"] = None
    approved.at[idx, "execution_status"] = STATUS_PENDING_NEXT_BAR
    approved.at[idx, "fill_price"] = None
    approved.at[idx, "raw_fill_price"] = None
    approved.at[idx, "effective_fill_price"] = None
    approved.at[idx, "commission_cost"] = 0.0
    approved.at[idx, "notional"] = None
    approved.at[idx, "requested_shares"] = None
    approved.at[idx, "filled_shares"] = 0.0
    approved.at[idx, "liquidity_status"] = None
    approved.at[idx, "execution_price_source"] = STATUS_PENDING_NEXT_BAR
    approved.at[idx, "order_status"] = STATUS_PENDING_NEXT_BAR
    approved.at[idx, "order_notes"] = msg
    approved.at[idx, "execution_notes"] = msg


def write_outputs(
    state_dir: Path,
    order_log: pd.DataFrame,
    execution_log: pd.DataFrame,
) -> None:
    """order_log.csv ve execution_log.csv dosyalarını yazar."""
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    order_path = state_dir / "order_log.csv"
    exec_path = state_dir / "execution_log.csv"
    order_log.to_csv(order_path, index=False)
    execution_log.to_csv(exec_path, index=False)
    logger.info("order_log ve execution_log yazıldı: %s", state_dir)


def generate_report(
    state_dir: Path,
    metadata: Dict[str, Any],
    approved_df: pd.DataFrame,
    order_log: pd.DataFrame,
    execution_log: pd.DataFrame,
    output_path: Path,
) -> None:
    """execution_simulator_report.md raporunu üretir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _v(val: Any, pct: bool = False) -> str:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return "—"
        if pct:
            return f"{float(val):.2%}"
        return str(val)

    lines: List[str] = [
        "# Execution Simulator Report",
        "",
        "## 1. Context",
        "",
        f"- **Canonical strategy version:** {metadata.get('canonical_strategy_version', 'v2')}",
        f"- **Evaluation date:** {metadata.get('evaluation_date') or '—'}",
        f"- **Execution model:** {metadata.get('execution_model', ORDER_TYPE)}",
        "- **Assumptions:** MARKET_ON_NEXT_OPEN; fill_price = next trading day Open, fallback Close; Phase 6: slippage/commission/liquidity uygulanır.",
        "",
        "## 2. Approved Signals",
        "",
        f"- **Count:** {metadata.get('total_approved', 0)}",
        "",
    ]

    if approved_df.empty:
        lines.append("*Bugün için onaylı sinyal yok.*")
    else:
        tickers = approved_df["ticker"].tolist()
        lines.append(f"- **Tickers:** {', '.join(tickers)}")
        rs = approved_df["ranking_score"].dropna() if "ranking_score" in approved_df.columns else pd.Series(dtype=float)
        if not rs.empty:
            lines.append(f"- **Ranking score (min/mean/max):** {_v(rs.min())} / {_v(rs.mean())} / {_v(rs.max())}")
    lines.append("")

    lines.append("## 3. Simulated Orders")
    lines.append("")
    if order_log.empty:
        lines.append("*Emir yok.*")
    else:
        header = "| ticker | signal_date | intended_execution_date | order_type | target_weight | ranking_score | order_status | notes |"
        sep = "|" + "---|" * 8
        lines.append(header)
        lines.append(sep)
        for _, r in order_log.iterrows():
            lines.append(
                f"| {r['ticker']} | {_v(r.get('signal_date'))} | {_v(r.get('intended_execution_date'))} | "
                f"{r.get('order_type', '')} | {_v(r.get('target_weight'))} | {_v(r.get('ranking_score'))} | "
                f"{r.get('order_status', '')} | {str(r.get('notes', ''))[:40]} |"
            )
    lines.append("")

    lines.append("## 4. Simulated Fills")
    lines.append("")
    filled = metadata.get("total_filled", 0)
    skipped = metadata.get("total_skipped", 0)
    failed = metadata.get("total_failed_data", 0)
    failed_liq = metadata.get("total_failed_liquidity", 0)
    partial = metadata.get("total_partial_fill", 0)
    pending_next_bar = metadata.get("total_pending_next_bar", 0)
    comm_total = metadata.get("simulated_commission_total", 0)
    notional_total = metadata.get("simulated_notional_total", 0)
    lines.append(f"- **FILLED:** {filled}")
    lines.append(f"- **PARTIAL_FILL:** {partial}")
    lines.append(f"- **PENDING_NEXT_BAR:** {pending_next_bar}")
    lines.append(f"- **SKIPPED:** {skipped}")
    lines.append(f"- **FAILED_DATA:** {failed}")
    lines.append(f"- **FAILED_LIQUIDITY:** {failed_liq}")
    lines.append(f"- **Total notional (filled):** {_v(notional_total)}")
    lines.append(f"- **Total commission (filled):** {_v(comm_total)}")
    lines.append("")
    if execution_log.empty:
        lines.append("*Dolum kaydı yok.*")
    else:
        header = "| ticker | signal_date | intended_execution_date | actual_execution_date | execution_status | fill_price | target_weight | ranking_score | execution_price_source | notes |"
        sep = "|" + "---|" * 10
        lines.append(header)
        lines.append(sep)
        for _, r in execution_log.iterrows():
            lines.append(
                f"| {r['ticker']} | {_v(r.get('signal_date'))} | {_v(r.get('intended_execution_date'))} | "
                f"{_v(r.get('actual_execution_date'))} | {r.get('execution_status', '')} | {_v(r.get('fill_price'))} | "
                f"{_v(r.get('target_weight'))} | {_v(r.get('ranking_score'))} | {r.get('execution_price_source', '')} | {str(r.get('notes', ''))[:30]} |"
            )
    lines.append("")

    lines.append("## 5. Execution Notes")
    lines.append("")
    for note in metadata.get("notes", []):
        lines.append(f"- {note}")
    if not metadata.get("notes"):
        lines.append("- Bir sonraki işlem günü Open kullanıldı; gerekirse Close fallback.")
    lines.append("")

    lines.append("## 6. Summary")
    lines.append("")
    lines.append(f"- **Total approved:** {metadata.get('total_approved', 0)}")
    lines.append(f"- **Total filled:** {metadata.get('total_filled', 0)}")
    lines.append(f"- **Total partial fill:** {metadata.get('total_partial_fill', 0)}")
    lines.append(f"- **Total pending next bar:** {metadata.get('total_pending_next_bar', 0)}")
    lines.append(f"- **Total failed (FAILED_DATA):** {metadata.get('total_failed_data', 0)}")
    lines.append(f"- **Total failed (FAILED_LIQUIDITY):** {metadata.get('total_failed_liquidity', 0)}")
    lines.append(f"- **Simulated commission total:** {_v(metadata.get('simulated_commission_total'))}")
    lines.append(f"- **Simulated notional total:** {_v(metadata.get('simulated_notional_total'))}")
    lines.append("")
    lines.append("- **Operational:** Bu modül risk onayı sonrası kağıt emir ve dolum kaydı üretir; canlı broker entegrasyonu yoktur.")
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Rapor yazıldı: %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Onaylanan kağıt sinyaller için simüle emir ve dolum kayıtları üretir.",
    )
    parser.add_argument("--state-dir", type=str, default="outputs/paper_trading")
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="2mo")
    parser.add_argument("--output-report", type=str, default=None)
    parser.add_argument("--commission-fixed", type=float, default=DEFAULT_COMMISSION_FIXED)
    parser.add_argument("--commission-bps", type=float, default=DEFAULT_COMMISSION_BPS)
    parser.add_argument("--slippage-bps", type=float, default=DEFAULT_SLIPPAGE_BPS)
    parser.add_argument("--max-participation-rate", type=float, default=DEFAULT_MAX_PARTICIPATION_RATE)
    parser.add_argument("--liquidity-policy", type=str, default=DEFAULT_LIQUIDITY_POLICY, choices=["fail", "partial"])
    parser.add_argument(
        "--capital-multiplier",
        type=float,
        default=1.0,
        help="Birleşik karar motorundan sermaye ölçeği (0–1).",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    state_dir = Path(args.state_dir)
    report_path = Path(args.output_report) if args.output_report else state_dir / "reports" / "execution_simulator_report.md"

    order_log, execution_log, approved_df, metadata = run_execution_simulation(
        state_dir=state_dir,
        ticker_file=Path(args.ticker_file) if args.ticker_file else None,
        period=args.period,
        commission_fixed=args.commission_fixed,
        commission_bps=args.commission_bps,
        slippage_bps=args.slippage_bps,
        max_participation_rate=args.max_participation_rate,
        liquidity_policy=args.liquidity_policy,
        capital_multiplier=float(getattr(args, "capital_multiplier", 1.0)),
    )

    write_outputs(state_dir, order_log, execution_log)
    generate_report(state_dir, metadata, approved_df, order_log, execution_log, report_path)


if __name__ == "__main__":
    main()
