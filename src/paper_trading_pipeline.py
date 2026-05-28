# -*- coding: utf-8 -*-
"""
Paper Trading Pipeline.

Market close sonrası günlük çalıştırılır: veri indir, rejim hesapla, breakout sinyalleri üret,
sırala, max 5 pozisyonla portföy oluştur. Çıktı: signals_today.csv, portfolio_state.csv.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from .structural_filter_research import (
    FilterConfig,
    _build_entry_mask_for_config,
    _build_filter_columns,
    _fetch_benchmarks,
)
from .portfolio_backtest_runner import load_strategy_data
from .liquidity_filter import filter_data_by_liquidity
from .regime_engine import (
    DEFAULT_OUTPUT_PATH as REGIME_SERIES_PATH,
    allow_signal_generation_for_date,
    get_regime_label_for_date,
    load_regime_series,
)
from .exit_rules import (
    check_protective_stop_loss,
    evaluate_discretionary_exit,
)
from .adaptive_state import (
    load_adaptive_state,
    merge_adaptive_online_config,
    save_adaptive_state,
    update_online_thresholds,
)
from .daily_signal_generator import (
    TIER_2_CONDITIONAL,
    TIER_3_WATCHLIST,
    _assert_required_columns,
    build_signals_for_effective_date,
    compute_filter_pipeline_diagnostics,
    merge_adaptive_thresholds_config,
    merge_regime_adaptive_config,
    rank_signals,
    resolve_effective_signal_date,
    signals_tradable_tier1_only,
    trade_entry_matches_signal_day,
)
from .signal_quality_engine import evaluate_signal_quality
from .portfolio_construction_engine import (
    PortfolioConstructionConfig,
    construct_portfolio,
    ALLOCATION_EQUAL_WEIGHT,
    ALLOCATION_SCORE_WEIGHTED,
)
from .risk_drawdown_engine import (
    RiskDrawdownConfig,
    risk_decision_for_state_dir,
    apply_risk_controls,
)
from .paper_trading_monitor import (
    PaperMonitorConfig,
    generate_daily_paper_trading_report,
)
from .shadow_tracker import ShadowTracker
from .portfolio_engine import PortfolioEngine
from .portfolio_equity_state import load_portfolio_equity_state, merge_portfolio_state_config
from .risk_throttle import compute_risk_throttle, merge_risk_throttle_config
from .utils import setup_logging
from config.paths import BASELINE_CONFIG, PAPER_TRADING_OUTPUT, TICKER_FILE

logger = logging.getLogger(__name__)

def _load_baseline() -> dict:
    with open(BASELINE_CONFIG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_cfg = _load_baseline()

TICKER_FILE_PATH = TICKER_FILE
PERIOD = _cfg["data"]["default_period"]
STRATEGY_MODE = _cfg["strategy"]["strategy_mode"]
EXIT_MODE = _cfg["strategy"]["exit_mode"]
HOLDING_DAYS = _cfg["position"]["holding_days"]
STOP_LOSS = _cfg["risk"]["stop_loss"]
BREAKOUT_LOOKBACK = _cfg["signals"]["breakout_lookback"]
EXIT_LOOKBACK = _cfg["signals"].get("exit_lookback", 20)
VOLUME_SPIKE_MULTIPLIER = _cfg["signals"]["volume_spike_multiplier"]
REQUIRE_VOLUME_SPIKE = bool(_cfg["signals"].get("require_volume_spike", True))
RANKING_MODE = "combined_score"
MARKET_REGIME_FILTER = "neutral_and_bullish"
RELATIVE_STRENGTH_FILTER = "none"
TREND_QUALITY_FILTER = "none"
MAX_POSITIONS = _cfg["position"]["max_positions"]
USE_SIGNAL_QUALITY_FILTER = False
MIN_QUALITY_SCORE = 0.5
# Paper trading maliyet varsayımları (entry'e slippage, round-trip komisyona commission olarak yansıtılır)
PAPER_SLIPPAGE_PCT: float = _cfg["execution"]["slippage_pct"]   # %0.1 slippage (entry fiyatına eklenir)
PAPER_COMMISSION_PCT: float = _cfg["execution"]["commission_pct"]  # %0.1 round-trip komisyon
# Varsayılan: kapalı (geriye uyum). Açmak için sonraki iterasyonda CLI bayrağı eklenebilir.
USE_PORTFOLIO_CONSTRUCTION = False
PORTFOLIO_CONSTRUCTION_MODE = "equal_weight"
PORTFOLIO_MAX_PER_SECTOR = 2
TRADE_HISTORY_CSV = "trade_history.csv"

DEBUG_DISABLE_ALL_FILTERS = bool((_cfg.get("filters") or {}).get("debug_disable_all", False))
ENTRY_DATE_MATCH_WINDOW_BDAY = max(0, int((_cfg.get("signals") or {}).get("entry_date_match_window_bdays", 1)))


def _min_breakout_strength_from_loaded_cfg(cfg: dict) -> Optional[float]:
    """Modül yüklemede _cfg üzerinden signals.min_breakout_strength (null = filtre kapalı)."""
    try:
        v = (cfg.get("signals") or {}).get("min_breakout_strength")
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


MIN_BREAKOUT_STRENGTH = _min_breakout_strength_from_loaded_cfg(_cfg)

_tier2_prob_cfg = _cfg.get("tier2_probation") or {}
ENABLE_TIER2_PROBATION_EXECUTION = bool(_tier2_prob_cfg.get("enable_execution", False))
TIER2_PROBATION_MAX_POSITIONS = int(_tier2_prob_cfg.get("max_positions", 2))
TIER2_PROBATION_CAPITAL_FRACTION = float(_tier2_prob_cfg.get("capital_fraction", 0.1))
TIER2_PROBATION_POSITION_SIZE_MODE = str(
    _tier2_prob_cfg.get("position_size_mode", "equal_weight")
)
TIER2_PROBATION_DEDUPE_AGAINST_TIER1 = bool(_tier2_prob_cfg.get("dedupe_against_tier1", True))

_rt_cfg = merge_risk_throttle_config(_cfg.get("risk_throttle"))
_ps_cfg = merge_portfolio_state_config(_cfg.get("portfolio_state"))

# Entry filtreleri (opsiyonel; default kapalı)
ENTRY_FILTER_MIN_RECENT_RETURN = None  # Örn: 0.02 → son 20 barda +%2
ENTRY_FILTER_BREAKOUT_BUFFER = None  # Örn: 0.01 → breakout seviyesinin %1 üstü
# Basit trend filtresi (opsiyonel): Close > SMA50
USE_SMA50_TREND_FILTER = False


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _log_filter_breakdown(fb: Dict[str, Any]) -> None:
    """Filtre zinciri sayımlarını log dosyasına ve konsola (root logger) yazar."""
    logger.info("paper_filter_breakdown | --- baslangic ---")
    for anahtar, deger in fb.items():
        logger.info("paper_filter_breakdown | %s=%s", anahtar, deger)
    logger.info("paper_filter_breakdown | --- bitis ---")

DEFAULT_OUTPUT_DIR = PAPER_TRADING_OUTPUT
SIGNALS_TODAY_CSV = "signals_today.csv"
PORTFOLIO_STATE_CSV = "portfolio_state.csv"
PAPER_EQUITY_TRACKER_CSV = "paper_equity_tracker.csv"
SHADOW_REPORT_JSON = "reports/shadow_performance.json"
INITIAL_CAPITAL = 1.0
EXPECTED_RETURNS = {
    "pead": 0.033,
    "breakout": 0.015,
    "price_action": 0.012,
}


def _apply_optional_entry_filters(
    ranked_signals: List[Dict[str, Any]],
    data_by_ticker: Dict[str, pd.DataFrame],
    effective_date: pd.Timestamp,
) -> List[Dict[str, Any]]:
    """
    Sıralanmış sinyallere opsiyonel giriş kalite filtreleri uygular.
    Bu filtreler, kalite filtresi ve portföy inşasından ÖNCE çalışır.

    Filtreler:
    - ENTRY_FILTER_MIN_RECENT_RETURN: son 20 barda getiri eşiği
    - ENTRY_FILTER_BREAKOUT_BUFFER: fiyatın breakout seviyesinin buffer kadar üstünde olması
    """
    before = len(ranked_signals)
    if before == 0:
        return ranked_signals

    thr_ret = ENTRY_FILTER_MIN_RECENT_RETURN
    buf = ENTRY_FILTER_BREAKOUT_BUFFER
    active = []
    if thr_ret is not None:
        try:
            thr_ret = float(thr_ret)
            active.append(f"min_recent_return={thr_ret}")
        except Exception:  # noqa: BLE001
            thr_ret = None
    if buf is not None:
        try:
            buf = float(buf)
            active.append(f"breakout_buffer={buf}")
        except Exception:  # noqa: BLE001
            buf = None

    if thr_ret is None and buf is None:
        return ranked_signals

    kept: List[Dict[str, Any]] = []
    removed: List[str] = []

    for s in ranked_signals:
        ticker = s.get("ticker")
        if not ticker:
            continue
        df = data_by_ticker.get(str(ticker))
        if df is None or df.empty or effective_date not in df.index:
            # Veri yoksa: aktif filtre varsa bu ticker'ı ele (fail closed sadece bu filtre katmanında)
            removed.append(str(ticker))
            continue

        ok = True

        # A) Son 20 bar getiri filtresi
        if thr_ret is not None:
            try:
                idx = df.index.get_loc(effective_date)
                if isinstance(idx, slice):
                    idx = idx.start
                if idx is None or idx < 20:
                    ok = False
                else:
                    c0 = float(df.iloc[idx - 20]["Close"])
                    c1 = float(df.iloc[idx]["Close"])
                    r = (c1 / c0) - 1.0 if c0 > 0 else -1.0
                    if r < float(thr_ret):
                        ok = False
            except Exception:  # noqa: BLE001
                ok = False

        # B) Breakout buffer filtresi
        if ok and buf is not None:
            try:
                idx = df.index.get_loc(effective_date)
                if isinstance(idx, slice):
                    idx = idx.start
                if idx is None or idx <= 0:
                    ok = False
                else:
                    lookback = int(BREAKOUT_LOOKBACK)
                    if idx < lookback:
                        ok = False
                    else:
                        # Breakout seviyesi: önceki lookback barın en yüksek High'ı (bugün hariç)
                        window = df.iloc[idx - lookback: idx]
                        if "High" in window.columns:
                            breakout_level = float(window["High"].max())
                        else:
                            breakout_level = float(window["Close"].max())
                        entry_price = float(df.iloc[idx]["Close"])
                        if entry_price < breakout_level * (1.0 + float(buf)):
                            ok = False
            except Exception:  # noqa: BLE001
                ok = False

        if ok:
            kept.append(s)
        else:
            removed.append(str(ticker))

    after = len(kept)
    logger.info(
        "Entry filter effect | date=%s | before=%d | after=%d | removed=%d | %s",
        effective_date.strftime("%Y-%m-%d"),
        before,
        after,
        before - after,
        " | ".join(active) if active else "filters=none",
    )
    if removed:
        logger.debug("Entry filter removed tickers (ilk 10): %s", ", ".join(removed[:10]))
    return kept


def _apply_sma50_trend_filter(
    ranked_signals: List[Dict[str, Any]],
    data_with_filters: Dict[str, pd.DataFrame],
    effective_date: pd.Timestamp,
) -> List[Dict[str, Any]]:
    """
    Opsiyonel trend filtresi:
    - Close > SMA50 olmayan sinyalleri eler.

    Notlar:
    - Eğer SMA50 kolonuna erişilemiyorsa ilgili ticker için filtre uygulanmaz (güvenli skip).
    - Sadece USE_SMA50_TREND_FILTER=True iken aktiftir.
    """
    if not USE_SMA50_TREND_FILTER:
        return ranked_signals

    before = len(ranked_signals)
    if before == 0:
        return ranked_signals

    kept: List[Dict[str, Any]] = []
    removed: List[str] = []

    for s in ranked_signals:
        ticker = s.get("ticker")
        if not ticker:
            continue
        df = data_with_filters.get(str(ticker))
        if df is None or effective_date not in df.index:
            # Veri yoksa bu filtre için skip: sinyal kalmaya devam etsin
            kept.append(s)
            continue
        row = df.loc[effective_date]
        try:
            close = float(row.get("Close", 0.0))
            sma50 = float(row.get("SMA50", 0.0)) if "SMA50" in row else None  # type: ignore[assignment]
        except Exception:  # noqa: BLE001
            sma50 = None
        if sma50 is None:
            # SMA50 yoksa filtreyi uygulama
            kept.append(s)
            continue
        if close > float(sma50):
            kept.append(s)
        else:
            removed.append(str(ticker))

    after = len(kept)
    logger.info(
        "SMA50 trend filtresi | date=%s | before=%d | after=%d | removed=%d | reason=failed_sma50_trend",
        effective_date.strftime("%Y-%m-%d"),
        before,
        after,
        before - after,
    )
    if removed:
        logger.debug(
            "SMA50 trend filtresi ile elenen tickers (ilk 10): %s",
            ", ".join(removed[:10]),
        )
    return kept


def _apply_breakout_quality_filter(
    ranked_signals: List[Dict[str, Any]],
    data_with_filters: Dict[str, pd.DataFrame],
    effective_date: pd.Timestamp,
) -> List[Dict[str, Any]]:
    """
    Basit breakout kalite filtresi:
    - Close > SMA20 şartını sağlamayan sinyalleri eler.

    Uygulama noktası:
    - Entry filtrelerinden SONRA
    - Kalite filtresi / portföy inşasından ÖNCE
    """
    before = len(ranked_signals)
    if before == 0:
        return ranked_signals

    kept: List[Dict[str, Any]] = []
    removed: List[str] = []
    for s in ranked_signals:
        ticker = s.get("ticker")
        if not ticker:
            continue
        df = data_with_filters.get(str(ticker))
        if df is None or effective_date not in df.index:
            removed.append(str(ticker))
            continue
        row = df.loc[effective_date]
        try:
            close = float(row.get("Close", 0.0))
            sma20 = float(row.get("SMA20", 0.0))
        except Exception:  # noqa: BLE001
            removed.append(str(ticker))
            continue
        if close > sma20 and sma20 > 0.0:
            kept.append(s)
        else:
            removed.append(str(ticker))

    after = len(kept)
    logger.info(
        "Breakout quality filter (Close>SMA20) | date=%s | before=%d | after=%d | removed=%d",
        effective_date.strftime("%Y-%m-%d"),
        before,
        after,
        before - after,
    )
    if removed:
        logger.debug("Breakout quality filter removed tickers (ilk 10): %s", ", ".join(removed[:10]))
    return kept


def _ensure_regime_series(period: str = PERIOD) -> Path:
    """market_regime_series.csv yoksa veya güncel değilse üretir."""
    path = REGIME_SERIES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from .generate_regime_series import generate_regime_series
        if not path.exists() or path.stat().st_size == 0:
            generate_regime_series(period=period, output_path=path)
            logger.info("Rejim serisi üretildi: %s", path)
        else:
            df = pd.read_csv(path)
            if "date" in df.columns and not df.empty:
                last_date = pd.to_datetime(df["date"]).max()
                # Son 5 iş gününden eskiyse yenile (opsiyonel)
                if pd.Timestamp.now() - last_date > pd.Timedelta(days=7):
                    generate_regime_series(period=period, output_path=path)
                    logger.info("Rejim serisi güncellendi: %s", path)
    except Exception as e:  # pylint: disable=broad-except
        logger.warning("Rejim serisi üretilemedi: %s. Sinyal üretimi rejim filtresiz devam edebilir.", e)
    return path


def _diagnose_trades_for_date(
    trades: List[Any],
    data_with_filters: Dict[str, pd.DataFrame],
    cfg: FilterConfig,
    effective_date: pd.Timestamp,
    entry_date_match_window_bdays: int = 1,
) -> None:
    """
    Hafif diyagnostik: efektif tarihte kaç aday trade var ve yapısal maskeler ne kadarını eliyor?
    Production davranışını değiştirmez; sadece log yazar.
    """
    # 1) Efektif güne göre (±iş günü) eşleşen trade'ler
    trades_on_date = [
        t
        for t in trades
        if getattr(t, "entry_date", None) is not None
        and trade_entry_matches_signal_day(
            t.entry_date,
            effective_date,
            entry_date_match_window_bdays,
        )
    ]
    logger.info(
        "Paper pipeline diag: effective_date=%s, trades_on_date=%d (total_trades=%d)",
        effective_date.date(),
        len(trades_on_date),
        len(trades),
    )

    if not trades_on_date:
        return

    # 2) Her ticker için maskeyi al
    entry_masks: Dict[str, pd.Series] = {}
    for ticker, df in data_with_filters.items():
        entry_masks[ticker] = _build_entry_mask_for_config(df, cfg)

    kept = 0
    rs_fails = 0
    mr_col_fails = 0
    trend_fails = 0

    for t in trades_on_date:
        df = data_with_filters.get(t.ticker)
        bd = pd.Timestamp(t.entry_date).normalize()
        if df is None or bd not in df.index:
            continue
        row = df.loc[bd]
        mask = entry_masks.get(t.ticker)
        allowed = bool(mask.get(bd, False)) if mask is not None else False
        if allowed:
            kept += 1
            continue

        # Basit sayım: hangi kolonlar false?
        if cfg.relative_strength in ("rs_3m_positive", "rs_6m_positive"):
            col = cfg.relative_strength
            if not bool(row.get(col, False)):
                rs_fails += 1
        if cfg.market_regime in ("spy_above_sma200", "qqq_above_sma200"):
            col = cfg.market_regime
            if not bool(row.get(col, False)):
                mr_col_fails += 1
        if cfg.trend_quality in (
            "close_above_sma50",
            "sma50_above_sma200",
            "close_above_sma50_and_sma50_above_sma200",
        ):
            col = {
                "close_above_sma50": "close_above_sma50",
                "sma50_above_sma200": "sma50_above_sma200",
                "close_above_sma50_and_sma50_above_sma200": "close_above_sma50_and_sma50_above_sma200",
            }[cfg.trend_quality]
            if not bool(row.get(col, False)):
                trend_fails += 1

    logger.info(
        "Paper pipeline diag: trades_on_date_before_mask=%d, kept_after_mask=%d, rs_fails=%d, mr_col_fails=%d, trend_fails=%d",
        len(trades_on_date),
        kept,
        rs_fails,
        mr_col_fails,
        trend_fails,
    )


def _update_paper_equity_tracker(
    output_dir: Path,
    state: List[Dict[str, Any]],
    data_with_filters: Dict[str, pd.DataFrame],
    effective_date: pd.Timestamp,
    spy_df: pd.DataFrame,
) -> None:
    """
    portfolio_value ve spy_value hesaplayıp paper_equity_tracker.csv'ye satır ekler.
    portfolio_value = cash + Σ(position_value); cash = initial - allocated, position_value = (1/max_positions)*capital*(today_price/entry_price).
    spy_value = 1.0 * (SPY_bugün / SPY_ilk_tarih); ilk tarih tracker'daki ilk satır veya bugün.
    """
    tracker_path = output_dir / PAPER_EQUITY_TRACKER_CSV
    output_dir.mkdir(parents=True, exist_ok=True)

    # Portföy değeri: eşit ağırlık (her pozisyon girişte initial_capital/max_positions kadar aldı)
    capital_per_slot = INITIAL_CAPITAL / MAX_POSITIONS
    cash = INITIAL_CAPITAL - capital_per_slot * len(state)
    position_sum = 0.0
    for pos in state:
        ticker = pos.get("ticker")
        entry_price = float(pos.get("entry_price", 0))
        if entry_price <= 0:
            continue
        df = data_with_filters.get(ticker)
        if df is None or effective_date not in df.index:
            # Fiyat yoksa entry fiyatıyla aynı kabul et (getiri 0)
            position_sum += capital_per_slot
            continue
        today_price = float(df.loc[effective_date]["Close"])
        position_sum += capital_per_slot * (today_price / entry_price)
    portfolio_value = round(cash + position_sum, 6)

    # SPY benchmark: tracker'daki ilk tarihin SPY kapanışına göre normalize (spy_value = 1.0 * bugün/ilk_gün)
    spy_value = 1.0
    if not spy_df.empty and "Close" in spy_df.columns:
        if isinstance(spy_df.index, pd.DatetimeIndex):
            spy_close = spy_df["Close"]
        elif "Date" in spy_df.columns:
            spy_close = spy_df.set_index(pd.to_datetime(spy_df["Date"]))["Close"]
        else:
            spy_close = spy_df["Close"]
        dates = spy_close.index
        try:
            if effective_date in dates:
                spy_today = float(spy_close.loc[effective_date])
            else:
                before = dates[dates <= effective_date]
                spy_today = float(spy_close.loc[before[-1]]) if len(before) > 0 else 1.0
            if tracker_path.exists() and tracker_path.stat().st_size > 0:
                existing = pd.read_csv(tracker_path)
                first_date = pd.Timestamp(existing["date"].iloc[0])
                if first_date in dates:
                    spy_first = float(spy_close.loc[first_date])
                else:
                    before_f = dates[dates <= first_date]
                    spy_first = float(spy_close.loc[before_f[-1]]) if len(before_f) > 0 else spy_today
                spy_value = round(1.0 * (spy_today / spy_first), 6)
            else:
                spy_value = 1.0
        except Exception:  # pylint: disable=broad-except
            spy_value = 1.0

    row = {
        "date": effective_date.strftime("%Y-%m-%d"),
        "portfolio_value": portfolio_value,
        "spy_value": spy_value,
    }
    # Aynı tarih için birden fazla satır yazmamak için: varsa o tarihi sil, sonra tek satır ekle.
    if tracker_path.exists() and tracker_path.stat().st_size > 0:
        try:
            existing = pd.read_csv(tracker_path)
            if "date" in existing.columns:
                existing["date"] = existing["date"].astype(str)
                existing = existing[existing["date"] != row["date"]]
            existing = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
            existing.to_csv(tracker_path, index=False)
        except Exception as e:  # pylint: disable=broad-except
            logger.warning("paper_equity_tracker güncellenemedi: %s", e)
            pd.DataFrame([row]).to_csv(tracker_path, index=False, header=True)
    else:
        pd.DataFrame([row]).to_csv(tracker_path, index=False, columns=["date", "portfolio_value", "spy_value"])
    logger.info(
        "paper_equity_tracker güncellendi (equity_updated_for_date=%s): %s (portfolio_value=%.4f, spy_value=%.4f)",
        row["date"],
        tracker_path,
        portfolio_value,
        spy_value,
    )


def _load_portfolio_state(state_dir: Path) -> List[Dict[str, Any]]:
    """portfolio_state.csv varsa yükler; yoksa veya boşsa boş liste."""
    path = state_dir / PORTFOLIO_STATE_CSV
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return []
    if df.empty:
        return []
    for col in ("ticker", "entry_date", "entry_price", "holding_days"):
        if col not in df.columns:
            logger.warning("portfolio_state.csv'de '%s' kolonu yok, boş state kullanılıyor.", col)
            return []
    return df.to_dict("records")


def _should_halt_new_trades(output_dir: Path) -> bool:
    """
    Basit risk engine kancası:
    - trade_history.csv'den return_pct okur
    - max_drawdown / son N trade ortalaması ile halt kararı verir
    """
    cfg = (_cfg.get("risk_engine") or {})
    if not bool(cfg.get("enabled", False)):
        return False
    history_path = Path(output_dir) / TRADE_HISTORY_CSV
    if not history_path.exists() or history_path.stat().st_size == 0:
        return False
    try:
        hist = pd.read_csv(history_path)
    except Exception:  # noqa: BLE001
        return False
    ret_col = None
    for c in ("return_pct", "realized_return"):
        if c in hist.columns:
            ret_col = c
            break
    if ret_col is None:
        return False
    returns = pd.to_numeric(hist[ret_col], errors="coerce").dropna().astype(float).tolist()
    if not returns:
        return False
    from .risk_engine import build_risk_engine_from_returns

    engine = build_risk_engine_from_returns(returns, cfg)
    halted = engine.should_stop_trading()
    if halted:
        logger.warning(
            "TRADING HALTED | drawdown=%.4f max_drawdown=%.4f returns=%d lookback=%d min_avg_return=%.4f",
            engine.compute_drawdown(),
            float(cfg.get("max_drawdown", 0.10)),
            len(engine.trade_returns),
            int(cfg.get("lookback_trades", 20)),
            float(cfg.get("min_avg_return", 0.0)),
        )
    return halted


def _resolve_next_execution_date_for_ticker(
    df: pd.DataFrame,
    signal_date: pd.Timestamp,
) -> Optional[pd.Timestamp]:
    """Sinyal gününden sonraki ilk işlem gününü döndürür."""
    if df is None or df.empty:
        return None
    idx = pd.DatetimeIndex(df.index).sort_values().unique()
    later = idx[idx > pd.Timestamp(signal_date)]
    if len(later) == 0:
        return None
    return pd.Timestamp(later[0])


def _resolve_entry_price(
    df: pd.DataFrame,
    signal_date: pd.Timestamp,
    execution_date: pd.Timestamp,
) -> float:
    """
    Entry fiyatı: T+1 Open -> T+1 Close -> T Close fallback.
    """
    if execution_date in df.index:
        row = df.loc[execution_date]
        op = row.get("Open")
        if pd.notna(op):
            return float(op)
        cp = row.get("Close")
        if pd.notna(cp):
            return float(cp)
    if signal_date in df.index:
        c0 = df.loc[signal_date].get("Close")
        if pd.notna(c0):
            return float(c0)
    return 0.0


def _should_exit_position(
    ticker: str,
    entry_date: pd.Timestamp,
    entry_price: float,
    holding_days_so_far: int,
    data_by_ticker: Dict[str, pd.DataFrame],
    effective_date: pd.Timestamp,
    stop_loss: float,
    exit_lookback: int,
) -> Tuple[bool, float, str]:
    """
    Bugünkü bara göre pozisyon çıkış tetiklenmiş mi?
    Önce stop_loss, sonra n_day_low / time_exit.
    """
    df = data_by_ticker.get(ticker)
    if df is None or effective_date not in df.index:
        # Veri yoksa çıkış yapma (pozisyonu koru)
        return False, 0.0, ""
    try:
        entry_idx = df.index.get_loc(entry_date)
    except KeyError:
        return False
    current_idx = df.index.get_loc(effective_date)
    if current_idx <= entry_idx:
        return False, 0.0, ""
    row = df.iloc[current_idx]
    low_price = float(row.get("Low", row.get("Close", 0)))
    close_price = float(row["Close"])
    bars_held = current_idx - entry_idx

    # 1) Koruyucu stop loss
    triggered, _ = check_protective_stop_loss(low_price, entry_price, stop_loss)
    if triggered:
        # Stop tetiklenirse exit_price olarak low_price, reason olarak "stop_loss" kullan.
        return True, low_price, "stop_loss"
    # 2) Discretionary: n_day_low_exit veya time_exit
    triggered, reason, _ = evaluate_discretionary_exit(
        EXIT_MODE,
        df,
        entry_idx,
        current_idx,
        entry_price,
        HOLDING_DAYS,
        exit_lookback=exit_lookback,
    )
    if triggered:
        exit_reason = reason or EXIT_MODE
        # Discretionary çıkışlarda exit_price olarak günün kapanışını kullan.
        return True, close_price, exit_reason
    return False, 0.0, ""


def _update_portfolio_state(
    state: List[Dict[str, Any]],
    data_by_ticker: Dict[str, pd.DataFrame],
    effective_date: pd.Timestamp,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Açık pozisyonlara exit kurallarını uygulayıp:
    - güncel holding_days ile kalan pozisyon listesini,
    - kapanan işlemler için closed_trades listesini döndürür.

    holding_days:
    - Her yeni işlem gününde bir artırılır (once per new trading day).
    - Aynı effective_date için tekrar çalıştırılırsa artırılmaz.
    """
    updated: List[Dict[str, Any]] = []
    closed_trades: List[Dict[str, Any]] = []
    incremented_count = 0
    for pos in state:
        ticker = pos.get("ticker")
        entry_date = pd.Timestamp(pos.get("entry_execution_date", pos["entry_date"]))
        entry_price = float(pos["entry_price"])
        prev_holding = int(pos.get("holding_days", 0))

        # Yeni gün mü? entry_date'ten ileriye geçtiysek holding_days'i +1 yap
        if effective_date > entry_date:
            holding_days_so_far = prev_holding + 1
            incremented_count += 1
        else:
            holding_days_so_far = prev_holding

        exit_triggered, exit_price, exit_reason = _should_exit_position(
            ticker,
            entry_date,
            entry_price,
            holding_days_so_far,
            data_by_ticker,
            effective_date,
            STOP_LOSS,
            EXIT_LOOKBACK,
        )
        if exit_triggered:
            return_pct = 0.0
            commission = float(pos.get("commission_pct", PAPER_COMMISSION_PCT))
            if entry_price > 0.0 and exit_price > 0.0:
                return_pct = (exit_price / entry_price) - 1.0 - commission
            closed_trades.append(
                {
                    "ticker": ticker,
                    "entry_date": entry_date.strftime("%Y-%m-%d"),
                    "exit_date": effective_date.strftime("%Y-%m-%d"),
                    "entry_price": float(entry_price),
                    "exit_price": float(exit_price),
                    "holding_days": int(holding_days_so_far),
                    "return_pct": float(round(return_pct, 6)),
                    "exit_reason": exit_reason,
                    "ranking_score": float(pos.get("ranking_score", 0.0)),
                    "breakout_strength": float(pos.get("breakout_strength", 0.0)),
                    "volume_ratio": float(pos.get("volume_ratio", 0.0)),
                    "rs_score": float(pos.get("rs_score", 0.5)),
                    "trend_strength": float(pos.get("trend_strength", 0.0)),
                }
            )
            logger.debug(
                "Closed trade: %s entry=%s exit=%s return=%.4f reason=%s",
                ticker,
                entry_date.strftime("%Y-%m-%d"),
                effective_date.strftime("%Y-%m-%d"),
                return_pct,
                exit_reason,
            )
            continue
        updated.append({
            "ticker": ticker,
            "signal_date": str(pos.get("signal_date", pos.get("entry_date", ""))),
            "entry_date": entry_date.strftime("%Y-%m-%d"),
            "entry_execution_date": entry_date.strftime("%Y-%m-%d"),
            "entry_price": entry_price,
            "holding_days": holding_days_so_far,
        })

    logger.info(
        "Paper pipeline: updated_positions_count=%d, incremented_holding_days=%d (effective_date=%s)",
        len(updated),
        incremented_count,
        effective_date.strftime("%Y-%m-%d"),
    )
    return updated, closed_trades


def _signals_to_today_format(
    signals: List[Dict[str, Any]],
    data_with_filters: Dict[str, pd.DataFrame],
    signal_date: pd.Timestamp,
    allocation_by_ticker: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[Dict[str, Any]]:
    """Sinyal listesinden signals_today satırları: ticker, entry_price, stop_loss, score."""
    rows: List[Dict[str, Any]] = []
    for s in signals:
        ticker = s.get("ticker")
        df = data_with_filters.get(ticker)
        if df is None or signal_date not in df.index:
            continue
        execution_date = _resolve_next_execution_date_for_ticker(df, signal_date)
        if execution_date is None:
            continue
        entry_raw = _resolve_entry_price(df, signal_date, execution_date)
        if entry_raw <= 0:
            continue
        close = float(df.loc[signal_date]["Close"])
        simulated_entry = round(entry_raw, 4)
        stop_level = close * (1.0 - STOP_LOSS)
        alloc = (allocation_by_ticker or {}).get(str(ticker), {})
        satir: Dict[str, Any] = {
            "ticker": ticker,
            "strategy_type": str(s.get("strategy_type", "breakout")),
            "signal_date": signal_date.strftime("%Y-%m-%d"),
            "entry_execution_date": execution_date.strftime("%Y-%m-%d"),
            "entry_price": simulated_entry,
            "stop_loss": round(stop_level, 4),
            "score": round(float(s.get("ranking_score", 0)), 4),
            "ranking_score": float(s.get("ranking_score", 0.0)),
            "breakout_strength": float(s.get("breakout_strength") or 0.0),
            "volume_ratio": float(s.get("volume_ratio") or 0.0),
            "rs_score": float(s.get("rs_score", 0.5)),
            "trend_strength": float(s.get("trend_strength") or 0.0),
            "portfolio_rank": int(alloc.get("portfolio_rank", 0)) if alloc else 0,
            "target_weight": float(alloc.get("target_weight", 0.0)) if alloc else 0.0,
            "target_capital": float(alloc.get("target_capital", 0.0)) if alloc else 0.0,
            "selection_reason": str(alloc.get("selection_reason", "")) if alloc else "",
            "commission_pct": PAPER_COMMISSION_PCT,
        }
        if s.get("confidence_level") is not None:
            satir["confidence_level"] = s.get("confidence_level")
        if s.get("weight_multiplier") is not None:
            satir["weight_multiplier"] = s.get("weight_multiplier")
        if s.get("execution_bucket") is not None:
            satir["execution_bucket"] = s.get("execution_bucket")
        if "probation_selected" in s:
            satir["probation_selected"] = s.get("probation_selected")
        if s.get("probation_weight") is not None:
            satir["probation_weight"] = s.get("probation_weight")
        if s.get("probation_capital") is not None:
            satir["probation_capital"] = s.get("probation_capital")
        rows.append(satir)
    return rows


def run_paper_trading_pipeline(
    ticker_file: str = str(TICKER_FILE_PATH),
    period: str = PERIOD,
    output_dir: Optional[Path] = None,
    as_of_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Pipeline: veri indir -> rejim hesapla -> sinyal üret -> sırala -> portföy güncelle -> çıktı yaz.
    Döner: {"signals_today": [...], "portfolio_state": [...], "effective_date": ...}
    """
    output_dir = Path(output_dir or DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    shadow_path = output_dir / SHADOW_REPORT_JSON
    shadow_tracker = ShadowTracker.from_json(shadow_path)

    # 1) Rejim serisi
    regime_path = _ensure_regime_series(period=period)

    # 2) Veri
    data = load_strategy_data(
        ticker_file,
        period=period,
        strategy_mode=STRATEGY_MODE,
        breakout_lookback=BREAKOUT_LOOKBACK,
        volume_spike_multiplier=VOLUME_SPIKE_MULTIPLIER,
    )
    if not data:
        raise ValueError("Paper pipeline: veri yüklenemedi.")
    data = filter_data_by_liquidity(data)
    if not data:
        raise ValueError("Paper pipeline: likidite filtresi sonrası evren boş.")
    _assert_required_columns(data)

    spy_df, qqq_df = _fetch_benchmarks(period)
    data_with_filters = _build_filter_columns(data, spy_df, qqq_df)
    effective_date = resolve_effective_signal_date(data_with_filters, as_of_date)
    logger.info(
        "Paper pipeline tarih: run_date=%s as_of=%s effective_date=%s entry_match_window_bdays=%d",
        pd.Timestamp.now().strftime("%Y-%m-%d"),
        as_of_date,
        effective_date.strftime("%Y-%m-%d"),
        ENTRY_DATE_MATCH_WINDOW_BDAY,
    )

    # 3) Mevcut portföy state'ini yükle ve exit kurallarıyla güncelle
    state = _load_portfolio_state(output_dir)
    state, closed_trades = _update_portfolio_state(state, data_with_filters, effective_date)
    logger.info("Paper pipeline: closed_trades=%d", len(closed_trades))

    # Kapanan işlemleri trade_history.csv'ye ekle
    if closed_trades:
        history_path = output_dir / TRADE_HISTORY_CSV
        df_new = pd.DataFrame(closed_trades)
        if history_path.exists() and history_path.stat().st_size > 0:
            try:
                existing_hist = pd.read_csv(history_path)
                existing_hist = pd.concat([existing_hist, df_new], ignore_index=True)
                existing_hist.to_csv(history_path, index=False)
            except Exception as e:  # pylint: disable=broad-except
                logger.warning("trade_history.csv güncellenemedi: %s", e)
                df_new.to_csv(history_path, index=False)
        else:
            df_new.to_csv(
                history_path,
                index=False,
                columns=[
                    "ticker",
                    "entry_date",
                    "exit_date",
                    "entry_price",
                    "exit_price",
                    "holding_days",
                    "return_pct",
                    "exit_reason",
                ],
            )
        for ct in closed_trades:
            shadow_tracker.close_trade(
                ticker=ct.get("ticker"),
                exit_date=ct.get("exit_date"),
                realized_return=ct.get("return_pct"),
            )
    open_tickers = {p["ticker"] for p in state}

    filter_diag_payload: Optional[Dict[str, Any]] = None

    # 4) Rejim filtresi: neutral_and_bullish değilse sinyal üretme
    if not allow_signal_generation_for_date(regime_path, effective_date, MARKET_REGIME_FILTER):
        regime_label = get_regime_label_for_date(effective_date, regime_series_path=regime_path)
        logger.info("Rejim bugün sinyal üretimine kapalı: %s (rejim=%s)", effective_date.date(), regime_label)
        signals_today_rows: List[Dict[str, Any]] = []
        fb_rejim: Dict[str, Any] = {
            "rejim_sinyal_uretimi_kapali": True,
            "initial": None,
            "after_entry_date_match": None,
            "after_trade_volume_spike": None,
            "after_has_bar_data": None,
            "after_regime_mask": None,
            "after_relative_strength": None,
            "after_trend": None,
            "after_volume": None,
            "after_bar_volume_spike": None,
            "after_structural_pipeline_raw_signals": None,
            "after_rank": None,
            "after_exclude_open_positions": None,
            "after_optional_entry_filters": None,
            "after_volume_filter_sma50_trend": None,
            "after_breakout_quality_close_sma20": None,
            "after_signal_quality_engine": None,
            "after_portfolio_construction": None,
            "after_risk_controls": None,
            "halt_new_trades": None,
            "final_signals_today": None,
        }
        _log_filter_breakdown(fb_rejim)
        filter_diag_payload = {
            "effective_date": str(effective_date.date()),
            "rejim_sinyal_uretimi_kapali": True,
            "filter_diagnostics": {
                "initial_candidates": None,
                "after_pead": None,
                "after_price": None,
                "after_relative_strength": None,
                "after_trend": None,
                "after_all_filters": None,
            },
            "filter_breakdown": fb_rejim,
            "debug_report": {"filter_breakdown": fb_rejim},
        }
    else:
        # 5) Efektif gün barında doğrudan sinyal (Trade üretmeden)
        cfg = FilterConfig(
            market_regime=MARKET_REGIME_FILTER,
            relative_strength=RELATIVE_STRENGTH_FILTER,
            trend_quality=TREND_QUALITY_FILTER,
        )
        at_paper = merge_adaptive_thresholds_config(_cfg.get("adaptive_thresholds"))
        ra_paper = merge_regime_adaptive_config(_cfg.get("regime_adaptive"))
        adaptive_paper_snap: Dict[str, Any] = {}
        regime_paper_snap: Dict[str, Any] = {}
        at_paper_pass: Optional[Dict[str, Any]] = None
        if at_paper.get("enabled"):
            at_paper_pass = dict(at_paper)
            at_paper_pass["regime_series_path"] = str(regime_path)
            at_paper_pass["market_regime_filter"] = MARKET_REGIME_FILTER
        use_ra_paper = bool(at_paper.get("enabled")) and bool(ra_paper.get("enabled"))
        ao_paper = merge_adaptive_online_config(_cfg.get("adaptive_online"))
        ad_paper_state = None
        online_thr_paper: Optional[Dict[str, Any]] = None
        if ao_paper.get("enabled"):
            ad_paper_state = load_adaptive_state(
                Path(str(ao_paper["state_path"])),
                max_history_days=int(ao_paper.get("max_history_days", 60)),
            )
            if ad_paper_state.last_thresholds:
                online_thr_paper = dict(ad_paper_state.last_thresholds)
        collect_ad_paper = at_paper_pass is not None or online_thr_paper is not None or bool(ao_paper.get("enabled"))
        regime_dbg_paper = use_ra_paper or bool(ao_paper.get("enabled"))
        raw_signals = build_signals_for_effective_date(
            data_with_filters,
            cfg,
            effective_date,
            STRATEGY_MODE,
            RANKING_MODE,
            REQUIRE_VOLUME_SPIKE,
            VOLUME_SPIKE_MULTIPLIER,
            MIN_BREAKOUT_STRENGTH,
            debug_bypass_structural=DEBUG_DISABLE_ALL_FILTERS,
            adaptive_thresholds_config=at_paper_pass,
            adaptive_debug=adaptive_paper_snap if collect_ad_paper else None,
            regime_adaptive_config=ra_paper if use_ra_paper else None,
            regime_thresholds_debug=regime_paper_snap if regime_dbg_paper else None,
            online_thresholds=online_thr_paper,
        )
        if ao_paper.get("enabled") and at_paper.get("enabled") and ad_paper_state is not None:
            update_online_thresholds(
                state=ad_paper_state,
                today_signals=raw_signals,
                adaptive_config=at_paper,
                regime_config=ra_paper,
                baseline_min_breakout_strength=MIN_BREAKOUT_STRENGTH,
                as_of_date=effective_date,
                smoothing_alpha=float(ao_paper.get("smoothing_alpha", 0.3)),
            )
            save_adaptive_state(ad_paper_state, Path(str(ao_paper["state_path"])))
        tier1_signals = signals_tradable_tier1_only(raw_signals)
        n_tier2 = sum(1 for s in raw_signals if int(s.get("tier", 1)) == TIER_2_CONDITIONAL)
        n_watch_t3 = sum(
            1 for s in raw_signals if int(s.get("tier", 1)) == TIER_3_WATCHLIST
        )
        diag_trades = [
            SimpleNamespace(
                ticker=s["ticker"],
                entry_date=pd.Timestamp(s["signal_date"]).normalize(),
                volume_spike=bool(s["volume_spike"]),
            )
            for s in tier1_signals
        ]
        logger.info(
            "Paper pipeline: effective_bar_signals tier1=%d tier2=%d tier3_watchlist=%d (tickers=%d)",
            len(tier1_signals),
            n_tier2,
            n_watch_t3,
            len(data_with_filters),
        )
        logger.info(
            "paper_filter_breakdown | initial_total=%d tier1=%d tier2=%d tier3_watchlist=%d",
            len(raw_signals),
            len(tier1_signals),
            n_tier2,
            n_watch_t3,
        )
        if tier1_signals:
            logger.info(
                "Paper pipeline: ham sinyal ticker ornekleri (ilk 12): %s",
                [s.get("ticker") for s in tier1_signals[:12]],
            )
        # Diyagnostik: yapısal zincir Trade benzeri nesnelerle (yalnızca ticker/entry_date/hacim)
        _diagnose_trades_for_date(
            diag_trades,
            data_with_filters,
            cfg,
            effective_date,
            entry_date_match_window_bdays=ENTRY_DATE_MATCH_WINDOW_BDAY,
        )

        diag = compute_filter_pipeline_diagnostics(
            data_with_filters,
            diag_trades,
            cfg,
            effective_date,
            require_volume_spike=REQUIRE_VOLUME_SPIKE,
            volume_spike_multiplier=VOLUME_SPIKE_MULTIPLIER,
            entry_date_match_window_bdays=ENTRY_DATE_MATCH_WINDOW_BDAY,
        )
        fd0 = diag.get("filter_diagnostics", {})
        logger.info(
            "Paper pipeline: ref_daily_csv pead=%s price=%s | aday=%s tarih=%s trade_hacim=%s veri=%s",
            fd0.get("after_pead"),
            fd0.get("after_price"),
            fd0.get("initial_candidates"),
            fd0.get("after_entry_date_match"),
            fd0.get("after_trade_volume_spike"),
            fd0.get("after_has_bar_data"),
        )
        logger.info(
            "Paper pipeline: yapisal rejim=%s rs=%s trend=%s bar_hacim=%s (tum_yapisal_son=%s)",
            fd0.get("after_regime_mask"),
            fd0.get("after_relative_strength"),
            fd0.get("after_trend"),
            fd0.get("after_bar_volume_spike"),
            fd0.get("after_all_filters"),
        )
        logger.info("Paper pipeline: filtre_dususleri %s", diag.get("drops"))

        if DEBUG_DISABLE_ALL_FILTERS:
            logger.warning(
                "Paper pipeline: filters.debug_disable_all=true — yapisal maske ve opsiyonel giris filtreleri atlaniyor",
            )

        logger.info(
            "Paper pipeline: raw_signals_after_structural_filters=%d",
            len(tier1_signals),
        )
        logger.info(
            "paper_filter_breakdown | after_structural_pipeline_raw_signals=%d",
            len(tier1_signals),
        )
        if tier1_signals:
            logger.info(
                "Paper pipeline: ham sinyal signal_date (entry bar) ornekleri: %s",
                [str(s.get("signal_date")) for s in tier1_signals[:12]],
            )
        ranked = rank_signals(tier1_signals)
        n_after_rank = len(ranked)
        logger.info(
            "Paper pipeline: ranked_signals=%d",
            n_after_rank,
        )

        # 5.1) Zaten portföyde olanları çıkar (duplicate exposure)
        ranked = [s for s in ranked if s.get("ticker") not in open_tickers]
        n_after_open = len(ranked)

        # 5.1b) Opsiyonel entry filtreleri (ranking sonrası, kalite öncesi)
        if DEBUG_DISABLE_ALL_FILTERS:
            n_after_entry_opt = len(ranked)
        else:
            ranked = _apply_optional_entry_filters(ranked, data_with_filters, effective_date)
            n_after_entry_opt = len(ranked)

        # 5.1b.1) Opsiyonel trend filtresi: Close > SMA50
        if DEBUG_DISABLE_ALL_FILTERS:
            n_after_sma50 = len(ranked)
        else:
            ranked = _apply_sma50_trend_filter(ranked, data_with_filters, effective_date)
            n_after_sma50 = len(ranked)

        # 5.1c) Breakout kalite filtresi: Close > SMA20
        if DEBUG_DISABLE_ALL_FILTERS:
            n_after_breakout_q = len(ranked)
        else:
            ranked = _apply_breakout_quality_filter(ranked, data_with_filters, effective_date)
            n_after_breakout_q = len(ranked)

        # 5.2) Kalite filtresi (opsiyonel)
        ranked_df = pd.DataFrame(ranked)
        if not ranked_df.empty:
            accepted_df, _, _ = evaluate_signal_quality(
                ranked_df,
                use_filter=USE_SIGNAL_QUALITY_FILTER,
                min_quality_score=MIN_QUALITY_SCORE,
            )
        else:
            accepted_df = ranked_df
        logger.info(
            "Paper pipeline: after_quality_filter=%d (use_filter=%s)",
            len(accepted_df),
            USE_SIGNAL_QUALITY_FILTER,
        )

        # 5.3) Portföy inşası: kapasite + diversifikasyon + tahsis
        slots_available = max(0, MAX_POSITIONS - len(state))
        pc_cfg = PortfolioConstructionConfig(
            use_portfolio_construction=USE_PORTFOLIO_CONSTRUCTION,
            max_positions=int(slots_available),
            available_capital=INITIAL_CAPITAL,
            allocation_mode=(
                ALLOCATION_SCORE_WEIGHTED
                if (PORTFOLIO_CONSTRUCTION_MODE or "").strip().lower() == ALLOCATION_SCORE_WEIGHTED
                else ALLOCATION_EQUAL_WEIGHT
            ),
            max_per_sector=int(PORTFOLIO_MAX_PER_SECTOR),
            min_quality_score=float(MIN_QUALITY_SCORE) if USE_SIGNAL_QUALITY_FILTER else 0.0,
        )
        constructed_df, summary = construct_portfolio(accepted_df, pc_cfg) if not accepted_df.empty else (accepted_df, {})

        if USE_PORTFOLIO_CONSTRUCTION:
            # Normal mod: sadece selected_flag=True olanlar portföye aday
            selected_df = constructed_df[constructed_df.get("selected_flag", False) == True] if not constructed_df.empty else constructed_df
        else:
            # Pasif mod: kapasite/diversifikasyon seçimleri uygulanmaz, accepted_df doğrudan geçer
            selected_df = accepted_df.head(slots_available).copy()

        logger.info(
            "Paper pipeline: after_portfolio_construction selected=%d (use_portfolio_construction=%s, slots_available=%d ile kırpıldı)",
            len(selected_df) if selected_df is not None else 0,
            USE_PORTFOLIO_CONSTRUCTION,
            slots_available,
        )
        allocation_by_ticker = {}
        if not selected_df.empty and "ticker" in selected_df.columns:
            for _, r in selected_df.iterrows():
                allocation_by_ticker[str(r.get("ticker"))] = {
                    "portfolio_rank": int(_safe_float(r.get("portfolio_rank", 0))),
                    "target_weight": float(_safe_float(r.get("target_weight", 0.0))),
                    "target_capital": float(_safe_float(r.get("target_capital", 0.0))),
                    "selection_reason": str(r.get("selection_reason", "")),
                }

        # 5.4) Risk / drawdown motoru: günlük karar
        risk_cfg = RiskDrawdownConfig(
            use_risk_drawdown_engine=True,
            max_drawdown_limit=-0.25,
            reduce_drawdown_threshold=-0.15,
            max_positions=MAX_POSITIONS,
        )
        risk_state = risk_decision_for_state_dir(output_dir, risk_cfg)
        risk_decision = risk_state["decision"]
        n_before_risk = len(selected_df) if selected_df is not None else 0
        if not selected_df.empty:
            before = len(selected_df)
            selected_df = apply_risk_controls(selected_df, risk_decision)
            # risk_blocked = True olanları trade etmeyeceğiz
            selected_df = selected_df[selected_df.get("risk_blocked", False) == False]
            logger.info(
                "Paper pipeline: after_risk_controls allowed=%d blocked=%d decision=%s",
                len(selected_df),
                before - len(selected_df),
                (risk_decision.get('risk_decision') if isinstance(risk_decision, dict) else None),
            )

        n_after_risk_step = len(selected_df) if selected_df is not None else 0

        # 5.5) signals_today çıktısı: seçilenler (risk sonrası)
        halt_blocked = _should_halt_new_trades(output_dir)
        if halt_blocked:
            selected_df = selected_df.iloc[0:0].copy()
        candidates = selected_df.to_dict("records") if not selected_df.empty else []
        signals_today_rows = _signals_to_today_format(candidates, data_with_filters, effective_date, allocation_by_ticker=allocation_by_ticker)
        tier2_probation_rows: List[Dict[str, Any]] = []
        if ENABLE_TIER2_PROBATION_EXECUTION and not halt_blocked:
            for row in signals_today_rows:
                row["execution_bucket"] = "tier1"
            t2_capital = float(INITIAL_CAPITAL) * float(TIER2_PROBATION_CAPITAL_FRACTION)
            if _ps_cfg.get("enabled") and _rt_cfg.get("enabled") and _rt_cfg.get("apply_to_tier2_probation"):
                _st_path = Path(BASELINE_CONFIG).resolve().parent.parent / str(
                    _ps_cfg.get("state_path", "data/portfolio_equity_state.json")
                )
                _st_paper = load_portfolio_equity_state(_st_path)
                _tr_paper = compute_risk_throttle(
                    equity_curve=_st_paper.equity_curve,
                    recent_returns=_st_paper.trade_returns,
                    config=_rt_cfg,
                )
                t2_capital *= float(_tr_paper.get("throttle_multiplier", 1.0))
            _ = TIER2_PROBATION_POSITION_SIZE_MODE
            prob_picks = PortfolioEngine.select_tier2_probation_positions(
                signals=list(raw_signals),
                max_positions=int(TIER2_PROBATION_MAX_POSITIONS),
                capital=t2_capital,
                dedupe_against_tier1=TIER2_PROBATION_DEDUPE_AGAINST_TIER1,
            )
            tier1_tickers_today = {str(c.get("ticker")) for c in candidates if c.get("ticker")}
            prob_picks = [
                p
                for p in prob_picks
                if str(p.get("ticker", "")) not in open_tickers
                and str(p.get("ticker", "")) not in tier1_tickers_today
            ]
            alloc_prob: Dict[str, Dict[str, Any]] = {}
            for idx, p in enumerate(prob_picks, start=1):
                tkr = str(p.get("ticker", ""))
                alloc_prob[tkr] = {
                    "portfolio_rank": idx,
                    "target_weight": float(p.get("probation_weight") or 0.0),
                    "target_capital": float(p.get("probation_capital") or 0.0),
                    "selection_reason": "tier2_probation",
                }
            tier2_probation_rows = _signals_to_today_format(
                prob_picks, data_with_filters, effective_date, allocation_by_ticker=alloc_prob
            )
            for r in tier2_probation_rows:
                r["execution_bucket"] = "tier2_probation"
                r["probation_selected"] = True
        signals_today_rows = signals_today_rows + tier2_probation_rows
        logger.info(
            "Paper pipeline: final_signals_today=%d (probation=%d)",
            len(signals_today_rows),
            len(tier2_probation_rows),
        )

        n_after_quality = len(accepted_df)
        n_after_portfolio_pre_risk = n_before_risk

        fd = dict(diag.get("filter_diagnostics", {}))
        fd.update(
            {
                "after_rank": n_after_rank,
                "after_exclude_open_positions": n_after_open,
                "after_optional_entry_filters": n_after_entry_opt,
                "after_volume_filter_sma50_trend": n_after_sma50,
                "after_breakout_quality_close_sma20": n_after_breakout_q,
                "after_signal_quality_engine": n_after_quality,
                "after_portfolio_construction": n_after_portfolio_pre_risk,
                "after_risk_controls": n_after_risk_step,
                "halt_new_trades": bool(halt_blocked),
                "final_signals_today": len(signals_today_rows),
            }
        )
        drops2 = dict(diag.get("drops", {}))
        drops2.update(
            {
                "open_positions_duplicate": n_after_rank - n_after_open,
                "optional_entry": n_after_open - n_after_entry_opt,
                "sma50_trend": n_after_entry_opt - n_after_sma50,
                "breakout_quality": n_after_sma50 - n_after_breakout_q,
                "signal_quality": n_after_breakout_q - n_after_quality,
                "portfolio_construction": n_after_quality - n_after_portfolio_pre_risk,
                "risk_controls": n_after_portfolio_pre_risk - n_after_risk_step,
                "halt_new_trades": n_after_risk_step - len(candidates),
            }
        )

        # Tek sözlükte tam zincir: yapısal (RS→trend→bar hacim) + sonraki pipeline (fd0 yukarıda)
        filter_breakdown: Dict[str, Any] = {
            "rejim_sinyal_uretimi_kapali": False,
            "initial": fd0.get("initial_candidates"),
            "after_pead_reference_csv": fd0.get("after_pead"),
            "after_price_reference_csv": fd0.get("after_price"),
            "after_entry_date_match": fd0.get("after_entry_date_match"),
            "after_trade_volume_spike": fd0.get("after_trade_volume_spike"),
            "after_has_bar_data": fd0.get("after_has_bar_data"),
            "after_regime_mask": fd0.get("after_regime_mask"),
            "after_relative_strength": fd0.get("after_relative_strength"),
            "after_trend": fd0.get("after_trend"),
            "after_bar_volume_spike": fd0.get("after_bar_volume_spike"),
            "after_volume": fd0.get("after_bar_volume_spike"),
            "after_structural_pipeline_raw_signals": len(tier1_signals),
            "after_rank": n_after_rank,
            "after_exclude_open_positions": n_after_open,
            "after_optional_entry_filters": n_after_entry_opt,
            "after_volume_filter_sma50_trend": n_after_sma50,
            "after_breakout_quality_close_sma20": n_after_breakout_q,
            "after_signal_quality_engine": n_after_quality,
            "after_portfolio_construction": n_after_portfolio_pre_risk,
            "after_risk_controls": n_after_risk_step,
            "halt_new_trades": bool(halt_blocked),
            "final_signals_today": len(signals_today_rows),
        }
        _log_filter_breakdown(filter_breakdown)

        filter_diag_payload = {
            "effective_date": str(effective_date.date()),
            "debug_disable_all": DEBUG_DISABLE_ALL_FILTERS,
            "filter_diagnostics": fd,
            "drops": drops2,
            "filter_breakdown": filter_breakdown,
            "debug_report": {"filter_breakdown": filter_breakdown},
        }
        logger.info(
            "Paper pipeline: son_asama rank=%s acik_poz=%s kalite=%s risk_son=%s",
            n_after_rank,
            n_after_open,
            len(accepted_df),
            len(candidates),
        )

        # 6) Yeni girişleri state'e ekle
        for row in signals_today_rows:
            kayit: Dict[str, Any] = {
                "ticker": row["ticker"],
                "signal_date": row.get("signal_date", effective_date.strftime("%Y-%m-%d")),
                "entry_date": row.get("entry_execution_date", effective_date.strftime("%Y-%m-%d")),
                "entry_execution_date": row.get("entry_execution_date", effective_date.strftime("%Y-%m-%d")),
                "entry_price": row["entry_price"],
                "ranking_score": float(row.get("ranking_score", 0.0)),
                "breakout_strength": float(row.get("breakout_strength", 0.0)),
                "volume_ratio": float(row.get("volume_ratio", 0.0)),
                "rs_score": float(row.get("rs_score", 0.5)),
                "trend_strength": float(row.get("trend_strength", 0.0)),
                "commission_pct": row.get("commission_pct", PAPER_COMMISSION_PCT),
                "holding_days": 0,
            }
            if row.get("execution_bucket") is not None:
                kayit["execution_bucket"] = row["execution_bucket"]
            if "probation_capital" in row and row.get("probation_capital") is not None:
                kayit["probation_capital"] = row.get("probation_capital")
            state.append(kayit)
            shadow_tracker.log_trade(
                ticker=row.get("ticker"),
                entry_date=row.get("entry_execution_date", row.get("signal_date", "")),
                expected_return=EXPECTED_RETURNS.get(str(row.get("strategy_type", "")).lower(), None),
                strategy_type=row.get("strategy_type"),
                confidence_level=row.get("confidence_level"),
            )

    # 7) Çıktıları yaz (boş olsa bile sütun başlıklarıyla)
    signals_path = output_dir / SIGNALS_TODAY_CSV
    signals_df = pd.DataFrame(signals_today_rows)
    if signals_df.empty:
        bos_sutunlar = [
            "ticker",
            "strategy_type",
            "signal_date",
            "entry_execution_date",
            "entry_price",
            "stop_loss",
            "score",
            "portfolio_rank",
            "target_weight",
            "target_capital",
            "selection_reason",
            "commission_pct",
        ]
        if ENABLE_TIER2_PROBATION_EXECUTION:
            bos_sutunlar.extend(
                ["execution_bucket", "probation_selected", "probation_weight", "probation_capital"]
            )
        signals_df = pd.DataFrame(columns=bos_sutunlar)
    signals_df.to_csv(signals_path, index=False)
    logger.info("signals_today.csv yazıldı: %s (%d sinyal)", signals_path, len(signals_today_rows))

    state_path = output_dir / PORTFOLIO_STATE_CSV
    state_df = pd.DataFrame(state)
    if state_df.empty:
        state_df = pd.DataFrame(
            columns=["ticker", "signal_date", "entry_date", "entry_execution_date", "entry_price", "commission_pct", "holding_days"]
        )
    state_df.to_csv(state_path, index=False)
    logger.info("portfolio_state.csv yazıldı: %s (%d pozisyon)", state_path, len(state))

    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    if filter_diag_payload is not None:
        diag_path = reports_dir / "filter_diagnostics.json"
        with open(diag_path, "w", encoding="utf-8") as f:
            json.dump(filter_diag_payload, f, ensure_ascii=False, indent=2)
        logger.info("filter_diagnostics.json yazildi: %s", diag_path)

    # 8) Performans takibi: paper_equity_tracker.csv (portfolio_value, spy_value)
    _update_paper_equity_tracker(output_dir, state, data_with_filters, effective_date, spy_df)
    shadow_tracker.save_report(shadow_path)

    # 9) Monitoring / diagnostics (opsiyonel ama varsayılan açık)
    monitor_cfg = PaperMonitorConfig(
        enable_paper_monitoring=True,
        recent_days_short=5,
        recent_days_long=20,
    )
    try:
        generate_daily_paper_trading_report(output_dir, monitor_cfg)
    except Exception as exc:  # pylint: disable=broad-except
        logger.warning("Paper trading monitor raporu üretilemedi: %s", exc)

    return {
        "effective_date": effective_date,
        "signals_today": signals_today_rows,
        "portfolio_state": state,
        "regime_path": str(regime_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper trading pipeline: günlük veri, rejim, sinyal ve portföy state.",
    )
    parser.add_argument("--ticker-file", type=str, default=str(TICKER_FILE_PATH))
    parser.add_argument("--period", type=str, default=PERIOD)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--as-of-date", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()
    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_DIR
    run_paper_trading_pipeline(
        ticker_file=args.ticker_file,
        period=args.period,
        output_dir=output_dir,
        as_of_date=args.as_of_date,
    )


if __name__ == "__main__":
    main()
