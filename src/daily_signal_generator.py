# -*- coding: utf-8 -*-
"""
Daily Signal Generator.

Canonical v2 stratejisi için seçilen tarihte (veya en son barda) hangi ticker'larda
geçerli giriş sinyali olduğunu üretir; sıralar ve CSV/rapor yazar.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
import yfinance as yf
from pandas.tseries.offsets import BDay

from config.paths import BASELINE_CONFIG, OUTPUTS_ROOT, PROJECT_ROOT

from .backtest import Trade, _breakout_strength_meets_minimum, get_all_candidate_trades
from .scoring import compute_ranking_score, score_signals
from .signals import (
    PEAD_TIER_ORDER,
    check_pead_signal,
    compute_pead_momentum_pct,
    compute_raw_signals_from_row,
    count_pead_vix_blocks_per_tier,
    detect_price_signals,
    entry_condition_met,
    resolve_pead_tier,
)
from .earnings_data import get_earnings_surprise
from .structural_filter_research import (
    FilterConfig,
    _build_entry_mask_for_config,
    _build_filter_columns,
    _fetch_benchmarks,
    build_entry_mask_components,
)
from .portfolio_backtest_runner import load_strategy_data
from .portfolio_engine import (
    PortfolioEngine,
    apply_tier2_probation_fields_to_tier2_signals,
    merge_risk_sizing_config,
)
from .utils import setup_logging
from .liquidity_filter import filter_data_by_liquidity
from .config_version import generate_config_hash, get_git_commit
from .execution_policy import format_expected_r_fields
from .debug_report import build_daily_debug_report, save_daily_debug_report
from .regime_engine import (
    get_current_regime_from_file,
    allow_signal_generation_for_date,
)
from .signal_quality_engine import evaluate_signal_quality
from .signal_quality_band import (
    assign_signal_quality_bands_to_dataframe,
    merge_signal_quality_band_config,
    summarize_signal_quality_bands,
)
from .portfolio_construction_engine import (
    PortfolioConstructionConfig,
    construct_portfolio,
    ALLOCATION_EQUAL_WEIGHT,
    ALLOCATION_SCORE_WEIGHTED,
)
from .signal_tier_diagnostics import (
    analyze_tier2_promotion_readiness,
    sort_tier_candidates,
    summarize_signal_tiers,
)
from .signal_tier_outcomes import FORWARD_OUTCOME_KEYS, merge_forward_outcomes_into_signal
from .tier2_shadow_portfolio import (
    apply_shadow_fields_to_tier2_signals,
    build_tier2_shadow_positions,
    compare_tier1_vs_tier2_shadow,
    simulate_tier2_shadow_portfolio,
)
from .adaptive_thresholds import (
    compute_adaptive_thresholds,
    compute_regime_adaptive_thresholds,
    get_effective_threshold,
)
from .regime_detection import detect_market_regime, regime_features_from_bar
from .adaptive_state import (
    AdaptiveThresholdState,
    load_adaptive_state,
    merge_adaptive_online_config,
    save_adaptive_state,
    update_online_thresholds,
)
from .strategy_risk_budget import merge_strategy_risk_budget_config
from .strategy_runner import (
    merge_meta_strategy_config,
    run_multi_strategy_day,
    tag_tier1_meta_capital,
)
from .portfolio_equity_state import (
    PortfolioEquityState,
    load_portfolio_equity_state,
    merge_portfolio_state_config,
    save_portfolio_equity_state,
)
from .risk_engine import merge_risk_engine_config
from .risk_throttle import compute_risk_throttle, merge_risk_throttle_config
from .execution_realism import merge_execution_realism_config

logger = logging.getLogger(__name__)


def _portfolio_state_path_resolved(ps_cfg: Mapping[str, Any]) -> Path:
    rel = str(ps_cfg.get("state_path", "data/portfolio_equity_state.json"))
    root = Path(BASELINE_CONFIG).resolve().parent.parent
    return (root / rel).resolve()


def resolve_risk_throttle_context(params: Dict[str, Any]) -> None:
    """params içine risk_throttle_snapshot, portfolio_state_snapshot ve throttle_result yazar."""
    rt = merge_risk_throttle_config(params.get("risk_throttle"))
    ps = merge_portfolio_state_config(params.get("portfolio_state"))
    params["risk_throttle"] = rt
    params["portfolio_state"] = ps
    if not ps.get("enabled"):
        params["portfolio_state_snapshot"] = {
            "enabled": False,
            "equity_points": 0,
            "recent_return_points": 0,
        }
        snap = compute_risk_throttle(
            equity_curve=None,
            recent_returns=None,
            config={**rt, "enabled": False},
        )
        params["risk_throttle_snapshot"] = snap
        params["throttle_result"] = snap
        return
    path = _portfolio_state_path_resolved(ps)
    st = load_portfolio_equity_state(path)
    params["_portfolio_equity_state_cache"] = st
    params["portfolio_state_snapshot"] = {
        "enabled": True,
        "equity_points": len(st.equity_curve),
        "recent_return_points": len(st.trade_returns),
    }
    if not rt.get("enabled"):
        snap = compute_risk_throttle(config={**rt, "enabled": False})
        params["risk_throttle_snapshot"] = snap
        params["throttle_result"] = snap
        return
    snap = compute_risk_throttle(
        equity_curve=st.equity_curve,
        recent_returns=st.trade_returns,
        config=rt,
    )
    params["risk_throttle_snapshot"] = snap
    params["throttle_result"] = snap


def probation_throttle_multiplier(params: Dict[str, Any]) -> float:
    rt = merge_risk_throttle_config(params.get("risk_throttle"))
    ps = merge_portfolio_state_config(params.get("portfolio_state"))
    if not ps.get("enabled") or not rt.get("enabled"):
        return 1.0
    if not rt.get("apply_to_tier2_probation"):
        return 1.0
    tr = params.get("risk_throttle_snapshot") or {}
    return float(tr.get("throttle_multiplier", 1.0))


def persist_portfolio_equity_state_bootstrap(params: Dict[str, Any], initial_capital: float) -> None:
    """İlk çalıştırmada equity eğrisini bootstrap eder (kaba güvenli)."""
    ps = merge_portfolio_state_config(params.get("portfolio_state"))
    if not ps.get("enabled"):
        return
    path = _portfolio_state_path_resolved(ps)
    st = params.get("_portfolio_equity_state_cache")
    if not isinstance(st, PortfolioEquityState):
        st = load_portfolio_equity_state(path)
    ic = float(initial_capital)
    if not st.equity_curve:
        st.add_equity_point(ic)
    save_portfolio_equity_state(st, path)

DEFAULT_REGIME_SERIES_PATH = Path("outputs/research_results/market_regime_series.csv")

# Sinyal kademeleri: yürütme yalnızca Tier 1; Tier 2 etiket; Tier 3 gözlem / dashboard
TIER_1_TRADABLE = 1
TIER_2_CONDITIONAL = 2
TIER_3_WATCHLIST = 3


@dataclass(frozen=True)
class _GateEvaluation:
    """Efektif bar için kapı durumu (Tier 1 = mevcut tradable zinciri ile bire bir)."""

    min_breakout_passed: bool
    entry_core_passed: bool
    structural_mask_passed: bool
    volume_gate_passed: bool
    raw_breakout: bool
    raw_volume_spike: bool
    breakout_confirmed: bool
    tradable_passed: bool
    reasons_failed: Tuple[str, ...]


def _safe_float_tier(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        if isinstance(v, float) and math.isnan(v):
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _tier2_conditional_eligible(gates: _GateEvaluation) -> bool:
    """
    Tier 2 (yalnız etiket): çekirdek + onay + ham breakout/hacim tamam;
    min breakout veya yapısal maske eksik (tradable değil).
    """
    if gates.tradable_passed:
        return False
    if not gates.entry_core_passed:
        return False
    if not gates.raw_volume_spike:
        return False
    if not gates.breakout_confirmed:
        return False
    if not gates.raw_breakout:
        return False
    if gates.min_breakout_passed and gates.structural_mask_passed:
        return False
    return True


def _tier2_conditional_tier_reason(gates: _GateEvaluation) -> str:
    min_f = not gates.min_breakout_passed
    st_f = not gates.structural_mask_passed
    if min_f and st_f:
        return "conditional_multiple_gate_fail"
    if min_f:
        return "conditional_min_breakout_failed"
    if st_f:
        return "conditional_structural_mask_failed"
    return "conditional_multiple_gate_fail"


def _tier_reason_watchlist(gates: _GateEvaluation) -> str:
    if gates.tradable_passed:
        return "tradable_full_pass"
    if gates.raw_breakout and gates.raw_volume_spike:
        if not gates.min_breakout_passed:
            return "watchlist_raw_ok_min_breakout_failed"
        if not gates.entry_core_passed:
            return "watchlist_raw_ok_entry_core_failed"
        if not gates.structural_mask_passed:
            return "watchlist_raw_ok_structural_mask_failed"
        if not gates.volume_gate_passed:
            return "watchlist_raw_ok_volume_gate_failed"
        return "watchlist_raw_ok_other_gate_failed"
    if gates.raw_breakout and not gates.raw_volume_spike:
        return "watchlist_breakout_without_volume_spike"
    if gates.raw_volume_spike and not gates.raw_breakout:
        return "watchlist_volume_spike_without_breakout"
    return "not_signal_like"


def _sort_signals_by_tier_and_score(signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sıra: Tier 1 → 2 → 3; aynı tier içinde ranking_score, breakout_strength, volume_ratio azalan."""

    def _key(s: Dict[str, Any]) -> Tuple[int, float, float, float, str]:
        tier = int(s.get("tier", 99))
        return (
            tier,
            -_safe_float_tier(s.get("ranking_score"), 0.0),
            -_safe_float_tier(s.get("breakout_strength"), 0.0),
            -_safe_float_tier(s.get("volume_ratio"), 0.0),
            str(s.get("ticker", "")),
        )

    return sorted(signals, key=_key)


def signals_tradable_tier1_only(signals: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Yürütme / sıralama / kalite: yalnızca Tier 1."""
    return [dict(s) for s in signals if int(s.get("tier", TIER_1_TRADABLE)) == TIER_1_TRADABLE]


CANONICAL_DEFAULTS: Dict[str, Any] = {
    "strategy_mode": "breakout_volume_momentum_exit_alpha_v1",
    "exit_mode": "n_day_low_exit",
    "breakout_lookback": 10,
    "volume_spike_multiplier": 1.2,
    "holding_days": 20,
    "stop_loss": 0.06,
    "exit_lookback": 20,
    "max_positions": 5,
    "position_sizing": "equal_weight",
    "ranking_mode": "combined_score",
    "market_regime_filter": "neutral_and_bullish",
    # RS artık varsayılan olarak sert filtre değil; skorlayıcı faktör
    "relative_strength_filter": "none",
    "trend_quality_filter": "none",
    "ticker_file": "data/tickers_nasdaq100.txt",
    "period": "5y",
    "use_signal_quality_filter": False,
    "min_quality_score": 0.5,
    "use_portfolio_construction": False,
    "portfolio_construction_mode": "equal_weight",
    "portfolio_max_per_sector": 2,
    "require_volume_spike": True,
    "include_tier2_shadow_portfolio": False,
    "tier2_shadow_max_positions": 5,
    "tier2_shadow_dedupe_against_tier1": True,
    "enable_tier2_probation_execution": False,
    "tier2_probation_max_positions": 2,
    "tier2_probation_capital_fraction": 0.1,
    "tier2_probation_position_size_mode": "equal_weight",
    "tier2_probation_dedupe_against_tier1": True,
    "portfolio_capital_for_probation": 1.0,
    "adaptive_thresholds": {
        "enabled": False,
        "lookback_days": 30,
        "min_samples": 50,
        "max_adjustment": 0.1,
        "target_metric": "ret_5d",
        "use_adaptive_for_tier1": False,
        "respect_regime_for_calibration": False,
        "confidence_floor": 0.3,
    },
    "regime_adaptive": {
        "enabled": False,
        "fallback_to_global": True,
        "min_samples_per_regime": 20,
    },
    "adaptive_online": {
        "enabled": False,
        "state_path": "data/adaptive_state.json",
        "max_history_days": 60,
        "smoothing_alpha": 0.3,
    },
    "meta_strategy": {"enabled": False},
    "strategies": [],
    "strategy_risk_budget": {
        "enabled": False,
        "min_strategy_weight": 0.1,
        "max_strategy_weight": 0.7,
        "smoothing_alpha": 0.4,
        "state_path": "data/strategy_weights_state.json",
    },
    "initial_capital": 100000.0,
    "risk_engine": {
        "enabled": False,
        "max_per_sector": 2,
        "max_similar_rs_gap": 0.1,
        "max_similar_trend_gap": 0.1,
        "max_same_reason": 2,
        "use_post_risk_weight_cap": False,
        "post_risk_max_weight_per_position": 0.35,
        "post_risk_cap_mode": "hard_cap",
    },
    "risk_sizing": {
        "enabled": False,
        "mode": "inverse_vol",
        "min_weight": 0.0,
        "max_weight": 1.0,
    },
    "risk_throttle": {
        "enabled": False,
        "mode": "drawdown_and_returns",
        "max_drawdown_limit": 0.08,
        "drawdown_reduction_floor": 0.35,
        "lookback_trades": 20,
        "min_recent_avg_return": -0.002,
        "recovery_avg_return": 0.003,
        "apply_to_tier2_probation": False,
    },
    "portfolio_state": {
        "enabled": False,
        "state_path": "data/portfolio_equity_state.json",
        "max_points": 500,
    },
    "signal_quality_band": {
        "enabled": False,
        "expand_observe_only": True,
        "core_min_quality_score": 0.65,
        "expand_min_quality_score": 0.5,
        "watch_floor_quality_score": 0.35,
        "expand_multiplier": 0.35,
    },
    # Yeni ad: `signal_quality_bands` (minimum invaziv: varsayılanlar legacy davranışla uyumlu).
    "signal_quality_bands": {
        "enabled": False,
        "expand_execution_enabled": False,
        "write_band_to_artifacts": True,
        "core_min_quality_score": 0.65,
        "expand_min_quality_score": 0.5,
        "watch_floor_quality_score": 0.35,
        "reject_floor_quality_score": 0.25,
        "expand_multiplier": 0.35,
    },
}


def load_require_volume_spike_from_baseline() -> bool:
    """configs/baseline.yaml signals.require_volume_spike (varsayılan True)."""
    try:
        with open(BASELINE_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        sig = cfg.get("signals") or {}
        return bool(sig.get("require_volume_spike", True))
    except Exception:  # noqa: BLE001
        return True


def _read_min_breakout_strength_from_baseline_yaml() -> Optional[float]:
    """Üst seviye çağrılar tarafından açık kullanım; baseline signals.min_breakout_strength."""
    try:
        with open(BASELINE_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        sig = cfg.get("signals") or {}
        v = sig.get("min_breakout_strength")
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError, OSError):
        return None


def load_entry_date_match_window_from_baseline() -> int:
    """configs/baseline.yaml signals.entry_date_match_window_bdays (varsayılan 1)."""
    try:
        with open(BASELINE_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        sig = cfg.get("signals") or {}
        return max(0, int(sig.get("entry_date_match_window_bdays", 1)))
    except Exception:  # noqa: BLE001
        return 1


def load_column_names_from_baseline() -> Dict[str, str]:
    """configs/baseline.yaml column_names bölümünü okur."""
    varsayilan = {
        "regime_pass": "market_regime_pass",
        "trend_quality": "trend_quality_pass",
        "relative_strength": "relative_strength_pass",
    }
    try:
        with open(BASELINE_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        cn = cfg.get("column_names") or {}
        if not isinstance(cn, dict):
            return varsayilan
        out = varsayilan.copy()
        for k in varsayilan.keys():
            v = cn.get(k)
            if isinstance(v, str) and v.strip():
                out[k] = v.strip()
        return out
    except Exception:  # noqa: BLE001
        return varsayilan


def load_pead_params_from_baseline() -> Dict[str, Any]:
    """configs/baseline.yaml pead_strategy bölümünü okur."""
    try:
        with open(BASELINE_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        pead = (cfg.get("pead_strategy") or {}).copy()
        if not isinstance(pead, dict):
            return {"enabled": False}
        return pead
    except Exception:  # noqa: BLE001
        return {"enabled": False}


def load_strategy_tiers_from_baseline() -> Optional[Dict[str, Any]]:
    """configs/baseline.yaml strategy_tiers bölümü; yoksa veya boşsa None."""
    try:
        with open(BASELINE_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        st = cfg.get("strategy_tiers")
        if not isinstance(st, dict) or not st:
            return None
        return st
    except Exception:  # noqa: BLE001
        return None


def load_price_action_from_baseline() -> Dict[str, Any]:
    """configs/baseline.yaml price_action bölümü."""
    try:
        with open(BASELINE_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        pa = cfg.get("price_action")
        if not isinstance(pa, dict):
            return {"enabled": False}
        return pa
    except Exception:  # noqa: BLE001
        return {"enabled": False}


def _price_action_weight_multiplier(confidence_level: str) -> float:
    if str(confidence_level).lower() == "low":
        return 0.5
    return 1.0


def _count_price_action_levels(signals_df: pd.DataFrame) -> Tuple[int, int, int]:
    """price_action: toplam, medium, low."""
    if signals_df is None or signals_df.empty or "strategy_type" not in signals_df.columns:
        return 0, 0, 0
    m = signals_df["strategy_type"].astype(str) == "price_action"
    if not bool(m.any()):
        return 0, 0, 0
    sub = signals_df.loc[m, "confidence_level"].astype(str)
    toplam = int(m.sum())
    orta = int((sub == "medium").sum())
    dusuk = int((sub == "low").sum())
    return toplam, orta, dusuk


def _collect_price_action_rows(
    data_with_filters: Dict[str, pd.DataFrame],
    effective_date: pd.Timestamp,
    price_action_params: Dict[str, Any],
    breakout_lookback: int,
    volume_spike_multiplier: float,
    market_regime: str,
    relative_strength: str,
    trend_quality: str,
    filtered_by_regime_count: int,
) -> List[Dict[str, Any]]:
    if not bool(price_action_params.get("enabled", False)):
        return []
    vm = float(price_action_params.get("volume_multiplier", 1.2))
    rsi_max = float(price_action_params.get("rsi_oversold_max", 30.0))
    cikti: List[Dict[str, Any]] = []
    for ticker, df_t in data_with_filters.items():
        try:
            # price_action satırları da aynı veri çerçevesinden türediği için,
            # ranking analizlerinde kullanılacak temel feature'ları mümkünse taşıyalım.
            # Bu, trading karar mantığını değiştirmez; yalnızca feature coverage'ı düzeltir.
            def _extract_features_for_date(df_in: pd.DataFrame, dt: pd.Timestamp) -> Dict[str, Any]:
                if df_in is None or df_in.empty:
                    return {"breakout_strength": None, "volume_ratio": None, "trend_strength": None}
                # effective_date timezone naif; index tz olabilir.
                idx = df_in.index
                key = dt
                if getattr(idx, "tz", None) is not None and getattr(key, "tzinfo", None) is None:
                    try:
                        key = pd.Timestamp(key).tz_localize(idx.tz)
                    except Exception:  # noqa: BLE001
                        key = dt
                try:
                    if key in df_in.index:
                        r = df_in.loc[key]
                        if hasattr(r, "iloc") and not isinstance(r, pd.Series):
                            r = r.iloc[-1]
                    else:
                        sub = df_in.loc[:key]
                        if sub.empty:
                            return {"breakout_strength": None, "volume_ratio": None, "trend_strength": None}
                        r = sub.iloc[-1]
                except Exception:  # noqa: BLE001
                    return {"breakout_strength": None, "volume_ratio": None, "trend_strength": None}
                out_f: Dict[str, Any] = {"breakout_strength": None, "volume_ratio": None, "trend_strength": None}
                for k in ("breakout_strength", "volume_ratio", "trend_strength"):
                    try:
                        v = r.get(k) if hasattr(r, "get") else None
                        out_f[k] = float(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else None
                    except Exception:  # noqa: BLE001
                        out_f[k] = None
                return out_f

            feat = _extract_features_for_date(df_t, effective_date)
            ham = detect_price_signals(
                df_t,
                signal_date=effective_date.date(),
                volume_multiplier=vm,
                rsi_oversold_max=rsi_max,
            )
            for s in ham:
                guven = str(s.get("confidence_level", "medium"))
                wm = _price_action_weight_multiplier(guven)
                alt = str(s.get("signal_subtype", ""))
                skor = 1.0 if guven == "medium" else 0.5
                cikti.append(
                    {
                        "signal_date": effective_date,
                        "ticker": ticker,
                        "ranking_score": skor,
                        "breakout_strength": feat.get("breakout_strength"),
                        "volume_ratio": feat.get("volume_ratio"),
                        "trend_strength": feat.get("trend_strength"),
                        "volume_spike": False,
                        "rs_score": None,
                        "market_regime_pass": True,
                        "relative_strength_pass": True,
                        "trend_quality_pass": True,
                        "suggested_priority_rank": None,
                        "strategy_version": "v2",
                        "strategy_type": "price_action",
                        "confidence_level": guven,
                        "weight_multiplier": wm,
                        "signal_subtype": alt,
                        "pead_tier": None,
                        "breakout_lookback": breakout_lookback,
                        "volume_spike_multiplier": volume_spike_multiplier,
                        "market_regime_filter": market_regime,
                        "relative_strength_filter": relative_strength,
                        "trend_quality_filter": trend_quality,
                        "filtered_by_regime_count": filtered_by_regime_count,
                        "bullish_only_active": market_regime == "bullish_only",
                    }
                )
        except Exception:  # noqa: BLE001
            continue
    return cikti


def _load_risk_vix_elevated_capital_params() -> Tuple[float, float]:
    """risk.vix elevated eşiği ve yüksek VIX'te sermaye çarpanı (baseline.yaml)."""
    try:
        with open(BASELINE_CONFIG, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        rv = (cfg.get("risk") or {}).get("vix") or {}
        eth = float(rv.get("elevated_threshold", 30.0))
        scale = float(rv.get("elevated_capital_scale", 0.5))
        return eth, scale
    except Exception:  # noqa: BLE001
        return 30.0, 0.5


def _capital_scale_from_vix(
    vix_opt: Optional[float],
    elevated_threshold: float,
    elevated_scale: float,
) -> float:
    """VIX elevated eşiğinin üstünde sermayeyi ölçekler; sinyalleri silmez."""
    if vix_opt is None:
        return 1.0
    if float(vix_opt) > float(elevated_threshold):
        return float(elevated_scale)
    return 1.0


def _count_pead_confidence_levels(signals_df: pd.DataFrame) -> Tuple[int, int, int]:
    """Günlük çıktıda PEAD satırlarını güven seviyesine göre sayar."""
    if signals_df is None or signals_df.empty:
        return 0, 0, 0
    if "strategy_type" not in signals_df.columns or "confidence_level" not in signals_df.columns:
        return 0, 0, 0
    m = signals_df["strategy_type"].astype(str) == "pead"
    if not bool(m.any()):
        return 0, 0, 0
    sub = signals_df.loc[m, "confidence_level"].astype(str)
    return (
        int((sub == "high").sum()),
        int((sub == "medium").sum()),
        int((sub == "low").sum()),
    )


def _get_vix_value_for_date(signal_date: pd.Timestamp, period: str = "1y") -> Optional[float]:
    """Verilen tarihe eşit/önceki en yakın VIX kapanışını döndürür."""
    try:
        df = yf.download("^VIX", period=period, progress=False, auto_adjust=True, threads=False)
    except Exception:  # noqa: BLE001
        return None
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance bazı ortamlarda MultiIndex döndürüyor: ('Close','^VIX') vb.
        df = df.droplevel(1, axis=1) if df.columns.nlevels > 1 else df
    if "Close" not in df.columns:
        return None
    ix = pd.to_datetime(df.index).tz_localize(None).normalize()
    t = pd.Timestamp(signal_date).normalize()
    mask = ix <= t
    if not bool(mask.any()):
        return None
    last_idx = int(mask.nonzero()[0][-1])
    try:
        return float(df["Close"].iloc[last_idx])
    except Exception:  # noqa: BLE001
        return None

# RS skorunun sıralamadaki ağırlığı (0–1 arası); kalan ağırlık mevcut ranking_score'a gider.
RS_RANKING_WEIGHT: float = 0.30
COLUMN_NAMES: Dict[str, str] = load_column_names_from_baseline()


def _assert_required_columns(data_by_ticker: Dict[str, pd.DataFrame]) -> None:
    """Backtest motorunun beklediği kolonların gerçekten var olduğunu doğrular."""
    required_cols = {"Close", "Volume", "SMA20", "SMA50", "RSI14", "PrevHigh20", "PrevAvgVolume20"}
    example_df = next(iter(data_by_ticker.values()))
    missing = required_cols - set(example_df.columns)
    if missing:
        raise RuntimeError(
            f"Günlük sinyal: indikatör şeması eksik, beklenen kolonlar yok: {sorted(missing)}. "
            "Bu kolonlar normalde indicators.enrich_with_indicators ve load_strategy_data üzerinden üretilmelidir."
        )


def trade_entry_matches_signal_day(
    entry_date: pd.Timestamp,
    signal_date: pd.Timestamp,
    window_bdays: int = 1,
) -> bool:
    """
    Aday trade giriş günü ile pipeline efektif gününü hizalar.
    window_bdays=0: yalnızca tam gün eşleşmesi; >0: ±window_bdays iş günü bandı.
    """
    e = pd.Timestamp(entry_date).normalize()
    s = pd.Timestamp(signal_date).normalize()
    if window_bdays <= 0:
        return e == s
    if e == s:
        return True
    lo = s - BDay(window_bdays)
    hi = s + BDay(window_bdays)
    return bool(lo <= e <= hi)


def resolve_effective_signal_date(
    data_by_ticker: Dict[str, pd.DataFrame],
    as_of_date: Optional[str],
) -> pd.Timestamp:
    """
    Efektif sinyal tarihi: tüm ticker'larda ortak takvimde, as_of'a kadar son işlem günü.
    Sistem tarihi yerine veriyle hizalı son bar kullanılır (as_of yoksa ortak son tarih).
    """
    if not data_by_ticker:
        raise ValueError("resolve_effective_signal_date: data_by_ticker boş")
    ortak: Optional[set] = None
    for df in data_by_ticker.values():
        kume = {pd.Timestamp(x).normalize() for x in df.index}
        ortak = kume if ortak is None else ortak & kume
    if ortak:
        tum_tarihler = sorted(ortak)
    else:
        ref = next(iter(data_by_ticker.values()))
        tum_tarihler = sorted({pd.Timestamp(x).normalize() for x in ref.index})
        logger.warning(
            "Ortak takvim kesişimi boş; tek referans ticker takvimi kullanılıyor (%d bar)",
            len(tum_tarihler),
        )
    if as_of_date is None:
        return pd.Timestamp(tum_tarihler[-1])
    hedef = pd.Timestamp(as_of_date).normalize()
    onceki = [d for d in tum_tarihler if d <= hedef]
    if not onceki:
        raise ValueError(f"Veri başlangıcından önce tarih istendi: {as_of_date}")
    return pd.Timestamp(onceki[-1])


def _data_clipped_to_effective_date(
    data_by_ticker: Dict[str, pd.DataFrame],
    effective_date: pd.Timestamp,
) -> Dict[str, pd.DataFrame]:
    """
    Günlük/paper aday üretimi: her seriyi effective_date'ye kadar (dahil) keser.
    İndeks monoton artan DatetimeIndex varsayılır; etiket yoksa loc yine de <= uç değerini seçer.
    """
    raw = pd.Timestamp(effective_date)
    if getattr(raw, "tzinfo", None) is not None:
        raw = raw.tz_convert("UTC")
    clip_naive = pd.Timestamp(raw.normalize().date())
    out: Dict[str, pd.DataFrame] = {}
    for ticker, df in data_by_ticker.items():
        if df is None or df.empty:
            continue
        idx = df.index
        if getattr(idx, "tz", None) is not None:
            clip_for_loc = pd.Timestamp(clip_naive.date()).tz_localize(idx.tz)
        else:
            clip_for_loc = clip_naive
        sub = df.loc[:clip_for_loc]
        if sub.empty:
            continue
        out[ticker] = sub
    return out


def compute_candidate_trades_for_signals(
    data_by_ticker: Dict[str, pd.DataFrame],
    strategy_mode: str,
    holding_days: int,
    stop_loss: float,
    volume_spike_multiplier: float,
    exit_mode: str,
    exit_lookback: int,
    ranking_mode: str,
    require_volume_spike: bool = True,
    min_breakout_strength: Optional[float] = None,
    effective_date: Optional[pd.Timestamp] = None,
) -> List[Trade]:
    """Mevcut backtest motoruyla aday trade listesi; effective_date verilirse veri o güne kadar kesilir."""
    data_in = (
        _data_clipped_to_effective_date(data_by_ticker, effective_date)
        if effective_date is not None
        else data_by_ticker
    )
    trades = get_all_candidate_trades(
        data_in,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        ranking_mode=ranking_mode,
        exit_mode=exit_mode,
        exit_lookback=exit_lookback,
        require_volume_spike=require_volume_spike,
        min_breakout_strength=min_breakout_strength,
    )
    return trades


def _compose_signal_row(
    *,
    ticker: str,
    bar_date: pd.Timestamp,
    row: Any,
    cfg: FilterConfig,
    ranking_mode: str,
    breakout: bool,
    volume_spike_b: bool,
    trend_confirmation: bool,
    rsi_oversold: bool,
    tier: int,
    tier_reason: str,
    failed_gates: Optional[List[str]] = None,
    market_spy_above_sma50: Optional[bool] = None,
) -> Dict[str, Any]:
    """Ortak sinyal alanları (Tier 1 / 2 / 3 için aynı gövde)."""
    pending = {
        "breakout": breakout,
        "volume_spike": volume_spike_b,
        "rsi_oversold": rsi_oversold,
        "trend_confirmation": trend_confirmation,
    }
    score_at_entry = score_signals(pending)
    breakout_strength = row.get("breakout_strength")
    volume_ratio = row.get("volume_ratio")
    trend_strength = row.get("trend_strength")
    rs_score = row.get("rs_score", 0.5)
    ranking_score = compute_ranking_score(
        ranking_mode,
        breakout_strength,
        volume_ratio,
        trend_strength,
        score_at_entry,
    )
    if market_spy_above_sma50 is not None:
        spy_eff = bool(market_spy_above_sma50)
    else:
        raw_spy = row.get("market_spy_above_sma50") if hasattr(row, "get") else None
        spy_eff = bool(raw_spy) if raw_spy is not None else True

    sig: Dict[str, Any] = {
        "signal_date": bar_date,
        "ticker": ticker,
        "ranking_score": ranking_score,
        "breakout_strength": breakout_strength,
        "volume_ratio": volume_ratio,
        "trend_strength": trend_strength,
        "volume_spike": volume_spike_b,
        "rs_score": rs_score,
        "market_spy_above_sma50": spy_eff,
        COLUMN_NAMES["regime_pass"]: _resolve_regime_pass(row, cfg.market_regime),
        COLUMN_NAMES["relative_strength"]: _resolve_relative_strength_pass(
            row, cfg.relative_strength
        ),
        COLUMN_NAMES["trend_quality"]: True,
        "tier": tier,
        "tier_reason": tier_reason,
    }
    if failed_gates is not None:
        sig["failed_gates"] = list(failed_gates)
    return sig


def _build_tier2_signal_row(
    *,
    ticker: str,
    bar_date: pd.Timestamp,
    row: Any,
    cfg: FilterConfig,
    ranking_mode: str,
    breakout: bool,
    volume_spike_b: bool,
    trend_confirmation: bool,
    rsi_oversold: bool,
    gates: _GateEvaluation,
    reasons_failed: List[str],
    market_spy_above_sma50: Optional[bool] = None,
) -> Dict[str, Any]:
    """Tier 2: yürütme yok; `_compose_signal_row` ile aynı alanlar."""
    return _compose_signal_row(
        ticker=ticker,
        bar_date=bar_date,
        row=row,
        cfg=cfg,
        ranking_mode=ranking_mode,
        breakout=breakout,
        volume_spike_b=volume_spike_b,
        trend_confirmation=trend_confirmation,
        rsi_oversold=rsi_oversold,
        tier=TIER_2_CONDITIONAL,
        tier_reason=_tier2_conditional_tier_reason(gates),
        failed_gates=list(reasons_failed),
        market_spy_above_sma50=market_spy_above_sma50,
    )


def merge_adaptive_thresholds_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """baseline / params adaptive_thresholds sözlüğünü tam şema ile birleştirir."""
    out: Dict[str, Any] = {
        "enabled": False,
        "lookback_days": 30,
        "min_samples": 50,
        "max_adjustment": 0.1,
        "target_metric": "ret_5d",
        "use_adaptive_for_tier1": False,
        "respect_regime_for_calibration": False,
        "confidence_floor": 0.3,
    }
    if isinstance(user, dict):
        out.update(user)
    return out


def _online_thresholds_active(online_thresholds: Optional[Mapping[str, Any]]) -> bool:
    if online_thresholds is None or not isinstance(online_thresholds, Mapping):
        return False
    g = online_thresholds.get("global")
    if isinstance(g, Mapping) and g.get("recommended_min_breakout_strength") is not None:
        return True
    return False


def _regime_pkg_from_online(online_thresholds: Mapping[str, Any]) -> Dict[str, Any]:
    keys = ("global", "bull", "bear", "sideways")
    gblk = online_thresholds.get("global")
    if not isinstance(gblk, dict):
        gblk = {}
    out: Dict[str, Any] = {}
    for k in keys:
        b = online_thresholds.get(k)
        out[k] = dict(b) if isinstance(b, dict) else dict(gblk)
    return out


def merge_regime_adaptive_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """baseline / params regime_adaptive sözlüğünü tam şema ile birleştirir."""
    out: Dict[str, Any] = {
        "enabled": False,
        "fallback_to_global": True,
        "min_samples_per_regime": 20,
    }
    if isinstance(user, Mapping):
        out.update(dict(user))
    return out


def _adaptive_calibration_trading_dates(
    data_with_filters: Dict[str, pd.DataFrame],
    effective_date: pd.Timestamp,
    lookback_days: int,
) -> List[pd.Timestamp]:
    """Veri indekslerinden efektif tarihe kadar son N takvim günü (benzersiz, eskiden yeniye)."""
    ed = pd.Timestamp(effective_date).normalize()
    if getattr(ed, "tzinfo", None) is not None:
        ed = ed.tz_convert("UTC").normalize()
    all_days: set = set()
    for df in data_with_filters.values():
        if df is None or df.empty:
            continue
        for ix in df.index:
            t = pd.Timestamp(ix).normalize()
            if getattr(t, "tzinfo", None) is not None:
                t = t.tz_convert("UTC").normalize()
            if t <= ed:
                all_days.add(t)
    sorted_desc = sorted(all_days, reverse=True)
    n = max(1, int(lookback_days))
    picked = sorted_desc[:n]
    return sorted(picked)


def build_signals_for_effective_date(
    data_with_filters: Dict[str, pd.DataFrame],
    cfg: FilterConfig,
    effective_date: pd.Timestamp,
    strategy_mode: str,
    ranking_mode: str,
    require_volume_spike: bool,
    volume_spike_multiplier: Optional[float],
    min_breakout_strength: Optional[float],
    debug_bypass_structural: bool = False,
    include_watchlist_tier3: bool = True,
    include_tier2_conditional: bool = True,
    include_forward_outcomes: bool = False,
    adaptive_thresholds_config: Optional[Mapping[str, Any]] = None,
    adaptive_debug: Optional[Dict[str, Any]] = None,
    regime_adaptive_config: Optional[Mapping[str, Any]] = None,
    regime_thresholds_debug: Optional[Dict[str, Any]] = None,
    online_thresholds: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Efektif tarih barında (Trade üretmeden) sinyal satırları.

    Tier 1: Önceki tradable zinciri ile aynı (sıra: min_breakout → entry_condition_met →
    yapısal maske → bar volume_spike tekrar).

    Tier 2 (isteğe bağlı, yalnız etiket): çekirdek + breakout_confirmed + ham breakout/hacim;
    min breakout veya yapısal maske eliyor; yürütme yok.

    Tier 3 (isteğe bağlı): raw breakout + raw volume_spike True iken tradable zincirde elenenler;
    yürütme zincirine sokulmaz (çağıran Tier 1 süzer).

    breakout_confirmed: ertesi bar varsa backtest ile aynı; yoksa aynı gün Close > PrevHigh20
    (entry_condition_met içinde moda göre kullanılır).

    include_forward_outcomes: True ise Tier 1/2/3 satırlarına ileriye dönük getiri / max yukarı-aşağı
    alanları eklenir (tarihsel analiz); günlük canlı akışta genelde False bırakılır.

    adaptive_thresholds_config: etkinse geçmiş günlerde outcome’lu sinyal toplanır; Tier 2/3 için
    önerilen min_breakout_strength uygulanır (Tier 1 varsayılan olarak statik; use_adaptive_for_tier1 ile açılır).
    adaptive_debug: verilirse compute_adaptive_thresholds çıktısı buraya yazılır.
    regime_adaptive_config: yalnız adaptive_thresholds.enabled ile birlikte; rejime göre eşik (varsayılan kapalı).
    regime_thresholds_debug: dolu dict verilirse global/bull/bear/sideways paketi buraya yazılır.
    online_thresholds: öncelik 1 — kalıcı çevrimiçi durumdan gelen global/rejim paketi (batch kalibrasyonu atlar).
    """
    raw_ed = pd.Timestamp(effective_date)
    if getattr(raw_ed, "tzinfo", None) is not None:
        raw_ed = raw_ed.tz_convert("UTC")
    bar_naive = pd.Timestamp(raw_ed.normalize().date())

    entry_masks: Dict[str, pd.Series] = {}
    for tk, dfr in data_with_filters.items():
        entry_masks[tk] = _build_entry_mask_for_config(dfr, cfg)

    at_cfg = merge_adaptive_thresholds_config(
        adaptive_thresholds_config if isinstance(adaptive_thresholds_config, Mapping) else None
    )
    ra_cfg = merge_regime_adaptive_config(
        regime_adaptive_config if isinstance(regime_adaptive_config, Mapping) else None
    )
    use_regime_adaptive = bool(at_cfg.get("enabled")) and bool(ra_cfg.get("enabled"))
    online_active = _online_thresholds_active(online_thresholds)
    regime_pkg: Optional[Dict[str, Any]] = None

    min_bs_t1: Optional[float] = min_breakout_strength
    min_bs_23: Optional[float] = min_breakout_strength
    if online_active:
        regime_pkg = _regime_pkg_from_online(online_thresholds)  # type: ignore[arg-type]
        gblk = regime_pkg["global"]
        if adaptive_debug is not None:
            adaptive_debug.clear()
            adaptive_debug.update(gblk)
        if regime_thresholds_debug is not None:
            regime_thresholds_debug.clear()
            regime_thresholds_debug.update(regime_pkg)
        rec_o = gblk.get("recommended_min_breakout_strength")
        if rec_o is not None:
            min_bs_23 = float(rec_o)
        if at_cfg.get("use_adaptive_for_tier1") and rec_o is not None:
            min_bs_t1 = float(rec_o)
    elif at_cfg.get("enabled"):
        cal_dates = _adaptive_calibration_trading_dates(
            data_with_filters,
            bar_naive,
            int(at_cfg.get("lookback_days", 30)),
        )
        respect = bool(at_cfg.get("respect_regime_for_calibration", False))
        rpath = at_cfg.get("regime_series_path")
        mreg = at_cfg.get("market_regime_filter")
        hist_acc: List[Dict[str, Any]] = []
        for d in cal_dates:
            if (
                respect
                and rpath is not None
                and mreg
                and str(mreg) in ("bullish_only", "neutral_and_bullish")
            ):
                try:
                    if not allow_signal_generation_for_date(Path(str(rpath)), d, str(mreg)):
                        continue
                except Exception:  # noqa: BLE001
                    pass
            hist_acc.extend(
                build_signals_for_effective_date(
                    data_with_filters,
                    cfg,
                    d,
                    strategy_mode,
                    ranking_mode,
                    require_volume_spike,
                    volume_spike_multiplier,
                    min_breakout_strength,
                    debug_bypass_structural,
                    include_watchlist_tier3,
                    include_tier2_conditional,
                    True,
                    adaptive_thresholds_config=None,
                    adaptive_debug=None,
                    regime_adaptive_config=None,
                    regime_thresholds_debug=None,
                    online_thresholds=None,
                )
            )
        if use_regime_adaptive:
            regime_pkg = compute_regime_adaptive_thresholds(
                signals=hist_acc,
                lookback_days=int(at_cfg.get("lookback_days", 30)),
                min_samples=int(at_cfg.get("min_samples", 50)),
                min_samples_per_regime=int(ra_cfg.get("min_samples_per_regime", 20)),
                baseline_min_breakout_strength=min_breakout_strength,
                target_metric=str(at_cfg.get("target_metric", "ret_5d")),
                max_adjustment=float(at_cfg.get("max_adjustment", 0.1)),
                as_of_date=bar_naive,
                confidence_floor=float(at_cfg.get("confidence_floor", 0.3)),
            )
            gblk = regime_pkg["global"]
            if adaptive_debug is not None:
                adaptive_debug.clear()
                adaptive_debug.update(gblk)
            if regime_thresholds_debug is not None:
                regime_thresholds_debug.clear()
                regime_thresholds_debug.update(
                    {
                        "global": gblk,
                        "bull": regime_pkg["bull"],
                        "bear": regime_pkg["bear"],
                        "sideways": regime_pkg["sideways"],
                    }
                )
            rec = gblk.get("recommended_min_breakout_strength")
            if rec is not None:
                min_bs_23 = float(rec)
            if at_cfg.get("use_adaptive_for_tier1") and rec is not None:
                min_bs_t1 = float(rec)
        else:
            ath = compute_adaptive_thresholds(
                signals=hist_acc,
                lookback_days=int(at_cfg.get("lookback_days", 30)),
                min_samples=int(at_cfg.get("min_samples", 50)),
                baseline_min_breakout_strength=min_breakout_strength,
                target_metric=str(at_cfg.get("target_metric", "ret_5d")),
                max_adjustment=float(at_cfg.get("max_adjustment", 0.1)),
                as_of_date=bar_naive,
                confidence_floor=float(at_cfg.get("confidence_floor", 0.3)),
            )
            if adaptive_debug is not None:
                adaptive_debug.clear()
                adaptive_debug.update(ath)
            rec = ath.get("recommended_min_breakout_strength")
            if rec is not None:
                min_bs_23 = float(rec)
            if at_cfg.get("use_adaptive_for_tier1"):
                min_bs_t1 = float(rec) if rec is not None else min_bs_t1

    out: List[Dict[str, Any]] = []

    def _make_signal_row(
        *,
        ticker: str,
        bar_date: pd.Timestamp,
        row: Any,
        rs: Dict[str, Any],
        breakout: bool,
        volume_spike_b: bool,
        trend_confirmation: bool,
        rsi_oversold: bool,
        tier: int,
        tier_reason: str,
        failed_gates: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        spy_u = row.get("market_spy_above_sma50") if hasattr(row, "get") else None
        if spy_u is None:
            spy_u = rs.get("market_spy_above_sma50", True)
        return _compose_signal_row(
            ticker=ticker,
            bar_date=bar_date,
            row=row,
            cfg=cfg,
            ranking_mode=ranking_mode,
            breakout=breakout,
            volume_spike_b=volume_spike_b,
            trend_confirmation=trend_confirmation,
            rsi_oversold=rsi_oversold,
            tier=tier,
            tier_reason=tier_reason,
            failed_gates=failed_gates,
            market_spy_above_sma50=bool(spy_u),
        )

    for ticker, df in data_with_filters.items():
        if df is None or df.empty:
            continue
        idx = df.index
        if getattr(idx, "tz", None) is not None:
            lookup = pd.Timestamp(bar_naive.date()).tz_localize(idx.tz)
        else:
            lookup = bar_naive
        if lookup not in df.index:
            continue
        loc = df.index.get_loc(lookup)
        if isinstance(loc, slice):
            _start, stop, _step = loc.indices(len(df))
            i = stop - 1
        elif isinstance(loc, (int, np.integer)):
            i = int(loc)
        else:
            nz = np.flatnonzero(np.asarray(loc, dtype=bool))
            if nz.size == 0:
                continue
            i = int(nz[-1])

        row = df.iloc[i]
        tomorrow_row = df.iloc[i + 1] if i + 1 < len(df) else None

        rs = compute_raw_signals_from_row(row, volume_spike_multiplier=volume_spike_multiplier)
        breakout = bool(rs["breakout"])
        volume_spike_b = bool(rs["volume_spike"])
        trend_confirmation = bool(rs["trend_confirmation"])
        rsi_oversold = bool(rs["rsi_oversold"])

        breakout_confirmed = False
        if breakout and pd.notna(row.get("PrevHigh20")):
            ref = float(row["PrevHigh20"])
            if tomorrow_row is not None:
                breakout_confirmed = float(tomorrow_row["Close"]) > ref
            else:
                breakout_confirmed = float(row["Close"]) > ref

        rfeat = regime_features_from_bar(row, rs)
        rlab = detect_market_regime(row=rfeat)
        bl_thr = float(min_breakout_strength) if min_breakout_strength is not None else None

        if min_breakout_strength is None:
            min_ok_23 = _breakout_strength_meets_minimum(row, None)
        elif regime_pkg is not None and bl_thr is not None and (online_active or use_regime_adaptive):
            eff_23 = get_effective_threshold(
                regime=rlab,
                thresholds=regime_pkg,
                baseline_min_breakout_strength=bl_thr,
                fallback_to_global=bool(ra_cfg.get("fallback_to_global", True)),
            )
            min_ok_23 = _breakout_strength_meets_minimum(row, eff_23)
        else:
            min_ok_23 = _breakout_strength_meets_minimum(row, min_bs_23)

        if min_breakout_strength is None:
            min_ok_t1 = _breakout_strength_meets_minimum(row, None)
        elif (
            at_cfg.get("use_adaptive_for_tier1")
            and regime_pkg is not None
            and bl_thr is not None
            and (online_active or use_regime_adaptive)
        ):
            eff_t1 = get_effective_threshold(
                regime=rlab,
                thresholds=regime_pkg,
                baseline_min_breakout_strength=bl_thr,
                fallback_to_global=bool(ra_cfg.get("fallback_to_global", True)),
            )
            min_ok_t1 = _breakout_strength_meets_minimum(row, eff_t1)
        else:
            min_ok_t1 = _breakout_strength_meets_minimum(row, min_bs_t1)

        entry_ok = entry_condition_met(
            breakout,
            volume_spike_b,
            trend_confirmation,
            strategy_mode,
            price_above_sma50=rs.get("price_above_sma50", False),
            breakout_confirmed=breakout_confirmed,
            low_vol_ok=rs.get("low_vol_ok", False),
            semis_cycle_bull=rs.get("semis_cycle_bull", False),
            smh_above_sma50=rs.get("smh_above_sma50", False),
            spy_above_sma200=rs.get("spy_above_sma200", False),
            market_spy_above_sma50=rs.get("market_spy_above_sma50", True),
            vol_tradeable=rs.get("vol_tradeable", True),
            alpha_quality_pass=rs.get("alpha_quality_pass", True),
            pead_v1_entry=rs.get("pead_v1_entry", False),
            require_volume_spike=require_volume_spike,
        )
        mask_series = entry_masks.get(ticker)
        mask_ok = debug_bypass_structural or (
            mask_series is not None and bool(mask_series.get(lookup, False))
        )
        vol_gate = (not require_volume_spike) or bool(rs.get("volume_spike"))

        tradable = bool(min_ok_t1 and entry_ok and mask_ok and vol_gate)

        reasons_failed: List[str] = []
        if not breakout:
            reasons_failed.append("raw_breakout_failed")
        if require_volume_spike and not volume_spike_b:
            reasons_failed.append("raw_volume_spike_failed")
        if not min_ok_t1:
            reasons_failed.append("min_breakout_strength_failed")
        if not entry_ok:
            reasons_failed.append("entry_core_failed")
        if not debug_bypass_structural and not mask_ok:
            reasons_failed.append("structural_mask_failed")
        if require_volume_spike and not bool(rs.get("volume_spike")):
            reasons_failed.append("bar_volume_spike_failed")

        bar_lbl = row.name
        bar_date = pd.Timestamp(bar_lbl)
        if getattr(bar_date, "tzinfo", None) is not None:
            bar_date = bar_date.tz_convert("UTC")
        bar_date = pd.Timestamp(bar_date.normalize().date())

        gates = _GateEvaluation(
            min_breakout_passed=min_ok_23,
            entry_core_passed=entry_ok,
            structural_mask_passed=mask_ok,
            volume_gate_passed=vol_gate,
            raw_breakout=breakout,
            raw_volume_spike=volume_spike_b,
            breakout_confirmed=breakout_confirmed,
            tradable_passed=tradable,
            reasons_failed=tuple(reasons_failed),
        )

        if tradable:
            sig = _make_signal_row(
                ticker=ticker,
                bar_date=bar_date,
                row=row,
                rs=rs,
                breakout=breakout,
                volume_spike_b=volume_spike_b,
                trend_confirmation=trend_confirmation,
                rsi_oversold=rsi_oversold,
                tier=TIER_1_TRADABLE,
                tier_reason="tradable_full_pass",
            )
            if include_forward_outcomes:
                sig = merge_forward_outcomes_into_signal(sig, df)
            out.append(sig)
            continue

        if include_tier2_conditional and _tier2_conditional_eligible(gates):
            spy_t2 = row.get("market_spy_above_sma50") if hasattr(row, "get") else None
            if spy_t2 is None:
                spy_t2 = rs.get("market_spy_above_sma50", True)
            sig = _build_tier2_signal_row(
                ticker=ticker,
                bar_date=bar_date,
                row=row,
                cfg=cfg,
                ranking_mode=ranking_mode,
                breakout=breakout,
                volume_spike_b=volume_spike_b,
                trend_confirmation=trend_confirmation,
                rsi_oversold=rsi_oversold,
                gates=gates,
                reasons_failed=list(reasons_failed),
                market_spy_above_sma50=bool(spy_t2),
            )
            if include_forward_outcomes:
                sig = merge_forward_outcomes_into_signal(sig, df)
            out.append(sig)
            continue

        if include_watchlist_tier3 and breakout and volume_spike_b:
            sig = _make_signal_row(
                ticker=ticker,
                bar_date=bar_date,
                row=row,
                rs=rs,
                breakout=breakout,
                volume_spike_b=volume_spike_b,
                trend_confirmation=trend_confirmation,
                rsi_oversold=rsi_oversold,
                tier=TIER_3_WATCHLIST,
                tier_reason=_tier_reason_watchlist(gates),
                failed_gates=list(reasons_failed),
            )
            if include_forward_outcomes:
                sig = merge_forward_outcomes_into_signal(sig, df)
            out.append(sig)

    return _sort_signals_by_tier_and_score(out)


def _resolve_regime_pass(row: Dict[str, Any], regime_filter: str) -> bool:
    """
    Rejim filtresi geçip geçmediğini güvenli şekilde hesaplar.
    - regime_filter "none" ise her zaman True döner.
    - regime_filter bir kolon adıysa ve row'da varsa o kolonun bool değerini döner.
    - Kolon row'da yoksa False döner ve bir kez uyarı loglar.
    """
    if regime_filter == "none":
        return True
    if regime_filter in row:
        return bool(row[regime_filter])
    logger.warning(
        "market_regime_pass hesaplanamadı: '%s' kolonu satırda yok. "
        "False döndürülüyor. Dataframe kolonlarını kontrol et.",
        regime_filter,
    )
    return False


def _resolve_relative_strength_pass(row: Dict[str, Any], relative_strength_filter: str) -> bool:
    """
    Relative strength filtresi geçişini güvenli hesaplar.
    - none ise True
    - kolon varsa kolon bool değeri
    - kolon yoksa warning + False (fail-closed)
    """
    if relative_strength_filter == "none":
        return True
    if relative_strength_filter in row:
        return bool(row.get(relative_strength_filter))
    logger.warning(
        "relative_strength kolonu bulunamadi: %s — sinyal reddedildi",
        relative_strength_filter,
    )
    return False


def _pead_price_counts_from_daily_csv(signal_date: pd.Timestamp) -> Dict[str, int]:
    """Günlük sinyal CSV (PEAD / fiyat) referans sayıları — paper breakout zincirinden bağımsız."""
    path = OUTPUTS_ROOT / "daily_signals.csv"
    if not path.exists():
        return {"pead": 0, "price_action": 0}
    try:
        df = pd.read_csv(path)
        if df.empty or "signal_date" not in df.columns:
            return {"pead": 0, "price_action": 0}
        df["signal_date"] = pd.to_datetime(df["signal_date"], errors="coerce")
        day = df[df["signal_date"].dt.normalize() == pd.Timestamp(signal_date).normalize()]
        if "strategy_type" not in day.columns:
            return {"pead": 0, "price_action": 0}
        st = day["strategy_type"].astype(str).str.lower()
        return {
            "pead": int((st == "pead").sum()),
            "price_action": int((st == "price_action").sum()),
        }
    except Exception:  # noqa: BLE001
        logger.warning("daily_signals.csv okunamadi; PEAD/fiyat referans sayilari 0")
        return {"pead": 0, "price_action": 0}


def compute_filter_pipeline_diagnostics(
    data_with_filters: Dict[str, pd.DataFrame],
    trades: List[Trade],
    cfg: FilterConfig,
    signal_date: pd.Timestamp,
    require_volume_spike: bool,
    volume_spike_multiplier: Optional[float],
    entry_date_match_window_bdays: int = 1,
) -> Dict[str, Any]:
    """
    Yapısal filtre zinciri için adım adım sayımlar (paper / canonical ile uyumlu sıra).
    PEAD ve fiyat sayıları outputs/daily_signals.csv üzerinden yalnızca referanstır
    (paper breakout adaylarını doğrudan filtrelemez).
    """
    ref = _pead_price_counts_from_daily_csv(signal_date)
    initial_candidates = len(trades)
    on_date = [
        t
        for t in trades
        if trade_entry_matches_signal_day(t.entry_date, signal_date, entry_date_match_window_bdays)
    ]

    components: Dict[str, Dict[str, pd.Series]] = {}
    for ticker, df in data_with_filters.items():
        components[ticker] = build_entry_mask_components(df, cfg)

    after_entry_date = len(on_date)
    after_trade_vol = [t for t in on_date if (not require_volume_spike) or bool(t.volume_spike)]
    n_after_trade_vol = len(after_trade_vol)

    after_data: List[Trade] = []
    for t in after_trade_vol:
        df = data_with_filters.get(t.ticker)
        bd = pd.Timestamp(t.entry_date).normalize()
        if df is not None and bd in df.index:
            after_data.append(t)
    n_after_data = len(after_data)

    def _pass(t: Trade, key: str) -> bool:
        bd = pd.Timestamp(t.entry_date).normalize()
        comp = components.get(t.ticker)
        if comp is None:
            return False
        return bool(comp[key].get(bd, False))

    after_regime = [t for t in after_data if _pass(t, "regime")]
    after_rs = [t for t in after_regime if _pass(t, "relative_strength")]
    after_trend = [t for t in after_rs if _pass(t, "trend_quality")]
    after_combined_direct = [t for t in after_data if _pass(t, "combined")]

    after_bar_vol: List[Trade] = []
    for t in after_trend:
        df = data_with_filters.get(t.ticker)
        if df is None:
            continue
        bd = pd.Timestamp(t.entry_date).normalize()
        if bd not in df.index:
            continue
        row = df.loc[bd]
        bar_flags = compute_raw_signals_from_row(row, volume_spike_multiplier=volume_spike_multiplier)
        if require_volume_spike and not bool(bar_flags.get("volume_spike")):
            continue
        after_bar_vol.append(t)
    n_after_bar = len(after_bar_vol)

    fd = {
        "initial_candidates": initial_candidates,
        "after_pead": ref["pead"],
        "after_price": ref["price_action"],
        "after_entry_date_match": after_entry_date,
        "after_trade_volume_spike": n_after_trade_vol,
        "after_has_bar_data": n_after_data,
        "after_regime_mask": len(after_regime),
        "after_relative_strength": len(after_rs),
        "after_trend": len(after_trend),
        "after_structural_combined_direct": len(after_combined_direct),
        "after_bar_volume_spike": n_after_bar,
        "after_all_filters": n_after_bar,
    }

    drops = {
        "entry_date_mismatch": initial_candidates - after_entry_date,
        "trade_volume_spike": after_entry_date - n_after_trade_vol,
        "missing_bar_or_data": n_after_trade_vol - n_after_data,
        "regime": n_after_data - len(after_regime),
        "relative_strength": len(after_regime) - len(after_rs),
        "trend_quality": len(after_rs) - len(after_trend),
        "structural_mismatch_sequential_vs_combined": abs(len(after_trend) - len(after_combined_direct)),
        "bar_volume_spike": len(after_trend) - n_after_bar,
    }

    logger.info(
        "Filtre tanisi: aday=%s tarih_eslesen=%s hacim_trade=%s veri=%s rejim=%s rs=%s trend=%s bar_hacim=%s",
        initial_candidates,
        after_entry_date,
        n_after_trade_vol,
        n_after_data,
        len(after_regime),
        len(after_rs),
        len(after_trend),
        n_after_bar,
    )
    return {"filter_diagnostics": fd, "drops": drops}


def filter_valid_signals_for_date(
    data_with_filters: Dict[str, pd.DataFrame],
    trades: List[Trade],
    cfg: FilterConfig,
    signal_date: pd.Timestamp,
    ranking_mode: str,
    require_volume_spike: bool = True,
    volume_spike_multiplier: Optional[float] = None,
    debug_bypass_structural: bool = False,
    entry_date_match_window_bdays: int = 1,
) -> List[Dict[str, Any]]:
    """
    Efektif güne göre (±iş günü penceresi) yapısal filtreleri geçen trade'leri sinyal satırı yapar.
    Satır verisi trade'in gerçek entry_date barından okunur (bar_date).
    debug_bypass_structural True ise yapısal maske atlanır (tanı modu; bar hacim kuralları
    require_volume_spike ile aynı kalır).
    """
    # Filtre maskeleri
    entry_masks: Dict[str, pd.Series] = {}
    for ticker, df in data_with_filters.items():
        entry_masks[ticker] = _build_entry_mask_for_config(df, cfg)

    signals: List[Dict[str, Any]] = []
    for t in trades:
        if not trade_entry_matches_signal_day(t.entry_date, signal_date, entry_date_match_window_bdays):
            continue
        bar_date = pd.Timestamp(t.entry_date).normalize()
        # Koruyucu: kaynakta volume zorunlu olsa bile hacimsiz sinyal kabul edilmez
        if require_volume_spike and not bool(t.volume_spike):
            continue
        df = data_with_filters.get(t.ticker)
        if df is None or bar_date not in df.index:
            continue
        mask = entry_masks.get(t.ticker)
        if not debug_bypass_structural and (
            mask is None or not bool(mask.get(bar_date, False))
        ):
            continue
        row = df.loc[bar_date]
        bar_flags = compute_raw_signals_from_row(row, volume_spike_multiplier=volume_spike_multiplier)
        if require_volume_spike and not bool(bar_flags.get("volume_spike")):
            continue
        breakout_strength = row.get("breakout_strength")
        volume_ratio = row.get("volume_ratio")
        trend_strength = row.get("trend_strength")
        rs_score = row.get("rs_score", 0.5)
        ranking_score = compute_ranking_score(
            ranking_mode,
            breakout_strength,
            volume_ratio,
            trend_strength,
            t.score_at_entry,
        )
        signals.append(
            {
                "signal_date": bar_date,
                "ticker": t.ticker,
                "ranking_score": ranking_score,
                "breakout_strength": breakout_strength,
                "volume_ratio": volume_ratio,
                "trend_strength": trend_strength,
                "volume_spike": bool(t.volume_spike),
                "rs_score": rs_score,
                COLUMN_NAMES["regime_pass"]: _resolve_regime_pass(row, cfg.market_regime),
                COLUMN_NAMES["relative_strength"]: _resolve_relative_strength_pass(
                    row, cfg.relative_strength
                ),
                COLUMN_NAMES["trend_quality"]: True,  # canonical v2'de none
            }
        )
    return signals


def rank_signals(signals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """ranking_score ve opsiyonel rs_score'a göre azalan sıralama ve priority_rank ataması yapar."""
    if not signals:
        return []
    weight_rs = max(0.0, min(1.0, RS_RANKING_WEIGHT))
    weight_rank = 1.0 - weight_rs

    def _score_with_rs(s: Dict[str, Any]) -> float:
        base = float(s.get("ranking_score", 0.0))
        rs = float(s.get("rs_score", 0.5))
        return weight_rank * base + weight_rs * rs

    sorted_signals = sorted(signals, key=_score_with_rs, reverse=True)
    for i, s in enumerate(sorted_signals, start=1):
        s["suggested_priority_rank"] = i
    return sorted_signals


def _signal_dataframe_column_order(
    include_tier2_shadow_columns: bool = False,
    include_tier2_probation_columns: bool = False,
) -> List[str]:
    """Çekirdek → sıralama → yürütme → tanı → ileri outcome → gölge → probation → yapısal meta."""
    rg = COLUMN_NAMES["regime_pass"]
    rs = COLUMN_NAMES["relative_strength"]
    tq = COLUMN_NAMES["trend_quality"]
    core = [
        "signal_date",
        "ticker",
        "tier",
        "strategy_type",
        "tier_reason",
    ]
    ranking = [
        "ranking_score",
        "breakout_strength",
        "volume_ratio",
        "trend_strength",
        "rs_score",
        "volume_spike",
    ]
    execution = [
        "weight",
        "raw_allocated_capital",
        "throttle_multiplier",
        "allocated_capital",
        "vol_proxy",
        "risk_adjusted_weight",
        "risk_weight_cap_applied",
        "risk_weight_cap_feasible",
        "meta_strategy_name",
        "meta_strategy_weight",
        "meta_allocated_capital",
        "strategy_weight",
        "strategy_allocated_capital",
        "execution_requested_capital",
        "execution_fill_ratio",
        "execution_filled_capital",
        "execution_slippage_bps",
        "execution_spread_bps",
        "execution_total_cost_bps",
        "execution_price_impact",
        "execution_status",
        "execution_notes",
    ]
    diagnostic = ["vol_tradeable", "failed_gates"]
    forward = list(FORWARD_OUTCOME_KEYS)
    shadow = (
        ["shadow_selected", "shadow_weight", "shadow_bucket", "shadow_rank"]
        if include_tier2_shadow_columns
        else []
    )
    probation = (
        ["probation_selected", "probation_weight", "probation_capital", "execution_bucket"]
        if include_tier2_probation_columns
        else []
    )
    meta = [
        "suggested_priority_rank",
        "strategy_version",
        rg,
        rs,
        tq,
        "breakout_lookback",
        "volume_spike_multiplier",
        "market_regime_filter",
        "relative_strength_filter",
        "trend_quality_filter",
        "filtered_by_regime_count",
        "bullish_only_active",
    ]
    return core + ranking + execution + diagnostic + forward + shadow + probation + meta


def signals_to_dataframe(
    signals: List[Dict[str, Any]],
    cfg: FilterConfig,
    params: Dict[str, Any],
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """Sinyal listesini CSV ile aynı şemada DataFrame yapar (Phase 8: programatik kullanım)."""
    cols = _signal_dataframe_column_order(
        bool(params.get("include_tier2_shadow_columns", False)),
        bool(params.get("include_tier2_probation_columns", False)),
    )
    base_row: Dict[str, Any] = {c: None for c in cols}
    base_row.update(
        {
            "strategy_version": "v2",
            "strategy_type": "breakout",
            "tier": TIER_1_TRADABLE,
            "breakout_lookback": params["breakout_lookback"],
            "volume_spike_multiplier": params["volume_spike_multiplier"],
            "market_regime_filter": cfg.market_regime,
            "relative_strength_filter": cfg.relative_strength,
            "trend_quality_filter": cfg.trend_quality,
            "filtered_by_regime_count": params.get("filtered_by_regime_count", 0),
            "bullish_only_active": params.get("bullish_only_active", False),
        }
    )
    rows: List[Dict[str, Any]] = []
    for s in signals:
        r = base_row.copy()
        r.update(s)
        ti = int(r.get("tier", TIER_1_TRADABLE))
        if ti == TIER_2_CONDITIONAL:
            r["strategy_type"] = "conditional"
        elif ti == TIER_3_WATCHLIST:
            r["strategy_type"] = "watchlist"
        fg = r.get("failed_gates")
        if isinstance(fg, (list, tuple)):
            r["failed_gates"] = json.dumps(list(fg), ensure_ascii=False)
        rows.append(r)
    return pd.DataFrame(rows, columns=cols)


def _union_columns_concat_down(frames: List[pd.DataFrame]) -> pd.DataFrame:
    """Satır birleştirme: tüm çerçevelerin kolon birliği (CSV / final_df)."""
    dolu = [f for f in frames if f is not None and not f.empty]
    if not dolu:
        return pd.DataFrame()
    cols: List[str] = []
    for f in dolu:
        for c in f.columns:
            if c not in cols:
                cols.append(c)
    pieces = [f.reindex(columns=cols) for f in dolu]
    return pd.concat(pieces, ignore_index=True, sort=False)


def _zero_alloc_for_watchlike_rows(df: pd.DataFrame) -> pd.DataFrame:
    """conditional / watchlist satırlarında weight ve allocated_capital sıfırlanır."""
    if df.empty or "strategy_type" not in df.columns:
        return df
    out = df.copy()
    m = out["strategy_type"].astype(str).isin(["conditional", "watchlist"])
    for col in ("weight", "allocated_capital", "raw_allocated_capital"):
        if col in out.columns:
            out.loc[m, col] = pd.to_numeric(out.loc[m, col], errors="coerce").fillna(0.0)
    return out


def _apply_execution_realism_to_dataframe(
    df: pd.DataFrame,
    params: Dict[str, Any],
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Tahsis sonrası yürütme gerçekçiliği alanlarını ekler; hata durumunda aynı DataFrame döner."""
    try:
        from .execution_realism import REALISM_OUTPUT_FIELDS, merge_execution_realism_config, simulate_execution_realism

        if df is None or df.empty:
            return df, {"enabled": False, "mode": "simple", "summary": {}}
        cfg = merge_execution_realism_config(params.get("execution_realism"))
        sim = simulate_execution_realism(positions=df.to_dict("records"), config=cfg)
        new_df = pd.DataFrame(sim["positions"])
        orig_cols = list(df.columns)
        for c in REALISM_OUTPUT_FIELDS:
            if c not in new_df.columns:
                new_df[c] = None
        extra = [c for c in REALISM_OUTPUT_FIELDS if c not in orig_cols]
        cols = orig_cols + [c for c in extra if c in new_df.columns]
        return new_df.reindex(columns=cols), {
            "enabled": bool(cfg.get("enabled")),
            "mode": str(cfg.get("mode") or "simple"),
            "summary": sim["summary"],
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("Execution realism uygulanamadı: %s", exc)
        return df, {"enabled": False, "mode": "simple", "summary": {}}


def write_signal_outputs(
    signals: List[Dict[str, Any]],
    cfg: FilterConfig,
    params: Dict[str, Any],
    as_of_date: pd.Timestamp,
    output_csv: Path,
    output_report: Path,
    output_json: Optional[Path] = None,
    use_signal_quality_filter: bool = False,
    min_quality_score: float = 0.5,
    use_portfolio_construction: bool = False,
    portfolio_construction_mode: str = "equal_weight",
    portfolio_max_positions: Optional[int] = None,
    portfolio_max_per_sector: int = 2,
) -> None:
    """CSV, Markdown rapor ve opsiyonel JSON çıktısı üretir."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_report.parent.mkdir(parents=True, exist_ok=True)
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)

    resolve_risk_throttle_context(params)

    tier1_ranked = rank_signals(signals_tradable_tier1_only(signals))
    tier2_signals = [
        dict(s) for s in signals if int(s.get("tier", TIER_1_TRADABLE)) == TIER_2_CONDITIONAL
    ]
    watch_signals = [
        dict(s) for s in signals if int(s.get("tier", TIER_1_TRADABLE)) == TIER_3_WATCHLIST
    ]

    inc_fwd = bool(params.get("include_forward_outcomes", False))
    p_shadow = bool(params.get("include_tier2_shadow_portfolio", False))
    shadow_sim_result: Optional[Dict[str, Any]] = None
    tier1_vs_t2_shadow: Optional[Dict[str, Any]] = None
    t2_for_df = [dict(s) for s in tier2_signals]
    if p_shadow and inc_fwd and tier2_signals:
        shadow_sim_result = simulate_tier2_shadow_portfolio(
            signals=signals,
            max_positions=int(params.get("tier2_shadow_max_positions", 5)),
            dedupe_against_tier1=bool(params.get("tier2_shadow_dedupe_against_tier1", True)),
        )
        tier1_vs_t2_shadow = compare_tier1_vs_tier2_shadow(
            tier1_signals=signals_tradable_tier1_only(signals),
            tier2_shadow_positions=shadow_sim_result["selected_positions"],
        )
        apply_shadow_fields_to_tier2_signals(t2_for_df, shadow_sim_result["selected_positions"])

    p_prob = bool(params.get("enable_tier2_probation_execution", False))
    prob_cap_base = float(params.get("portfolio_capital_for_probation", 1.0))
    tier2_prob_bucket = (
        prob_cap_base
        * float(params.get("tier2_probation_capital_fraction", 0.1))
        * probation_throttle_multiplier(params)
    )
    if p_prob:
        probation_summary = {
            "enabled": True,
            "selected_positions": [],
            "total_capital_allocated": 0.0,
            "position_count": 0,
        }
    else:
        probation_summary = {
            "enabled": False,
            "selected_positions": [],
            "total_capital_allocated": 0.0,
            "position_count": 0,
        }
    prob_sel: List[Dict[str, Any]] = []
    if p_prob and tier2_signals:
        prob_sel = PortfolioEngine.select_tier2_probation_positions(
            signals=list(signals),
            max_positions=int(params.get("tier2_probation_max_positions", 2)),
            capital=tier2_prob_bucket,
            dedupe_against_tier1=bool(params.get("tier2_probation_dedupe_against_tier1", True)),
        )
        apply_tier2_probation_fields_to_tier2_signals(t2_for_df, prob_sel)
        tot_prob = sum(float(x.get("probation_capital") or 0.0) for x in prob_sel)
        probation_summary = {
            "enabled": True,
            "selected_positions": [dict(x) for x in prob_sel],
            "total_capital_allocated": float(tot_prob),
            "position_count": len(prob_sel),
        }
    elif p_prob and t2_for_df:
        apply_tier2_probation_fields_to_tier2_signals(t2_for_df, [])

    if p_prob:
        for s in tier1_ranked:
            s["execution_bucket"] = "tier1"
        for s in watch_signals:
            s["execution_bucket"] = None
            s["probation_selected"] = False
            s["probation_weight"] = None
            s["probation_capital"] = None

    params_csv = {
        **params,
        "include_tier2_shadow_columns": bool(p_shadow and inc_fwd and bool(tier2_signals)),
        "include_tier2_probation_columns": p_prob,
    }

    df_t1 = signals_to_dataframe(tier1_ranked, cfg, params_csv, as_of_date)
    df_t2 = (
        signals_to_dataframe(t2_for_df, cfg, params_csv, as_of_date) if t2_for_df else pd.DataFrame()
    )
    df_watch = (
        signals_to_dataframe(watch_signals, cfg, params_csv, as_of_date) if watch_signals else pd.DataFrame()
    )

    if not df_t1.empty:
        accepted_df, rejected_df, quality_stats = evaluate_signal_quality(
            df_t1,
            use_filter=use_signal_quality_filter,
            min_quality_score=min_quality_score,
        )
    else:
        accepted_df = df_t1
        rejected_df = df_t1
        quality_stats = {
            "total_signals": 0,
            "accepted_signals": 0,
            "rejected_signals": 0,
            "avg_quality_score_all": None,
            "avg_quality_score_accepted": None,
            "reject_reasons_counts": {},
            "config": {},
        }

    # 0) Portföy inşası (opsiyonel): accepted_df üzerinde selection + target_weight üret
    portfolio_stats = None
    portfolio_df = accepted_df
    if not accepted_df.empty:
        max_pos = int(portfolio_max_positions) if portfolio_max_positions is not None else int(params.get("max_positions", 5))
        alloc_mode = (
            ALLOCATION_SCORE_WEIGHTED
            if (portfolio_construction_mode or "").strip().lower() == ALLOCATION_SCORE_WEIGHTED
            else ALLOCATION_EQUAL_WEIGHT
        )
        pc_cfg = PortfolioConstructionConfig(
            use_portfolio_construction=use_portfolio_construction,
            max_positions=max_pos,
            available_capital=1.0,  # günlük sinyal çıktısı: normalize
            allocation_mode=alloc_mode,
            max_per_sector=int(portfolio_max_per_sector),
            min_quality_score=float(min_quality_score) if use_signal_quality_filter else 0.0,
        )
        portfolio_df, portfolio_stats = construct_portfolio(accepted_df, pc_cfg)

    out_csv_df = _union_columns_concat_down([portfolio_df, df_t2, df_watch])
    out_csv_df = _zero_alloc_for_watchlike_rows(out_csv_df)

    out_csv_df = assign_signal_quality_bands_to_dataframe(out_csv_df, params)
    band_summary_counts = summarize_signal_quality_bands(out_csv_df)
    band_cfg_snapshot = merge_signal_quality_band_config(
        params.get("signal_quality_bands") or params.get("signal_quality_band")
    )
    params["signal_quality_band_summary"] = {
        "config": band_cfg_snapshot,
        "counts": band_summary_counts,
    }
    try:
        if bool(band_cfg_snapshot.get("write_band_to_artifacts", True)):
            band_json_path = output_csv.parent / "signal_quality_band.json"
            band_json_path.parent.mkdir(parents=True, exist_ok=True)
            with band_json_path.open("w", encoding="utf-8") as bjf:
                json.dump(
                    {"config": band_cfg_snapshot, "summary": band_summary_counts},
                    bjf,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
    except Exception as band_exc:  # noqa: BLE001
        logger.warning("signal_quality_band.json yazılamadı: %s", band_exc)

    out_csv_df, execution_realism_snap = _apply_execution_realism_to_dataframe(out_csv_df, params)
    params["execution_realism_snapshot"] = execution_realism_snap

    out_csv_df.to_csv(output_csv, index=False)

    if not portfolio_df.empty:
        accepted_signals = out_csv_df.iloc[: len(portfolio_df)].to_dict("records")
    else:
        accepted_signals = []
    rejected_signals: List[Dict[str, Any]] = rejected_df.to_dict("records")

    signals_for_diag = [dict(s) for s in signals]
    tier_diag = summarize_signal_tiers(signals_for_diag)
    t1_promo = signals_tradable_tier1_only(signals)
    promo_readiness = analyze_tier2_promotion_readiness(t1_promo, tier2_signals)

    # Rapor
    def _v(val: Any, pct: bool = False) -> str:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return "—"
        if pct:
            return f"{float(val):.2%}"
        return f"{float(val):.4f}"

    lines: List[str] = [
        "# Daily Signal Report (Strategy v2)",
        "",
        "## 1. Strateji bağlamı",
        "",
        f"- **canonical_strategy_version:** v2",
        f"- **Evren:** {params['ticker_file']}",
        f"- **Periyot (veri):** {params['period']}",
        f"- **As-of (efektif) tarih:** {as_of_date.date()}",
        f"- **Filtreler:** market_regime={cfg.market_regime}, relative_strength={cfg.relative_strength}, trend_quality={cfg.trend_quality}",
        f"- **Bullish regime filtresi:** {'aktif (sadece bullish günler)' if params.get('bullish_only_active') else 'kapalı (any)'}",
        f"- **Rejim filtreye takılan gün sayısı (bu çalıştırma):** {params.get('filtered_by_regime_count', 0)}",
        f"- **Sinyal kalite filtresi:** {'aktif' if use_signal_quality_filter else 'pasif'}",
        f"- **Min quality_score eşiği:** {min_quality_score:.2f}",
        f"- **Portföy inşası:** {'aktif' if use_portfolio_construction else 'pasif'}",
        f"- **Portföy tahsis modu:** {portfolio_construction_mode}",
        f"- **Portföy max_positions (seçim):** {portfolio_max_positions if portfolio_max_positions is not None else params.get('max_positions', '—')}",
        f"- **Sektör başına max aday:** {portfolio_max_per_sector}",
        "",
        "## 2. Piyasa bağlamı",
        "",
    ]

    # Piyasa rejimi (QQQ SMA200 üstü mü?) → ilk ticari ticker'dan kontrol etmeye çalışalım
    mr_pass = None
    if tier1_ranked:
        mr_pass = tier1_ranked[0].get("market_regime_pass", None)
    elif signals:
        mr_pass = signals[0].get("market_regime_pass", None)
    if mr_pass is None:
        lines.append("- Piyasa rejim filtresi durumu: belirlenemedi (yapısal kolonlar için veri yetersiz).")
    else:
        lines.append(f"- **market_regime_filter geçti mi?** {'EVET' if mr_pass else 'HAYIR'}")
    lines.append("")

    lines.append("## 3. Sinyal özeti")
    lines.append("")
    lines.append(
        f"- **Sinyal kalite bandı:** enabled={band_cfg_snapshot.get('enabled')}, "
        f"expand_observe_only={band_cfg_snapshot.get('expand_observe_only')}"
    )
    lines.append(
        f"- **Band sayıları (CSV satırları):** core={band_summary_counts.get('core', 0)} "
        f"expand={band_summary_counts.get('expand', 0)} watch={band_summary_counts.get('watch', 0)} "
        f"reject={band_summary_counts.get('reject', 0)}"
    )
    lines.append(f"- **Tier 1 (yürütülebilir, ham sıralı):** {len(tier1_ranked)}")
    lines.append(f"- **Tier 2 (koşullu etiket, CSV’ye eklenen):** {len(tier2_signals)}")
    lines.append(f"- **Tier 3 (watchlist, CSV’ye eklenen):** {len(watch_signals)}")
    lines.append(f"- **Toplam ham sinyal (filtre öncesi, yalnız Tier 1 kalite hattı):** {quality_stats['total_signals']}")
    lines.append(f"- **Kalite filtresini geçen sinyal:** {quality_stats['accepted_signals']}")
    lines.append(f"- **Kalite filtresiyle elenen sinyal:** {quality_stats['rejected_signals']}")
    lines.append(
        f"- **Ortalama quality_score (tüm sinyaller):** "
        f"{_v(quality_stats.get('avg_quality_score_all'), pct=False)}"
    )
    lines.append(
        f"- **Ortalama quality_score (kalan sinyaller):** "
        f"{_v(quality_stats.get('avg_quality_score_accepted'), pct=False)}"
    )
    lines.append("")

    lines.append("### Tier telemetry (offline / CSV)")
    lines.append("")
    lines.append(f"- Toplam (tüm tier): {tier_diag.get('total_count', 0)}")
    lines.append("")
    lines.append("#### Tier 2 tier_reason dağılımı")
    lines.append("")
    if tier_diag.get("tier2_reason_counts"):
        lines.append("| reason | adet |")
        lines.append("|---|---|")
        for rk, rv in sorted(
            tier_diag["tier2_reason_counts"].items(), key=lambda x: x[1], reverse=True
        ):
            lines.append(f"| {rk} | {int(rv)} |")
    else:
        lines.append("*Tier 2 yok.*")
    lines.append("")
    lines.append("#### Tier 3 tier_reason dağılımı")
    lines.append("")
    if tier_diag.get("tier3_reason_counts"):
        lines.append("| reason | adet |")
        lines.append("|---|---|")
        for rk, rv in sorted(
            tier_diag["tier3_reason_counts"].items(), key=lambda x: x[1], reverse=True
        ):
            lines.append(f"| {rk} | {int(rv)} |")
    else:
        lines.append("*Tier 3 yok.*")
    lines.append("")
    lines.append("#### En sık failed_gates (Tier 2 + Tier 3)")
    lines.append("")
    if tier_diag.get("failed_gate_counts"):
        lines.append("| gate | adet |")
        lines.append("|---|---|")
        for gk, gv in sorted(
            tier_diag["failed_gate_counts"].items(), key=lambda x: x[1], reverse=True
        )[:20]:
            lines.append(f"| {gk} | {int(gv)} |")
    else:
        lines.append("*Yok.*")
    lines.append("")

    cand_hdr = (
        "| ticker | tier_reason | ranking_score | breakout_strength | "
        "volume_ratio | trend_strength | rs_score |"
    )
    cand_sep = "|---|---|---|---|---|---|---|"
    lines.append("#### Top 5 Tier 2 aday")
    lines.append("")
    t2_top = sort_tier_candidates(tier2_signals)[:5]
    if not t2_top:
        lines.append("*Tier 2 yok.*")
    else:
        lines.append(cand_hdr)
        lines.append(cand_sep)
        for s in t2_top:
            lines.append(
                f"| {s.get('ticker', '')} | {s.get('tier_reason', '')} | {_v(s.get('ranking_score'))} | "
                f"{_v(s.get('breakout_strength'))} | {_v(s.get('volume_ratio'))} | "
                f"{_v(s.get('trend_strength'))} | {_v(s.get('rs_score'))} |"
            )
    lines.append("")
    lines.append("#### Top 5 Tier 3 aday")
    lines.append("")
    t3_top = sort_tier_candidates(watch_signals)[:5]
    if not t3_top:
        lines.append("*Tier 3 yok.*")
    else:
        lines.append(cand_hdr)
        lines.append(cand_sep)
        for s in t3_top:
            lines.append(
                f"| {s.get('ticker', '')} | {s.get('tier_reason', '')} | {_v(s.get('ranking_score'))} | "
                f"{_v(s.get('breakout_strength'))} | {_v(s.get('volume_ratio'))} | "
                f"{_v(s.get('trend_strength'))} | {_v(s.get('rs_score'))} |"
            )
    lines.append("")

    if inc_fwd and tier_diag.get("forward"):
        f2 = tier_diag["forward"].get("tier2") or {}
        f3 = tier_diag["forward"].get("tier3") or {}
        lines.append("### İleri outcome özeti (ret_5d / win_rate_5d, Tier 2 ve Tier 3)")
        lines.append("")
        lines.append(
            f"- **Tier 2:** avg_ret_5d={_v(f2.get('avg_ret_5d'))} win_rate_5d={_v(f2.get('win_rate_5d'), pct=True)} "
            f"avg_max_upside_5d={_v(f2.get('avg_max_upside_5d'))} avg_max_drawdown_5d={_v(f2.get('avg_max_drawdown_5d'))}"
        )
        lines.append(
            f"- **Tier 3:** avg_ret_5d={_v(f3.get('avg_ret_5d'))} win_rate_5d={_v(f3.get('win_rate_5d'), pct=True)} "
            f"avg_max_upside_5d={_v(f3.get('avg_max_upside_5d'))} avg_max_drawdown_5d={_v(f3.get('avg_max_drawdown_5d'))}"
        )
        lines.append("")

    lines.append("### Top 5 sinyal (ranking_score, quality_score)")
    lines.append("")
    if not accepted_signals:
        lines.append("*Bugün için geçerli sinyal yok.*")
    else:
        top5 = accepted_signals[:5]
        header = "| ticker | ranking_score | quality_score | quality_bucket | breakout_strength | volume_ratio | trend_strength | priority_rank |"
        sep = "|---|---|---|---|---|---|---|---|"
        lines.append(header)
        lines.append(sep)
        for s in top5:
            lines.append(
                f"| {s['ticker']} | {_v(s.get('ranking_score'))} | {_v(s.get('quality_score'))} | "
                f"{s.get('quality_bucket', '')} | {_v(s.get('breakout_strength'))} | "
                f"{_v(s.get('volume_ratio'))} | {_v(s.get('trend_strength'))} | {s.get('suggested_priority_rank', '')} |"
            )
    lines.append("")

    lines.append("## 4. Tüm sinyaller (kalite filtresini geçenler)")
    lines.append("")
    if not accepted_signals:
        lines.append("*Yok.*")
    else:
        header = (
            "| ticker | ranking_score | quality_score | quality_bucket | allocation_score | "
            "selected | target_weight | breakout_strength | volume_ratio | trend_strength | priority_rank | "
            "vol_proxy | risk_adjusted_weight | raw_allocated_capital | throttle_multiplier | allocated_capital |"
        )
        sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
        lines.append(header)
        lines.append(sep)
        for s in accepted_signals:
            sel = s.get("selected_flag", "")
            tw = s.get("target_weight", "")
            lines.append(
                f"| {s['ticker']} | {_v(s.get('ranking_score'))} | {_v(s.get('quality_score'))} | "
                f"{s.get('quality_bucket', '')} | {_v(s.get('allocation_score'))} | {sel} | {_v(tw)} | "
                f"{_v(s.get('breakout_strength'))} | {_v(s.get('volume_ratio'))} | {_v(s.get('trend_strength'))} | "
                f"{s.get('suggested_priority_rank', '')} | {_v(s.get('vol_proxy'))} | {_v(s.get('risk_adjusted_weight'))} | "
                f"{_v(s.get('raw_allocated_capital'))} | {_v(s.get('throttle_multiplier'))} | {_v(s.get('allocated_capital'))} |"
            )
    lines.append("")

    # 5. Kalite filtresi detayları
    lines.append("## 5. Sinyal kalite filtresi detayları")
    lines.append("")
    if quality_stats["total_signals"] == 0:
        lines.append("- Bugün için ham sinyal üretilmedi; kalite filtresi devreye girmedi.")
    else:
        lines.append(
            f"- Ham sinyal sayısı: {quality_stats['total_signals']}, "
            f"geçen: {quality_stats['accepted_signals']}, "
            f"elenen: {quality_stats['rejected_signals']}."
        )
        if quality_stats.get("reject_reasons_counts"):
            lines.append("")
            lines.append("### En sık görülen ret nedenleri")
            lines.append("")
            lines.append("| reason | count |")
            lines.append("|---|---|")
            for reason, count in sorted(
                quality_stats["reject_reasons_counts"].items(), key=lambda x: x[1], reverse=True
            ):
                lines.append(f"| {reason} | {int(count)} |")
        else:
            lines.append("- Herhangi bir sinyal kalite filtresi tarafından elenmedi.")
    lines.append("")

    # 6) Portföy inşası özeti
    lines.append("## 6. Portföy inşası özeti")
    lines.append("")
    if portfolio_stats is None:
        lines.append("- Portföy inşası çalıştırılmadı (veri yok).")
    else:
        lines.append(f"- Aday (kalite sonrası): {portfolio_stats.get('total_candidates')}")
        lines.append(f"- Seçilen: {portfolio_stats.get('selected')}")
        lines.append(f"- Kapasite yüzünden düşen: {portfolio_stats.get('dropped_by_capacity')}")
        lines.append(f"- Diversifikasyon yüzünden düşen: {portfolio_stats.get('dropped_by_diversification')}")
        lines.append(f"- Sektör kolonu: {portfolio_stats.get('sector_column_used') or 'yok'}")
        if portfolio_stats.get("selected_tickers"):
            lines.append("")
            lines.append("### Seçilen ticker'lar")
            lines.append("")
            for t in portfolio_stats["selected_tickers"]:
                lines.append(f"- {t}")
    lines.append("")

    lines.append("## Execution Realism")
    lines.append("")
    _er_snap = params.get("execution_realism_snapshot") or {}
    lines.append(f"- **enabled:** {_er_snap.get('enabled', False)}")
    lines.append(f"- **mode:** {_er_snap.get('mode', '—')}")
    _sum = _er_snap.get("summary") or {}
    if _sum:
        lines.append(f"- **requested_count:** {_sum.get('requested_count', '—')}")
        lines.append(f"- **filled_count:** {_sum.get('filled_count', '—')}")
        lines.append(f"- **partial_fill_count:** {_sum.get('partial_fill_count', '—')}")
        lines.append(f"- **rejected_count:** {_sum.get('rejected_count', '—')}")
        lines.append(f"- **avg_slippage_bps:** {_v(_sum.get('avg_slippage_bps'))}")
        lines.append(f"- **avg_fill_ratio:** {_v(_sum.get('avg_fill_ratio'))}")
        lines.append(f"- **total_requested_capital:** {_v(_sum.get('total_requested_capital'))}")
        lines.append(f"- **total_filled_capital:** {_v(_sum.get('total_filled_capital'))}")
    else:
        lines.append("- *Özet yok veya realism kapalı.*")
    lines.append("")
    if accepted_signals and any(
        accepted_signals[0].get(k) is not None for k in ("execution_status", "execution_fill_ratio")
    ):
        lines.append(
            "| ticker | execution_status | execution_fill_ratio | execution_total_cost_bps | execution_filled_capital |"
        )
        lines.append("|---|---|---|---|---|")
        for s in accepted_signals:
            lines.append(
                f"| {s.get('ticker', '')} | {s.get('execution_status', '')} | "
                f"{_v(s.get('execution_fill_ratio'))} | {_v(s.get('execution_total_cost_bps'))} | "
                f"{_v(s.get('execution_filled_capital'))} |"
            )
        lines.append("")

    lines.append("## Tier 2 Shadow Portfolio")
    lines.append("")
    if not p_shadow:
        lines.append(
            "- *Gölge portföy analizi kapalı (`include_tier2_shadow_portfolio=False`).*"
        )
    elif not inc_fwd:
        lines.append(
            "- *`include_forward_outcomes=False` olduğu için gölge portföy metrikleri hesaplanmadı.*"
        )
    elif not tier2_signals:
        lines.append("- *Bu gün Tier 2 adayı yok.*")
    elif shadow_sim_result is not None:
        sim = shadow_sim_result
        lines.append(f"- **Toplam Tier 2 aday:** {sim.get('total_tier2_candidates', 0)}")
        lines.append(f"- **Dedupe sonrası (gün içi):** {sim.get('total_tier2_after_dedupe', 0)}")
        lines.append(f"- **Gölge seçilen adet:** {sim.get('selected_count', 0)}")
        lines.append(f"- **portfolio_ret_5d:** {_v(sim.get('portfolio_ret_5d'))}")
        lines.append(f"- **portfolio_ret_10d:** {_v(sim.get('portfolio_ret_10d'))}")
        lines.append(f"- **portfolio_avg_max_upside_5d:** {_v(sim.get('portfolio_avg_max_upside_5d'))}")
        lines.append(f"- **portfolio_avg_max_drawdown_5d:** {_v(sim.get('portfolio_avg_max_drawdown_5d'))}")
        lines.append("")
        lines.append("### Top selected shadow positions")
        lines.append("")
        sel = sim.get("selected_positions") or []
        if not sel:
            lines.append("*Seçilen gölge pozisyon yok (tüm adaylar elendi veya outcome eksik).*")
        else:
            sh = (
                "| ticker | shadow_rank | shadow_weight | tier_reason | ranking_score | "
                "breakout_strength | volume_ratio | ret_5d | max_upside_5d | max_drawdown_5d |"
            )
            sp = "|---|---|---|---|---|---|---|---|---|---|"
            lines.append(sh)
            lines.append(sp)
            for row in sel:
                lines.append(
                    f"| {row.get('ticker', '')} | {row.get('shadow_rank', '')} | "
                    f"{_v(row.get('shadow_weight'))} | {row.get('tier_reason', '')} | "
                    f"{_v(row.get('ranking_score'))} | {_v(row.get('breakout_strength'))} | "
                    f"{_v(row.get('volume_ratio'))} | {_v(row.get('ret_5d'))} | "
                    f"{_v(row.get('max_upside_5d'))} | {_v(row.get('max_drawdown_5d'))} |"
                )
        lines.append("")
        lines.append("### Tier 1 vs Tier 2 shadow (5d özeti)")
        lines.append("")
        if tier1_vs_t2_shadow:
            cmpo = tier1_vs_t2_shadow
            lines.append(
                f"- **Tier 1 avg_ret_5d:** {_v(cmpo.get('tier1_avg_ret_5d'))} — "
                f"**Tier 2 shadow avg_ret_5d:** {_v(cmpo.get('tier2_shadow_avg_ret_5d'))}"
            )
            lines.append(
                f"- **Tier 1 win_rate_5d:** {_v(cmpo.get('tier1_win_rate_5d'), pct=True)} — "
                f"**Tier 2 shadow win_rate_5d:** {_v(cmpo.get('tier2_shadow_win_rate_5d'), pct=True)}"
            )
            lines.append(
                f"- **Tier 1 avg_max_drawdown_5d:** {_v(cmpo.get('tier1_avg_max_drawdown_5d'))} — "
                f"**Tier 2 shadow avg_max_drawdown_5d:** {_v(cmpo.get('tier2_shadow_avg_max_drawdown_5d'))}"
            )
        else:
            lines.append("*Kıyaslama verisi yok.*")
    lines.append("")

    lines.append("## Tier 2 Probation Execution")
    lines.append("")
    if not p_prob:
        lines.append("- **Durum:** kapalı (`enable_tier2_probation_execution=False`).")
    else:
        lines.append("- **Durum:** açık")
        lines.append(
            f"- **max_positions:** {int(params.get('tier2_probation_max_positions', 2))}"
        )
        lines.append(
            f"- **capital_fraction:** {_v(params.get('tier2_probation_capital_fraction'))}"
        )
        lines.append(f"- **Seçilen adet:** {probation_summary.get('position_count', 0)}")
        lines.append("")
        lines.append("### Probation seçimleri")
        lines.append("")
        ps = probation_summary.get("selected_positions") or []
        if not ps:
            lines.append("*Seçilen probation pozisyonu yok.*")
        else:
            ph = (
                "| ticker | probation_weight | probation_capital | ranking_score | "
                "breakout_strength | volume_ratio | tier_reason |"
            )
            pp = "|---|---|---|---|---|---|---|"
            lines.append(ph)
            lines.append(pp)
            for row in ps:
                lines.append(
                    f"| {row.get('ticker', '')} | {_v(row.get('probation_weight'))} | "
                    f"{_v(row.get('probation_capital'))} | {_v(row.get('ranking_score'))} | "
                    f"{_v(row.get('breakout_strength'))} | {_v(row.get('volume_ratio'))} | "
                    f"{row.get('tier_reason', '')} |"
                )
    lines.append("")

    lines.append("## Adaptive Thresholds")
    lines.append("")
    ath = params.get("adaptive_thresholds_snapshot")
    if not ath:
        lines.append("- *Bu çalıştırmada adaptif eşik özeti yok (kapalı veya hesaplanmadı).*")
    else:
        bl = ath.get("baseline_min_breakout_strength")
        rc = ath.get("recommended_min_breakout_strength")
        lines.append(f"- **baseline_min_breakout_strength:** {_v(bl)}")
        lines.append(f"- **recommended_min_breakout_strength:** {_v(rc)}")
        if bl is not None and rc is not None and not (isinstance(bl, float) and pd.isna(bl)):
            try:
                lines.append(f"- **delta (öneri − baseline):** {_v(float(rc) - float(bl))}")
            except (TypeError, ValueError):
                lines.append("- **delta:** —")
        lines.append(f"- **sample_size:** {ath.get('sample_size', '—')}")
        lines.append(f"- **confidence:** {_v(ath.get('confidence'))}")
        if ath.get("used_fallback"):
            lines.append(f"- **fallback:** {ath.get('fallback_reason', '')}")
    lines.append("")

    lines.append("## Regime Adaptive Thresholds")
    lines.append("")
    rts = params.get("regime_thresholds_snapshot")
    if not rts:
        lines.append(
            "- *Rejim bazlı adaptif eşik yok (`regime_adaptive.enabled=false` veya adaptif kapalı).*"
        )
    else:
        lines.append("| Regime | Threshold | Sample Size | Confidence |")
        lines.append("|---|---|---|---|")
        for rk in ("bull", "bear", "sideways", "global"):
            blk = rts.get(rk)
            if not isinstance(blk, dict):
                lines.append(f"| {rk} | — | — | — |")
                continue
            lines.append(
                f"| {rk} | {_v(blk.get('recommended_min_breakout_strength'))} | "
                f"{blk.get('sample_size', '—')} | {_v(blk.get('confidence'))} |"
            )
    lines.append("")

    lines.append("## Online Adaptive State")
    lines.append("")
    oas = params.get("online_adaptive_snapshot")
    if not oas:
        lines.append("- *Çevrimiçi adaptif özet yok (`adaptive_online.enabled=false`).*")
    else:
        lines.append(f"- **enabled:** {bool(oas.get('enabled'))}")
        lines.append(f"- **history_days:** {oas.get('history_days', '—')}")
        lines.append(f"- **smoothing_alpha:** {_v(oas.get('smoothing_alpha'))}")
        ct = oas.get("current_thresholds")
        if isinstance(ct, dict) and ct.get("global"):
            g = ct["global"]
            if isinstance(g, dict):
                lines.append(
                    f"- **global threshold:** {_v(g.get('recommended_min_breakout_strength'))} "
                    f"(smoothed={bool(g.get('smoothing_applied'))})"
                )
        else:
            lines.append("- **current threshold:** — (henüz kalıcı öneri yok)")
    lines.append("")

    lines.append("## Strategy Performance")
    lines.append("")
    sp = params.get("strategy_performance")
    sw = params.get("strategy_weights")
    if not sp:
        lines.append("- *Meta-strateji kapalı veya bu çalıştırmada özet yok (`meta_strategy.enabled=false`).*")
    else:
        lines.append("| Strategy | Avg Return | Win Rate | Drawdown | Weight |")
        lines.append("|---|---|---|---|---|")
        for name, m in sp.items():
            if not isinstance(m, dict):
                continue
            wv = sw.get(name) if isinstance(sw, dict) else None
            lines.append(
                f"| {name} | {_v(m.get('avg_ret_5d'))} | {_v(m.get('win_rate_5d'), pct=True)} | "
                f"{_v(m.get('avg_drawdown'))} | {_v(wv)} |"
            )
    lines.append("")

    lines.append("## Strategy Risk Budget")
    lines.append("")
    srb_snap = params.get("strategy_risk_budget_snapshot")
    srb_cfg = merge_strategy_risk_budget_config(params.get("strategy_risk_budget"))
    if not srb_cfg.get("enabled"):
        lines.append(
            "- *Strateji risk bütçesi kapalı (`strategy_risk_budget.enabled=false` veya meta-strateji kapalı).*"
        )
    elif not isinstance(srb_snap, dict) or not srb_snap.get("enabled"):
        lines.append("- *Yapılandırma açık ancak bu çalıştırmada anlamlı anlık görüntü üretilmedi.*")
    else:
        wmap = srb_snap.get("weights") if isinstance(srb_snap.get("weights"), dict) else {}
        sp2 = params.get("strategy_performance")
        lines.append("| Strategy | Weight | Avg Return | Win Rate | Drawdown |")
        lines.append("|---|---|---|---|---|")
        if isinstance(sp2, dict):
            for name, m in sp2.items():
                if not isinstance(m, dict):
                    continue
                wv = wmap.get(name) if isinstance(wmap, dict) else None
                lines.append(
                    f"| {name} | {_v(wv)} | {_v(m.get('avg_ret_5d'))} | "
                    f"{_v(m.get('win_rate_5d'), pct=True)} | {_v(m.get('avg_drawdown'))} |"
                )
        else:
            for name, wv in (wmap or {}).items():
                lines.append(f"| {name} | {_v(wv)} | — | — | — |")
    lines.append("")

    lines.append("## Risk Engine Summary")
    lines.append("")
    res = params.get("risk_engine_snapshot")
    if not res:
        lines.append("- *Risk engine özeti yok (bu akışta birleşik portföy seçimi çalışmadı veya rapor parametresi eksik).*")
    else:
        lines.append(f"- **selected_count:** {res.get('selected_count', '—')}")
        rj = res.get("rejections") or {}
        lines.append(f"- **rejected_due_to_sector:** {rj.get('sector', 0)}")
        lines.append(f"- **rejected_due_to_correlation:** {rj.get('correlation', 0)}")
        lines.append(f"- **rejected_due_to_pattern:** {rj.get('pattern', 0)}")
        lines.append(f"- **enabled:** {bool(res.get('enabled'))}")
        prc = res.get("post_risk_weight_cap")
        if isinstance(prc, dict):
            lines.append(
                f"- **post-risk weight cap:** enabled={bool(prc.get('enabled'))}, "
                f"max_weight={prc.get('max_weight', '—')}, applied={bool(prc.get('applied'))}, "
                f"feasible={bool(prc.get('feasible'))}"
            )
    lines.append("")

    lines.append("## Risk Sizing")
    lines.append("")
    rsz = params.get("risk_sizing_snapshot")
    _rscfg = params.get("risk_sizing") if isinstance(params.get("risk_sizing"), dict) else {}
    if not rsz:
        lines.append(
            "- *Risk sizing özeti yok (bu akışta tahsis çalışmadı veya anlık snapshot üretilmedi).*"
        )
        lines.append(f"- **config enabled:** {bool(_rscfg.get('enabled'))}")
        lines.append(f"- **config mode:** {_rscfg.get('mode', '—')}")
    else:
        lines.append(f"- **enabled:** {bool(rsz.get('enabled'))}")
        lines.append(f"- **mode:** {rsz.get('mode', '—')}")
        lines.append(f"- **applied:** {bool(rsz.get('applied'))}")
    lines.append("")

    lines.append("## Risk Throttle")
    lines.append("")
    rth = params.get("risk_throttle_snapshot")
    if not isinstance(rth, dict):
        lines.append("- *Risk throttle özeti yok (kapalı veya snapshot üretilmedi).*")
    else:
        lines.append(f"- **enabled:** {bool(rth.get('enabled'))}")
        lines.append(f"- **throttle_multiplier:** {_v(rth.get('throttle_multiplier'))}")
        lines.append(f"- **current_drawdown:** {_v(rth.get('current_drawdown'))}")
        lines.append(f"- **recent_avg_return:** {_v(rth.get('recent_avg_return'))}")
        lines.append(f"- **throttle_reason:** {rth.get('throttle_reason', '—')}")
    lines.append("")

    lines.append("## 7. Yorum")
    lines.append("")
    if not accepted_signals:
        if mr_pass is False:
            lines.append(
                "- Piyasa rejim filtresi (ör. QQQ>SMA200) bugün geçerli değil görünüyor; bu nedenle canonical v2 stratejisi sinyal üretmiyor."
            )
        else:
            lines.append(
                "- Bugün için canonical v2 koşullarını sağlayan sinyal bulunmadı; strateji ve/veya kalite filtresi oldukça seçici davranıyor olabilir."
            )
    else:
        if len(accepted_signals) <= 3:
            lines.append(
                "- Az sayıda ama görece yüksek skorlu sinyal var; portföy seçiminde her bir ismin etkisi büyük olabilir."
            )
        elif len(accepted_signals) > CANONICAL_DEFAULTS["max_positions"]:
            lines.append(
                "- Birden fazla geçerli sinyal var; sıralama, kalite skoru ve slot seçimi portföy sonucunu anlamlı şekilde etkileyebilir."
            )
        else:
            lines.append(
                "- Geçerli sinyal sayısı, portföydeki slot sayısına yakın; slot baskısı sınırlı ama seçim sırası ve kalite skoru hâlâ önemli."
            )
    lines.append("")

    with output_report.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


    # Opsiyonel JSON çıktısı (CSV/Markdown rapor sonrasında)
    if output_json:
        payload = {
            "signal_date": str(as_of_date.date()),
            "strategy_version": "v2",
            "total_signals": quality_stats["total_signals"],
            "accepted_signals": quality_stats["accepted_signals"],
            "rejected_signals": quality_stats["rejected_signals"],
            "avg_quality_score_all": quality_stats["avg_quality_score_all"],
            "avg_quality_score_accepted": quality_stats["avg_quality_score_accepted"],
            "reject_reasons_counts": quality_stats["reject_reasons_counts"],
            "portfolio_construction": {
                "enabled": use_portfolio_construction,
                "mode": portfolio_construction_mode,
                "stats": portfolio_stats,
            },
            "filters": {
                "market_regime_filter": cfg.market_regime,
                "relative_strength_filter": cfg.relative_strength,
                "trend_quality_filter": cfg.trend_quality,
            },
            "market_regime_filter": cfg.market_regime,
            "filtered_by_regime_count": params.get("filtered_by_regime_count", 0),
            "bullish_only_active": params.get("bullish_only_active", False),
            "signals": accepted_signals,
            "rejected_signals": rejected_signals,
            "tier2_conditional_signals": [_to_json_safe(dict(x)) for x in t2_for_df],
            "watchlist_tier3_signals": [_to_json_safe(dict(x)) for x in watch_signals],
            "tier_diagnostics": _to_json_safe(
                {**tier_diag, "promotion_readiness": promo_readiness}
            ),
            "tier2_shadow_portfolio": (
                _to_json_safe(shadow_sim_result)
                if (p_shadow and inc_fwd and tier2_signals and shadow_sim_result is not None)
                else None
            ),
            "tier1_vs_tier2_shadow": (
                _to_json_safe(tier1_vs_t2_shadow)
                if (p_shadow and inc_fwd and tier2_signals and tier1_vs_t2_shadow is not None)
                else None
            ),
            "tier2_probation_execution": _to_json_safe(probation_summary),
            "adaptive_thresholds": _to_json_safe(params.get("adaptive_thresholds_snapshot")),
            "regime_thresholds": _to_json_safe(params.get("regime_thresholds_snapshot")),
            "online_adaptive": _to_json_safe(params.get("online_adaptive_snapshot")),
            "strategy_performance": _to_json_safe(params.get("strategy_performance")),
            "strategy_weights": _to_json_safe(params.get("strategy_weights")),
            "strategy_risk_budget": _to_json_safe(
                params.get("strategy_risk_budget_snapshot")
                if params.get("strategy_risk_budget_snapshot") is not None
                else {
                    "enabled": bool(
                        merge_strategy_risk_budget_config(params.get("strategy_risk_budget")).get("enabled")
                    ),
                    "weights": {},
                    "smoothed": False,
                }
            ),
            "risk_engine": _to_json_safe(params.get("risk_engine_snapshot")),
            "risk_sizing": _to_json_safe(params.get("risk_sizing_snapshot")),
            "risk_throttle": _to_json_safe(params.get("risk_throttle_snapshot")),
            "portfolio_state": _to_json_safe(params.get("portfolio_state_snapshot")),
            "execution_realism": {
                "enabled": bool((params.get("execution_realism_snapshot") or {}).get("enabled")),
                "mode": str((params.get("execution_realism_snapshot") or {}).get("mode") or "simple"),
                "summary": _to_json_safe((params.get("execution_realism_snapshot") or {}).get("summary")),
            },
            "signal_quality_band": _to_json_safe(params.get("signal_quality_band_summary")),
        }
        with output_json.open("w", encoding="utf-8") as f:
            json.dump(_to_json_safe(payload), f, ensure_ascii=False, indent=2)

    try:
        from .monitoring_snapshot import write_monitoring_artifacts_safe

        write_monitoring_artifacts_safe(
            signal_rows=list(signals),
            final_df=out_csv_df,
            params=params,
            portfolio_summary=portfolio_stats if isinstance(portfolio_stats, dict) else None,
            risk_snapshot=params.get("risk_engine_snapshot") if isinstance(params.get("risk_engine_snapshot"), dict) else None,
            output_paths={
                "output_csv": output_csv,
                "output_report": output_report,
                "output_json": output_json,
                "auxiliary": {
                    "tier_diag": tier_diag,
                    "probation_summary": probation_summary,
                    "shadow_sim_result": shadow_sim_result if isinstance(shadow_sim_result, dict) else {},
                    "tier1_vs_t2_shadow": tier1_vs_t2_shadow,
                    "quality_stats": quality_stats,
                    "portfolio_stats": portfolio_stats,
                    "signal_date": str(as_of_date.date()),
                    "shadow_enabled_flag": bool(p_shadow and inc_fwd and bool(tier2_signals)),
                    "execution_realism_summary": params.get("execution_realism_snapshot"),
                },
            },
        )
    except Exception as mon_exc:  # noqa: BLE001
        logger.warning("Monitoring snapshot yazılamadı: %s", mon_exc)

    try:
        from .execution_realism import write_execution_realism_log_safe

        _ers = params.get("execution_realism_snapshot") or {}
        write_execution_realism_log_safe(
            _ers.get("summary") or {},
            run_id=str(as_of_date.date()),
            signal_date=str(as_of_date.date()),
            reports_dir=PROJECT_ROOT / "reports",
        )
    except Exception as er_exc:  # noqa: BLE001
        logger.warning("Execution realism log yazılamadı: %s", er_exc)


def _to_json_safe(obj: Any) -> Any:
    """
    JSON dump öncesi payload'ı güvenli ilkel tiplere dönüştürür.
    - Timestamp / datetime → ISO string
    - numpy / pandas scalar → Python scalar
    - NaN / NaT → None
    - dict / list / tuple → rekürsif
    Diğer tipler olduğu gibi bırakılır (json.dump hata verirse üst seviye yakalanır).
    """
    # pandas Timestamp / datetime
    try:
        import numpy as _np  # type: ignore[import]
    except Exception:  # noqa: BLE001
        _np = None  # type: ignore[assignment]

    if isinstance(obj, pd.Timestamp):
        if obj is pd.NaT:
            return None
        return obj.isoformat()

    # numpy scalar
    if _np is not None and isinstance(obj, (_np.generic,)):  # type: ignore[arg-type]
        if _np.issubdtype(obj.dtype, _np.floating):  # type: ignore[attr-defined]
            val = float(obj)
            return None if pd.isna(val) else val
        if _np.issubdtype(obj.dtype, _np.integer):  # type: ignore[attr-defined]
            return int(obj)
        return obj.item()

    # pandas NA / NaN
    if isinstance(obj, float) and pd.isna(obj):
        return None

    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]

    return obj


def write_daily_signal_report(
    signals: List[Dict[str, Any]],
    as_of_date: pd.Timestamp,
    output_path: Path,
    strategy_name: str = "default",
    config_hash: Optional[str] = None,
    git_commit: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    current_regime: Optional[str] = None,
) -> None:
    """
    Standart sinyal raporu: outputs/signals/daily_signal_report.csv (90 gün roadmap).
    current_regime verilirse market_regime sütunu eklenir (regime_engine çıktısı).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "date",
        "strategy_name",
        "ticker",
        "signal_type",
        "entry_rule",
        "entry_date",
        "breakout_level",
        "stop_level",
        "ranking_score",
        "config_hash",
        "git_commit",
        # Execution policy ile uyumlu expected R alanları (ilk sürüm: kısmen dolu)
        "planned_entry_price",
        "stop_distance_pct",
        "target_distance_pct",
        "risk_reward_ratio",
    ]
    if current_regime is not None:
        cols.append("market_regime")
    ch = config_hash or ""
    gc = git_commit or ""
    entry_rule = (params or {}).get("strategy_mode", "breakout_volume_momentum_exit")
    regime_str = current_regime if current_regime is not None else ""
    stop_loss_pct = None
    if params is not None:
        stop_loss_pct = params.get("stop_loss")
    expected_fields = format_expected_r_fields(stop_loss_pct)
    if not signals:
        next_entry_date = (pd.Timestamp(as_of_date) + BDay(1)).strftime("%Y-%m-%d")
        row = {
            "date": as_of_date.strftime("%Y-%m-%d"),
            "strategy_name": strategy_name,
            "ticker": "no_signal",
            "signal_type": "",
            "entry_rule": entry_rule,
            "entry_date": next_entry_date,
            "breakout_level": "",
            "stop_level": "",
            "ranking_score": "",
            "config_hash": ch,
            "git_commit": gc,
        }
        row.update(expected_fields)
        if "market_regime" in cols:
            row["market_regime"] = regime_str
        df = pd.DataFrame([row])
        df.to_csv(output_path, index=False, columns=cols)
        return
    rows = []
    next_entry_date = (pd.Timestamp(as_of_date) + BDay(1)).strftime("%Y-%m-%d")
    for s in signals:
        r = {
            "date": as_of_date.strftime("%Y-%m-%d"),
            "strategy_name": strategy_name,
            "ticker": s.get("ticker", ""),
            "signal_type": "breakout_volume",
            "entry_rule": entry_rule,
            "entry_date": next_entry_date,
            "breakout_level": s.get("breakout_strength", ""),
            "stop_level": "",
            "ranking_score": s.get("ranking_score", ""),
            "config_hash": ch,
            "git_commit": gc,
        }
        r.update(expected_fields)
        if "market_regime" in cols:
            r["market_regime"] = regime_str
        rows.append(r)
    pd.DataFrame(rows).to_csv(output_path, index=False, columns=cols)


def generate_signals_dataframe(
    config: Dict[str, Any],
    as_of_date: Optional[str] = None,
    period: Optional[str] = None,
    include_forward_outcomes: bool = False,
    include_tier2_shadow_columns: bool = False,
    include_tier2_probation_columns: bool = False,
) -> pd.DataFrame:
    """
    Tek bir strateji konfigürasyonu için sinyal DataFrame üretir (Phase 8: multi-strategy).
    config: ticker_file, strategy_mode, breakout_lookback, volume_spike_multiplier, holding_days,
            stop_loss, exit_lookback, ranking_mode, market_regime_filter, relative_strength_filter,
            trend_quality_filter (opsiyonel; yoksa CANONICAL_DEFAULTS kullanılır).
    include_forward_outcomes: True ise geçmiş barlardan Tier 1/2/3 için ileri outcome kolonları doldurulur.
    include_tier2_shadow_columns: True ise Tier 2 satırlarında gölge seçim kolonları doldurulur (yürütme yok).
    include_tier2_probation_columns: True ise probation / execution_bucket kolonları eklenir.
    Döndürür: CSV ile aynı şemada DataFrame; veri yoksa boş DataFrame.
    """
    params = {**CANONICAL_DEFAULTS, **config}
    if "execution_realism" not in config:
        try:
            with open(BASELINE_CONFIG, encoding="utf-8") as _yf_er:
                _y_er = yaml.safe_load(_yf_er) or {}
            params["execution_realism"] = merge_execution_realism_config(_y_er.get("execution_realism"))
        except (OSError, TypeError, ValueError):
            params["execution_realism"] = merge_execution_realism_config(None)
    else:
        params["execution_realism"] = merge_execution_realism_config(config.get("execution_realism"))
    if (not params.get("strategies")) or ("meta_strategy" not in config) or ("initial_capital" not in config) or (
        "risk_engine" not in config
    ) or ("risk_sizing" not in config) or ("risk_throttle" not in config) or ("portfolio_state" not in config) or (
        "strategy_risk_budget" not in config
    ):
        try:
            with open(BASELINE_CONFIG, encoding="utf-8") as f:
                _yb_df = yaml.safe_load(f) or {}
            if not params.get("strategies"):
                params["strategies"] = _yb_df.get("strategies") or []
            if "meta_strategy" not in config:
                params["meta_strategy"] = merge_meta_strategy_config(_yb_df.get("meta_strategy"))
            if "initial_capital" not in config:
                params["initial_capital"] = float(
                    (_yb_df.get("position") or {}).get("initial_capital", CANONICAL_DEFAULTS["initial_capital"])
                )
            if "risk_engine" not in config:
                params["risk_engine"] = merge_risk_engine_config(_yb_df.get("risk_engine"))
            if "risk_sizing" not in config:
                params["risk_sizing"] = merge_risk_sizing_config(_yb_df.get("risk_sizing"))
            if "risk_throttle" not in config:
                params["risk_throttle"] = merge_risk_throttle_config(_yb_df.get("risk_throttle"))
            if "portfolio_state" not in config:
                params["portfolio_state"] = merge_portfolio_state_config(_yb_df.get("portfolio_state"))
            if "strategy_risk_budget" not in config:
                params["strategy_risk_budget"] = merge_strategy_risk_budget_config(
                    _yb_df.get("strategy_risk_budget")
                )
        except (OSError, TypeError, ValueError):
            pass
    resolve_risk_throttle_context(params)
    inc_fwd = bool(include_forward_outcomes or params.get("include_forward_outcomes", False))
    ticker_file = params.get("ticker_file", CANONICAL_DEFAULTS["ticker_file"])
    period = period or params.get("period", "5y")
    strategy_mode = params.get("strategy_mode", CANONICAL_DEFAULTS["strategy_mode"])
    breakout_lookback = params.get("breakout_lookback", CANONICAL_DEFAULTS["breakout_lookback"])
    volume_spike_multiplier = params.get("volume_spike_multiplier", CANONICAL_DEFAULTS["volume_spike_multiplier"])
    holding_days = params.get("holding_days", CANONICAL_DEFAULTS["holding_days"])
    stop_loss = params.get("stop_loss", CANONICAL_DEFAULTS["stop_loss"])
    exit_lookback = params.get("exit_lookback", CANONICAL_DEFAULTS["exit_lookback"])
    exit_mode = params.get("exit_mode", CANONICAL_DEFAULTS["exit_mode"])
    ranking_mode = params.get("ranking_mode", CANONICAL_DEFAULTS["ranking_mode"])
    market_regime = params.get("market_regime_filter", CANONICAL_DEFAULTS["market_regime_filter"])
    relative_strength = params.get("relative_strength_filter", CANONICAL_DEFAULTS["relative_strength_filter"])
    trend_quality = params.get("trend_quality_filter", CANONICAL_DEFAULTS["trend_quality_filter"])
    use_signal_quality_filter = params.get("use_signal_quality_filter", CANONICAL_DEFAULTS["use_signal_quality_filter"])
    min_quality_score = params.get("min_quality_score", CANONICAL_DEFAULTS["min_quality_score"])
    use_portfolio_construction = params.get(
        "use_portfolio_construction", CANONICAL_DEFAULTS["use_portfolio_construction"]
    )
    portfolio_construction_mode = params.get(
        "portfolio_construction_mode", CANONICAL_DEFAULTS["portfolio_construction_mode"]
    )
    portfolio_max_per_sector = params.get(
        "portfolio_max_per_sector", CANONICAL_DEFAULTS["portfolio_max_per_sector"]
    )
    require_volume_spike = bool(params.get("require_volume_spike", CANONICAL_DEFAULTS["require_volume_spike"]))
    pead_params = params.get("pead_strategy") or load_pead_params_from_baseline()
    strategy_tiers_cfg: Optional[Dict[str, Any]] = params.get("strategy_tiers")
    if strategy_tiers_cfg is None:
        strategy_tiers_cfg = load_strategy_tiers_from_baseline()
    use_pead_tiers = bool(strategy_tiers_cfg)
    price_action_params = params.get("price_action") or load_price_action_from_baseline()

    if "min_breakout_strength" in config:
        v_mbs = config["min_breakout_strength"]
        min_bs_resolved: Optional[float] = None if v_mbs is None else float(v_mbs)
    else:
        min_bs_resolved = _read_min_breakout_strength_from_baseline_yaml()

    try:
        data = load_strategy_data(
            ticker_file,
            period=period,
            strategy_mode=strategy_mode,
            breakout_lookback=breakout_lookback,
            volume_spike_multiplier=volume_spike_multiplier,
        )
    except Exception:  # pylint: disable=broad-except
        return pd.DataFrame()
    if not data:
        return pd.DataFrame()
    data = filter_data_by_liquidity(data)
    if not data:
        return pd.DataFrame()
    try:
        _assert_required_columns(data)
    except RuntimeError:  # pylint: disable=broad-except
        return pd.DataFrame()

    try:
        spy_df, qqq_df = _fetch_benchmarks(period)
        data_with_filters = _build_filter_columns(data, spy_df, qqq_df)
    except Exception:  # pylint: disable=broad-except
        data_with_filters = data

    try:
        effective_date = resolve_effective_signal_date(data_with_filters, as_of_date)
    except ValueError:  # pylint: disable=broad-except
        return pd.DataFrame()

    regime_series_path = params.get("regime_series_path") or DEFAULT_REGIME_SERIES_PATH
    ao_full = merge_adaptive_online_config(params.get("adaptive_online"))
    ad_state_df: Optional[AdaptiveThresholdState] = None
    online_thr_df: Optional[Dict[str, Any]] = None
    if ao_full.get("enabled"):
        ad_state_df = load_adaptive_state(
            Path(str(ao_full["state_path"])),
            max_history_days=int(ao_full.get("max_history_days", 60)),
        )
        if ad_state_df.last_thresholds:
            online_thr_df = dict(ad_state_df.last_thresholds)

    tier1_list: List[Dict[str, Any]] = []
    watch_list: List[Dict[str, Any]] = []
    tier2_list: List[Dict[str, Any]] = []
    if market_regime in ("bullish_only", "neutral_and_bullish") and not allow_signal_generation_for_date(
        regime_series_path, effective_date, market_regime
    ):
        raw_signals: List[Dict[str, Any]] = []
        ranked_signals: List[Dict[str, Any]] = []
        filtered_by_regime_count = 1
        params["strategy_risk_budget_snapshot"] = None
        params["online_adaptive_snapshot"] = {
            "enabled": bool(ao_full.get("enabled")),
            "history_days": ad_state_df.history_day_count() if ad_state_df else 0,
            "current_thresholds": ad_state_df.last_thresholds if ad_state_df else None,
            "smoothed": True,
            "smoothing_alpha": float(ao_full.get("smoothing_alpha", 0.3)),
        }
    else:
        cfg = FilterConfig(
            market_regime=market_regime,
            relative_strength=relative_strength,
            trend_quality=trend_quality,
        )
        at_user = params.get("adaptive_thresholds")
        at_full = merge_adaptive_thresholds_config(at_user if isinstance(at_user, dict) else None)
        ra_user = params.get("regime_adaptive")
        ra_full = merge_regime_adaptive_config(ra_user if isinstance(ra_user, dict) else None)
        adaptive_snap: Dict[str, Any] = {}
        regime_snap: Dict[str, Any] = {}
        at_pass: Optional[Dict[str, Any]] = None
        if at_full.get("enabled"):
            at_pass = dict(at_full)
            at_pass["regime_series_path"] = str(regime_series_path)
            at_pass["market_regime_filter"] = market_regime
        use_ra = bool(at_full.get("enabled")) and bool(ra_full.get("enabled"))
        collect_ad_df = at_pass is not None or online_thr_df is not None or bool(ao_full.get("enabled"))
        regime_dbg_df = use_ra or bool(ao_full.get("enabled"))
        meta_full = merge_meta_strategy_config(params.get("meta_strategy"))
        strategies_cfg = params.get("strategies")
        if not isinstance(strategies_cfg, list):
            strategies_cfg = []
        use_meta = bool(meta_full.get("enabled")) and any(
            isinstance(s, dict) and bool(s.get("enabled")) for s in strategies_cfg
        )

        global_build = {
            "cfg": cfg,
            "effective_date": effective_date,
            "strategy_mode": strategy_mode,
            "ranking_mode": ranking_mode,
            "require_volume_spike": require_volume_spike,
            "volume_spike_multiplier": volume_spike_multiplier,
            "min_breakout_strength": min_bs_resolved,
            "debug_bypass_structural": bool(params.get("debug_bypass_structural", False)),
            "include_watchlist_tier3": bool(params.get("include_watchlist_tier3", True)),
            "include_tier2_conditional": bool(params.get("include_tier2_conditional", True)),
            "include_forward_outcomes": inc_fwd,
            "adaptive_thresholds_config": at_pass,
            "adaptive_debug": adaptive_snap if collect_ad_df else None,
            "regime_adaptive_config": ra_full if use_ra else None,
            "regime_thresholds_debug": regime_snap if regime_dbg_df else None,
            "online_thresholds": online_thr_df,
            "strategy_risk_budget": merge_strategy_risk_budget_config(params.get("strategy_risk_budget")),
        }
        if use_meta:
            raw_signals, meta_perf, meta_weights, budget_snap = run_multi_strategy_day(
                market_data=data_with_filters,
                cfg=cfg,
                effective_date=effective_date,
                strategies=strategies_cfg,
                global_build=global_build,
            )
            params["strategy_performance"] = meta_perf
            params["strategy_weights"] = meta_weights
            params["strategy_risk_budget_snapshot"] = budget_snap
            _srb = merge_strategy_risk_budget_config(params.get("strategy_risk_budget"))
            tag_tier1_meta_capital(
                raw_signals,
                meta_weights,
                float(params.get("initial_capital", CANONICAL_DEFAULTS["initial_capital"])),
                strategy_risk_budget_enabled=bool(_srb.get("enabled")),
            )
        else:
            raw_signals = build_signals_for_effective_date(
                data_with_filters,
                cfg,
                effective_date,
                strategy_mode,
                ranking_mode,
                require_volume_spike,
                volume_spike_multiplier,
                min_bs_resolved,
                debug_bypass_structural=bool(params.get("debug_bypass_structural", False)),
                include_watchlist_tier3=bool(params.get("include_watchlist_tier3", True)),
                include_tier2_conditional=bool(params.get("include_tier2_conditional", True)),
                include_forward_outcomes=inc_fwd,
                adaptive_thresholds_config=at_pass,
                adaptive_debug=adaptive_snap if collect_ad_df else None,
                regime_adaptive_config=ra_full if use_ra else None,
                regime_thresholds_debug=regime_snap if regime_dbg_df else None,
                online_thresholds=online_thr_df,
            )
            params["strategy_performance"] = None
            params["strategy_weights"] = None
            params["strategy_risk_budget_snapshot"] = None
        if adaptive_snap:
            params["adaptive_thresholds_snapshot"] = dict(adaptive_snap)
        params["regime_thresholds_snapshot"] = dict(regime_snap) if regime_snap else None
        if (
            ao_full.get("enabled")
            and at_full.get("enabled")
            and ad_state_df is not None
        ):
            update_online_thresholds(
                state=ad_state_df,
                today_signals=raw_signals,
                adaptive_config=at_full,
                regime_config=ra_full,
                baseline_min_breakout_strength=min_bs_resolved,
                as_of_date=effective_date,
                smoothing_alpha=float(ao_full.get("smoothing_alpha", 0.3)),
            )
            save_adaptive_state(ad_state_df, Path(str(ao_full["state_path"])))
        params["online_adaptive_snapshot"] = {
            "enabled": bool(ao_full.get("enabled")),
            "history_days": ad_state_df.history_day_count() if ad_state_df else 0,
            "current_thresholds": ad_state_df.last_thresholds if ad_state_df else None,
            "smoothed": True,
            "smoothing_alpha": float(ao_full.get("smoothing_alpha", 0.3)),
        }
        tier1_list = signals_tradable_tier1_only(raw_signals)
        tier2_list = [
            dict(s) for s in raw_signals if int(s.get("tier", TIER_1_TRADABLE)) == TIER_2_CONDITIONAL
        ]
        watch_list = [
            dict(s) for s in raw_signals if int(s.get("tier", TIER_1_TRADABLE)) == TIER_3_WATCHLIST
        ]
        filtered_by_regime_count = 0

    inc_sc = bool(
        include_tier2_shadow_columns or params.get("include_tier2_shadow_columns", False)
    )
    if tier2_list and inc_sc and raw_signals:
        shadow_pick_rows = build_tier2_shadow_positions(
            signals=list(raw_signals),
            max_positions=int(params.get("tier2_shadow_max_positions", 5)),
            dedupe_against_tier1=bool(params.get("tier2_shadow_dedupe_against_tier1", True)),
        )
        apply_shadow_fields_to_tier2_signals(tier2_list, shadow_pick_rows)

    inc_pr = bool(
        include_tier2_probation_columns or params.get("include_tier2_probation_columns", False)
    )
    enable_prob_exec = bool(params.get("enable_tier2_probation_execution", False))
    prob_bucket_df = (
        float(params.get("portfolio_capital_for_probation", 1.0))
        * float(params.get("tier2_probation_capital_fraction", 0.1))
        * probation_throttle_multiplier(params)
    )
    if tier1_list and inc_pr:
        for s in tier1_list:
            s["execution_bucket"] = "tier1"
    if watch_list and inc_pr:
        for s in watch_list:
            s["execution_bucket"] = None
            s["probation_selected"] = False
            s["probation_weight"] = None
            s["probation_capital"] = None
    if tier2_list and inc_pr:
        if enable_prob_exec and raw_signals:
            sel_pr_df = PortfolioEngine.select_tier2_probation_positions(
                signals=list(raw_signals),
                max_positions=int(params.get("tier2_probation_max_positions", 2)),
                capital=prob_bucket_df,
                dedupe_against_tier1=bool(params.get("tier2_probation_dedupe_against_tier1", True)),
            )
            apply_tier2_probation_fields_to_tier2_signals(tier2_list, sel_pr_df)
        else:
            apply_tier2_probation_fields_to_tier2_signals(tier2_list, [])

    if filtered_by_regime_count == 1:
        ranked_signals = []
    else:
        ranked_signals = rank_signals(tier1_list)

    cfg = FilterConfig(
        market_regime=market_regime,
        relative_strength=relative_strength,
        trend_quality=trend_quality,
    )
    params_for_df = {
        "breakout_lookback": breakout_lookback,
        "volume_spike_multiplier": volume_spike_multiplier,
        "market_regime_filter": market_regime,
        "relative_strength_filter": relative_strength,
        "trend_quality_filter": trend_quality,
        "filtered_by_regime_count": filtered_by_regime_count,
        "bullish_only_active": market_regime == "bullish_only",
        "include_tier2_shadow_columns": inc_sc,
        "include_tier2_probation_columns": inc_pr,
    }
    df_t1 = signals_to_dataframe(ranked_signals, cfg, params_for_df, effective_date)
    df_t2 = (
        signals_to_dataframe(tier2_list, cfg, params_for_df, effective_date) if tier2_list else pd.DataFrame()
    )
    df_watch = (
        signals_to_dataframe(watch_list, cfg, params_for_df, effective_date) if watch_list else pd.DataFrame()
    )
    if df_t1.empty:
        accepted_df = df_t1.copy()
    else:
        accepted_df, _, _ = evaluate_signal_quality(
            df_t1,
            use_filter=use_signal_quality_filter,
            min_quality_score=min_quality_score,
        )
    if accepted_df.empty:
        out_df = accepted_df.copy()
    else:
        pc_cfg = PortfolioConstructionConfig(
            use_portfolio_construction=use_portfolio_construction,
            max_positions=int(params.get("max_positions", CANONICAL_DEFAULTS["max_positions"])),
            available_capital=1.0,
            allocation_mode=(
                ALLOCATION_SCORE_WEIGHTED
                if (portfolio_construction_mode or "").strip().lower() == ALLOCATION_SCORE_WEIGHTED
                else ALLOCATION_EQUAL_WEIGHT
            ),
            max_per_sector=int(portfolio_max_per_sector),
            min_quality_score=float(min_quality_score) if use_signal_quality_filter else 0.0,
        )
        out_df, _ = construct_portfolio(accepted_df, pc_cfg)
    if "strategy_type" not in out_df.columns:
        out_df["strategy_type"] = "breakout"

    # PEAD (olay güdümlü) + price_action (fiyat tabanlı ikinci alpha)
    vix_threshold = float(pead_params.get("vix_threshold", 20.0))
    earnings_match_count = 0
    pead_pass_count = 0
    vix_blok_toplam: Dict[str, int] = {k: 0 for k in PEAD_TIER_ORDER}
    pead_rows: List[Dict[str, Any]] = []

    pead_on = bool(pead_params.get("enabled", False))
    use_price_action = bool(price_action_params.get("enabled", False))
    need_vix = pead_on or use_price_action
    vix_val: Optional[float] = (
        _get_vix_value_for_date(effective_date, period=str(period)) if need_vix else None
    )
    vix_elevated_th, vix_elev_scale = _load_risk_vix_elevated_capital_params()
    engine_capital = (
        float(_capital_scale_from_vix(vix_val, vix_elevated_th, vix_elev_scale)) if need_vix else 1.0
    )

    if pead_on:
        if not use_pead_tiers and vix_val is None:
            pass
        else:
            for ticker, df_t in data_with_filters.items():
                try:
                    sur = get_earnings_surprise(ticker, effective_date.date())
                    if sur is None:
                        continue
                    earnings_match_count += 1
                    if use_pead_tiers:
                        mom20_pct = compute_pead_momentum_pct(effective_date.date(), df_t)
                        vix_for_tier: Optional[float] = float(vix_val) if vix_val is not None else None
                        if mom20_pct is not None:
                            blok = count_pead_vix_blocks_per_tier(
                                float(sur), mom20_pct, vix_for_tier, strategy_tiers_cfg
                            )
                            for anahtar, adet in blok.items():
                                vix_blok_toplam[anahtar] = vix_blok_toplam.get(anahtar, 0) + int(adet)
                        resolved = resolve_pead_tier(
                            effective_date.date(),
                            df_t,
                            float(sur),
                            vix_for_tier,
                            strategy_tiers_cfg,
                            mom20_precalc=mom20_pct,
                        )
                        if resolved is None:
                            continue
                        _tier_key, conf_level, w_mult, mom20_v = resolved
                        pead_pass_count += 1
                        pead_rows.append(
                            {
                                "signal_date": effective_date,
                                "ticker": ticker,
                                "ranking_score": float(sur),
                                "breakout_strength": None,
                                "volume_ratio": None,
                                "trend_strength": float(mom20_v),
                                "volume_spike": False,
                                "rs_score": None,
                                "market_regime_pass": True,
                                "relative_strength_pass": True,
                                "trend_quality_pass": True,
                                "suggested_priority_rank": None,
                                "strategy_version": "v2",
                                "strategy_type": "pead",
                                "confidence_level": conf_level,
                                "weight_multiplier": float(w_mult),
                                "pead_tier": _tier_key,
                                "breakout_lookback": breakout_lookback,
                                "volume_spike_multiplier": volume_spike_multiplier,
                                "market_regime_filter": market_regime,
                                "relative_strength_filter": relative_strength,
                                "trend_quality_filter": trend_quality,
                                "filtered_by_regime_count": filtered_by_regime_count,
                                "bullish_only_active": market_regime == "bullish_only",
                            }
                        )
                    else:
                        chk = check_pead_signal(
                            ticker=ticker,
                            signal_date=effective_date.date(),
                            price_data=df_t,
                            earnings_surprise=float(sur),
                            vix_value=float(vix_val),
                            params=pead_params,
                        )
                        if not bool(chk.get("signal")):
                            continue
                        pead_pass_count += 1
                        pead_rows.append(
                            {
                                "signal_date": effective_date,
                                "ticker": ticker,
                                "ranking_score": float(chk.get("surprise") or 0.0),
                                "breakout_strength": None,
                                "volume_ratio": None,
                                "trend_strength": float(chk.get("mom20") or 0.0),
                                "volume_spike": False,
                                "rs_score": None,
                                "market_regime_pass": True,
                                "relative_strength_pass": True,
                                "trend_quality_pass": True,
                                "suggested_priority_rank": None,
                                "strategy_version": "v2",
                                "strategy_type": "pead",
                                "confidence_level": "high",
                                "weight_multiplier": 1.0,
                                "pead_tier": "pead_high",
                                "breakout_lookback": breakout_lookback,
                                "volume_spike_multiplier": volume_spike_multiplier,
                                "market_regime_filter": market_regime,
                                "relative_strength_filter": relative_strength,
                                "trend_quality_filter": trend_quality,
                                "filtered_by_regime_count": filtered_by_regime_count,
                                "bullish_only_active": market_regime == "bullish_only",
                            }
                        )
                except Exception:  # noqa: BLE001
                    continue

    price_rows = _collect_price_action_rows(
        data_with_filters,
        effective_date,
        price_action_params,
        breakout_lookback,
        volume_spike_multiplier,
        market_regime,
        relative_strength,
        trend_quality,
        filtered_by_regime_count,
    )

    pead_df = pd.DataFrame(pead_rows)
    if not pead_df.empty:
        pead_df = pead_df.sort_values("ranking_score", ascending=False).head(5).copy()
        pead_df["suggested_priority_rank"] = range(1, len(pead_df) + 1)

    price_df = pd.DataFrame(price_rows)
    if not price_df.empty:
        price_df = price_df.sort_values("ranking_score", ascending=False).head(5).copy()
        price_df["suggested_priority_rank"] = range(1, len(price_df) + 1)

    parcalar: List[pd.DataFrame] = [out_df]
    if not pead_df.empty:
        parcalar.append(pead_df)
    if not price_df.empty:
        parcalar.append(price_df)
    combined_df = pd.concat(parcalar, ignore_index=True, sort=False)

    _re_cfg = merge_risk_engine_config(params.get("risk_engine"))
    _rs_cfg = merge_risk_sizing_config(params.get("risk_sizing"))
    _rt_cfg = merge_risk_throttle_config(params.get("risk_throttle"))
    _max_pos_engine = int(params.get("max_positions", CANONICAL_DEFAULTS["max_positions"]))
    engine = PortfolioEngine(
        {
            "max_positions": _max_pos_engine,
            "capital": engine_capital,
            "risk_engine": _re_cfg,
            "risk_sizing": _rs_cfg,
            "risk_throttle": _rt_cfg,
            "throttle_result": params.get("throttle_result") or params.get("risk_throttle_snapshot"),
        }
    )
    selected = engine.select_positions(combined_df)
    final_df = engine.allocate_capital(selected)
    rej = {"sector": 0, "correlation": 0, "pattern": 0}
    if _re_cfg.get("enabled") and getattr(engine, "_last_risk_stats", None):
        rej = dict((engine._last_risk_stats or {}).get("rejections") or rej)
    _snap_re: Dict[str, Any] = {
        "enabled": bool(_re_cfg.get("enabled")),
        "selected_count": int(len(selected)) if selected is not None else 0,
        "rejections": rej,
    }
    _prc = getattr(engine, "_last_post_risk_weight_cap", None)
    if isinstance(_prc, dict):
        _snap_re["post_risk_weight_cap"] = dict(_prc)
    params["risk_engine_snapshot"] = _snap_re
    _rss = getattr(engine, "_last_risk_sizing_snapshot", None)
    if isinstance(_rss, dict):
        params["risk_sizing_snapshot"] = dict(_rss)
    _rts = getattr(engine, "_last_risk_throttle_snapshot", None)
    if isinstance(_rts, dict):
        params["risk_throttle_snapshot"] = dict(_rts)

    tail_parts = [p for p in (df_t2, df_watch) if p is not None and not p.empty]
    if tail_parts:
        if final_df.empty:
            final_df = _union_columns_concat_down(tail_parts)
        else:
            final_df = _union_columns_concat_down([final_df] + tail_parts)
        final_df = _zero_alloc_for_watchlike_rows(final_df)

    if not final_df.empty:
        for fk in FORWARD_OUTCOME_KEYS:
            if fk not in final_df.columns:
                final_df[fk] = np.nan

    if inc_pr and final_df is not None and not final_df.empty:
        if "execution_bucket" not in final_df.columns:
            final_df["execution_bucket"] = None
        ti_num = pd.to_numeric(
            final_df["tier"] if "tier" in final_df.columns else pd.Series([np.nan] * len(final_df)),
            errors="coerce",
        ).fillna(1).astype(int)
        is_t2 = ti_num == TIER_2_CONDITIONAL
        is_t3 = ti_num == TIER_3_WATCHLIST
        eb_out: List[Any] = []
        for i in range(len(final_df)):
            t = int(ti_num.iloc[i])
            v = final_df["execution_bucket"].iloc[i]
            if t == TIER_3_WATCHLIST:
                eb_out.append(None)
            elif t == TIER_2_CONDITIONAL:
                eb_out.append(v)
            else:
                if v is None or v == "" or (isinstance(v, float) and pd.isna(v)):
                    eb_out.append("tier1")
                else:
                    eb_out.append(v)
        final_df["execution_bucket"] = eb_out
        if "probation_selected" not in final_df.columns:
            final_df["probation_selected"] = False
        final_df.loc[~is_t2, "probation_selected"] = False
        if "probation_weight" not in final_df.columns:
            final_df["probation_weight"] = None
        if "probation_capital" not in final_df.columns:
            final_df["probation_capital"] = None
        final_df.loc[~is_t2, "probation_weight"] = None
        final_df.loc[~is_t2, "probation_capital"] = None

    sh, sm, sl = _count_pead_confidence_levels(final_df)
    sp_tot, sp_med, sp_low = _count_price_action_levels(final_df)
    vix_rapor_blok = dict(vix_blok_toplam) if use_pead_tiers else {}

    report = build_daily_debug_report(
        date=effective_date.date(),
        vix_value=vix_val,
        vix_threshold=vix_threshold,
        earnings_match_count=earnings_match_count,
        pead_pass_count=pead_pass_count,
        total_signals_before_filter=len(combined_df),
        total_signals_after_filter=len(final_df),
        halted_by_risk_engine=False,
        signals_high=sh,
        signals_medium=sm,
        signals_low=sl,
        signals_blocked_by_vix_per_tier=vix_rapor_blok,
        signals_price_total=sp_tot,
        signals_price_medium=sp_med,
        signals_price_low=sp_low,
    )
    save_daily_debug_report(report)
    if len(final_df) == 0 and pead_on and not pead_rows and earnings_match_count == 0:
        logger.info("Trade yok: earnings eventi bulunamadi.")
    elif len(final_df) == 0 and pead_on and not pead_rows and earnings_match_count > 0:
        logger.info("Trade yok: earnings var ama PEAD filtresini gecen sinyal yok.")
    persist_portfolio_equity_state_bootstrap(params, float(params.get("initial_capital", CANONICAL_DEFAULTS["initial_capital"])))
    return final_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Canonical v2 stratejisi için günlük sinyal üreticisi.",
    )
    parser.add_argument("--ticker-file", type=str, default=CANONICAL_DEFAULTS["ticker_file"])
    parser.add_argument("--period", type=str, default=CANONICAL_DEFAULTS["period"])
    parser.add_argument("--as-of-date", type=str, default=None)
    parser.add_argument("--breakout-lookback", type=int, default=CANONICAL_DEFAULTS["breakout_lookback"])
    parser.add_argument("--volume-spike-multiplier", type=float, default=CANONICAL_DEFAULTS["volume_spike_multiplier"])
    parser.add_argument("--holding-days", type=int, default=CANONICAL_DEFAULTS["holding_days"])
    parser.add_argument("--stop-loss", type=float, default=CANONICAL_DEFAULTS["stop_loss"])
    parser.add_argument("--exit-lookback", type=int, default=CANONICAL_DEFAULTS["exit_lookback"])
    parser.add_argument("--max-positions", type=int, default=CANONICAL_DEFAULTS["max_positions"])
    parser.add_argument("--position-sizing", type=str, default=CANONICAL_DEFAULTS["position_sizing"])
    parser.add_argument("--ranking-mode", type=str, default=CANONICAL_DEFAULTS["ranking_mode"])
    parser.add_argument("--market-regime-filter", type=str, default=CANONICAL_DEFAULTS["market_regime_filter"],
                        help="any, bullish_only, qqq_above_sma200, spy_above_sma200, none")
    parser.add_argument("--regime-series-path", type=str, default=None,
                        help="market_regime_series.csv yolu (varsayılan: outputs/research_results/market_regime_series.csv)")
    parser.add_argument("--relative-strength-filter", type=str, default=CANONICAL_DEFAULTS["relative_strength_filter"])
    parser.add_argument("--trend-quality-filter", type=str, default=CANONICAL_DEFAULTS["trend_quality_filter"])
    parser.add_argument("--output-csv", type=str, default="outputs/daily_signals.csv")
    parser.add_argument("--output-report", type=str, default="outputs/reports/daily_signal_report.md")
    parser.add_argument("--output-json", type=str, default="outputs/daily_signals.json")
    parser.add_argument(
        "--use-signal-quality-filter",
        action="store_true",
        help="Sinyal kalite motorunu (v1) aktif edip düşük kaliteli sinyalleri ele.",
    )
    parser.add_argument(
        "--min-quality-score",
        type=float,
        default=CANONICAL_DEFAULTS["min_quality_score"],
        help="Kalite filtresi aktifken minimum quality_score eşiği.",
    )
    parser.add_argument(
        "--use-portfolio-construction",
        action="store_true",
        help="Portföy inşası (v1) aktif: kapasite + diversifikasyon + tahsis.",
    )
    parser.add_argument(
        "--portfolio-construction-mode",
        type=str,
        default=CANONICAL_DEFAULTS["portfolio_construction_mode"],
        help="Tahsis modu: equal_weight veya score_weighted.",
    )
    parser.add_argument(
        "--portfolio-max-per-sector",
        type=int,
        default=CANONICAL_DEFAULTS["portfolio_max_per_sector"],
        help="Sektör bilgisi varsa sektör başına maksimum aday sayısı.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    require_vs = load_require_volume_spike_from_baseline()
    min_bs_main = _read_min_breakout_strength_from_baseline_yaml()
    try:
        with open(BASELINE_CONFIG, encoding="utf-8") as _yf:
            _ybl = yaml.safe_load(_yf) or {}
        _at_bl = merge_adaptive_thresholds_config(_ybl.get("adaptive_thresholds"))
        _ra_bl = merge_regime_adaptive_config(_ybl.get("regime_adaptive"))
        _ao_bl = merge_adaptive_online_config(_ybl.get("adaptive_online"))
        _meta_bl = merge_meta_strategy_config(_ybl.get("meta_strategy"))
        _strategies_yaml = _ybl.get("strategies") or []
        if not isinstance(_strategies_yaml, list):
            _strategies_yaml = []
        _ic_main = float((_ybl.get("position") or {}).get("initial_capital", 100000.0))
        _re_bl = merge_risk_engine_config(_ybl.get("risk_engine"))
        _rs_bl = merge_risk_sizing_config(_ybl.get("risk_sizing"))
        _rt_bl = merge_risk_throttle_config(_ybl.get("risk_throttle"))
        _ps_bl = merge_portfolio_state_config(_ybl.get("portfolio_state"))
        _srb_bl = merge_strategy_risk_budget_config(_ybl.get("strategy_risk_budget"))
        _er_bl = merge_execution_realism_config(_ybl.get("execution_realism"))
        _sqb_bl = merge_signal_quality_band_config(
            _ybl.get("signal_quality_bands") or _ybl.get("signal_quality_band")
        )
    except Exception:  # noqa: BLE001
        _at_bl = merge_adaptive_thresholds_config(None)
        _ra_bl = merge_regime_adaptive_config(None)
        _ao_bl = merge_adaptive_online_config(None)
        _meta_bl = merge_meta_strategy_config(None)
        _strategies_yaml = []
        _ic_main = 100000.0
        _re_bl = merge_risk_engine_config(None)
        _rs_bl = merge_risk_sizing_config(None)
        _rt_bl = merge_risk_throttle_config(None)
        _ps_bl = merge_portfolio_state_config(None)
        _srb_bl = merge_strategy_risk_budget_config(None)
        _er_bl = merge_execution_realism_config(None)
        _sqb_bl = merge_signal_quality_band_config(None)

    params: Dict[str, Any] = {
        "ticker_file": args.ticker_file,
        "period": args.period,
        "breakout_lookback": args.breakout_lookback,
        "volume_spike_multiplier": args.volume_spike_multiplier,
        "holding_days": args.holding_days,
        "stop_loss": args.stop_loss,
        "exit_lookback": args.exit_lookback,
        "max_positions": args.max_positions,
        "position_sizing": args.position_sizing,
        "ranking_mode": args.ranking_mode,
        "use_signal_quality_filter": args.use_signal_quality_filter,
        "min_quality_score": args.min_quality_score,
        "use_portfolio_construction": args.use_portfolio_construction,
        "portfolio_construction_mode": args.portfolio_construction_mode,
        "portfolio_max_per_sector": args.portfolio_max_per_sector,
        "require_volume_spike": require_vs,
        "include_forward_outcomes": False,
        "adaptive_thresholds": _at_bl,
        "regime_adaptive": _ra_bl,
        "adaptive_online": _ao_bl,
        "meta_strategy": _meta_bl,
        "strategies": _strategies_yaml,
        "initial_capital": _ic_main,
        "risk_engine": _re_bl,
        "risk_engine_snapshot": None,
        "risk_sizing": _rs_bl,
        "risk_sizing_snapshot": None,
        "risk_throttle": _rt_bl,
        "portfolio_state": _ps_bl,
        "strategy_risk_budget": _srb_bl,
        "execution_realism": _er_bl,
        "execution_realism_snapshot": None,
        "risk_throttle_snapshot": None,
        "portfolio_state_snapshot": None,
        "strategy_risk_budget_snapshot": None,
        # Unified pipeline tarafından her ikisi de tolere edilir.
        "signal_quality_bands": _sqb_bl,
        "signal_quality_band": _sqb_bl,
    }

    # Backtest ile aynı indikatör hattını kullan: load_universe → fetch → liquidity_filter → indicators
    data = load_strategy_data(
        args.ticker_file,
        period=args.period,
        strategy_mode=CANONICAL_DEFAULTS["strategy_mode"],
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
    )
    if not data:
        logger.error("Günlük sinyal: veri yüklenemedi.")
        return
    data = filter_data_by_liquidity(data)
    if not data:
        logger.error("Günlük sinyal: likidite filtresi sonrası evren boş.")
        return
    _assert_required_columns(data)

    # Yapısal filtre kolonlarını, structural_filter_research ile aynı yoldan ekle
    spy_df, qqq_df = _fetch_benchmarks(args.period)
    data_with_filters = _build_filter_columns(data, spy_df, qqq_df)

    try:
        effective_date = resolve_effective_signal_date(data_with_filters, args.as_of_date)
    except ValueError as exc:
        logger.error("Günlük sinyal: efektif tarih belirlenemedi: %s", exc)
        return

    regime_series_path = Path(args.regime_series_path) if args.regime_series_path else DEFAULT_REGIME_SERIES_PATH
    ad_main_state: Optional[AdaptiveThresholdState] = None
    online_thr_main: Optional[Dict[str, Any]] = None
    if _ao_bl.get("enabled"):
        ad_main_state = load_adaptive_state(
            Path(str(_ao_bl["state_path"])),
            max_history_days=int(_ao_bl.get("max_history_days", 60)),
        )
        if ad_main_state.last_thresholds:
            online_thr_main = dict(ad_main_state.last_thresholds)  # type: ignore[assignment]

    if args.market_regime_filter in ("bullish_only", "neutral_and_bullish") and not allow_signal_generation_for_date(
        regime_series_path, effective_date, args.market_regime_filter
    ):
        raw_signals = []
        ranked_signals = []
        filtered_by_regime_count = 1
        params["strategy_risk_budget_snapshot"] = None
        params["online_adaptive_snapshot"] = {
            "enabled": bool(_ao_bl.get("enabled")),
            "history_days": ad_main_state.history_day_count() if ad_main_state else 0,
            "current_thresholds": ad_main_state.last_thresholds if ad_main_state else None,
            "smoothed": True,
            "smoothing_alpha": float(_ao_bl.get("smoothing_alpha", 0.3)),
        }
    else:
        cfg = FilterConfig(
            market_regime=args.market_regime_filter,
            relative_strength=args.relative_strength_filter,
            trend_quality=args.trend_quality_filter,
        )
        at_main = merge_adaptive_thresholds_config(params.get("adaptive_thresholds"))
        ra_main = merge_regime_adaptive_config(params.get("regime_adaptive"))
        adaptive_main: Dict[str, Any] = {}
        regime_main_snap: Dict[str, Any] = {}
        at_main_pass: Optional[Dict[str, Any]] = None
        if at_main.get("enabled"):
            at_main_pass = dict(at_main)
            at_main_pass["regime_series_path"] = str(regime_series_path)
            at_main_pass["market_regime_filter"] = args.market_regime_filter
        use_ra_main = bool(at_main.get("enabled")) and bool(ra_main.get("enabled"))
        collect_ad_main = at_main_pass is not None or online_thr_main is not None or bool(_ao_bl.get("enabled"))
        regime_dbg_main = use_ra_main or bool(_ao_bl.get("enabled"))
        meta_main = merge_meta_strategy_config(params.get("meta_strategy"))
        strategies_main = params.get("strategies") or []
        if not isinstance(strategies_main, list):
            strategies_main = []
        use_meta_main = bool(meta_main.get("enabled")) and any(
            isinstance(s, dict) and bool(s.get("enabled")) for s in strategies_main
        )
        global_build_main = {
            "cfg": cfg,
            "effective_date": effective_date,
            "strategy_mode": CANONICAL_DEFAULTS["strategy_mode"],
            "ranking_mode": args.ranking_mode,
            "require_volume_spike": require_vs,
            "volume_spike_multiplier": args.volume_spike_multiplier,
            "min_breakout_strength": min_bs_main,
            "debug_bypass_structural": False,
            "include_watchlist_tier3": True,
            "include_tier2_conditional": True,
            "include_forward_outcomes": False,
            "adaptive_thresholds_config": at_main_pass,
            "adaptive_debug": adaptive_main if collect_ad_main else None,
            "regime_adaptive_config": ra_main if use_ra_main else None,
            "regime_thresholds_debug": regime_main_snap if regime_dbg_main else None,
            "online_thresholds": online_thr_main,
            "strategy_risk_budget": merge_strategy_risk_budget_config(params.get("strategy_risk_budget")),
        }
        if use_meta_main:
            raw_signals, meta_perf, meta_weights, budget_snap_main = run_multi_strategy_day(
                market_data=data_with_filters,
                cfg=cfg,
                effective_date=effective_date,
                strategies=strategies_main,
                global_build=global_build_main,
            )
            params["strategy_performance"] = meta_perf
            params["strategy_weights"] = meta_weights
            params["strategy_risk_budget_snapshot"] = budget_snap_main
            tag_tier1_meta_capital(
                raw_signals,
                meta_weights,
                float(params.get("initial_capital", CANONICAL_DEFAULTS["initial_capital"])),
                strategy_risk_budget_enabled=bool(
                    merge_strategy_risk_budget_config(params.get("strategy_risk_budget")).get("enabled")
                ),
            )
        else:
            raw_signals = build_signals_for_effective_date(
                data_with_filters,
                cfg,
                effective_date,
                CANONICAL_DEFAULTS["strategy_mode"],
                args.ranking_mode,
                require_vs,
                args.volume_spike_multiplier,
                min_bs_main,
                debug_bypass_structural=False,
                adaptive_thresholds_config=at_main_pass,
                adaptive_debug=adaptive_main if collect_ad_main else None,
                regime_adaptive_config=ra_main if use_ra_main else None,
                regime_thresholds_debug=regime_main_snap if regime_dbg_main else None,
                online_thresholds=online_thr_main,
            )
            params["strategy_performance"] = None
            params["strategy_weights"] = None
            params["strategy_risk_budget_snapshot"] = None
        if adaptive_main:
            params["adaptive_thresholds_snapshot"] = dict(adaptive_main)
        params["regime_thresholds_snapshot"] = dict(regime_main_snap) if regime_main_snap else None
        if (
            _ao_bl.get("enabled")
            and at_main.get("enabled")
            and ad_main_state is not None
        ):
            update_online_thresholds(
                state=ad_main_state,
                today_signals=raw_signals,
                adaptive_config=at_main,
                regime_config=ra_main,
                baseline_min_breakout_strength=min_bs_main,
                as_of_date=effective_date,
                smoothing_alpha=float(_ao_bl.get("smoothing_alpha", 0.3)),
            )
            save_adaptive_state(ad_main_state, Path(str(_ao_bl["state_path"])))
        params["online_adaptive_snapshot"] = {
            "enabled": bool(_ao_bl.get("enabled")),
            "history_days": ad_main_state.history_day_count() if ad_main_state else 0,
            "current_thresholds": ad_main_state.last_thresholds if ad_main_state else None,
            "smoothed": True,
            "smoothing_alpha": float(_ao_bl.get("smoothing_alpha", 0.3)),
        }
        ranked_signals = rank_signals(signals_tradable_tier1_only(raw_signals))
        filtered_by_regime_count = 0

    cfg = FilterConfig(
        market_regime=args.market_regime_filter,
        relative_strength=args.relative_strength_filter,
        trend_quality=args.trend_quality_filter,
    )
    params["filtered_by_regime_count"] = filtered_by_regime_count
    params["bullish_only_active"] = args.market_regime_filter == "bullish_only"

    write_signal_outputs(
        signals=raw_signals if filtered_by_regime_count == 0 else [],
        cfg=cfg,
        params=params,
        as_of_date=effective_date,
        output_csv=Path(args.output_csv),
        output_report=Path(args.output_report),
        output_json=Path(args.output_json) if args.output_json else None,
        use_signal_quality_filter=args.use_signal_quality_filter,
        min_quality_score=args.min_quality_score,
        use_portfolio_construction=args.use_portfolio_construction,
        portfolio_construction_mode=args.portfolio_construction_mode,
        portfolio_max_positions=args.max_positions,
        portfolio_max_per_sector=args.portfolio_max_per_sector,
    )
    # Standart sinyal raporu (config_hash, git_commit, rejim ile)
    current_regime = get_current_regime_from_file(DEFAULT_REGIME_SERIES_PATH, effective_date)
    write_daily_signal_report(
        signals=ranked_signals,
        as_of_date=effective_date,
        output_path=Path("outputs/signals/daily_signal_report.csv"),
        strategy_name="v2",
        config_hash=generate_config_hash(params),
        git_commit=get_git_commit(),
        params=params,
        current_regime=current_regime,
    )


if __name__ == "__main__":
    main()

