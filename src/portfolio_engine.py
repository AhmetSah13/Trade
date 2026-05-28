# -*- coding: utf-8 -*-
"""
Portfolio Engine (Phase 3).

Execution ve state çıktılarını okuyup sermaye muhasebesi yapar; portföy equity ve PnL metrikleri üretir.
Phase 3.2: Mark-to-market fiyatlama, unrealized PnL, gerçek equity.
Phase 3.3: trade_history tabanlı realized PnL; equity = cash + open_market_value + realized_pnl.
Phase 3.4: exposure / utilization / concentration metrikleri (gross_exposure, ratios, largest_position_*).
Mevcut pipeline aşamalarını değiştirmez; yalnızca yeni dosyalar yazar.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .signal_tier_diagnostics import sort_tier_candidates
from .tier2_shadow_portfolio import normalize_signal_date_key

from .data_pipeline.market_data_store import (
    load_universe_from_store,
    period_to_date_range,
    _dataframe_to_datetime_index,
)
from .position_sizer import (
    DEFAULT_FIXED_NOTIONAL,
    DEFAULT_SIZING_MODE,
    compute_position_size,
)
from .risk_throttle import merge_risk_throttle_config
from .utils import setup_logging

logger = logging.getLogger(__name__)


def merge_risk_sizing_config(user: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """risk_sizing baseline / params birleştirmesi (varsayılan: kapalı)."""
    out: Dict[str, Any] = {
        "enabled": False,
        "mode": "inverse_vol",
        "min_weight": 0.0,
        "max_weight": 1.0,
    }
    if isinstance(user, Mapping):
        out.update(dict(user))
    return out


# Varsayılan sermaye parametreleri (equal-weight için)
DEFAULT_INITIAL_CAPITAL = 100_000.0
DEFAULT_MAX_POSITIONS = 5
DEFAULT_MARK_PRICE_PERIOD = "2mo"

# Fiyat kaynağı etiketleri (mark-to-market fallback zinciri)
PRICE_SOURCE_ASOF_CLOSE = "asof_close"
PRICE_SOURCE_PREVIOUS_CLOSE = "previous_close"
PRICE_SOURCE_ENTRY_FALLBACK = "entry_price_fallback"
PRICE_SOURCE_FAILED_DATA = "failed_data_fallback"

TIER_1_TRADABLE_INT = 1
TIER_2_CONDITIONAL_INT = 2


def _safe_int_tier_probation(v: Any) -> int:
    try:
        if v is None:
            return 0
        return int(v)
    except (TypeError, ValueError):
        return 0


def _group_signals_by_date_probation(signals: Sequence[Mapping[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    out: Dict[str, List[Mapping[str, Any]]] = {}
    for s in signals:
        k = normalize_signal_date_key(s.get("signal_date"))
        out.setdefault(k, []).append(s)
    return out


def apply_tier2_probation_fields_to_tier2_signals(
    tier2_signals: List[Dict[str, Any]],
    probation_selected: List[Dict[str, Any]],
) -> None:
    """Tier 2 satırlarına probation_* ve execution_bucket yazar (seçilmeyen: False / None)."""
    keymap: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for p in probation_selected:
        k = (normalize_signal_date_key(p.get("signal_date")), str(p.get("ticker", "")))
        keymap[k] = p

    for s in tier2_signals:
        k = (normalize_signal_date_key(s.get("signal_date")), str(s.get("ticker", "")))
        if k in keymap:
            p = keymap[k]
            s["probation_selected"] = True
            s["probation_weight"] = p.get("probation_weight")
            s["probation_capital"] = p.get("probation_capital")
            s["execution_bucket"] = "tier2_probation"
        else:
            s["probation_selected"] = False
            s["probation_weight"] = None
            s["probation_capital"] = None
            s["execution_bucket"] = None


class PortfolioEngine:
    """Günlük sinyaller için basit seçim + tahsis motoru (V1)."""

    def __init__(self, config: dict):
        """
        config:
          max_positions: int
          capital: float (or: 1.0 = %100)
          risk_engine: opsiyonel sözlük (risk_engine.merge_risk_engine_config ile uyumlu)
          risk_sizing: opsiyonel (merge_risk_sizing_config; inverse_vol tahsis çarpanı)
          risk_throttle: opsiyonel (merge_risk_throttle_config)
          throttle_result: compute_risk_throttle çıktısı (çağıran besler; yoksa çarpan 1.0)
        """
        self.max_positions = int(config.get("max_positions", 5))
        self.capital = float(config.get("capital", 1.0))
        self.max_weight_per_position = float(config.get("max_weight_per_position", 0.4))
        raw_re = config.get("risk_engine")
        self.risk_engine_config: Optional[Dict[str, Any]] = None
        if isinstance(raw_re, dict):
            from .risk_engine import merge_risk_engine_config

            self.risk_engine_config = merge_risk_engine_config(raw_re)
        self._last_risk_stats: Optional[Dict[str, Any]] = None
        self._use_ranking_weights_after_risk = False
        self._last_post_risk_weight_cap: Optional[Dict[str, Any]] = None
        _rc = self.risk_engine_config or {}
        self.risk_use_post_weight_cap = bool(_rc.get("use_post_risk_weight_cap", False))
        try:
            self.risk_post_max_weight_per_position = float(_rc.get("post_risk_max_weight_per_position", 0.35))
        except (TypeError, ValueError):
            self.risk_post_max_weight_per_position = 0.35
        self.risk_post_cap_mode = str(_rc.get("post_risk_cap_mode", "hard_cap"))
        _raw_rs = config.get("risk_sizing")
        self.risk_sizing_config: Dict[str, Any] = merge_risk_sizing_config(
            _raw_rs if isinstance(_raw_rs, dict) else None
        )
        self._last_risk_sizing_snapshot: Optional[Dict[str, Any]] = None
        _raw_rt = config.get("risk_throttle")
        self.risk_throttle_config: Dict[str, Any] = merge_risk_throttle_config(
            _raw_rt if isinstance(_raw_rt, dict) else None
        )
        _tr_res = config.get("throttle_result")
        self.throttle_result: Optional[Dict[str, Any]] = _tr_res if isinstance(_tr_res, dict) else None
        self._last_risk_throttle_snapshot: Optional[Dict[str, Any]] = None

    def _apply_throttle_allocation(self, out: pd.DataFrame) -> None:
        """Ağırlıkları değiştirmeden raw_allocated_capital ve throttle sonrası allocated_capital yazar."""
        cfg = self.risk_throttle_config or {}
        enabled = bool(cfg.get("enabled"))
        tr = self.throttle_result
        if not enabled or tr is None:
            mult = 1.0
            reason = "throttle_disabled" if not enabled else "missing_throttle_result"
            dd = 0.0
            ravg = 0.0
        else:
            mult = float(tr.get("throttle_multiplier", 1.0))
            reason = str(tr.get("throttle_reason", ""))
            dd = float(tr.get("current_drawdown", 0.0))
            ravg = float(tr.get("recent_avg_return", 0.0))
        raw = self.capital * pd.to_numeric(out["weight"], errors="coerce").fillna(0.0)
        out["raw_allocated_capital"] = raw
        out["throttle_multiplier"] = float(mult)
        out["allocated_capital"] = raw * float(mult)
        disp_reason = ""
        if enabled and isinstance(tr, dict):
            disp_reason = str(tr.get("throttle_reason", reason))
        else:
            disp_reason = reason
        self._last_risk_throttle_snapshot = {
            "enabled": bool(enabled),
            "mode": str(cfg.get("mode", "drawdown_and_returns")),
            "throttle_multiplier": float(mult),
            "current_drawdown": dd,
            "recent_avg_return": ravg,
            "throttle_reason": disp_reason,
        }

    @staticmethod
    def _compute_vol_proxy_series(selected_df: pd.DataFrame) -> pd.Series:
        """vol_proxy = abs(max_drawdown_5d) + 1e-6; yoksa 1.0."""
        col = selected_df.get("max_drawdown_5d")
        if col is None:
            return pd.Series(1.0, index=selected_df.index, dtype=float)
        v = pd.to_numeric(col, errors="coerce")
        out = pd.Series(1.0, index=selected_df.index, dtype=float)
        ok = v.notna()
        out.loc[ok] = v.loc[ok].abs() + 1e-6
        return out

    def _compute_inverse_vol_weights(self, selected_df: pd.DataFrame) -> pd.Series:
        """inv_vol / sum(inv_vol), indeks selected_df ile hizalı."""
        vp = self._compute_vol_proxy_series(selected_df)
        inv = 1.0 / vp
        inv = inv.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        s = float(inv.sum())
        n = len(inv)
        if s <= 1e-15 or n == 0:
            return pd.Series(1.0 / float(max(n, 1)), index=selected_df.index, dtype=float)
        return inv / s

    def _apply_risk_sizing_to_base(
        self,
        base_weights: pd.Series,
        out_df: pd.DataFrame,
    ) -> Tuple[pd.Series, bool]:
        """
        inverse_vol: base × vol_weight, normalize, min/max clamp, normalize.
        Kapalı veya bilinmeyen mod: base ağırlıkları döner.
        """
        cfg = self.risk_sizing_config or {}
        if not bool(cfg.get("enabled")):
            return base_weights.copy(), False
        mode = str(cfg.get("mode", "inverse_vol"))
        if mode != "inverse_vol":
            return base_weights.copy(), False
        vol_w = self._compute_inverse_vol_weights(out_df)
        combined = base_weights * vol_w
        tc = float(combined.sum())
        if tc <= 1e-15:
            combined = base_weights.copy()
        else:
            combined = combined / tc
        try:
            mn = float(cfg.get("min_weight", 0.0))
            mx = float(cfg.get("max_weight", 1.0))
        except (TypeError, ValueError):
            mn, mx = 0.0, 1.0
        combined = combined.clip(lower=mn, upper=mx)
        t2 = float(combined.sum())
        if t2 > 1e-15:
            combined = combined / t2
        return combined, True

    @staticmethod
    def _apply_post_risk_weight_cap(
        raw_weights: pd.Series,
        max_weight: float,
    ) -> Tuple[pd.Series, bool, bool]:
        """
        Risk yolu sonrası opsiyonel tavan: clip + oransal yeniden dağıtım (iteratif).
        Dönüş: (ağırlıklar, uygulandı_mı, matematiksel olarak mümkün_mü).
        """
        raw = pd.Series(raw_weights, dtype=float).copy()
        w = raw.clip(lower=0.0)
        total = float(w.sum())
        if total <= 1e-15:
            return raw, False, True
        w = w / total
        try:
            mw = float(max_weight)
        except (TypeError, ValueError):
            return raw, False, True
        if mw <= 0.0 or mw >= 1.0:
            return raw, False, True
        n = len(w)
        if n * mw < 1.0 - 1e-9:
            return w, False, False
        x = np.asarray(w.values, dtype=float).copy()
        idx = w.index.tolist()
        applied = False
        tol = 1e-12
        for _ in range(10000):
            over_mask = x > mw + tol
            if not bool(over_mask.any()):
                break
            applied = True
            excess = float((x[over_mask] - mw).sum())
            x[over_mask] = mw
            under_mask = ~over_mask
            if not bool(under_mask.any()):
                return w, False, False
            su = float(x[under_mask].sum())
            if su <= tol:
                nu = int(under_mask.sum())
                x[under_mask] = x[under_mask] + excess / float(max(nu, 1))
            else:
                x[under_mask] = x[under_mask] + excess * (x[under_mask] / su)
            xs = float(x.sum())
            if xs > 1e-15:
                x = x / xs
        out = pd.Series(x, index=idx, dtype=float)
        s2 = float(out.sum())
        if s2 > 1e-15:
            out = out / s2
        if float(out.max()) > mw + 1e-6:
            return w, False, False
        return out, applied, True

    @staticmethod
    def select_tier2_probation_positions(
        *,
        signals: List[Dict[str, Any]],
        max_positions: int,
        capital: float,
        dedupe_against_tier1: bool,
    ) -> List[Dict[str, Any]]:
        """
        Tier 2 adaylarından ayrı sermaye kovası için seçim (Tier 1 yürütme zincirine girmez).

        capital:         Tier 2 kovasına ayrılmış mutlak sermaye (çağıran total * fraction ile çarpar).
        """
        if not signals or max_positions <= 0:
            return []

        tier2_capital = float(capital)
        if tier2_capital <= 0:
            return []

        by_date = _group_signals_by_date_probation(signals)
        selected_all: List[Dict[str, Any]] = []

        for _dk, day_signals in sorted(by_date.items(), key=lambda x: x[0]):
            t1_tickers = {
                str(s.get("ticker", ""))
                for s in day_signals
                if _safe_int_tier_probation(s.get("tier")) == TIER_1_TRADABLE_INT and s.get("ticker")
            }
            pool = [
                dict(s)
                for s in day_signals
                if _safe_int_tier_probation(s.get("tier")) == TIER_2_CONDITIONAL_INT and s.get("ticker")
            ]
            if dedupe_against_tier1:
                pool = [s for s in pool if str(s.get("ticker", "")) not in t1_tickers]

            ranked = sort_tier_candidates(pool)
            picked = ranked[: int(max_positions)]
            n = len(picked)
            w = (1.0 / float(n)) if n > 0 else 0.0
            for row in picked:
                row["probation_selected"] = True
                row["probation_weight"] = float(w)
                row["probation_capital"] = float(w) * tier2_capital
                row["execution_bucket"] = "tier2_probation"
                selected_all.append(row)

        return selected_all

    def compute_signal_score(self, row):
        """
        Basit ve deterministik sinyal skoru.

        Kurallar:
        - PEAD sinyali breakout'tan daha degerli.
        - PEAD icin: temel 2.0 × weight_multiplier (guven katmani).
        """
        if row.get("strategy_type") == "pead":
            temel = 2.0
            wm = row.get("weight_multiplier")
            if wm is None or (isinstance(wm, float) and pd.isna(wm)):
                wm = 1.0
            else:
                try:
                    wm = float(wm)
                except (TypeError, ValueError):
                    wm = 1.0
            return temel * wm
        if row.get("strategy_type") == "price_action":
            temel = 1.0
            wm = row.get("weight_multiplier")
            if wm is None or (isinstance(wm, float) and pd.isna(wm)):
                wm = 1.0
            else:
                try:
                    wm = float(wm)
                except (TypeError, ValueError):
                    wm = 1.0
            return temel * wm
        if row.get("strategy_type") == "watchlist":
            return -1.0e9
        if row.get("strategy_type") == "conditional":
            return -9.99e8
        return 1.0

    def compute_volatility(self, price_series: pd.Series) -> Optional[float]:
        """
        20 günlük volatilite hesaplar (getiri std).
        """
        returns = price_series.pct_change().dropna()
        if len(returns) < 5:
            return None
        vol = returns.tail(20).std()
        if pd.isna(vol):
            return None
        return float(vol)

    def _apply_weight_cap(self, weights: pd.Series) -> pd.Series:
        """Ağırlıklara üst sınır uygular, sonra 1.0'e normalize eder."""
        if weights.empty:
            return weights
        w = weights.astype(float).clip(lower=0.0)
        total = float(w.sum())
        if total <= 0:
            return w
        w = w / total
        n = len(w)
        cap = max(float(self.max_weight_per_position), 1.0 / float(n))
        if float(w.max()) <= cap + 1e-12:
            return w

        remaining = set(w.index.tolist())
        fixed = pd.Series(0.0, index=w.index, dtype=float)
        remaining_budget = 1.0

        while remaining:
            rem_list = list(remaining)
            base = w.loc[rem_list]
            base_sum = float(base.sum())
            if base_sum <= 0:
                equal_w = remaining_budget / float(len(rem_list))
                for idx in rem_list:
                    fixed.loc[idx] = equal_w
                break

            proposed = base / base_sum * remaining_budget
            above = proposed[proposed > cap + 1e-12]
            if above.empty:
                for idx, val in proposed.items():
                    fixed.loc[idx] = float(val)
                break

            for idx in above.index:
                fixed.loc[idx] = cap
                remaining_budget -= cap
                remaining.remove(idx)

            if remaining_budget <= 1e-12:
                for idx in remaining:
                    fixed.loc[idx] = 0.0
                break

        total_fixed = float(fixed.sum())
        if total_fixed > 0:
            fixed = fixed / total_fixed
        return fixed

    def select_positions(self, signals_df: pd.DataFrame) -> pd.DataFrame:
        """
        Girdi:
          signals_df (daily_signals.csv formatı)

        Beklenen kolonlar:
          - ticker
          - strategy_type
          - signal_date

        İşlev:
          - risk_engine.enabled: ranking_score + greedy çeşitlendirme
          - aksi: mevcut skor sıralaması + max_positions kırpma
        """
        self._last_risk_stats = None
        self._use_ranking_weights_after_risk = False
        if signals_df is None or signals_df.empty:
            return pd.DataFrame(columns=list(signals_df.columns) if signals_df is not None else [])
        rc = self.risk_engine_config
        if rc is not None and bool(rc.get("enabled")):
            from .risk_engine import select_diversified_portfolio

            records = signals_df.to_dict("records")
            selected, stats = select_diversified_portfolio(
                signals=records,
                max_positions=self.max_positions,
                risk_config=rc,
            )
            self._last_risk_stats = stats
            self._use_ranking_weights_after_risk = True
            if not selected:
                return pd.DataFrame(columns=list(signals_df.columns))
            return pd.DataFrame(selected)
        out = signals_df.copy()
        out["score"] = out.apply(self.compute_signal_score, axis=1)
        out = out.sort_values("score", ascending=False, kind="stable")
        return out.head(self.max_positions).copy()

    def allocate_capital(
        self,
        selected_df: pd.DataFrame,
        price_data_by_ticker: Optional[Dict[str, pd.Series]] = None,
    ) -> pd.DataFrame:
        """
        İşlev:
          - Equal weight allocation
          - weight = 1 / N

        Çıktıya ek kolonlar:
          - weight
          - allocated_capital
        """
        self._last_post_risk_weight_cap = None
        self._last_risk_sizing_snapshot = None
        self._last_risk_throttle_snapshot = None
        if selected_df is None or selected_df.empty:
            out = pd.DataFrame(columns=list(selected_df.columns) if selected_df is not None else [])
            if "weight" not in out.columns:
                out["weight"] = pd.Series(dtype=float)
            if "allocated_capital" not in out.columns:
                out["allocated_capital"] = pd.Series(dtype=float)
            if "volatility" not in out.columns:
                out["volatility"] = pd.Series(dtype=float)
            return out
        if getattr(self, "_use_ranking_weights_after_risk", False):
            out = selected_df.copy()
            n = len(out)
            rs = pd.to_numeric(out.get("ranking_score"), errors="coerce").fillna(0.0)
            total_rs = float(rs.sum())
            if total_rs <= 1e-12:
                raw_weights = pd.Series(1.0 / float(n), index=out.index, dtype=float)
            else:
                raw_weights = rs / total_rs
            out["vol_proxy"] = self._compute_vol_proxy_series(out)
            w_after_sizing, rs_applied = self._apply_risk_sizing_to_base(raw_weights, out)
            out["risk_adjusted_weight"] = w_after_sizing
            use_cap_cfg = bool(getattr(self, "risk_use_post_weight_cap", False))
            mode = str(getattr(self, "risk_post_cap_mode", "hard_cap"))
            mw = float(getattr(self, "risk_post_max_weight_per_position", 0.35))
            effective_cap = use_cap_cfg and mode == "hard_cap"
            applied = False
            feasible = True
            final_w = w_after_sizing
            if effective_cap:
                final_w, applied, feasible = self._apply_post_risk_weight_cap(w_after_sizing, mw)
                if not feasible:
                    final_w = w_after_sizing
                    applied = False
            out["weight"] = final_w
            self._apply_throttle_allocation(out)
            if "volatility" not in out.columns:
                out["volatility"] = pd.Series([None] * n, index=out.index, dtype=float)
            if effective_cap:
                out["risk_weight_cap_applied"] = bool(applied and feasible)
                out["risk_weight_cap_feasible"] = bool(feasible)
            else:
                out["risk_weight_cap_applied"] = False
                out["risk_weight_cap_feasible"] = True
            self._last_post_risk_weight_cap = {
                "enabled": use_cap_cfg,
                "mode": mode,
                "max_weight": mw,
                "applied": bool(applied and feasible) if effective_cap else False,
                "feasible": bool(feasible) if effective_cap else True,
            }
            _rsc = self.risk_sizing_config or {}
            self._last_risk_sizing_snapshot = {
                "enabled": bool(_rsc.get("enabled")),
                "mode": str(_rsc.get("mode", "inverse_vol")),
                "applied": bool(rs_applied),
            }
            return out
        out = selected_df.copy()
        n = len(out)
        if "score" in out.columns:
            out["_score_num"] = pd.to_numeric(out["score"], errors="coerce")
        else:
            out["_score_num"] = pd.Series([None] * n, index=out.index, dtype=float)

        # Volatiliteyi varsa dış veriyle hesapla, yoksa mevcut kolonu kullan.
        if "volatility" in out.columns:
            out["volatility"] = pd.to_numeric(out["volatility"], errors="coerce")
        else:
            out["volatility"] = pd.Series([None] * n, index=out.index, dtype=float)

        if price_data_by_ticker:
            for idx, row in out.iterrows():
                ticker = row.get("ticker")
                series = price_data_by_ticker.get(str(ticker)) if ticker is not None else None
                if series is None:
                    continue
                try:
                    vol = self.compute_volatility(series)
                except Exception:  # noqa: BLE001
                    vol = None
                if vol is not None:
                    out.at[idx, "volatility"] = float(vol)

        score_series = out["_score_num"].fillna(0.0)
        total_score = float(score_series.sum())
        has_score = total_score > 0.0

        vol_series = pd.to_numeric(out["volatility"], errors="coerce")
        valid_vol = vol_series.notna() & (vol_series > 0)
        all_vol_valid = bool(valid_vol.all()) and n > 0

        if has_score and all_vol_valid:
            risk_score = score_series / vol_series
            total_risk_score = float(risk_score.sum())
            if total_risk_score > 0:
                raw_weights = risk_score / total_risk_score
            else:
                raw_weights = score_series / total_score
        elif has_score:
            raw_weights = score_series / total_score
        else:
            raw_weights = pd.Series(1.0 / float(n), index=out.index, dtype=float)

        out["vol_proxy"] = self._compute_vol_proxy_series(out)
        w_after_sizing, rs_applied = self._apply_risk_sizing_to_base(raw_weights, out)
        out["risk_adjusted_weight"] = w_after_sizing
        out["weight"] = self._apply_weight_cap(w_after_sizing)
        self._apply_throttle_allocation(out)
        out = out.drop(columns=["_score_num"], errors="ignore")
        _rsc = self.risk_sizing_config or {}
        self._last_risk_sizing_snapshot = {
            "enabled": bool(_rsc.get("enabled")),
            "mode": str(_rsc.get("mode", "inverse_vol")),
            "applied": bool(rs_applied),
        }
        return out


def _safe_read_csv(path: Path) -> pd.DataFrame:
    """CSV yoksa veya boşsa boş DataFrame döndürür."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # pragma: no cover
        return pd.DataFrame()


def load_portfolio_inputs(
    state_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """
    execution_log, open_positions, trade_history ve (varsa) son equity snapshot'ı yükler.
    Döndürür: (execution_log, open_positions, trade_history, last_equity_df veya None).
    """
    state_dir = Path(state_dir)
    exec_df = _safe_read_csv(state_dir / "execution_log.csv")
    open_df = _safe_read_csv(state_dir / "open_positions.csv")
    hist_df = _safe_read_csv(state_dir / "trade_history.csv")
    curve_path = state_dir / "daily_equity_curve.csv"
    last_equity = None
    if curve_path.exists() and curve_path.stat().st_size > 0:
        try:
            curve_df = pd.read_csv(curve_path)
            if not curve_df.empty and "equity" in curve_df.columns:
                last_equity = curve_df.tail(1)
        except Exception:  # pylint: disable=broad-except
            pass
    return exec_df, open_df, hist_df, last_equity


def compute_realized_pnl(
    trade_history_df: pd.DataFrame,
    initial_capital: float,
    sizing_mode: str = DEFAULT_SIZING_MODE,
    max_positions: int = DEFAULT_MAX_POSITIONS,
    fixed_notional: Optional[float] = None,
) -> Tuple[float, pd.Series]:
    """
    trade_history.csv satırlarından kümülatif realized PnL hesaplar.
    Sizing engine ile tutarlı: allocation/shares sizing_mode ve position_weight'a göre.
    Döndürür: (total_realized_pnl, per_trade_realized_series).
    """
    required = ["entry_price", "exit_price"]
    if trade_history_df.empty or not all(c in trade_history_df.columns for c in required):
        return 0.0, pd.Series(dtype=float)
    total = 0.0
    per_trade: List[float] = []
    for _, r in trade_history_df.iterrows():
        try:
            entry_price = float(r.get("entry_price", 0.0))
            exit_price = float(r.get("exit_price", 0.0))
            pos_weight = r.get("position_weight")
            if pos_weight is not None:
                try:
                    pos_weight = float(pos_weight)
                except (TypeError, ValueError):
                    pos_weight = None
            size_out = compute_position_size(
                entry_price=entry_price,
                current_equity=initial_capital,
                sizing_mode=sizing_mode,
                max_positions=max_positions,
                position_weight=pos_weight,
                fixed_notional=fixed_notional,
            )
            shares = size_out["shares"]
            if shares <= 0:
                per_trade.append(0.0)
                continue
            entry_cost = shares * entry_price
            exit_value = shares * exit_price
            pnl = exit_value - entry_cost
            total += pnl
            per_trade.append(pnl)
        except (TypeError, ValueError):  # pylint: disable=broad-except
            per_trade.append(0.0)
    return total, pd.Series(per_trade)


def compute_portfolio_exposure_metrics(
    position_snapshot_df: pd.DataFrame,
    equity: float,
    cash: float,
    open_market_value: float,
    positions_count: int,
    max_positions: int,
) -> Dict[str, Any]:
    """
    Portföy exposure, utilization ve concentration metrikleri (saf fonksiyon).
    market_value ile mark-to-market tabanlı; boş portföyda 0/0 güvenli varsayılan.
    """
    gross_exposure = open_market_value
    invested_ratio = (open_market_value / equity) if equity > 0 else 0.0
    cash_ratio = (cash / equity) if equity > 0 else 0.0
    utilization_ratio = (positions_count / max_positions) if max_positions > 0 else 0.0
    if position_snapshot_df.empty or "market_value" not in position_snapshot_df.columns:
        largest_position_value = 0.0
        average_position_value = 0.0
    else:
        mv = position_snapshot_df["market_value"]
        largest_position_value = float(mv.max())
        average_position_value = float(mv.mean())
    largest_position_weight = (largest_position_value / equity) if equity > 0 else 0.0
    return {
        "gross_exposure": gross_exposure,
        "invested_ratio": invested_ratio,
        "cash_ratio": cash_ratio,
        "utilization_ratio": utilization_ratio,
        "largest_position_value": largest_position_value,
        "largest_position_weight": largest_position_weight,
        "average_position_value": average_position_value,
    }


def _fetch_mark_prices_for_tickers(
    tickers: List[str],
    period: str = DEFAULT_MARK_PRICE_PERIOD,
    universe: str = "nasdaq100",
) -> Dict[str, pd.DataFrame]:
    """
    Açık pozisyon ticker'ları için OHLCV verisini data store'dan yükler; testlerde monkeypatch edilebilir.
    Döndürür: ticker -> DataFrame (DatetimeIndex, Close kolonu).
    """
    if not tickers:
        return {}
    start_date, end_date = period_to_date_range(period)
    raw = load_universe_from_store(universe, tickers, start_date=start_date, end_date=end_date)
    data: Dict[str, pd.DataFrame] = {}
    for t, df in raw.items():
        if df is not None and not df.empty and "Close" in df.columns:
            data[t] = _dataframe_to_datetime_index(df).sort_index()
        else:
            logger.debug("Mark fiyat verisi store'da yok: %s", t)
    return data


def _lookup_mark_price(
    ticker: str,
    as_of_date: Optional[pd.Timestamp],
    data_df: Optional[pd.DataFrame],
    entry_price: float,
) -> Tuple[float, str]:
    """
    as_of_date için Close fiyatı arar; yoksa önceki Close, yoksa entry_price fallback.
    Döndürür: (current_price, price_source).
    """
    if as_of_date is None or pd.isna(as_of_date):
        return entry_price, PRICE_SOURCE_ENTRY_FALLBACK
    if data_df is None or data_df.empty or "Close" not in data_df.columns:
        return entry_price, PRICE_SOURCE_ENTRY_FALLBACK
    try:
        idx = data_df.index
        if hasattr(idx, "normalize"):
            idx = idx.normalize()
        as_of_norm = pd.Timestamp(as_of_date).normalize() if hasattr(as_of_date, "normalize") else pd.Timestamp(as_of_date)
    except Exception:  # pylint: disable=broad-except
        return entry_price, PRICE_SOURCE_ENTRY_FALLBACK
    close_series = data_df["Close"]
    if as_of_norm in idx:
        val = close_series.loc[as_of_norm]
        if pd.notna(val):
            return float(val), PRICE_SOURCE_ASOF_CLOSE
    # Önceki gün veya en son mevcut Close
    on_or_before = idx[idx <= as_of_norm]
    if len(on_or_before) > 0:
        last_date = on_or_before[-1]
        val = close_series.loc[last_date]
        if pd.notna(val):
            return float(val), PRICE_SOURCE_PREVIOUS_CLOSE
    return entry_price, PRICE_SOURCE_ENTRY_FALLBACK


def build_position_pnl_snapshot(
    open_positions: pd.DataFrame,
    price_data_by_ticker: Dict[str, pd.DataFrame],
    as_of_date: Optional[pd.Timestamp],
    initial_capital: float,
    max_positions: int,
    sizing_mode: str = DEFAULT_SIZING_MODE,
    current_equity: Optional[float] = None,
    fixed_notional: Optional[float] = None,
    strategy_weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Açık pozisyonlar için mark-to-market snapshot; sizing engine ile allocation/shares.
    Phase 8: strategy_weights verilirse her pozisyonun strategy_name'ine göre strategy_capital kullanılır.
    """
    base_cols = [
        "ticker", "entry_date", "entry_price", "position_weight", "shares", "cost",
        "current_price", "market_value", "unrealized_pnl", "price_source",
        "sizing_mode", "allocation", "target_weight_used",
    ]
    if open_positions.empty:
        return pd.DataFrame(columns=base_cols + (["strategy_name"] if strategy_weights else []))
    weight_col = "position_weight" if "position_weight" in open_positions.columns else None
    entry_col = "entry_price"
    entry_date_col = "entry_date" if "entry_date" in open_positions.columns else None
    strategy_col = "strategy_name" if "strategy_name" in open_positions.columns else None
    n_open = len(open_positions)

    rows: List[Dict[str, Any]] = []
    for _, r in open_positions.iterrows():
        entry_price = float(r.get(entry_col, 0.0))
        if entry_price <= 0:
            continue
        strategy_name = str(r.get(strategy_col, "default")) if strategy_col else "default"
        if strategy_weights:
            strategy_capital = initial_capital * float(strategy_weights.get(strategy_name, 1.0))
        else:
            strategy_capital = current_equity if current_equity is not None and current_equity > 0 else initial_capital
        pos_weight = r.get(weight_col)
        if pos_weight is not None:
            try:
                pos_weight = float(pos_weight)
            except (TypeError, ValueError):
                pos_weight = None
        size_out = compute_position_size(
            entry_price=entry_price,
            current_equity=strategy_capital,
            sizing_mode=sizing_mode,
            max_positions=max_positions,
            current_open_positions=n_open,
            position_weight=pos_weight,
            fixed_notional=fixed_notional,
        )
        shares = size_out["shares"]
        allocation = size_out["allocation"]
        target_weight_used = size_out["target_weight_used"]
        cost = shares * entry_price
        ticker = str(r.get("ticker", ""))
        entry_date = r.get(entry_date_col)
        if entry_date is not None and hasattr(entry_date, "normalize"):
            entry_date = pd.Timestamp(entry_date).normalize()
        elif entry_date is not None:
            try:
                entry_date = pd.Timestamp(entry_date)
            except Exception:  # pylint: disable=broad-except
                entry_date = None
        data_df = price_data_by_ticker.get(ticker)
        current_price, price_source = _lookup_mark_price(ticker, as_of_date, data_df, entry_price)
        market_value = shares * current_price
        unrealized_pnl = market_value - cost

        row_dict = {
            "ticker": ticker,
            "entry_date": entry_date,
            "entry_price": entry_price,
            "position_weight": pos_weight if pos_weight is not None else target_weight_used,
            "shares": shares,
            "cost": cost,
            "current_price": current_price,
            "market_value": market_value,
            "unrealized_pnl": unrealized_pnl,
            "price_source": price_source,
            "sizing_mode": size_out["sizing_mode_used"],
            "allocation": allocation,
            "target_weight_used": target_weight_used,
        }
        if strategy_weights or strategy_col:
            row_dict["strategy_name"] = strategy_name
        rows.append(row_dict)
    return pd.DataFrame(rows)


def compute_position_allocations(
    open_positions: pd.DataFrame,
    initial_capital: float,
    max_positions: int,
    sizing_mode: str = DEFAULT_SIZING_MODE,
    current_equity: Optional[float] = None,
    fixed_notional: Optional[float] = None,
) -> pd.DataFrame:
    """
    open_positions için position_sizer ile allocation/shares hesaplar (fiyat yok; current_price=entry).
    Snapshot şemasına sizing_mode, allocation, target_weight_used eklenir.
    """
    if open_positions.empty:
        return pd.DataFrame(
            columns=[
                "ticker", "entry_date", "entry_price", "position_weight", "shares", "cost",
                "current_price", "market_value", "unrealized_pnl", "price_source",
                "sizing_mode", "allocation", "target_weight_used",
            ]
        )
    equity_for_sizing = current_equity if current_equity is not None and current_equity > 0 else initial_capital
    weight_col = "position_weight" if "position_weight" in open_positions.columns else None
    entry_col = "entry_price"
    entry_date_col = "entry_date" if "entry_date" in open_positions.columns else None
    n_open = len(open_positions)

    rows: list[Dict[str, Any]] = []
    for _, r in open_positions.iterrows():
        entry_price = float(r.get(entry_col, 0.0))
        if entry_price <= 0:
            continue
        pos_weight = r.get(weight_col)
        if pos_weight is not None:
            try:
                pos_weight = float(pos_weight)
            except (TypeError, ValueError):
                pos_weight = None
        size_out = compute_position_size(
            entry_price=entry_price,
            current_equity=equity_for_sizing,
            sizing_mode=sizing_mode,
            max_positions=max_positions,
            current_open_positions=n_open,
            position_weight=pos_weight,
            fixed_notional=fixed_notional,
        )
        shares = size_out["shares"]
        allocation = size_out["allocation"]
        cost = shares * entry_price
        current_price = float(r.get("current_price", entry_price))
        market_value = shares * current_price
        unrealized_pnl = market_value - cost
        entry_date = r.get(entry_date_col)

        rows.append({
            "ticker": r.get("ticker", ""),
            "entry_date": entry_date,
            "entry_price": entry_price,
            "position_weight": pos_weight if pos_weight is not None else size_out["target_weight_used"],
            "shares": shares,
            "cost": cost,
            "current_price": current_price,
            "market_value": market_value,
            "unrealized_pnl": unrealized_pnl,
            "price_source": PRICE_SOURCE_ENTRY_FALLBACK,
            "sizing_mode": size_out["sizing_mode_used"],
            "allocation": allocation,
            "target_weight_used": size_out["target_weight_used"],
        })
    return pd.DataFrame(rows)


def build_portfolio_state_from_snapshot(
    position_snapshot_df: pd.DataFrame,
    initial_capital: float,
    trade_history: Optional[pd.DataFrame] = None,
    execution_log: Optional[pd.DataFrame] = None,
    as_of_date: Optional[pd.Timestamp] = None,
    max_positions: int = DEFAULT_MAX_POSITIONS,
    sizing_mode: str = DEFAULT_SIZING_MODE,
    fixed_notional: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """
    Position snapshot ve (opsiyonel) trade_history ile portföy state ve equity curve satırı üretir.
    Phase 8: position_snapshot'ta strategy_name varsa strategy_equity_curve satırları döner.
    Döndürür: (portfolio_state, equity_row, strategy_equity_rows).
    """
    realized_pnl, _ = compute_realized_pnl(
        trade_history if trade_history is not None and not trade_history.empty else pd.DataFrame(),
        initial_capital,
        sizing_mode=sizing_mode,
        max_positions=max_positions,
        fixed_notional=fixed_notional,
    )
    if position_snapshot_df.empty:
        invested = 0.0
        open_market_value = 0.0
        unrealized_pnl = 0.0
    else:
        invested = float(position_snapshot_df["cost"].sum())
        open_market_value = float(position_snapshot_df["market_value"].sum())
        if "unrealized_pnl" in position_snapshot_df.columns:
            unrealized_pnl = float(position_snapshot_df["unrealized_pnl"].sum())
        else:
            unrealized_pnl = open_market_value - invested
    cash = initial_capital - invested
    equity = cash + open_market_value + realized_pnl
    positions_count = len(position_snapshot_df)

    exposure = compute_portfolio_exposure_metrics(
        position_snapshot_df, equity, cash, open_market_value, positions_count, max_positions
    )

    portfolio_state: Dict[str, Any] = {
        "as_of_date": as_of_date,
        "initial_capital": initial_capital,
        "cash_balance": cash,
        "cash": cash,
        "invested_capital": invested,
        "invested": invested,
        "open_market_value": open_market_value,
        "total_equity": equity,
        "equity": equity,
        "realized_pnl": realized_pnl,
        "unrealized_pnl": unrealized_pnl,
        "open_positions_count": positions_count,
        "positions_count": positions_count,
        **exposure,
    }
    strategy_equity_rows: List[Dict[str, Any]] = []
    if "strategy_name" in position_snapshot_df.columns and not position_snapshot_df.empty:
        for strat, grp in position_snapshot_df.groupby("strategy_name", dropna=False):
            s_invested = float(grp["cost"].sum())
            s_mv = float(grp["market_value"].sum())
            s_unreal = float(grp["unrealized_pnl"].sum()) if "unrealized_pnl" in grp.columns else s_mv - s_invested
            strategy_equity_rows.append({
                "date": as_of_date,
                "strategy_name": str(strat) if pd.notna(strat) else "default",
                "equity": s_mv,
                "realized_pnl": 0.0,
                "unrealized_pnl": s_unreal,
            })
            portfolio_state[f"strategy_{strat}_invested"] = s_invested
            portfolio_state[f"strategy_{strat}_equity"] = s_mv
            portfolio_state[f"strategy_{strat}_unrealized_pnl"] = s_unreal

    filled_today = 0
    if execution_log is not None and not execution_log.empty and "execution_status" in execution_log.columns:
        filled_today = int((execution_log["execution_status"] == "FILLED").sum())
    portfolio_state["filled_count_today"] = filled_today

    equity_row: Dict[str, Any] = {
        "date": as_of_date,
        "equity": equity,
        "cash": cash,
        "invested": invested,
        "open_market_value": open_market_value,
        "realized_pnl_cumul": realized_pnl,
        "unrealized_pnl": unrealized_pnl,
        "positions_count": positions_count,
        "notes": "",
        **exposure,
    }
    return portfolio_state, equity_row, strategy_equity_rows


def build_portfolio_state(
    open_positions: pd.DataFrame,
    trade_history: pd.DataFrame,
    execution_log: pd.DataFrame,
    initial_capital: float,
    max_positions: int,
    as_of_date: Optional[pd.Timestamp] = None,
    sizing_mode: str = DEFAULT_SIZING_MODE,
    fixed_notional: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """
    Geriye dönük uyumluluk: open_positions ile snapshot üretir (current_price=entry_price),
    sonra build_portfolio_state_from_snapshot çağırır.
    Döndürür: (portfolio_state_dict, equity_curve_row_dict, position_snapshot_df).
    """
    snapshot_df = compute_position_allocations(
        open_positions, initial_capital, max_positions,
        sizing_mode=sizing_mode, current_equity=initial_capital, fixed_notional=fixed_notional,
    )
    if not snapshot_df.empty and "unrealized_pnl" not in snapshot_df.columns:
        snapshot_df = snapshot_df.copy()
        snapshot_df["unrealized_pnl"] = snapshot_df["market_value"] - snapshot_df["cost"]
    state, equity_row, strategy_equity_rows = build_portfolio_state_from_snapshot(
        snapshot_df, initial_capital, trade_history=trade_history,
        execution_log=execution_log, as_of_date=as_of_date,
        max_positions=max_positions,
        sizing_mode=sizing_mode,
        fixed_notional=fixed_notional,
    )
    return state, equity_row, snapshot_df


def write_portfolio_outputs(
    state_dir: Path,
    portfolio_state: Dict[str, Any],
    equity_row: Dict[str, Any],
    position_snapshot: pd.DataFrame,
    strategy_equity_rows: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """
    portfolio_state.csv (overwrite), daily_equity_curve.csv (append), position_pnl_snapshot.csv (overwrite) yazar.
    Phase 8: strategy_equity_rows verilirse strategy_equity_curve.csv append.
    """
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)

    # portfolio_state.csv — tek satır, overwrite
    state_path = state_dir / "portfolio_state.csv"
    state_df = pd.DataFrame([{k: v for k, v in portfolio_state.items()}])
    state_df.to_csv(state_path, index=False)
    logger.debug("portfolio_state.csv yazıldı: %s", state_path)

    # daily_equity_curve.csv — append
    curve_path = state_dir / "daily_equity_curve.csv"
    curve_df = pd.DataFrame([equity_row])
    if curve_path.exists():
        existing = pd.read_csv(curve_path)
        curve_df = pd.concat([existing, curve_df], ignore_index=True)
    curve_df.to_csv(curve_path, index=False)
    logger.debug("daily_equity_curve.csv güncellendi: %s", curve_path)

    # strategy_equity_curve.csv — append (Phase 8)
    if strategy_equity_rows:
        strat_curve_path = state_dir / "strategy_equity_curve.csv"
        strat_df = pd.DataFrame(strategy_equity_rows)
        if strat_curve_path.exists():
            existing = pd.read_csv(strat_curve_path)
            strat_df = pd.concat([existing, strat_df], ignore_index=True)
        strat_df.to_csv(strat_curve_path, index=False)
        logger.debug("strategy_equity_curve.csv güncellendi: %s", strat_curve_path)

    # position_pnl_snapshot.csv — overwrite
    snap_path = state_dir / "position_pnl_snapshot.csv"
    if position_snapshot.empty:
        position_snapshot.to_csv(snap_path, index=False)
    else:
        position_snapshot.to_csv(snap_path, index=False)
    logger.debug("position_pnl_snapshot.csv yazıldı: %s", snap_path)


def _load_strategy_weights_from_config(config_path: Optional[Path] = None) -> Optional[Dict[str, float]]:
    """configs/strategies.yaml'dan allocation_weight sözlüğü döner; yoksa None."""
    try:
        import yaml
        p = Path(config_path or "configs/strategies.yaml")
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        strategies = data.get("strategies") if isinstance(data, dict) else {}
        if not strategies or not isinstance(strategies, dict):
            return None
        weights = {}
        for name, cfg in strategies.items():
            if isinstance(cfg, dict) and "allocation_weight" in cfg:
                weights[str(name)] = float(cfg["allocation_weight"])
        total = sum(weights.values())
        if total <= 0:
            return None
        if abs(total - 1.0) > 1e-6:
            weights = {k: v / total for k, v in weights.items()}
        return weights
    except Exception:  # pylint: disable=broad-except
        return None


def run_portfolio_engine(
    state_dir: Path,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    max_positions: int = DEFAULT_MAX_POSITIONS,
    as_of_date: Optional[str] = None,
    period: str = DEFAULT_MARK_PRICE_PERIOD,
    fetch_mark_prices: Optional[Callable[..., Dict[str, pd.DataFrame]]] = None,
    sizing_mode: str = DEFAULT_SIZING_MODE,
    fixed_notional: Optional[float] = None,
    strategy_weights: Optional[Dict[str, float]] = None,
) -> None:
    """
    Pipeline'dan çağrılmak için: state_dir'den okuyup mark-to-market portföy çıktılarını yazar.
    Phase 8: strategy_weights verilirse (veya configs/strategies.yaml'dan yüklenirse) strateji bazlı sermaye kullanılır.
    """
    state_dir = Path(state_dir)
    as_of_ts = pd.Timestamp(as_of_date) if as_of_date else None
    exec_df, open_df, hist_df, _ = load_portfolio_inputs(state_dir)
    # as_of_date boşsa: mümkünse state içinden türet (equity curve date zorunlu dolu olmalı)
    if as_of_ts is None or pd.isna(as_of_ts):
        inferred: Optional[pd.Timestamp] = None
        try:
            if exec_df is not None and not exec_df.empty:
                for c in ("actual_execution_date", "intended_execution_date", "signal_date"):
                    if c in exec_df.columns:
                        d = pd.to_datetime(exec_df[c], errors="coerce").dropna()
                        if not d.empty:
                            inferred = pd.Timestamp(d.max()).normalize()
                            break
        except Exception:  # pragma: no cover
            inferred = None
        if inferred is None:
            try:
                if open_df is not None and not open_df.empty and "entry_date" in open_df.columns:
                    d = pd.to_datetime(open_df["entry_date"], errors="coerce").dropna()
                    if not d.empty:
                        inferred = pd.Timestamp(d.max()).normalize()
            except Exception:  # pragma: no cover
                inferred = None
        if inferred is None:
            try:
                if hist_df is not None and not hist_df.empty:
                    for c in ("exit_date", "entry_date"):
                        if c in hist_df.columns:
                            d = pd.to_datetime(hist_df[c], errors="coerce").dropna()
                            if not d.empty:
                                inferred = pd.Timestamp(d.max()).normalize()
                                break
            except Exception:  # pragma: no cover
                inferred = None
        as_of_ts = inferred if inferred is not None else pd.Timestamp.utcnow().normalize()
    logger.info("portfolio_engine as_of_date=%s inferred_as_of_ts=%s", as_of_date or "—", str(as_of_ts) if as_of_ts is not None else "—")
    if not open_df.empty and "strategy_name" not in open_df.columns and not exec_df.empty and "strategy_name" in exec_df.columns:
        filled = exec_df[exec_df["execution_status"].astype(str).str.upper() == "FILLED"]
        if not filled.empty:
            ticker_to_strategy = filled.groupby("ticker")["strategy_name"].first().to_dict()
            open_df = open_df.copy()
            open_df["strategy_name"] = open_df["ticker"].astype(str).map(lambda t: ticker_to_strategy.get(t, "default"))
    equity_for_sizing = initial_capital
    if strategy_weights is None and ("strategy_name" in open_df.columns if not open_df.empty else False):
        strategy_weights = _load_strategy_weights_from_config()

    if open_df.empty:
        position_snapshot = build_position_pnl_snapshot(
            open_df, {}, as_of_ts, initial_capital, max_positions,
            sizing_mode=sizing_mode, current_equity=equity_for_sizing, fixed_notional=fixed_notional,
            strategy_weights=strategy_weights,
        )
    else:
        tickers = open_df["ticker"].astype(str).unique().tolist()
        if fetch_mark_prices is not None:
            price_data = fetch_mark_prices(tickers, period)
        else:
            price_data = _fetch_mark_prices_for_tickers(tickers, period=period)
        position_snapshot = build_position_pnl_snapshot(
            open_df, price_data, as_of_ts, initial_capital, max_positions,
            sizing_mode=sizing_mode, current_equity=equity_for_sizing, fixed_notional=fixed_notional,
            strategy_weights=strategy_weights,
        )

    portfolio_state, equity_row, strategy_equity_rows = build_portfolio_state_from_snapshot(
        position_snapshot,
        initial_capital,
        trade_history=hist_df,
        execution_log=exec_df,
        as_of_date=as_of_ts,
        max_positions=max_positions,
        sizing_mode=sizing_mode,
        fixed_notional=fixed_notional,
    )
    write_portfolio_outputs(
        state_dir, portfolio_state, equity_row, position_snapshot,
        strategy_equity_rows=strategy_equity_rows or None,
    )
    logger.info("portfolio_engine equity_row_date=%s equity=%.2f", str(equity_row.get("date") or "—"), float(portfolio_state["total_equity"]))
    logger.info(
        "Portfolio engine tamamlandı: equity=%.2f, cash=%.2f, positions=%d",
        portfolio_state["total_equity"],
        portfolio_state["cash_balance"],
        portfolio_state["open_positions_count"],
    )


SIZING_MODE_CHOICES = ("fixed_notional", "equal_weight", "active_slot_equal_weight")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Portföy sermaye ve equity metrikleri üretir (Phase 3).",
    )
    parser.add_argument("--state-dir", type=str, default="outputs/paper_trading")
    parser.add_argument("--initial-capital", type=float, default=DEFAULT_INITIAL_CAPITAL)
    parser.add_argument("--max-positions", type=int, default=DEFAULT_MAX_POSITIONS)
    parser.add_argument("--as-of-date", type=str, default=None)
    parser.add_argument(
        "--sizing-mode",
        type=str,
        choices=SIZING_MODE_CHOICES,
        default=DEFAULT_SIZING_MODE,
        help="Pozisyon büyüklüğü modu (varsayılan: equal_weight)",
    )
    parser.add_argument(
        "--fixed-notional",
        type=float,
        default=DEFAULT_FIXED_NOTIONAL,
        help="fixed_notional modunda kullanılacak sabit dolar tutarı (varsayılan: 10000)",
    )
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    run_portfolio_engine(
        state_dir=Path(args.state_dir),
        initial_capital=args.initial_capital,
        max_positions=args.max_positions,
        as_of_date=args.as_of_date,
        sizing_mode=args.sizing_mode,
        fixed_notional=args.fixed_notional,
    )


if __name__ == "__main__":
    main()
