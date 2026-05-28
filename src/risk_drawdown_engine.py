from __future__ import annotations

"""
Risk / Drawdown Protection Engine (v1).

Amaç:
- Portföy seviyesinde drawdown, exposure ve son dönem performansını izleyip
  ALLOW / REDUCE / BLOCK kararları üretmek.
- Kötü dönemlerde yeni pozisyon açma hızını azaltmak veya tamamen durdurmak.

Bu modül:
- Sadece mevcut CSV/state çıktılarından (equity curve, trade_history, open_positions, signals) beslenir.
- Gerçek emir göndermez; decision + scale factor üretir.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import math
import pandas as pd


RISK_ALLOW = "ALLOW"
RISK_REDUCE = "REDUCE"
RISK_BLOCK = "BLOCK"


@dataclass
class RiskDrawdownConfig:
    """Risk/drawdown koruma ayarları."""

    use_risk_drawdown_engine: bool = True

    # Drawdown
    max_drawdown_limit: float = -0.25  # -%25 altında BLOCK
    reduce_drawdown_threshold: float = -0.15  # -%15 altında REDUCE
    rolling_window_days: int = 60

    # Cooldown
    cooldown_days_after_block: int = 5
    cooldown_days_after_reduce: int = 3

    # Loss streak / son dönem kalite
    max_loss_streak: int = 5
    recent_trades_lookback: int = 50
    min_recent_win_rate: float = 0.4  # bu seviyenin altı tehlike

    # Exposure
    max_gross_exposure: float = 1.0  # toplam ağırlık
    max_positions: int = 5

    # Scale-down
    reduced_risk_scale_factor: float = 0.5  # REDUCE modunda pozisyon büyüklüğü çarpanı


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        v = float(val)
        if math.isnan(v):
            return default
        return v
    except (TypeError, ValueError):
        return default


def compute_drawdown_state(equity_df: pd.DataFrame, cfg: RiskDrawdownConfig) -> Dict[str, Optional[float]]:
    """
    Equity curve üzerinden current ve rolling drawdown hesaplar.
    Beklenen kolonlar:
    - date
    - equity
    """
    if equity_df is None or equity_df.empty or "equity" not in equity_df.columns:
        return {
            "current_drawdown": None,
            "rolling_drawdown": None,
            "max_drawdown": None,
        }

    # Eksik günlerde equity NaN olabilir; drawdown NaN üretmesin diye sonlu değerler kullanılır
    eq = pd.to_numeric(equity_df["equity"], errors="coerce").dropna().reset_index(drop=True)
    if eq.empty:
        return {
            "current_drawdown": None,
            "rolling_drawdown": None,
            "max_drawdown": None,
        }
    run_max = eq.cummax()
    dd = (eq - run_max) / run_max.replace(0, float("nan"))
    current_dd = float(dd.iloc[-1])
    max_dd = float(dd.min())

    if len(eq) > cfg.rolling_window_days:
        window_eq = eq.iloc[-cfg.rolling_window_days :]
        w_run_max = window_eq.cummax()
        w_dd = (window_eq - w_run_max) / w_run_max.replace(0, float("nan"))
        rolling_dd = float(w_dd.min())
    else:
        rolling_dd = max_dd

    return {
        "current_drawdown": current_dd,
        "rolling_drawdown": rolling_dd,
        "max_drawdown": max_dd,
    }


def _compute_loss_streak_and_recent_stats(
    trade_history_df: pd.DataFrame,
    cfg: RiskDrawdownConfig,
) -> Dict[str, Optional[float]]:
    """
    Trade history üzerinden loss streak ve son dönem istatistiklerini hesaplar.
    Beklenen kolonlar:
    - realized_return veya return_pct
    """
    if trade_history_df is None or trade_history_df.empty:
        return {
            "loss_streak": None,
            "recent_win_rate": None,
            "recent_avg_return": None,
        }

    col = None
    for c in ("realized_return", "return_pct"):
        if c in trade_history_df.columns:
            col = c
            break
    if col is None:
        return {
            "loss_streak": None,
            "recent_win_rate": None,
            "recent_avg_return": None,
        }

    rets = trade_history_df[col].astype(float).tolist()
    # Loss streak: sondan başlayarak arka arkaya negatif trade sayısı
    loss_streak = 0
    for r in reversed(rets):
        if r < 0:
            loss_streak += 1
        else:
            break

    # Son recent_trades_lookback trade için win rate ve ortalama
    recent = rets[-cfg.recent_trades_lookback :] if len(rets) >= 1 else []
    if not recent:
        return {
            "loss_streak": loss_streak,
            "recent_win_rate": None,
            "recent_avg_return": None,
        }
    wins = sum(1 for r in recent if r > 0)
    recent_win_rate = wins / len(recent)
    recent_avg = sum(recent) / len(recent)
    return {
        "loss_streak": float(loss_streak),
        "recent_win_rate": float(recent_win_rate),
        "recent_avg_return": float(recent_avg),
    }


def _compute_exposure_state(open_positions_df: pd.DataFrame, cfg: RiskDrawdownConfig) -> Dict[str, float]:
    """
    Açık pozisyonlardan exposure ve pozisyon sayısını çıkarır.
    Beklenen kolonlar:
    - ticker
    - position_weight (opsiyonel; yoksa eşit ağırlık varsayılarak tahmin edilir)
    """
    if open_positions_df is None or open_positions_df.empty:
        return {
            "open_positions": 0,
            "gross_exposure": 0.0,
        }

    n = int(len(open_positions_df))
    if "position_weight" in open_positions_df.columns:
        exposure = float(open_positions_df["position_weight"].astype(float).sum())
    else:
        # Basit varsayım: eşit ağırlık
        exposure = float(min(1.0, n / max(1, cfg.max_positions)))

    return {
        "open_positions": n,
        "gross_exposure": exposure,
    }


def evaluate_risk_state(
    state_dir: str | Path,
    cfg: Optional[RiskDrawdownConfig] = None,
    today: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Mevcut state dizininden (paper trading veya simülasyon state) risk durumunu hesaplar.

    Beklenen dosyalar (varsa kullanılır):
    - daily_equity_curve.csv (kolon: equity)
    - trade_history.csv (kolon: realized_return veya return_pct)
    - open_positions.csv (kolon: ticker, position_weight)
    - risk_state_history.csv (cooldown takibi için, v1'de opsiyonel)
    """
    cfg = cfg or RiskDrawdownConfig()
    state_path = Path(state_dir)

    import logging

    logger = logging.getLogger(__name__)

    # Equity kaynağı:
    # - Öncelik: daily_equity_curve.csv (kolon: equity)
    # - Yoksa: paper_equity_tracker.csv (kolonlar: date, portfolio_value, spy_value)
    equity_df = _safe_read_csv(state_path / "daily_equity_curve.csv")
    if equity_df.empty or "equity" not in equity_df.columns:
        logger.info("daily_equity_curve.csv bulunamadı, paper_equity_tracker.csv kullanılıyor.")
        equity_df = _safe_read_csv(state_path / "paper_equity_tracker.csv")
        if not equity_df.empty and "portfolio_value" in equity_df.columns:
            # İstenen: portfolio_value -> equity, date'i index yap
            if "date" in equity_df.columns:
                equity_df = equity_df.copy()
                equity_df["date"] = pd.to_datetime(equity_df["date"], errors="coerce")
                equity_df = equity_df.dropna(subset=["date"])
                equity_df = equity_df.rename(columns={"portfolio_value": "equity"})
                equity_df = equity_df.set_index("date")
            else:
                equity_df = equity_df.rename(columns={"portfolio_value": "equity"})

    trades_df = _safe_read_csv(state_path / "trade_history.csv")

    # Open positions kaynağı:
    # - Öncelik: open_positions.csv (kolon: ticker, position_weight)
    # - Yoksa: portfolio_state.csv (kolonlar: ticker, entry_price, holding_days, ...)
    #   position_weight yoksa eşit ağırlık olarak üret.
    open_df = _safe_read_csv(state_path / "open_positions.csv")
    if open_df.empty:
        logger.info("open_positions.csv bulunamadı, portfolio_state.csv kullanılıyor.")
        open_df = _safe_read_csv(state_path / "portfolio_state.csv")
        if not open_df.empty and "position_weight" not in open_df.columns:
            n = int(len(open_df))
            w = (1.0 / n) if n > 0 else 0.0
            open_df = open_df.copy()
            open_df["position_weight"] = float(w)

    history_path = state_path / "risk_state_history.csv"
    history_df = _safe_read_csv(history_path)

    dd_state = compute_drawdown_state(equity_df, cfg)
    perf_state = _compute_loss_streak_and_recent_stats(trades_df, cfg)
    exp_state = _compute_exposure_state(open_df, cfg)

    # Cooldown gün sayısı (varsa tarih kolonundan hesaplanabilir, v1'de sadece satır sayısı ile yaklaşık)
    cooldown_days_remaining = None
    last_decision = None
    if not history_df.empty and "risk_decision" in history_df.columns:
        last_decision = str(history_df.iloc[-1]["risk_decision"])
        # Son BLOCK/REDUCE kararından bu yana geçen gün sayısını saymak için satır sayısını kaba temsil olarak kullan
        # (v1: tarih bilgilendirmesi yoksa; ileride date kolonu eklenebilir)
        total_entries = len(history_df)
        # Basit yaklaşım: eğer son satır BLOCK ise cooldown_days_after_block, REDUCE ise cooldown_days_after_reduce
        if last_decision == RISK_BLOCK:
            cooldown_days_remaining = cfg.cooldown_days_after_block
        elif last_decision == RISK_REDUCE:
            cooldown_days_remaining = cfg.cooldown_days_after_reduce

    return {
        "drawdown_state": dd_state,
        "performance_state": perf_state,
        "exposure_state": exp_state,
        "last_decision": last_decision,
        "cooldown_days_remaining": cooldown_days_remaining,
    }


def risk_decision_for_day(
    risk_state: Dict[str, Any],
    cfg: Optional[RiskDrawdownConfig] = None,
) -> Dict[str, Any]:
    """
    Günlük risk kararını (ALLOW/REDUCE/BLOCK) ve ölçek faktörünü üretir.

    Girdi: evaluate_risk_state çıktısı.
    """
    cfg = cfg or RiskDrawdownConfig()
    dd = risk_state.get("drawdown_state", {}) or {}
    perf = risk_state.get("performance_state", {}) or {}
    exp = risk_state.get("exposure_state", {}) or {}

    current_dd = _safe_float(dd.get("current_drawdown"), 0.0)
    max_dd = _safe_float(dd.get("max_drawdown"), 0.0)
    rolling_dd = _safe_float(dd.get("rolling_drawdown"), max_dd)

    loss_streak = _safe_float(perf.get("loss_streak"), 0.0)
    recent_win_rate = perf.get("recent_win_rate")

    open_positions = int(_safe_float(exp.get("open_positions"), 0.0))
    gross_exposure = _safe_float(exp.get("gross_exposure"), 0.0)

    reasons: List[str] = []
    decision = RISK_ALLOW
    risk_scale_factor = 1.0
    allowed_new_positions = cfg.max_positions
    block_new_entries_flag = False

    # 1) Aşırı drawdown → BLOCK
    if max(current_dd, rolling_dd, max_dd) <= cfg.max_drawdown_limit:
        decision = RISK_BLOCK
        risk_scale_factor = 0.0
        allowed_new_positions = 0
        block_new_entries_flag = True
        reasons.append(f"drawdown_limit_asti(max_dd={max_dd:.2%})")

    # 2) Orta seviye drawdown → REDUCE
    elif max(current_dd, rolling_dd) <= cfg.reduce_drawdown_threshold:
        decision = RISK_REDUCE
        risk_scale_factor = cfg.reduced_risk_scale_factor
        allowed_new_positions = max(0, int(cfg.max_positions * cfg.reduced_risk_scale_factor))
        reasons.append(
            f"drawdown_reduce_threshold_altinda(current={current_dd:.2%}, rolling={rolling_dd:.2%})"
        )

    # 3) Loss streak / düşük son dönem win rate
    if loss_streak >= cfg.max_loss_streak:
        if decision == RISK_ALLOW:
            decision = RISK_REDUCE
            risk_scale_factor = cfg.reduced_risk_scale_factor
            allowed_new_positions = max(0, int(cfg.max_positions * cfg.reduced_risk_scale_factor))
        reasons.append(f"loss_streak_yuksek({int(loss_streak)})")

    if recent_win_rate is not None and recent_win_rate < cfg.min_recent_win_rate:
        if decision == RISK_ALLOW:
            decision = RISK_REDUCE
            risk_scale_factor = cfg.reduced_risk_scale_factor
            allowed_new_positions = max(0, int(cfg.max_positions * cfg.reduced_risk_scale_factor))
        reasons.append(f"recent_win_rate_zayif({recent_win_rate:.2%})")

    # 4) Exposure sınırları (çok agresiften korunmak için)
    if gross_exposure >= cfg.max_gross_exposure + 1e-6 or open_positions >= cfg.max_positions:
        # Yeni girişlerin çoğunu engelle
        if decision == RISK_ALLOW:
            decision = RISK_REDUCE
            risk_scale_factor = min(risk_scale_factor, cfg.reduced_risk_scale_factor)
        allowed_new_positions = max(0, cfg.max_positions - open_positions)
        if allowed_new_positions == 0:
            block_new_entries_flag = True
        reasons.append(
            f"exposure_sinirina_yakin(open={open_positions}, gross_exposure={gross_exposure:.2f})"
        )

    if not reasons:
        reasons.append("normal_durum")

    return {
        "risk_decision": decision,
        "risk_reasons": reasons,
        "current_drawdown": current_dd,
        "rolling_drawdown": rolling_dd,
        "max_drawdown": max_dd,
        "loss_streak": loss_streak,
        "recent_win_rate": recent_win_rate,
        "open_positions": open_positions,
        "gross_exposure": gross_exposure,
        "allowed_new_positions": allowed_new_positions,
        "risk_scale_factor": risk_scale_factor,
        "block_new_entries_flag": block_new_entries_flag,
    }


def apply_risk_controls(
    signals_df: pd.DataFrame,
    risk_decision: Dict[str, Any],
) -> pd.DataFrame:
    """
    Günlük risk kararını sinyal listesine uygular:
    - BLOCK ise tüm sinyalleri "engellenmiş" olarak işaretler.
    - REDUCE ise allowed_new_positions kadarını bırakır, gerisini engeller.
    - ALLOW ise sinyallere dokunmaz (sadece açıklama kolonları eklenir).

    Beklenen kolonlar:
    - ticker (seçim için)
    - suggested_priority_rank veya portfolio_rank (varsa sıralama için)
    """
    if signals_df is None or signals_df.empty:
        return signals_df if signals_df is not None else pd.DataFrame()

    df = signals_df.copy()
    df["risk_blocked"] = False
    df["risk_decision"] = risk_decision.get("risk_decision")
    df["risk_reasons"] = ";".join(risk_decision.get("risk_reasons", []))

    decision = risk_decision.get("risk_decision")
    allowed_new = int(_safe_float(risk_decision.get("allowed_new_positions"), len(df)))

    if decision == RISK_BLOCK:
        df["risk_blocked"] = True
        return df

    # Sinyalleri priority'ye göre sırala
    sort_col = None
    for c in ("portfolio_rank", "suggested_priority_rank", "ranking_score"):
        if c in df.columns:
            sort_col = c
            break
    if sort_col is not None:
        ascending = sort_col in ("portfolio_rank", "suggested_priority_rank")
        df = df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)

    if decision == RISK_REDUCE and allowed_new < len(df):
        # allowed_new kadarını bırak, geri kalanları risk_blocked yap
        df.loc[allowed_new:, "risk_blocked"] = True

    return df


def risk_decision_for_state_dir(
    state_dir: str | Path,
    cfg: Optional[RiskDrawdownConfig] = None,
) -> Dict[str, Any]:
    """
    Tek adımda:
    - state dizininden risk_state hesapla
    - risk_decision üret
    Döndürdüğü dict hem raporlama hem de apply_risk_controls için kullanılabilir.
    """
    cfg = cfg or RiskDrawdownConfig()
    state = evaluate_risk_state(state_dir, cfg)
    decision = risk_decision_for_day(state, cfg)
    return {
        "risk_state": state,
        "decision": decision,
    }

