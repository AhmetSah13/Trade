from __future__ import annotations

"""
Portfolio Construction Engine (v1).

Amaç:
- Signal Quality filtresini geçmiş aday sinyaller arasından, portföy kapasitesi ve
  çeşitlendirme kısıtları altında hangi sinyallerin portföye gireceğine karar vermek.
- Deterministik bir sıralama + seçim + tahsis (allocation) katmanı sağlamak.

Bu modül:
- Strateji mantığını değiştirmez.
- Harici veri kaynağı veya ML eklemez.
- Mevcut sinyal kolonlarını (quality_score, ranking_score, breakout_strength, volume_ratio, trend_strength vb.)
  kullanır ve eksik kolonlarda güvenli fallback uygular.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import math
import pandas as pd


ALLOCATION_EQUAL_WEIGHT = "equal_weight"
ALLOCATION_SCORE_WEIGHTED = "score_weighted"


@dataclass
class PortfolioConstructionConfig:
    """Portföy seçim ve tahsis ayarları."""

    use_portfolio_construction: bool = True
    max_positions: int = 5
    available_capital: float = 1.0  # paper pipeline için 1.0 normalize; gerçek para için 100_000 vb.
    allocation_mode: str = ALLOCATION_EQUAL_WEIGHT

    # Çeşitlendirme
    max_per_sector: int = 2
    sector_column_candidates: Tuple[str, ...] = ("sector", "Sector", "gics_sector", "GICS_Sector")

    # Skor bileşen ağırlıkları (0–1 arası; toplamın 1 olması şart değil, normalize edilir)
    w_quality: float = 0.45
    w_edge: float = 0.15
    w_ranking: float = 0.20
    w_breakout: float = 0.10
    w_volume: float = 0.05
    w_trend: float = 0.05
    # Relative strength skoru (rs_score) için opsiyonel ağırlık
    w_rs: float = 0.05

    # Minimum kalite eşiği (adaylar zaten quality filtresinden geçmiş olsa da ikinci bir güvenlik)
    min_quality_score: float = 0.0


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        if isinstance(val, float) and math.isnan(val):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _find_sector_column(df: pd.DataFrame, cfg: PortfolioConstructionConfig) -> Optional[str]:
    for c in cfg.sector_column_candidates:
        if c in df.columns:
            return c
    return None


def rank_portfolio_candidates(
    candidates_df: pd.DataFrame,
    cfg: Optional[PortfolioConstructionConfig] = None,
) -> pd.DataFrame:
    """
    Adayları deterministik olarak sıralar ve allocation_score üretir.

    Beklenen kolonlar (opsiyonel):
    - quality_score (0–1)
    - edge_score (0–1) varsa
    - ranking_score (modelin mevcut ranking skoru)
    - breakout_strength (0–?)
    - volume_ratio (1.0+)
    - trend_strength (Close/SMA50 ~ 1.0+)
    """
    if candidates_df is None or candidates_df.empty:
        return pd.DataFrame()

    cfg = cfg or PortfolioConstructionConfig()
    df = candidates_df.copy()

    # Skorları güvenli şekilde al
    quality = df.get("quality_score", pd.Series([0.0] * len(df))).apply(lambda x: _clip01(_safe_float(x, 0.0)))
    edge = df.get("edge_score", pd.Series([0.0] * len(df))).apply(lambda x: _clip01(_safe_float(x, 0.0)))

    # ranking_score ham ölçekte olabilir; robust normalize edelim
    if "ranking_score" in df.columns:
        r = df["ranking_score"].apply(lambda x: _safe_float(x, 0.0)).astype(float)
        r_min = float(r.min())
        r_max = float(r.max())
        if r_max > r_min:
            ranking_norm = (r - r_min) / (r_max - r_min)
        else:
            ranking_norm = pd.Series([0.0] * len(df))
    else:
        ranking_norm = pd.Series([0.0] * len(df))

    breakout = df.get("breakout_strength", pd.Series([0.0] * len(df))).apply(lambda x: _safe_float(x, 0.0))
    breakout_norm = breakout.apply(lambda x: _clip01(min(1.0, x / 0.03)))  # ~3% kırılma iyi

    volume_ratio = df.get("volume_ratio", pd.Series([0.0] * len(df))).apply(lambda x: _safe_float(x, 0.0))
    volume_norm = volume_ratio.apply(lambda x: _clip01(min(1.0, x / 3.0)))  # 3x hacim spike iyi

    trend_strength = df.get("trend_strength", pd.Series([0.0] * len(df))).apply(lambda x: _safe_float(x, 0.0))
    # 1.00 → 0.0, 1.08 → 1.0
    trend_norm = trend_strength.apply(lambda x: _clip01((x - 1.0) / 0.08))

    # RS skoru: 0–1 bandında beklenir; yoksa nötr 0.5 kullanılır
    rs_series = df.get("rs_score", pd.Series([0.5] * len(df))).apply(lambda x: _clip01(_safe_float(x, 0.5)))

    # Ağırlıkları normalize et (toplam 0 ise tümünü 0 kabul et)
    weights = {
        "quality": float(cfg.w_quality),
        "edge": float(cfg.w_edge),
        "ranking": float(cfg.w_ranking),
        "breakout": float(cfg.w_breakout),
        "volume": float(cfg.w_volume),
        "trend": float(cfg.w_trend),
        "rs": float(cfg.w_rs),
    }
    w_sum = sum(max(0.0, v) for v in weights.values())
    if w_sum <= 0:
        w_sum = 1.0
    for k in weights:
        weights[k] = max(0.0, weights[k]) / w_sum

    allocation_score = (
        weights["quality"] * quality
        + weights["edge"] * edge
        + weights["ranking"] * ranking_norm
        + weights["breakout"] * breakout_norm
        + weights["volume"] * volume_norm
        + weights["trend"] * trend_norm
        + weights["rs"] * rs_series
    )

    df["allocation_score"] = allocation_score.astype(float)
    # Deterministik tie-breaker: allocation_score, quality_score, ranking_score, ticker
    sort_cols = []
    if "allocation_score" in df.columns:
        sort_cols.append("allocation_score")
    if "quality_score" in df.columns:
        sort_cols.append("quality_score")
    if "ranking_score" in df.columns:
        sort_cols.append("ranking_score")
    if "ticker" in df.columns:
        sort_cols.append("ticker")

    ascending = [False] * (len(sort_cols) - (1 if "ticker" in sort_cols else 0)) + ([True] if "ticker" in sort_cols else [])
    # Yukarıdaki yaklaşımda ticker'a True, geri kalanlara False verelim
    if "ticker" in sort_cols:
        asc = []
        for c in sort_cols:
            asc.append(True if c == "ticker" else False)
        ascending = asc

    df = df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
    df["portfolio_rank"] = range(1, len(df) + 1)
    return df


def allocate_positions(
    selected_df: pd.DataFrame,
    cfg: Optional[PortfolioConstructionConfig] = None,
) -> pd.DataFrame:
    """
    Seçilen adaylara target_weight ve target_capital atar.
    allocation_mode:
    - equal_weight: 1/max_positions
    - score_weighted: allocation_score ağırlıklı
    """
    if selected_df is None or selected_df.empty:
        return pd.DataFrame()

    cfg = cfg or PortfolioConstructionConfig()
    df = selected_df.copy()
    n = len(df)
    if cfg.max_positions <= 0:
        return pd.DataFrame()

    if cfg.allocation_mode == ALLOCATION_SCORE_WEIGHTED and "allocation_score" in df.columns:
        scores = df["allocation_score"].astype(float).clip(lower=0.0)
        ssum = float(scores.sum())
        if ssum > 0:
            weights = scores / ssum
        else:
            weights = pd.Series([1.0 / n] * n)
    else:
        # equal_weight: slot bazında
        w = 1.0 / float(cfg.max_positions)
        weights = pd.Series([w] * n)

    df["target_weight"] = weights.astype(float)
    df["target_capital"] = (df["target_weight"] * float(cfg.available_capital)).astype(float)
    return df


def construct_portfolio(
    candidates_df: pd.DataFrame,
    cfg: Optional[PortfolioConstructionConfig] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Tüm adaylar için:
    - sıralama (allocation_score)
    - kapasite + çeşitlendirme ile seçim
    - tahsis (target_weight, target_capital)
    alanlarını üretir.

    Döndürür:
    - out_df: tüm adaylar (seçildi / reddedildi bayrakları + hedef tahsis)
    - summary: kapasite/diversifikasyon kırılımları ve seçilen portföy özeti
    """
    if candidates_df is None or candidates_df.empty:
        return pd.DataFrame(), {
            "total_candidates": 0,
            "selected": 0,
            "dropped_by_capacity": 0,
            "dropped_by_diversification": 0,
            "allocation_mode": None,
            "max_positions": 0,
        }

    cfg = cfg or PortfolioConstructionConfig()
    ranked = rank_portfolio_candidates(candidates_df, cfg)

    # Varsayılan kolonlar
    ranked["selected_flag"] = False
    ranked["rejected_by_capacity"] = False
    ranked["rejected_by_diversification"] = False
    ranked["selection_reason"] = ""
    ranked["target_weight"] = 0.0
    ranked["target_capital"] = 0.0

    if not cfg.use_portfolio_construction:
        # Sadece ranking + allocation_score üretmiş olalım; seçim yapma
        return ranked, {
            "total_candidates": int(len(ranked)),
            "selected": 0,
            "dropped_by_capacity": 0,
            "dropped_by_diversification": 0,
            "allocation_mode": cfg.allocation_mode,
            "max_positions": int(cfg.max_positions),
            "note": "portfolio_construction_pasif",
        }

    # Güvenlik: minimum quality_score
    if "quality_score" in ranked.columns and cfg.min_quality_score > 0:
        ranked = ranked.copy()
        ranked["_quality_ok"] = ranked["quality_score"].astype(float) >= float(cfg.min_quality_score)
    else:
        ranked["_quality_ok"] = True

    sector_col = _find_sector_column(ranked, cfg)
    sector_counts: Dict[str, int] = {}

    selected_indices: List[int] = []
    dropped_capacity = 0
    dropped_div = 0

    for i, row in ranked.iterrows():
        if len(selected_indices) >= int(cfg.max_positions):
            ranked.at[i, "rejected_by_capacity"] = True
            ranked.at[i, "selection_reason"] = "kapasite_doldu"
            dropped_capacity += 1
            continue

        if not bool(row.get("_quality_ok", True)):
            ranked.at[i, "rejected_by_capacity"] = True
            ranked.at[i, "selection_reason"] = "min_quality_score_altinda"
            dropped_capacity += 1
            continue

        # Çeşitlendirme: sektör başına limit
        if sector_col is not None:
            sec = str(row.get(sector_col) or "UNKNOWN")
            if sec.strip() == "":
                sec = "UNKNOWN"
            if sector_counts.get(sec, 0) >= int(cfg.max_per_sector):
                ranked.at[i, "rejected_by_diversification"] = True
                ranked.at[i, "selection_reason"] = f"sektor_limiti_{sec}"
                dropped_div += 1
                continue
        else:
            sec = None

        selected_indices.append(i)
        ranked.at[i, "selected_flag"] = True
        ranked.at[i, "selection_reason"] = "secildi"
        if sec is not None:
            sector_counts[sec] = sector_counts.get(sec, 0) + 1

    selected_df = ranked.loc[selected_indices].copy()
    selected_df = allocate_positions(selected_df, cfg)

    # Tahsisleri ranked içine geri yaz
    for _, r in selected_df.iterrows():
        idx = int(r.name)
        ranked.at[idx, "target_weight"] = float(r.get("target_weight", 0.0))
        ranked.at[idx, "target_capital"] = float(r.get("target_capital", 0.0))

    ranked = ranked.drop(columns=["_quality_ok"], errors="ignore")

    summary = {
        "total_candidates": int(len(ranked)),
        "selected": int(len(selected_df)),
        "dropped_by_capacity": int(dropped_capacity),
        "dropped_by_diversification": int(dropped_div),
        "allocation_mode": cfg.allocation_mode,
        "max_positions": int(cfg.max_positions),
        "max_per_sector": int(cfg.max_per_sector),
        "sector_column_used": sector_col,
        "selected_tickers": selected_df["ticker"].astype(str).tolist() if "ticker" in selected_df.columns else [],
        "avg_target_weight_selected": float(selected_df["target_weight"].mean()) if not selected_df.empty else None,
    }
    return ranked, summary

