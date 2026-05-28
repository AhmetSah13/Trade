# -*- coding: utf-8 -*-
"""
Structural Filter Research.

Breakout + hacim stratejisi için yapısal filtrelerin (market regime, relative
strength, trend quality) tam örneklem performansını karşılaştırır.
Amaç: edge filtrelerle kurtarılabiliyor mu, yoksa yapısal olarak zayıf mı?
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

from config.settings import BACKTEST_SETTINGS, EXIT_SETTINGS
from .backtest import Trade, get_all_candidate_trades
from .regime_engine import DEFAULT_OUTPUT_PATH as DEFAULT_REGIME_SERIES_PATH, filter_trades_by_regime
from .data_pipeline.market_data_store import load_benchmarks_from_store
from .indicators import calculate_sma
from .main import compute_spy_benchmark_return
from .portfolio_backtest_runner import load_strategy_data
from .portfolio_construction import (
    PortfolioResult,
    allocate_position_weights,
    compute_portfolio_metrics,
    rank_candidates,
    select_positions_for_day,
)
from .utils import setup_logging

logger = logging.getLogger(__name__)

STRATEGY_MODE = "breakout_volume_momentum_exit"
EXIT_MODE = "n_day_low_exit"
HOLDING_DAYS = 20
STOP_LOSS = 0.06
EXIT_LOOKBACK = 20
MAX_POSITIONS = 5
POSITION_SIZING = "equal_weight"
RANKING_MODE = "combined_score"
DEFAULT_TICKER_FILE = "data/tickers_nasdaq100.txt"
DEFAULT_PERIOD = "5y"

MARKET_REGIME_FILTERS = ["none", "spy_above_sma200", "qqq_above_sma200"]
RELATIVE_STRENGTH_FILTERS = ["none", "rs_3m_positive", "rs_6m_positive"]
TREND_QUALITY_FILTERS = [
    "none",
    "close_above_sma50",
    "sma50_above_sma200",
    "close_above_sma50_and_sma50_above_sma200",
]


@dataclass
class FilterConfig:
    market_regime: str
    relative_strength: str
    trend_quality: str

    @property
    def label(self) -> str:
        return f"mr={self.market_regime}|rs={self.relative_strength}|tq={self.trend_quality}"


def _fetch_benchmarks(period: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """SPY ve QQQ verilerini data store (benchmarks) üzerinden yükler."""
    return load_benchmarks_from_store(period)


def _build_filter_columns(
    data_by_ticker: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    qqq_df: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """
    Her ticker DataFrame'ine yapısal filtre kolonları ekler:
    - spy_above_sma200, qqq_above_sma200
    - rs_3m_vs_spy, rs_6m_vs_spy
    - close_above_sma50, sma50_above_sma200
    """
    out: Dict[str, pd.DataFrame] = {}

    spy_ind = pd.DataFrame()
    qqq_ind = pd.DataFrame()
    if not spy_df.empty and "Close" in spy_df.columns:
        spy_ind["Close"] = spy_df["Close"]
        spy_ind["SMA200"] = calculate_sma(spy_ind["Close"], 200)
        spy_ind["ret_3m"] = spy_ind["Close"] / spy_ind["Close"].shift(63) - 1.0
        spy_ind["ret_6m"] = spy_ind["Close"] / spy_ind["Close"].shift(126) - 1.0
    if not qqq_df.empty and "Close" in qqq_df.columns:
        qqq_ind["Close"] = qqq_df["Close"]
        qqq_ind["SMA200"] = calculate_sma(qqq_ind["Close"], 200)

    for ticker, df in data_by_ticker.items():
        if df is None or df.empty or "Close" not in df.columns:
            continue
        d = df.copy()
        # Trend quality: SMA50/SMA200 ve close ilişkisi
        d["SMA50"] = calculate_sma(d["Close"], 50)
        d["SMA200"] = calculate_sma(d["Close"], 200)
        d["close_above_sma50"] = d["Close"] > d["SMA50"]
        d["sma50_above_sma200"] = d["SMA50"] > d["SMA200"]
        d["close_above_sma50_and_sma50_above_sma200"] = d["close_above_sma50"] & d["sma50_above_sma200"]

        # Market regime: SPY/QQQ > SMA200
        if not spy_ind.empty:
            spy_aligned = spy_ind.reindex(d.index).sort_index().ffill().bfill()
            d["spy_above_sma200"] = spy_aligned["Close"] > spy_aligned["SMA200"]
        else:
            d["spy_above_sma200"] = False
        if not qqq_ind.empty:
            qqq_aligned = qqq_ind.reindex(d.index).sort_index().ffill().bfill()
            d["qqq_above_sma200"] = qqq_aligned["Close"] > qqq_aligned["SMA200"]
        else:
            d["qqq_above_sma200"] = False

        # Relative strength vs SPY (3m/6m) + sürekli RS skoru
        if not spy_ind.empty:
            spy_aligned = spy_ind.reindex(d.index).sort_index().ffill().bfill()
            d["ret_3m"] = d["Close"] / d["Close"].shift(63) - 1.0
            d["ret_6m"] = d["Close"] / d["Close"].shift(126) - 1.0
            d["spy_ret_3m"] = spy_aligned["ret_3m"]
            d["spy_ret_6m"] = spy_aligned["ret_6m"]
            d["rs_3m_positive"] = (d["ret_3m"] > 0) & (d["ret_3m"] > d["spy_ret_3m"])
            d["rs_6m_positive"] = (d["ret_6m"] > 0) & (d["ret_6m"] > d["spy_ret_6m"])

            # Sürekli 6 aylık RS skoru (rs_6m_vs_spy: ticker_ret_6m - spy_ret_6m)
            d["rs_6m_vs_spy"] = d["ret_6m"] - d["spy_ret_6m"]
            # -0.10 → 0.0, 0 → 0.5, +0.10 → 1.0 (lineer, 0.20 banda ölçeklenmiş)
            rs = d["rs_6m_vs_spy"].clip(lower=-0.10, upper=0.10)
            rs = rs / 0.20 + 0.5
            d["rs_score_6m"] = rs.clip(lower=0.0, upper=1.0).fillna(0.5)
            # Genel amaçlı alias
            d["rs_score"] = d["rs_score_6m"]
        else:
            d["rs_3m_positive"] = False
            d["rs_6m_positive"] = False
            d["rs_6m_vs_spy"] = 0.0
            d["rs_score_6m"] = 0.5
            d["rs_score"] = 0.5

        out[ticker] = d

    return out


def _build_entry_mask_for_config(d: pd.DataFrame, cfg: FilterConfig) -> pd.Series:
    """Verilen ticker DataFrame'i için seçili filtre kombinasyonuna göre giriş maskesi döner."""
    mask = pd.Series(True, index=d.index)

    # Market regime: any / bullish_only / neutral_and_bullish gün bazlı CSV filtresinde uygulanır; kolon maskesi yok
    if cfg.market_regime in ("any", "bullish_only", "neutral_and_bullish"):
        pass
    elif cfg.market_regime == "spy_above_sma200":
        mask &= d.get("spy_above_sma200", False)
    elif cfg.market_regime == "qqq_above_sma200":
        mask &= d.get("qqq_above_sma200", False)

    # Relative strength
    if cfg.relative_strength == "rs_3m_positive":
        mask &= d.get("rs_3m_positive", False)
    elif cfg.relative_strength == "rs_6m_positive":
        mask &= d.get("rs_6m_positive", False)

    # Trend quality
    if cfg.trend_quality == "close_above_sma50":
        mask &= d.get("close_above_sma50", False)
    elif cfg.trend_quality == "sma50_above_sma200":
        mask &= d.get("sma50_above_sma200", False)
    elif cfg.trend_quality == "close_above_sma50_and_sma50_above_sma200":
        mask &= d.get("close_above_sma50_and_sma50_above_sma200", False)

    return mask.fillna(False)


def build_entry_mask_components(d: pd.DataFrame, cfg: FilterConfig) -> Dict[str, pd.Series]:
    """
    Yapısal filtreyi bileşenlere ayırır: rejim, göreli güç, trend kalitesi ve birleşik maske.
    Tanı amaçlı: hangi katmanın adayları kestiğini saymak için kullanılır.
    """
    regime = pd.Series(True, index=d.index)
    if cfg.market_regime in ("any", "bullish_only", "neutral_and_bullish"):
        pass
    elif cfg.market_regime == "spy_above_sma200":
        regime &= d.get("spy_above_sma200", False)
    elif cfg.market_regime == "qqq_above_sma200":
        regime &= d.get("qqq_above_sma200", False)

    rs = pd.Series(True, index=d.index)
    if cfg.relative_strength == "rs_3m_positive":
        rs &= d.get("rs_3m_positive", False)
    elif cfg.relative_strength == "rs_6m_positive":
        rs &= d.get("rs_6m_positive", False)

    trend = pd.Series(True, index=d.index)
    if cfg.trend_quality == "close_above_sma50":
        trend &= d.get("close_above_sma50", False)
    elif cfg.trend_quality == "sma50_above_sma200":
        trend &= d.get("sma50_above_sma200", False)
    elif cfg.trend_quality == "close_above_sma50_and_sma50_above_sma200":
        trend &= d.get("close_above_sma50_and_sma50_above_sma200", False)

    combined = regime & rs & trend
    return {
        "regime": regime.fillna(False),
        "relative_strength": rs.fillna(False),
        "trend_quality": trend.fillna(False),
        "combined": combined.fillna(False),
    }


def run_structural_filtered_portfolio(
    data_with_filters: Dict[str, pd.DataFrame],
    cfg: FilterConfig,
    max_positions: int,
    position_sizing: str,
    holding_days: int,
    stop_loss: float,
    strategy_mode: str,
    volume_spike_multiplier: float,
    exit_mode: str,
    exit_lookback: int,
    ranking_mode: str,
    entry_date_start: Optional[pd.Timestamp] = None,
    entry_date_end: Optional[pd.Timestamp] = None,
    regime_series_path: Optional[Union[Path, str]] = None,
) -> PortfolioResult:
    """
    Aday trade'leri mevcut backtest motoruyla üretir, sonra filtre maskelerine göre
    sadece izinli giriş günlerindeki trade'leri portföye alır.
    """
    all_trades = get_all_candidate_trades(
        data_with_filters,
        holding_days=holding_days,
        stop_loss=stop_loss,
        strategy_mode=strategy_mode,
        volume_spike_multiplier=volume_spike_multiplier,
        ranking_mode=ranking_mode,
        exit_mode=exit_mode,
        exit_lookback=exit_lookback,
    )
    if not all_trades:
        logger.warning("Yapısal filtre araştırması: aday trade yok (cfg=%s).", cfg.label)
        return PortfolioResult()

    # Tarih aralığı kısıtı (walk-forward için)
    if entry_date_start is not None or entry_date_end is not None:
        start_ts = pd.Timestamp(entry_date_start) if entry_date_start is not None else pd.Timestamp.min
        end_ts = pd.Timestamp(entry_date_end) if entry_date_end is not None else pd.Timestamp.max
        all_trades = [t for t in all_trades if start_ts <= t.entry_date <= end_ts]
        if not all_trades:
            logger.warning(
                "Yapısal filtre araştırması: tarih aralığında aday trade yok (cfg=%s, start=%s, end=%s).",
                cfg.label,
                entry_date_start,
                entry_date_end,
            )
            return PortfolioResult()

    # Gün bazlı rejim filtresi (bullish_only veya neutral_and_bullish)
    if cfg.market_regime in ("bullish_only", "neutral_and_bullish"):
        path = regime_series_path or DEFAULT_REGIME_SERIES_PATH
        all_trades = filter_trades_by_regime(all_trades, path, cfg.market_regime)
        if not all_trades:
            logger.warning("Yapısal filtre araştırması: rejim filtresi sonrası trade kalmadı (cfg=%s).", cfg.label)
            return PortfolioResult()

    # Ticker bazında giriş maskelerini hazırla
    entry_masks: Dict[str, pd.Series] = {}
    for ticker, df in data_with_filters.items():
        entry_masks[ticker] = _build_entry_mask_for_config(df, cfg)

    filtered_trades: List[Trade] = []
    for t in all_trades:
        mask = entry_masks.get(t.ticker)
        if mask is None:
            continue
        allowed = bool(mask.get(t.entry_date, False))
        if allowed:
            filtered_trades.append(t)

    if not filtered_trades:
        logger.warning("Yapısal filtre araştırması: filtre sonrası trade yok (cfg=%s).", cfg.label)
        return PortfolioResult()

    sorted_trades = rank_candidates(filtered_trades, ranking_mode=ranking_mode)
    accepted, slots, n_open_at_entry = select_positions_for_day(sorted_trades, max_positions)
    if not accepted:
        logger.warning("Yapısal filtre araştırması: slot kısıtı nedeniyle kabul edilen trade yok (cfg=%s).", cfg.label)
        return PortfolioResult()

    weights = allocate_position_weights(
        accepted,
        slots,
        n_open_at_entry,
        position_sizing=position_sizing,
        max_positions=max_positions,
        fixed_position_size=None,
    )
    enriched, equity_curve, _ = simulate_portfolio_like_portfolio_construction(accepted, weights, slots)
    result = compute_portfolio_metrics(enriched, equity_curve)
    return result


def simulate_portfolio_like_portfolio_construction(
    accepted_trades: List[Trade],
    weights: List[float],
    slots: List[int],
) -> Tuple[List[Any], List[float], List[pd.Timestamp]]:
    """
    portfolio_construction.simulate_portfolio ile aynı mantığı kullanan küçük sarmalayıcı.
    Burada Import döngüsünü önlemek için doğrudan fonksiyonu yeniden kullanırız.
    """
    # import burada yapılır; üstte zaten fonksiyon import edildi.
    from .portfolio_construction import simulate_portfolio  # type: ignore

    return simulate_portfolio(accepted_trades, weights, slots=slots)


def run_structural_filter_research(
    ticker_file: str | Path = DEFAULT_TICKER_FILE,
    period: str = DEFAULT_PERIOD,
    breakout_lookback: int = 10,
    volume_spike_multiplier: float = 1.5,
    max_positions: int = MAX_POSITIONS,
    position_sizing: str = POSITION_SIZING,
    ranking_mode: str = RANKING_MODE,
    strategy_mode: str = STRATEGY_MODE,
    exit_mode: str = EXIT_MODE,
    holding_days: int = HOLDING_DAYS,
    stop_loss: float = STOP_LOSS,
    exit_lookback: Optional[int] = None,
) -> pd.DataFrame:
    """Tüm filtre kombinasyonları için tam örneklem portföy backtest'i çalıştırır."""
    exit_lb = exit_lookback or EXIT_LOOKBACK
    ticker_file = str(ticker_file)

    # Veri + indikatörler
    data = load_strategy_data(
        ticker_file,
        period=period,
        strategy_mode=strategy_mode,
        breakout_lookback=breakout_lookback,
        volume_spike_multiplier=volume_spike_multiplier,
    )
    if not data:
        logger.warning("Yapısal filtre araştırması: veri yüklenemedi.")
        return pd.DataFrame()

    spy_df, qqq_df = _fetch_benchmarks(period)
    data_with_filters = _build_filter_columns(data, spy_df, qqq_df)

    spy_ret = compute_spy_benchmark_return(period)
    spy_val = float(spy_ret) if spy_ret is not None else float("nan")

    rows: List[Dict[str, Any]] = []

    # Grid: market × rs × trend
    for mr in MARKET_REGIME_FILTERS:
        for rs in RELATIVE_STRENGTH_FILTERS:
            for tq in TREND_QUALITY_FILTERS:
                cfg = FilterConfig(market_regime=mr, relative_strength=rs, trend_quality=tq)
                logger.info("Filtre kombinasyonu: %s", cfg.label)
                result = run_structural_filtered_portfolio(
                    data_with_filters=data_with_filters,
                    cfg=cfg,
                    max_positions=max_positions,
                    position_sizing=position_sizing,
                    holding_days=holding_days,
                    stop_loss=stop_loss,
                    strategy_mode=strategy_mode,
                    volume_spike_multiplier=volume_spike_multiplier,
                    exit_mode=exit_mode,
                    exit_lookback=exit_lb,
                    ranking_mode=ranking_mode,
                )
                excess = result.cumulative_return - spy_val if not pd.isna(spy_val) else float("nan")
                dd_adj = excess - 0.5 * abs(result.max_drawdown) if not pd.isna(excess) else float("nan")
                rows.append(
                    {
                        "ticker_file": ticker_file,
                        "period": period,
                        "strategy_mode": strategy_mode,
                        "breakout_lookback": breakout_lookback,
                        "volume_spike_multiplier": volume_spike_multiplier,
                        "max_positions": max_positions,
                        "position_sizing": position_sizing,
                        "ranking_mode": ranking_mode,
                        "market_regime_filter": mr,
                        "relative_strength_filter": rs,
                        "trend_quality_filter": tq,
                        "filter_label": cfg.label,
                        "total_trades": result.total_trades,
                        "win_rate": result.win_rate,
                        "cumulative_return": result.cumulative_return,
                        "max_drawdown": result.max_drawdown,
                        "spy_return": spy_val,
                        "excess_vs_spy": excess,
                        "average_return_per_trade": result.average_return_per_trade,
                        "average_holding_duration_days": result.average_holding_duration_days,
                        "average_concurrent_positions": result.average_concurrent_positions,
                        "utilization_ratio": result.utilization_ratio,
                        "dd_adjusted_score": dd_adj,
                    }
                )

    return pd.DataFrame(rows)


def _best_filter_per_group(df: pd.DataFrame, group_col: str, metric: str = "dd_adjusted_score") -> Optional[pd.Series]:
    """Belirli bir filter aksı için (örneğin market_regime) en iyi satırı döndürür."""
    if df.empty or group_col not in df.columns:
        return None
    # Sadece o aksı vary eden ve diğerleri 'none' olan satırları al
    if group_col == "market_regime_filter":
        mask = (df["relative_strength_filter"] == "none") & (df["trend_quality_filter"] == "none")
    elif group_col == "relative_strength_filter":
        mask = (df["market_regime_filter"] == "none") & (df["trend_quality_filter"] == "none")
    elif group_col == "trend_quality_filter":
        mask = (df["market_regime_filter"] == "none") & (df["relative_strength_filter"] == "none")
    else:
        mask = pd.Series(True, index=df.index)
    sub = df[mask].copy()
    sub = sub.dropna(subset=[metric])
    if sub.empty:
        return None
    return sub.sort_values(metric, ascending=False).iloc[0]


def generate_report(
    df: pd.DataFrame,
    output_path: Path,
    ticker_file: str,
    period: str,
    breakout_lookback: int,
    volume_spike_multiplier: float,
    max_positions: int,
    position_sizing: str,
    ranking_mode: str,
) -> None:
    """Markdown raporu üretir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _v(v: Any, pct: bool = False) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        if pct:
            return f"{float(v):.2%}"
        return f"{float(v):.4f}"

    lines: List[str] = [
        "# Structural Filter Research Raporu",
        "",
        "## 1. Strateji bağlamı",
        "",
        f"- **Evren:** {ticker_file}",
        f"- **Periyot:** {period}",
        f"- **strategy_mode:** {STRATEGY_MODE}",
        f"- **exit_mode:** {EXIT_MODE}",
        f"- **breakout_lookback:** {breakout_lookback}",
        f"- **volume_spike_multiplier:** {volume_spike_multiplier}",
        f"- **max_positions:** {max_positions}",
        f"- **position_sizing:** {position_sizing}",
        f"- **ranking_mode:** {ranking_mode}",
        "",
        "## 2. Test edilen filtreler",
        "",
        f"- **market_regime_filter:** {MARKET_REGIME_FILTERS}",
        f"- **relative_strength_filter:** {RELATIVE_STRENGTH_FILTERS}",
        f"- **trend_quality_filter:** {TREND_QUALITY_FILTERS}",
        "",
        "## 3. Tam örneklem karşılaştırma tablosu",
        "",
    ]

    if df.empty:
        lines.append("*Sonuç yok.*")
    else:
        cols = [
            "filter_label",
            "total_trades",
            "win_rate",
            "cumulative_return",
            "max_drawdown",
            "excess_vs_spy",
            "dd_adjusted_score",
        ]
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines.append(header)
        lines.append(sep)
        for _, r in df.sort_values("dd_adjusted_score", ascending=False).iterrows():
            cells = [
                str(r["filter_label"]),
                str(int(r["total_trades"])),
                _v(r["win_rate"], pct=True),
                _v(r["cumulative_return"]),
                _v(r["max_drawdown"]),
                _v(r["excess_vs_spy"]),
                _v(r["dd_adjusted_score"]),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 4. En iyi filtreler (dd_adjusted_score ve excess_vs_spy)")
    lines.append("")
    if not df.empty:
        best_overall = df.dropna(subset=["dd_adjusted_score"]).sort_values("dd_adjusted_score", ascending=False).head(3)
        lines.append("### dd_adjusted_score'a göre en iyi 3")
        lines.append("")
        for _, r in best_overall.iterrows():
            lines.append(
                f"- {r['filter_label']}: dd={_v(r['dd_adjusted_score'])}, excess={_v(r['excess_vs_spy'])}, trades={int(r['total_trades'])}"
            )
        lines.append("")

        for axis, name in [
            ("market_regime_filter", "Market regime"),
            ("relative_strength_filter", "Relative strength"),
            ("trend_quality_filter", "Trend quality"),
        ]:
            best = _best_filter_per_group(df, axis)
            if best is not None:
                lines.append(f"### En iyi {name} filtresi")
                lines.append("")
                lines.append(
                    f"- {best['filter_label']}: dd={_v(best['dd_adjusted_score'])}, excess={_v(best['excess_vs_spy'])}, trades={int(best['total_trades'])}"
                )
                lines.append("")
    else:
        lines.append("*Veri yok.*")
        lines.append("")

    lines.append("## 5. Walk-forward karşılaştırma (taslak)")
    lines.append("")
    lines.append(
        "- Bu sürümde walk-forward karşılaştırma sadece temel stratejide ayrık bir modül "
        "olarak (`walk_forward_validation`) çalıştırılmıştır. Yapısal filtreler için aynı "
        "fold tasarımıyla OOS testleri bir sonraki iterasyonda entegre edilebilir."
    )
    lines.append("")

    lines.append("## 6. Yorum")
    lines.append("")
    lines.append(
        "- Filtreler, toplam trade sayısını genellikle azaltırken dd_adjusted_score ve "
        "excess_vs_spy metriklerinde iyileşme sağlıyorsa, edge kalitesinin yapısal "
        "seçicilikle güçlenebildiğini gösterir."
    )
    lines.append(
        "- Eğer filtreler hem trade sayısını düşürüp hem de dd_adjusted_score'u belirgin "
        "şekilde artıramıyorsa, stratejinin çekirdek edge'i zayıf veya rejim bağımlı "
        "olabilir."
    )
    lines.append("")

    lines.append("## 7. Verdict")
    lines.append("")
    lines.append(_verdict_logic(df))
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Structural filter raporu yazıldı: %s", output_path)


def _verdict_logic(df: pd.DataFrame) -> str:
    """Basit heuristic verdict."""
    if df.empty:
        return "Yapısal filtre sonuçları yok; verdict verilemiyor."
    base = df[
        (df["market_regime_filter"] == "none")
        & (df["relative_strength_filter"] == "none")
        & (df["trend_quality_filter"] == "none")
    ]
    best = df.dropna(subset=["dd_adjusted_score"]).sort_values("dd_adjusted_score", ascending=False).iloc[0]
    parts: List[str] = []
    if not base.empty:
        base_row = base.iloc[0]
        if not pd.isna(base_row["dd_adjusted_score"]) and not pd.isna(best["dd_adjusted_score"]):
            delta = float(best["dd_adjusted_score"] - base_row["dd_adjusted_score"])
            if delta > 0.05:
                parts.append(
                    "**Yapısal filtreler anlamlı iyileşme sağlıyor.** En iyi konfigürasyonun dd_adjusted_score değeri, filtresiz duruma göre belirgin şekilde daha yüksek."
                )
            elif delta > 0.0:
                parts.append(
                    "**Filtreler hafif pozitif katkı sağlıyor.** Ancak iyileşme marjı sınırlı; aşırı karmaşık filtrelerden kaçınmakta fayda var."
                )
            else:
                parts.append(
                    "**Filtreler çekirdek edge'i kurtarmıyor.** Filtresiz stratejiye göre dd_adjusted_score artmıyor; yapısal redesign gerekebilir."
                )
    else:
        parts.append("Filtresiz referans satırı bulunamadı; filtre etkisi göreli olarak ölçülemiyor.")
    return " ".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Yapısal filtre araştırması: market regime / RS / trend quality filtreleriyle tam örneklem karşılaştırması.",
    )
    parser.add_argument("--ticker-file", type=str, default=DEFAULT_TICKER_FILE)
    parser.add_argument("--period", type=str, default=DEFAULT_PERIOD)
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS)
    parser.add_argument("--position-sizing", type=str, default=POSITION_SIZING)
    parser.add_argument("--ranking-mode", type=str, default=RANKING_MODE)
    parser.add_argument("--holding-days", type=int, default=HOLDING_DAYS)
    parser.add_argument("--stop-loss", type=float, default=STOP_LOSS)
    parser.add_argument("--exit-lookback", type=int, default=EXIT_LOOKBACK)
    parser.add_argument("--breakout-lookback", type=int, default=10)
    parser.add_argument("--volume-spike-multiplier", type=float, default=1.5)
    parser.add_argument(
        "--output-csv",
        type=str,
        default="outputs/structural_filter_research_summary.csv",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default="outputs/reports/structural_filter_research_report.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    df = run_structural_filter_research(
        ticker_file=args.ticker_file,
        period=args.period,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        ranking_mode=args.ranking_mode,
        strategy_mode=STRATEGY_MODE,
        exit_mode=EXIT_MODE,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        exit_lookback=args.exit_lookback,
    )

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not df.empty:
        df.to_csv(out_csv, index=False)
        logger.info("Structural filter summary CSV yazıldı: %s", out_csv)

    generate_report(
        df=df,
        output_path=Path(args.output_report),
        ticker_file=args.ticker_file,
        period=args.period,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        max_positions=args.max_positions,
        position_sizing=args.position_sizing,
        ranking_mode=args.ranking_mode,
    )


if __name__ == "__main__":
    main()

