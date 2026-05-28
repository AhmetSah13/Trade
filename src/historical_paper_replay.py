from __future__ import annotations

"""
Historical Paper Replay (v1).

Amaç:
- Gerçek zamanlı beklemeden, kâğıt işlem pipeline'ını geçmiş bir tarih aralığı
  için gün gün koşturmak.
- Aynı günlük lifecycle'ı (pozisyon güncelleme, exit, sinyaller, yeni girişler,
  equity ve trade_history güncellemesi) tekrar kullanmak.

Bu modül:
- Strateji mantığını değiştirmez.
- Sadece paper_trading_pipeline içindeki günlük akışı tarih döngüsü içine alır.
"""

import argparse
import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import math
import pandas as pd

from .portfolio_backtest_runner import load_strategy_data
from .paper_trading_pipeline import (
    run_paper_trading_pipeline,
    STRATEGY_MODE,
    BREAKOUT_LOOKBACK,
    VOLUME_SPIKE_MULTIPLIER,
    MARKET_REGIME_FILTER,
    RELATIVE_STRENGTH_FILTER,
    TREND_QUALITY_FILTER,
    USE_SIGNAL_QUALITY_FILTER,
    USE_PORTFOLIO_CONSTRUCTION,
    DEFAULT_OUTPUT_DIR,
)
from . import paper_trading_pipeline as ptp
from .experiment_metadata import write_run_metadata
from .sample_quality import compute_sample_quality_flag
from .pipeline_state_guard import temporary_pipeline_overrides
from .utils import setup_logging


logger = logging.getLogger(__name__)


@dataclass
class ReplayConfig:
    ticker_file: str = "data/tickers_nasdaq100.txt"
    period: str = "2y"
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    output_dir: str = "outputs/historical_paper_replay"

    # Strateji parametreleri (paper_trading_pipeline modülündeki sabitlerle uyumlu)
    breakout_lookback: int = BREAKOUT_LOOKBACK
    volume_spike_multiplier: float = VOLUME_SPIKE_MULTIPLIER
    market_regime_filter: str = MARKET_REGIME_FILTER
    relative_strength_filter: str = RELATIVE_STRENGTH_FILTER
    trend_quality_filter: str = TREND_QUALITY_FILTER
    use_signal_quality_filter: bool = USE_SIGNAL_QUALITY_FILTER
    use_portfolio_construction: bool = USE_PORTFOLIO_CONSTRUCTION

    # Workflow: çok uzun koşuları kısaltmak için son N işlem günüyle sınırla
    # None → sınırsız (mevcut davranış)
    max_days: Optional[int] = None

    # Entry filter / trend overrides (opsiyonel; default None → mevcut global değer korunur)
    entry_filter_min_recent_return: Optional[float] = None
    entry_filter_breakout_buffer: Optional[float] = None
    use_sma50_trend_filter: Optional[bool] = None


def _trading_days_for_range(
    cfg: ReplayConfig,
) -> List[pd.Timestamp]:
    """
    Evren verisine göre, verilen tarih aralığındaki işlem günlerini döndürür.
    Basit yaklaşım: ilk ticker'ın tarih indeksini takvim olarak kullanmak.
    """
    def _load(period: str) -> Dict[str, pd.DataFrame]:
        return load_strategy_data(
            cfg.ticker_file,
            period=period,
            strategy_mode=STRATEGY_MODE,
            breakout_lookback=cfg.breakout_lookback,
            volume_spike_multiplier=cfg.volume_spike_multiplier,
        )

    data = _load(cfg.period)
    if not data:
        # Daha anlaşılır teşhis: universe klasörü var mı?
        ticker_path = str(cfg.ticker_file).lower()
        universe = "nasdaq100"
        if "sp500" in ticker_path:
            universe = "sp500"
        market_root = Path("data") / "market_data"
        uni_dir = market_root / universe
        existing_universes: List[str] = []
        try:
            if market_root.exists():
                existing_universes = sorted([p.name for p in market_root.iterdir() if p.is_dir()])
        except Exception:  # noqa: BLE001
            existing_universes = []
        if not uni_dir.exists():
            raise RuntimeError(
                "Historical replay: veri yüklenemedi. "
                f"İstenen evren klasörü bulunamadı: {uni_dir}. "
                f"Mevcut evrenler: {existing_universes or 'yok'}. "
                "Çözüm: önce ilgili evren için data store'u doldurun (örn. daily_data_updater ile sp500 indir) "
                "veya mevcut evrenle (nasdaq100) deneyleri çalıştırın."
            )
        raise RuntimeError(
            "Historical replay: veri yüklenemedi. "
            f"Evren klasörü var ama hiç ticker verisi bulunamadı (universe={universe}, period={cfg.period}). "
            "Çözüm: data store'da ilgili ticker CSV'leri mevcut mu kontrol edin."
        )
    any_df = next(iter(data.values()))
    if not isinstance(any_df.index, pd.DatetimeIndex):
        raise RuntimeError("Historical replay: tarih indeksi bekleniyordu.")
    dates = any_df.index.sort_values().unique()
    if cfg.start_date:
        start_ts = pd.Timestamp(cfg.start_date)
        dates = dates[dates >= start_ts]
    if cfg.end_date:
        end_ts = pd.Timestamp(cfg.end_date)
        dates = dates[dates <= end_ts]
    # Eğer tarih aralığı verildi ve period çok kısa kaldığı için gün bulunamadıysa, daha geniş periyotla yeniden dene.
    if len(dates) == 0 and (cfg.start_date is not None or cfg.end_date is not None):
        fallback_period = "5y"
        if str(cfg.period).strip().lower() != fallback_period:
            logger.warning(
                "Historical replay: period=%s aralık için yetersiz kaldı; işlem günü bulunamadı. "
                "Tekrar denenecek period=%s (start=%s, end=%s).",
                cfg.period,
                fallback_period,
                cfg.start_date,
                cfg.end_date,
            )
            data2 = _load(fallback_period)
            if not data2:
                return []
            any_df2 = next(iter(data2.values()))
            if not isinstance(any_df2.index, pd.DatetimeIndex):
                return []
            dates2 = any_df2.index.sort_values().unique()
            if cfg.start_date:
                start_ts = pd.Timestamp(cfg.start_date)
                dates2 = dates2[dates2 >= start_ts]
            if cfg.end_date:
                end_ts = pd.Timestamp(cfg.end_date)
                dates2 = dates2[dates2 <= end_ts]
            dates = dates2

    return [pd.Timestamp(d) for d in dates]


def _compute_replay_summary(
    out_dir: Path,
    days_simulated: int,
) -> Dict[str, Any]:
    """
    portfolio_state.csv, trade_history.csv ve paper_equity_tracker.csv'den
    özet metrikler üretir.
    """
    summary: Dict[str, Any] = {
        "days_simulated": days_simulated,
        "total_entries": 0,
        "total_closed_trades": 0,
        "final_open_positions": 0,
        "final_portfolio_value": None,
        "win_rate": None,
        "avg_trade_return": None,
        "cumulative_return": None,
        "max_drawdown": None,
    }

    # trade_history: kapanan işlemler
    trade_hist_path = out_dir / "trade_history.csv"
    trades_df: Optional[pd.DataFrame] = None
    if trade_hist_path.exists() and trade_hist_path.stat().st_size > 0:
        try:
            trades_df = pd.read_csv(trade_hist_path)
        except Exception:  # noqa: BLE001
            trades_df = None

    if trades_df is not None and not trades_df.empty and "return_pct" in trades_df.columns:
        summary["total_closed_trades"] = int(len(trades_df))
        rets = trades_df["return_pct"].astype(float)
        wins = rets[rets > 0]
        summary["win_rate"] = float(len(wins) / len(rets)) if len(rets) > 0 else None
        summary["avg_trade_return"] = float(rets.mean()) if len(rets) > 0 else None
        # Basit kümülatif getiri: (1+r1)*(1+r2)*... - 1
        cum = 1.0
        for r in rets:
            cum *= (1.0 + float(r))
        summary["cumulative_return"] = float(cum - 1.0)

    # Açık pozisyon sayısı
    state_path = out_dir / "portfolio_state.csv"
    if state_path.exists() and state_path.stat().st_size > 0:
        try:
            st_df = pd.read_csv(state_path)
            summary["final_open_positions"] = int(len(st_df)) if not st_df.empty else 0
        except Exception:  # noqa: BLE001
            summary["final_open_positions"] = None

    # Equity eğrisi: portfolio_value üzerinden final değer + max drawdown
    equity_path = out_dir / "paper_equity_tracker.csv"
    if equity_path.exists() and equity_path.stat().st_size > 0:
        try:
            eq_df = pd.read_csv(equity_path)
            if not eq_df.empty and "portfolio_value" in eq_df.columns:
                pv_raw = pd.to_numeric(eq_df["portfolio_value"], errors="coerce")
                # NaN satırlar (eksik gün) kümülatif getiriyi bozmasın: yalnızca sonlu değerler
                pv = pv_raw.dropna().reset_index(drop=True)
                if len(pv) > 0:
                    summary["final_portfolio_value"] = float(pv.iloc[-1])
                else:
                    summary["final_portfolio_value"] = None
                if len(pv) >= 2:
                    first = float(pv.iloc[0])
                    last = float(pv.iloc[-1])
                    summary["cumulative_return_from_equity"] = float(last / first - 1.0) if first > 0 else 0.0
                else:
                    summary["cumulative_return_from_equity"] = 0.0
                # max drawdown
                max_dd = 0.0
                peak = -math.inf
                for v in pv:
                    v = float(v)
                    if v > peak:
                        peak = v
                    dd = (v / peak) - 1.0 if peak > 0 else 0.0
                    if dd < max_dd:
                        max_dd = dd
                summary["max_drawdown"] = float(max_dd)
        except Exception:  # noqa: BLE001
            pass

    return summary


def run_historical_replay(cfg: ReplayConfig) -> Dict[str, Any]:
    """Verilen tarih aralığı için günlük paper pipeline replay çalıştırır."""
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    days = _trading_days_for_range(cfg)
    if not days:
        raise RuntimeError("Historical replay: belirtilen aralıkta işlem günü bulunamadı.")

    # Kısa koşu: son N işlem günü
    if cfg.max_days is not None:
        try:
            n = int(cfg.max_days)
        except Exception:  # noqa: BLE001
            n = 0
        if n > 0 and len(days) > n:
            days = days[-n:]
            logger.info("Historical replay: max_days=%d uygulandı (son %d gün).", n, len(days))

    logger.info(
        "Historical replay: %d gün simüle edilecek (ilk=%s, son=%s)",
        len(days),
        days[0].strftime("%Y-%m-%d"),
        days[-1].strftime("%Y-%m-%d"),
    )

    # paper_trading_pipeline global ayarlarını bu süreç için geçici olarak override et.
    overrides: Dict[str, Any] = {
        "BREAKOUT_LOOKBACK": cfg.breakout_lookback,
        "VOLUME_SPIKE_MULTIPLIER": cfg.volume_spike_multiplier,
        "MARKET_REGIME_FILTER": cfg.market_regime_filter,
        "RELATIVE_STRENGTH_FILTER": cfg.relative_strength_filter,
        "TREND_QUALITY_FILTER": cfg.trend_quality_filter,
        "USE_SIGNAL_QUALITY_FILTER": cfg.use_signal_quality_filter,
        "USE_PORTFOLIO_CONSTRUCTION": cfg.use_portfolio_construction,
    }
    if cfg.entry_filter_min_recent_return is not None:
        overrides["ENTRY_FILTER_MIN_RECENT_RETURN"] = cfg.entry_filter_min_recent_return
    if cfg.entry_filter_breakout_buffer is not None:
        overrides["ENTRY_FILTER_BREAKOUT_BUFFER"] = cfg.entry_filter_breakout_buffer
    if cfg.use_sma50_trend_filter is not None:
        overrides["USE_SMA50_TREND_FILTER"] = cfg.use_sma50_trend_filter

    with temporary_pipeline_overrides(overrides):
        for d in days:
            as_of_str = d.strftime("%Y-%m-%d")
            logger.info("Historical replay: gün=%s", as_of_str)
            # Eğer cfg.period kısa bir pencere ise ve as_of_date daha eski kaldıysa paper pipeline veri yüklemeyi
            # güvenli kılmak için periyodu genişlet.
            run_period = cfg.period
            if cfg.start_date is not None or cfg.end_date is not None:
                # Tarih aralığı replay'de period "slice" yerine daha geniş veri okumak güvenlidir.
                run_period = "5y" if str(cfg.period).strip().lower() in ("6mo", "1y", "2y") else cfg.period
            run_paper_trading_pipeline(
                ticker_file=cfg.ticker_file,
                period=run_period,
                output_dir=out_dir,
                as_of_date=as_of_str,
            )

    summary = _compute_replay_summary(out_dir, days_simulated=len(days))

    # Özet çıktıları yaz
    md_path = out_dir / "replay_summary.md"
    json_path = out_dir / "replay_summary.json"

    lines: List[str] = []
    lines.append("# Historical Paper Replay Özeti")
    lines.append("")
    lines.append(f"- **ticker_file:** {cfg.ticker_file}")
    lines.append(f"- **period:** {cfg.period}")
    lines.append(
        f"- **tarih aralığı:** {days[0].strftime('%Y-%m-%d')} → {days[-1].strftime('%Y-%m-%d')} "
        f"({len(days)} gün)"
    )
    lines.append("")
    lines.append("## 1. Genel metrikler")
    lines.append("")
    lines.append(f"- **Simüle edilen gün sayısı:** {summary.get('days_simulated')}")
    lines.append(f"- **Toplam kapanan trade sayısı:** {summary.get('total_closed_trades')}")
    lines.append(f"- **Final açık pozisyon sayısı:** {summary.get('final_open_positions')}")
    lines.append(f"- **Final portföy değeri (paper_equity_tracker):** {summary.get('final_portfolio_value')}")
    lines.append(f"- **Win rate:** {summary.get('win_rate')}")
    lines.append(f"- **Ortalama trade getirisi:** {summary.get('avg_trade_return')}")
    lines.append(f"- **Kümülatif getiri (trade_history üzerinden):** {summary.get('cumulative_return')}")
    lines.append(f"- **Max drawdown (equity üzerinden):** {summary.get('max_drawdown')}")
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    # Sample quality etiketi (trade sayısına göre)
    flag, trade_count, basis = compute_sample_quality_flag(summary.get("total_closed_trades"))
    summary["sample_quality_flag"] = flag
    summary["sample_trade_count"] = trade_count
    summary["sample_quality_basis"] = basis

    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Deney metadata'sı
    meta: Dict[str, Any] = {
        "experiment_name": out_dir.name,
        "experiment_type": "historical_replay",
        "strategy_mode": STRATEGY_MODE,
        "ticker_file": cfg.ticker_file,
        "period": cfg.period,
        "date_range": {
            "start": days[0].strftime("%Y-%m-%d"),
            "end": days[-1].strftime("%Y-%m-%d"),
        },
        "parameter_overrides": {
            "breakout_lookback": cfg.breakout_lookback,
            "volume_spike_multiplier": cfg.volume_spike_multiplier,
            "market_regime_filter": cfg.market_regime_filter,
            "relative_strength_filter": cfg.relative_strength_filter,
            "trend_quality_filter": cfg.trend_quality_filter,
            "use_signal_quality_filter": cfg.use_signal_quality_filter,
            "use_portfolio_construction": cfg.use_portfolio_construction,
        },
        "market_regime_filter": cfg.market_regime_filter,
        "relative_strength_filter": cfg.relative_strength_filter,
        "trend_quality_filter": cfg.trend_quality_filter,
        "breakout_lookback": cfg.breakout_lookback,
        "volume_spike_multiplier": cfg.volume_spike_multiplier,
        "min_recent_return": cfg.entry_filter_min_recent_return,
        "breakout_buffer": cfg.entry_filter_breakout_buffer,
        "use_sma50_trend_filter": cfg.use_sma50_trend_filter,
        "breakout_quality_filter": "close_gt_sma20",
        "ranking_mode": getattr(ptp, "RANKING_MODE", None),
        "exit_mode": getattr(ptp, "EXIT_MODE", None),
        "holding_days": getattr(ptp, "HOLDING_DAYS", None),
        "stop_loss": getattr(ptp, "STOP_LOSS", None),
        "max_positions": getattr(ptp, "MAX_POSITIONS", None),
        "sample_quality_flag": flag,
        "sample_quality_basis": basis,
        "sample_trade_count": trade_count,
        "use_portfolio_construction": cfg.use_portfolio_construction,
        "metadata_version": 1,
        "source_script": "historical_paper_replay.py",
        "baseline_doc_ref": "docs/BASELINE_STRATEGY.md",
        "output_dir": str(out_dir),
        "changed_parameter": None,
        "changed_from": None,
        "changed_to": None,
        "notes": None,
    }
    write_run_metadata(out_dir, meta)

    logger.info("Historical replay tamamlandı. Özetler: %s, %s", md_path, json_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Historical paper trading replay (v1).")
    parser.add_argument("--ticker-file", type=str, default="data/tickers_nasdaq100.txt")
    parser.add_argument("--period", type=str, default="2y")
    parser.add_argument("--start-date", type=str, default=None)
    parser.add_argument("--end-date", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs/historical_paper_replay")

    parser.add_argument("--breakout-lookback", type=int, default=BREAKOUT_LOOKBACK)
    parser.add_argument("--volume-spike-multiplier", type=float, default=VOLUME_SPIKE_MULTIPLIER)
    parser.add_argument("--market-regime-filter", type=str, default=MARKET_REGIME_FILTER)
    parser.add_argument("--relative-strength-filter", type=str, default=RELATIVE_STRENGTH_FILTER)
    parser.add_argument("--trend-quality-filter", type=str, default=TREND_QUALITY_FILTER)
    parser.add_argument(
        "--entry-filter-min-recent-return",
        type=float,
        default=None,
        help="Opsiyonel: ENTRY_FILTER_MIN_RECENT_RETURN override (örn. 0.01). Verilmezse global değer korunur.",
    )
    parser.add_argument(
        "--entry-filter-breakout-buffer",
        type=float,
        default=None,
        help="Opsiyonel: ENTRY_FILTER_BREAKOUT_BUFFER override (örn. 0.005). Verilmezse global değer korunur.",
    )
    parser.add_argument(
        "--use-signal-quality-filter",
        action="store_true",
        default=USE_SIGNAL_QUALITY_FILTER,
        help="Sinyal kalite filtresini kullan (varsayılan: modül varsayımı).",
    )
    parser.add_argument(
        "--use-portfolio-construction",
        action="store_true",
        default=USE_PORTFOLIO_CONSTRUCTION,
        help="Portföy inşası katmanını kullan (varsayılan: modül varsayımı).",
    )
    parser.add_argument(
        "--use-sma50-trend-filter",
        action="store_true",
        default=False,
        help="Close > SMA50 trend filtresini etkinleştir (yalnızca verildiğinde override eder).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    cfg = ReplayConfig(
        ticker_file=args.ticker_file,
        period=args.period,
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=args.output_dir,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        market_regime_filter=args.market_regime_filter,
        relative_strength_filter=args.relative_strength_filter,
        trend_quality_filter=args.trend_quality_filter,
        use_signal_quality_filter=bool(args.use_signal_quality_filter),
        use_portfolio_construction=bool(args.use_portfolio_construction),
        entry_filter_min_recent_return=float(args.entry_filter_min_recent_return)
        if args.entry_filter_min_recent_return is not None
        else None,
        entry_filter_breakout_buffer=float(args.entry_filter_breakout_buffer)
        if args.entry_filter_breakout_buffer is not None
        else None,
        # CLI flag verilmezse None bırakarak global değeri koru;
        # verildiğinde True ile override et (sadece ON varyasyonu için).
        use_sma50_trend_filter=True if bool(args.use_sma50_trend_filter) else None,
    )

    run_historical_replay(cfg)


if __name__ == "__main__":
    main()

