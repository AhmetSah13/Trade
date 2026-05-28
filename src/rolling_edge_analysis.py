"""
Rolling Window Edge Analyzer.

Seçilen strateji konfigürasyonunu zamanda kayan pencerelerde çalıştırarak
edge'in gerçekten sürdürülebilir olup olmadığını değerlendirir.
Mevcut backtest ve sinyal mantığı kullanılır; yeniden uygulama yok.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .backtest import run_simple_strategy_backtest
from .data_pipeline.market_data_store import (
    load_benchmark_tickers_from_store,
    load_universe_from_store,
    period_to_date_range,
    _dataframe_to_datetime_index,
)
from .indicators import enrich_with_indicators
from .utils import read_tickers_file

logger = logging.getLogger(__name__)

# Pencere içinde en az bu kadar işlem günü olmalı (indikatörler için)
MIN_TRADING_DAYS_PER_WINDOW = 60
# Pencere başına düşük trade sayısı eşiği (yorum için)
LOW_TRADES_PER_WINDOW = 5


@dataclass
class WindowResult:
    """Tek bir rolling pencere için backtest özeti."""

    window_start: pd.Timestamp
    window_end: pd.Timestamp
    total_trades: int
    cumulative_return: float
    excess_return_vs_spy: Optional[float] = None
    win_rate: float = 0.0
    average_return: float = 0.0


@dataclass
class RollingConfig:
    """Rolling analiz ve strateji parametreleri."""

    ticker_file: str
    strategy_mode: str
    holding_days: int
    stop_loss: float
    period: str
    window_months: int
    step_months: int
    universe_label: str = ""
    breakout_lookback: Optional[int] = None
    volume_spike_multiplier: Optional[float] = None
    strategy_version: Optional[str] = None
    signal_schema_version: Optional[str] = None
    backtest_engine_version: Optional[str] = None


def build_rolling_windows(
    common_start: pd.Timestamp,
    common_end: pd.Timestamp,
    window_months: int,
    step_months: int,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """
    Ortak tarih aralığı üzerinde kayan pencereler üretir.
    Takvim ayı bilinçli: window_months ve step_months ay cinsindendir.
    """
    if common_end <= common_start:
        return []
    if window_months < 1 or step_months < 1:
        return []

    offset_window = pd.DateOffset(months=window_months)
    offset_step = pd.DateOffset(months=step_months)
    windows: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    start = pd.Timestamp(common_start)
    while start + offset_window <= common_end:
        end = start + offset_window
        windows.append((start, end))
        start = start + offset_step
    return windows


def _spy_return_for_range(spy_df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> Optional[float]:
    """SPY DataFrame'i [start, end] ile dilimleyip basit getiri hesaplar."""
    if spy_df.empty or "Close" not in spy_df.columns:
        return None
    sub = spy_df[(spy_df.index >= start) & (spy_df.index <= end)]
    if len(sub) < 2:
        return None
    first_close = float(sub["Close"].iloc[0])
    last_close = float(sub["Close"].iloc[-1])
    if first_close <= 0:
        return None
    return (last_close / first_close) - 1.0


def run_rolling_edge_analysis(
    config: RollingConfig,
    data_by_ticker: Dict[str, pd.DataFrame],
    spy_df: Optional[pd.DataFrame],
    windows: List[Tuple[pd.Timestamp, pd.Timestamp]],
) -> List[WindowResult]:
    """
    Her pencere için veriyi dilimleyip backtest çalıştırır; SPY getirisini aynı aralıkta hesaplar.
    """
    results: List[WindowResult] = []
    for w_start, w_end in windows:
        sliced: Dict[str, pd.DataFrame] = {}
        for ticker, df in data_by_ticker.items():
            if df.empty:
                continue
            sub = df[(df.index >= w_start) & (df.index <= w_end)]
            if len(sub) < MIN_TRADING_DAYS_PER_WINDOW:
                continue
            sliced[ticker] = sub
        if not sliced:
            logger.debug("Pencere %s–%s için yeterli veri yok, atlanıyor.", w_start, w_end)
            continue

        summary = run_simple_strategy_backtest(
            sliced,
            holding_days=config.holding_days,
            stop_loss=config.stop_loss,
            strategy_mode=config.strategy_mode,
            trade_log_path=None,
            volume_spike_multiplier=config.volume_spike_multiplier,
        )
        spy_ret = None
        if spy_df is not None:
            spy_ret = _spy_return_for_range(spy_df, w_start, w_end)
        excess = None
        if spy_ret is not None:
            excess = summary.cumulative_return - spy_ret

        results.append(
            WindowResult(
                window_start=w_start,
                window_end=w_end,
                total_trades=summary.total_trades,
                cumulative_return=summary.cumulative_return,
                excess_return_vs_spy=excess,
                win_rate=summary.win_rate,
                average_return=summary.average_return,
            )
        )
    return results


def compute_rolling_statistics(
    window_results: List[WindowResult],
) -> Dict[str, Any]:
    """Pencere sonuçları üzerinden özet istatistikler ve streak'leri hesaplar."""
    stats: Dict[str, Any] = {
        "avg_cumulative_return": None,
        "median_cumulative_return": None,
        "avg_excess_vs_spy": None,
        "pct_windows_positive_excess": None,
        "pct_windows_positive_cum_return": None,
        "avg_trade_count": None,
        "longest_negative_streak": None,
        "longest_positive_streak": None,
        "num_windows": len(window_results),
    }
    if not window_results:
        return stats

    cum_returns = [r.cumulative_return for r in window_results]
    stats["avg_cumulative_return"] = sum(cum_returns) / len(cum_returns)
    sorted_cr = sorted(cum_returns)
    mid = len(sorted_cr) // 2
    stats["median_cumulative_return"] = (
        sorted_cr[mid] if len(sorted_cr) % 2 else (sorted_cr[mid - 1] + sorted_cr[mid]) / 2
    )

    excesses = [r.excess_return_vs_spy for r in window_results if r.excess_return_vs_spy is not None]
    if excesses:
        stats["avg_excess_vs_spy"] = sum(excesses) / len(excesses)
        stats["pct_windows_positive_excess"] = sum(1 for e in excesses if e > 0) / len(excesses)
    else:
        stats["pct_windows_positive_excess"] = None

    stats["pct_windows_positive_cum_return"] = sum(1 for c in cum_returns if c > 0) / len(cum_returns)
    stats["avg_trade_count"] = sum(r.total_trades for r in window_results) / len(window_results)

    # Düşük trade sayılı pencere: Trades < 10 (istatistiksel güven için makul eşik)
    low_trade_threshold = 10
    low_trade_count = sum(1 for r in window_results if r.total_trades < low_trade_threshold)
    stats["count_windows_low_trades"] = low_trade_count
    stats["pct_windows_low_trades"] = low_trade_count / len(window_results) if window_results else 0

    # Streak: ardışık pencerelerde excess pozitif/negatif sayısı
    def _streak(series: List[Optional[float]], positive: bool) -> int:
        best = 0
        current = 0
        for v in series:
            if v is None:
                current = 0
                continue
            if (v > 0) == positive:
                current += 1
                best = max(best, current)
            else:
                current = 0
        return best

    excess_series = [r.excess_return_vs_spy for r in window_results]
    stats["longest_negative_streak"] = _streak(excess_series, False)
    stats["longest_positive_streak"] = _streak(excess_series, True)

    return stats


def _rolling_verdict(stats: Dict[str, Any], num_windows_attempted: int) -> str:
    """
    Deterministik verdict: weak / unstable / promising / robust.
    """
    n = stats.get("num_windows") or 0
    if n < 2:
        return "weak"
    pct_pos_excess = stats.get("pct_windows_positive_excess")
    pct_pos_cum = stats.get("pct_windows_positive_cum_return") or 0
    avg_excess = stats.get("avg_excess_vs_spy")
    avg_trades = stats.get("avg_trade_count") or 0
    neg_streak = stats.get("longest_negative_streak") or 0

    if pct_pos_excess is None:
        pct_pos_excess = pct_pos_cum  # excess yoksa cum return kullan

    if pct_pos_excess >= 0.7 and (avg_excess is None or avg_excess > 0.05) and avg_trades >= 8:
        if neg_streak <= 1:
            return "robust"
        return "promising"
    if pct_pos_excess >= 0.5 and (avg_excess is None or avg_excess > 0):
        return "promising"
    if pct_pos_excess is not None and pct_pos_excess < 0.3:
        return "weak"
    if avg_trades < LOW_TRADES_PER_WINDOW:
        return "weak"
    return "unstable"


def build_rolling_edge_summary(
    config: RollingConfig,
    windows_attempted: int,
    window_results: List[WindowResult],
    stats: Dict[str, Any],
    verdict: str,
) -> str:
    """Markdown rapor metnini üretir."""
    lines: List[str] = []
    lines.append("# Rolling Window Edge Raporu\n")

    # Tradeable mı? — Özet (karar çekirdeği)
    lines.append("## Tradeable mı? — Özet\n")
    n = stats.get("num_windows") or 0
    if n == 0:
        lines.append("Yeterli pencere yok; tradeable kararı verilemez.\n")
    else:
        pct_pos = stats.get("pct_windows_positive_excess")
        pct_str = f"{pct_pos * 100:.1f}%" if pct_pos is not None else "n/a (SPY yok)"
        lines.append(f"| Soru | Cevap |")
        lines.append(f"|------|-------|")
        lines.append(f"| **Pozitif excess oranı** | {pct_str} |")

        neg_streak = stats.get("longest_negative_streak")
        lines.append(f"| **En uzun negatif streak** | {neg_streak} pencere |" if neg_streak is not None else "| **En uzun negatif streak** | n/a |")

        avg_ex = stats.get("avg_excess_vs_spy")
        if avg_ex is not None:
            if avg_ex > 0.05:
                ex_interp = "Anlamlı (>0.05)"
            elif avg_ex > 0.01:
                ex_interp = "Zayıf anlamlılık (0.01–0.05)"
            elif avg_ex > 0:
                ex_interp = "Çok zayıf (<0.01)"
            else:
                ex_interp = "Anlamlı değil (≤0)"
            lines.append(f"| **Ortalama excess vs SPY** | {avg_ex:.4f} — {ex_interp} |")
        else:
            lines.append("| **Ortalama excess vs SPY** | n/a (SPY karşılaştırması yok) |")

        low_count = stats.get("count_windows_low_trades", 0)
        low_pct = stats.get("pct_windows_low_trades", 0)
        if low_count > 0:
            low_interp = "Güven sınırlı (birçok pencerede az trade)" if low_pct >= 0.5 else "Bazı pencerelerde düşük trade sayısı"
            lines.append(f"| **Düşük trade sayılı pencere (Trades < 10)** | {low_count} adet — {low_interp} |")
        else:
            lines.append("| **Düşük trade sayılı pencere (Trades < 10)** | 0 adet — Kabul edilebilir |")

        lines.append(f"| **Verdict** | **{verdict}** |")
        lines.append("")
        if verdict == "robust":
            lines.append("Sonuç: Edge rolling pencerelerde tutarlı; **tradeable aday** olarak değerlendirilebilir.")
        elif verdict == "promising":
            lines.append("Sonuç: Edge **umut verici**; ek doğrulama ve risk yönetimi ile tradeable aday olabilir.")
        elif verdict == "unstable":
            lines.append("Sonuç: Sonuçlar **kararsız**; tek statik dilime güvenmek riskli, tradeable kararı için yetersiz.")
        else:
            lines.append("Sonuç: Edge **zayıf** veya veri yetersiz; tradeable strateji için yeterli kanıt yok.")
    lines.append("")

    # A. Strategy Under Test
    lines.append("## A. Strategy Under Test\n")
    lines.append(f"- Universe / etiket: {config.universe_label or '(belirtilmedi)'}")
    lines.append(f"- Ticker dosyası: {config.ticker_file}")
    lines.append(f"- Strateji modu: {config.strategy_mode}")
    lines.append(f"- Holding days: {config.holding_days}")
    lines.append(f"- Stop loss: {config.stop_loss}")
    if config.breakout_lookback is not None:
        lines.append(f"- Breakout lookback: {config.breakout_lookback}")
    if config.volume_spike_multiplier is not None:
        lines.append(f"- Volume spike multiplier: {config.volume_spike_multiplier}")
    if config.strategy_version:
        lines.append(f"- Strateji versiyonu: {config.strategy_version}")
    if config.signal_schema_version:
        lines.append(f"- Sinyal şema versiyonu: {config.signal_schema_version}")
    if config.backtest_engine_version:
        lines.append(f"- Backtest motor versiyonu: {config.backtest_engine_version}")
    lines.append("")

    # B. Rolling Window Configuration
    lines.append("## B. Rolling Window Configuration\n")
    lines.append(f"- İstenen tarih aralığı (period): {config.period}")
    lines.append(f"- Pencere süresi: {config.window_months} ay")
    lines.append(f"- Adım: {config.step_months} ay")
    lines.append(f"- Denenen pencere sayısı: {windows_attempted}")
    lines.append(f"- Başarıyla değerlendirilen pencere sayısı: {len(window_results)}")
    lines.append("")

    # C. Rolling Window Results
    lines.append("## C. Rolling Window Results\n")
    if not window_results:
        lines.append("Pencere sonucu yok (veri veya süre yetersiz).\n")
    else:
        lines.append("| Window Start | Window End | Trades | Cumulative Return | Excess vs SPY | Win Rate |")
        lines.append("|--------------|------------|-------:|------------------:|--------------:|---------:|")
        for r in window_results:
            ex_str = f"{r.excess_return_vs_spy:.4f}" if r.excess_return_vs_spy is not None else "n/a"
            lines.append(
                f"| {r.window_start.date()} | {r.window_end.date()} | {r.total_trades} | "
                f"{r.cumulative_return:.4f} | {ex_str} | {r.win_rate:.2f} |"
            )
    lines.append("")

    # D. Rolling Stability Summary
    lines.append("## D. Rolling Stability Summary\n")
    if stats.get("num_windows", 0) == 0:
        lines.append("Özet istatistik hesaplanamadı (pencere sonucu yok).\n")
    else:
        lines.append(f"- Ortalama kümülatif getiri: {stats.get('avg_cumulative_return'):.4f}")
        lines.append(f"- Medyan kümülatif getiri: {stats.get('median_cumulative_return'):.4f}")
        if stats.get("avg_excess_vs_spy") is not None:
            lines.append(f"- Ortalama excess vs SPY: {stats['avg_excess_vs_spy']:.4f}")
        if stats.get("pct_windows_positive_excess") is not None:
            lines.append(f"- Pozitif excess olan pencerelerin oranı: {stats['pct_windows_positive_excess'] * 100:.1f}%")
        lines.append(f"- Pozitif kümülatif getiri olan pencerelerin oranı: {stats.get('pct_windows_positive_cum_return', 0) * 100:.1f}%")
        lines.append(f"- Pencere başına ortalama trade sayısı: {stats.get('avg_trade_count', 0):.1f}")
        if stats.get("longest_negative_streak") is not None:
            lines.append(f"- En uzun ardışık negatif excess serisi: {stats['longest_negative_streak']} pencere")
        if stats.get("longest_positive_streak") is not None:
            lines.append(f"- En uzun ardışık pozitif excess serisi: {stats['longest_positive_streak']} pencere")
    lines.append("")

    # E. Rolling Robustness Interpretation
    lines.append("## E. Rolling Robustness Interpretation\n")
    n = stats.get("num_windows") or 0
    if n < 2:
        lines.append("- Çok az pencere değerlendirilebildi; sonuçlar güvenilir sayılmamalı.")
    else:
        pct_ex = stats.get("pct_windows_positive_excess")
        pct_cum = stats.get("pct_windows_positive_cum_return")
        avg_tr = stats.get("avg_trade_count")
        neg_streak = stats.get("longest_negative_streak")
        if pct_ex is not None and pct_ex >= 0.7:
            lines.append("- Edge, pencerelerin çoğunda pozitif excess gösteriyor; sürdürülebilir görünüyor.")
        elif pct_ex is not None and pct_ex < 0.3:
            lines.append("- Edge, pencerelerin azında pozitif; sonuçlar belirli dönemlere sıkışmış olabilir.")
        if neg_streak is not None and neg_streak >= 3:
            lines.append("- Uzun ardışık negatif excess serileri var; rejim duyarlılığı veya kuru dönemler düşünülmeli.")
        if avg_tr is not None and avg_tr < LOW_TRADES_PER_WINDOW:
            lines.append("- Pencere başına trade sayısı genelde düşük; istatistiksel güven sınırlı.")
        if pct_cum is not None and pct_cum >= 0.5 and (pct_ex is None or pct_ex < 0.5):
            lines.append("- Kümülatif getiri çoğu pencerede pozitif ancak SPY karşılaştırması sınırlı; yorum dikkatli yapılmalı.")
    lines.append("")

    # F. Rolling Edge Verdict
    lines.append("## F. Rolling Edge Verdict\n")
    lines.append(f"- **Verdict: {verdict}**")
    if verdict == "robust":
        lines.append("- Edge, rolling pencerelerde tutarlı ve tradeable aday olarak değerlendirilebilir.")
    elif verdict == "promising":
        lines.append("- Edge umut verici ancak ek doğrulama ve risk yönetimi önerilir.")
    elif verdict == "unstable":
        lines.append("- Sonuçlar zaman içinde kararsız; tek bir statik dilime güvenmek riskli.")
    else:
        lines.append("- Edge zayıf veya veri yetersiz; tradeable strateji için yeterli kanıt yok.")
    lines.append("")

    return "\n".join(lines)


def _load_data_and_spy(
    ticker_file: str,
    period: str,
    provider=None,
    breakout_lookback: Optional[int] = None,
) -> Tuple[Dict[str, pd.DataFrame], Optional[pd.DataFrame], Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    """
    Ticker dosyasını ve SPY'ı data store'dan yükler, indikatör ekler; ortak tarih aralığını döndürür.
    provider kullanılmaz; geriye uyumluluk için parametre kabul edilir.
    """
    tickers = read_tickers_file(ticker_file)
    if not tickers:
        return {}, None, None, None
    universe = "nasdaq100" if "nasdaq100" in ticker_file.lower() else "sp500" if "sp500" in ticker_file.lower() else "nasdaq100"
    start_date, end_date = period_to_date_range(period)
    raw = load_universe_from_store(universe, tickers, start_date=start_date, end_date=end_date)
    bench = load_benchmark_tickers_from_store(["SPY"], period=period)
    spy_df = bench.get("SPY")

    data_by_ticker: Dict[str, pd.DataFrame] = {}
    for sym, df in raw.items():
        if df is None or df.empty:
            continue
        data_by_ticker[sym] = enrich_with_indicators(
            _dataframe_to_datetime_index(df),
            breakout_lookback=breakout_lookback,
        )
    if spy_df is not None and not spy_df.empty:
        spy_df = enrich_with_indicators(spy_df, breakout_lookback=breakout_lookback)

    if not data_by_ticker:
        return {}, spy_df, None, None

    starts = [df.index.min() for df in data_by_ticker.values() if not df.empty]
    ends = [df.index.max() for df in data_by_ticker.values() if not df.empty]
    if not starts or not ends:
        return data_by_ticker, spy_df, None, None
    common_start = max(starts)
    common_end = min(ends)
    return data_by_ticker, spy_df, common_start, common_end


def generate_rolling_edge_report(
    config: RollingConfig,
    output_path: Optional[Path] = None,
    provider=None,
) -> Tuple[Optional[Path], str]:
    """
    Rolling edge analizini çalıştırıp raporu dosyaya yazar.
    Veri data store'dan yüklenir; provider kullanılmaz.
    """
    try:
        data_by_ticker, spy_df, common_start, common_end = _load_data_and_spy(
            config.ticker_file,
            config.period,
            provider=None,
            breakout_lookback=config.breakout_lookback,
        )
    except FileNotFoundError as e:
        return None, f"Ticker dosyası bulunamadı: {e}"
    except ValueError as e:
        return None, f"Ticker dosyası boş veya geçersiz: {e}"
    if not data_by_ticker:
        return None, "Ticker verisi yüklenemedi veya boş; rapor üretilemedi."

    if common_start is None or common_end is None or common_end <= common_start:
        return None, "Ortak tarih aralığı belirlenemedi; yeterli veri yok."

    windows = build_rolling_windows(
        common_start, common_end,
        config.window_months, config.step_months,
    )
    if not windows:
        return None, "Verilen parametrelerle hiç rolling pencere üretilemedi."

    results = run_rolling_edge_analysis(config, data_by_ticker, spy_df, windows)
    stats = compute_rolling_statistics(results)
    verdict = _rolling_verdict(stats, len(windows))
    report_text = build_rolling_edge_summary(
        config, len(windows), results, stats, verdict
    )

    out = output_path or Path("outputs/reports/rolling/rolling_edge_report.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_text, encoding="utf-8")
    logger.info("Rolling edge raporu yazıldı: %s", out)
    return out, "Rolling edge raporu üretildi."
