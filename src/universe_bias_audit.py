# -*- coding: utf-8 -*-
"""
Universe Bias & Regime Dependence Audit.

Stratejinin edge'inin gerçek mi yoksa sektör/evren bias'ından mı geldiğini test eder.
Testler: evren genişletme, sektör hariç tutma, sektör bazlı performans, rejim testi.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .backtest import run_simple_strategy_backtest
from .data_pipeline.market_data_store import (
    load_benchmark_tickers_from_store,
    load_universe_from_store,
    period_to_date_range,
    _dataframe_to_datetime_index,
)
from .experiment_runner import (
    _enrich_data_with_smh_cycle,
    _enrich_data_with_smh_sma50,
    _enrich_data_with_spy_sma200,
)
from .indicators import enrich_with_indicators
from .main import compute_spy_benchmark_return
from .utils import read_tickers_file, setup_logging
from config.settings import DATA_SETTINGS, EXIT_SETTINGS

logger = logging.getLogger(__name__)

# Rejim dönemleri (başlangıç, bitiş)
REGIME_PERIODS = [
    ("2018-2019", "2018-01-01", "2019-12-31"),
    ("2020-2021", "2020-01-01", "2021-12-31"),
    ("2022", "2022-01-01", "2022-12-31"),
    ("2023-2025", "2023-01-01", "2025-12-31"),
]

# Sektör ticker dosyaları (test 3)
SECTOR_FILES = [
    ("semiconductors", "data/tickers_semiconductors.txt"),
    ("technology", "data/tickers_tech.txt"),
    ("healthcare", "data/tickers_healthcare.txt"),
    ("financials", "data/tickers_finance.txt"),
    ("consumer_discretionary", "data/tickers_consumer.txt"),
]


def _load_and_enrich(
    tickers: List[str],
    period: str,
    breakout_lookback: int,
    strategy_mode: str,
    universe: str = "nasdaq100",
) -> Dict[str, pd.DataFrame]:
    if not tickers:
        return {}
    start_date, end_date = period_to_date_range(period)
    raw = load_universe_from_store(universe, tickers, start_date=start_date, end_date=end_date)
    data: Dict[str, pd.DataFrame] = {}
    for t, df in raw.items():
        if df is None or df.empty:
            continue
        data[t] = enrich_with_indicators(
            _dataframe_to_datetime_index(df),
            breakout_lookback=breakout_lookback,
        )
    mode = (strategy_mode or "").strip().lower()
    if data and mode in ("breakout_volume_semis_cycle", "breakout_volume_momentum_exit_semis_cycle"):
        _enrich_data_with_smh_cycle(data, period, provider=None)
    if data and mode == "breakout_volume_momentum_exit_smh50":
        _enrich_data_with_smh_sma50(data, period, provider=None)
    if data and mode == "breakout_volume_momentum_exit_spy200":
        _enrich_data_with_spy_sma200(data, period, provider=None)
    return data


def _filter_data_by_dates(
    data: Dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
) -> Dict[str, pd.DataFrame]:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    out: Dict[str, pd.DataFrame] = {}
    for t, df in data.items():
        if df.empty:
            continue
        mask = (df.index >= start) & (df.index <= end)
        sub = df.loc[mask]
        if len(sub) < 30:
            continue
        out[t] = sub
    return out


def _spy_return_for_range(start_date: str, end_date: str) -> float:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    bench = load_benchmark_tickers_from_store(["SPY"], period="8y")
    df = bench.get("SPY")
    if df is None or df.empty or "Close" not in df.columns:
        return float("nan")
    mask = (df.index >= start) & (df.index <= end)
    sub = df.loc[mask]
    if len(sub) < 2:
        return float("nan")
    first = float(sub["Close"].iloc[0])
    last = float(sub["Close"].iloc[-1])
    if first <= 0:
        return float("nan")
    return (last / first) - 1.0


def _run_backtest_and_metrics(
    data: Dict[str, pd.DataFrame],
    spy_return: float,
    holding_days: int,
    stop_loss: float,
    strategy_mode: str,
    volume_spike_multiplier: Optional[float],
    exit_mode: Optional[str],
    exit_lookback: Optional[int],
) -> Tuple[int, float, float, float, float, float]:
    if not data:
        return 0, 0.0, 0.0, 0.0, float("nan"), 0.0
    atr_p = EXIT_SETTINGS.atr_period
    atr_m = EXIT_SETTINGS.atr_multiplier
    tp_pct = EXIT_SETTINGS.take_profit_pct
    summary = run_simple_strategy_backtest(
        data,
        trade_log_path=None,
        strategy_mode=strategy_mode,
        holding_days=holding_days,
        stop_loss=stop_loss,
        volume_spike_multiplier=volume_spike_multiplier,
        exit_mode=exit_mode,
        atr_period=atr_p,
        atr_multiplier=atr_m,
        exit_lookback=exit_lookback,
        take_profit_pct=tp_pct,
    )
    excess = summary.cumulative_return - spy_return if not pd.isna(spy_return) else float("nan")
    return (
        summary.total_trades,
        summary.win_rate,
        summary.cumulative_return,
        summary.max_drawdown,
        excess,
        summary.average_return,
    )


def run_universe_bias_audit(
    period: str = "5y",
    strategy_mode: str = "breakout_volume_momentum_exit",
    holding_days: int = 20,
    stop_loss: float = 0.06,
    exit_mode: Optional[str] = "n_day_low_exit",
    exit_lookback: Optional[int] = 20,
    breakout_lookback: Optional[int] = None,
    volume_spike_multiplier: Optional[float] = None,
    universe_semiconductors: str = "data/tickers_semiconductors.txt",
    universe_nasdaq100: str = "data/tickers_nasdaq100.txt",
    universe_sp500: str = "data/tickers_sp500.txt",
    universe_top500_liquid: Optional[str] = None,
    output_csv: str | Path = "outputs/universe_bias_audit.csv",
    output_report: str | Path = "outputs/reports/universe_bias_audit.md",
) -> pd.DataFrame:
    """
    Test 1: Evren genişletme
    Test 2: NASDAQ 100'den semis çıkar
    Test 3: Sektör bazlı performans
    Test 4: Rejim dönemleri
    Test 5: Survivorship bias notu (raporda)
    """
    b_lookback = breakout_lookback or DATA_SETTINGS.breakout_lookback
    v_mult = volume_spike_multiplier or DATA_SETTINGS.volume_spike_multiplier
    base_period = "8y" if any("202" in p[0] for p in REGIME_PERIODS) else period
    spy_full = compute_spy_benchmark_return(period)
    spy_val = float(spy_full) if spy_full is not None else float("nan")

    rows: List[Dict] = []

    # ----- Test 1: Universe expansion -----
    test1_configs = [
        ("universe_expansion", "semiconductors", universe_semiconductors),
        ("universe_expansion", "nasdaq100", universe_nasdaq100),
        ("universe_expansion", "sp500", universe_sp500),
    ]
    if universe_top500_liquid and Path(universe_top500_liquid).exists():
        test1_configs.append(("universe_expansion", "top500_liquid", universe_top500_liquid))
    for test_type, label, path in test1_configs:
        path = Path(path)
        if not path.exists():
            logger.warning("Evren dosyası yok, atlanıyor: %s", path)
            continue
        tickers = read_tickers_file(path)
        store_universe = "sp500" if label == "sp500" else "nasdaq100"
        data = _load_and_enrich(tickers, period, b_lookback, strategy_mode, universe=store_universe)
        t, wr, cum, dd, excess, avg_ret = _run_backtest_and_metrics(
            data, spy_val, holding_days, stop_loss, strategy_mode, v_mult, exit_mode, exit_lookback
        )
        rows.append({
            "test": test_type,
            "universe_or_period": label,
            "total_trades": t,
            "win_rate": wr,
            "cumulative_return": cum,
            "max_drawdown": dd,
            "excess_vs_spy": excess,
            "average_return_per_trade": avg_ret,
        })

    # ----- Test 2: Sector exclusion (NASDAQ 100 minus semis) -----
    nasdaq_path = Path(universe_nasdaq100)
    semis_path = Path(universe_semiconductors)
    if nasdaq_path.exists() and semis_path.exists():
        nasdaq_tickers = read_tickers_file(nasdaq_path)
        semis_set = set(read_tickers_file(semis_path))
        tickers_no_semis = [t for t in nasdaq_tickers if t not in semis_set]
        data = _load_and_enrich(tickers_no_semis, period, b_lookback, strategy_mode, universe="nasdaq100")
        t, wr, cum, dd, excess, avg_ret = _run_backtest_and_metrics(
            data, spy_val, holding_days, stop_loss, strategy_mode, v_mult, exit_mode, exit_lookback
        )
        rows.append({
            "test": "sector_exclusion",
            "universe_or_period": "nasdaq100_excluding_semiconductors",
            "total_trades": t,
            "win_rate": wr,
            "cumulative_return": cum,
            "max_drawdown": dd,
            "excess_vs_spy": excess,
            "average_return_per_trade": avg_ret,
        })

    # ----- Test 3: Sector split -----
    for sector_name, sector_path in SECTOR_FILES:
        path = Path(sector_path)
        if not path.exists():
            continue
        tickers = read_tickers_file(path)
        data = _load_and_enrich(tickers, period, b_lookback, strategy_mode, universe="nasdaq100")
        t, wr, cum, dd, excess, avg_ret = _run_backtest_and_metrics(
            data, spy_val, holding_days, stop_loss, strategy_mode, v_mult, exit_mode, exit_lookback
        )
        rows.append({
            "test": "sector_split",
            "universe_or_period": sector_name,
            "total_trades": t,
            "win_rate": wr,
            "cumulative_return": cum,
            "max_drawdown": dd,
            "excess_vs_spy": excess,
            "average_return_per_trade": avg_ret,
        })

    # ----- Test 4: Regime test -----
    all_tickers = read_tickers_file(Path(universe_semiconductors))
    if Path(universe_nasdaq100).exists():
        all_tickers = list(set(all_tickers) | set(read_tickers_file(Path(universe_nasdaq100))))
    data_full = _load_and_enrich(all_tickers, base_period, b_lookback, strategy_mode, universe="nasdaq100")
    for regime_name, start_date, end_date in REGIME_PERIODS:
        data_regime = _filter_data_by_dates(data_full, start_date, end_date)
        spy_regime = _spy_return_for_range(start_date, end_date)
        t, wr, cum, dd, excess, avg_ret = _run_backtest_and_metrics(
            data_regime, spy_regime, holding_days, stop_loss, strategy_mode, v_mult, exit_mode, exit_lookback
        )
        rows.append({
            "test": "regime",
            "universe_or_period": regime_name,
            "total_trades": t,
            "win_rate": wr,
            "cumulative_return": cum,
            "max_drawdown": dd,
            "excess_vs_spy": excess,
            "average_return_per_trade": avg_ret,
        })

    df = pd.DataFrame(rows)
    out_csv = Path(output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("Audit CSV: %s", out_csv)

    _write_audit_report(df, Path(output_report))
    return df


def _write_audit_report(df: pd.DataFrame, output_path: Path) -> None:
    lines: List[str] = []
    lines.append("# Universe Bias & Regime Dependence Audit")
    lines.append("")
    lines.append("Strateji: breakout + volume spike + n_day_low_exit. Edge'in sektör/evren/rejim bağımlılığı özeti.")
    lines.append("")
    lines.append("## Sonuç tablosu")
    lines.append("")
    lines.append(df.to_string(index=False))
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Edge sektör bağımlı mı?")
    lines.append("")
    semis_row = df[(df["test"] == "universe_expansion") & (df["universe_or_period"] == "semiconductors")]
    no_semis_row = df[(df["test"] == "sector_exclusion") & (df["universe_or_period"] == "nasdaq100_excluding_semiconductors")]
    sector_rows = df[df["test"] == "sector_split"]
    if not semis_row.empty and not no_semis_row.empty:
        e_semis = float(semis_row["excess_vs_spy"].iloc[0])
        e_no_semis = float(no_semis_row["excess_vs_spy"].iloc[0])
        if not sector_rows.empty:
            lines.append(f"- Semiconductors evreninde excess_vs_spy: {e_semis:.4f}")
            lines.append(f"- NASDAQ 100 (semis hariç) excess_vs_spy: {e_no_semis:.4f}")
            lines.append("- Semis çıkarılınca edge belirgin düşüyorsa strateji sektör bağımlıdır.")
    lines.append("- Sektör bazlı satırlarda (sector_split) hangi sektörlerde excess > 0 ve trade sayısı yeterli, tabloya bakın.")
    lines.append("")
    lines.append("## 2. Edge farklı evrenlerde stabil mi?")
    lines.append("")
    ue = df[df["test"] == "universe_expansion"]
    if not ue.empty:
        lines.append("- universe_expansion satırlarında semiconductors / nasdaq100 / sp500 karşılaştırın.")
        lines.append("- Tüm evrenlerde excess_vs_spy > 0 ve benzer getiri bandındaysa edge evrene göre stabil demektir.")
    lines.append("")
    lines.append("## 3. Strateji sadece belirli rejimlerde mi çalışıyor?")
    lines.append("")
    reg = df[df["test"] == "regime"]
    if not reg.empty:
        lines.append("- regime satırlarında 2018-2019, 2020-2021, 2022, 2023-2025 dönemleri karşılaştırılır.")
        lines.append("- 2022 (bear) veya diğer dönemlerde excess negatif veya drawdown çok yüksekse rejim bağımlılığı vardır.")
    lines.append("")
    lines.append("## 4. Production için en güvenli evren hangisi?")
    lines.append("")
    lines.append("- Hem farklı evrenlerde hem farklı rejimlerde excess > 0 ve makul drawdown veren evren tercih edilir.")
    lines.append("- Sadece semiconductors’ta güçlü, diğer evrenlerde zayıfsa production’da dar evren veya sektör rotasyonu düşünülebilir.")
    lines.append("")
    lines.append("## 5. Survivorship bias (Test 5)")
    lines.append("")
    lines.append("Bu backtest’te **güncel** ticker listeleri kullanılmaktadır (örn. bugünkü NASDAQ 100, S&P 500).")
    lines.append("Geçmişte listeden çıkmış veya birleşen hisseler dahil değildir; bu **survivorship bias** riski taşır.")
    lines.append("Tam tarihsel üyelik (point-in-time) kullanılmadığı sürece sonuçlar iyimser olabilir.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Rapor: %s", output_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Universe bias & regime dependence audit.")
    p.add_argument("--period", type=str, default="5y")
    p.add_argument("--strategy-mode", type=str, default="breakout_volume_momentum_exit")
    p.add_argument("--holding-days", type=int, default=20)
    p.add_argument("--stop-loss", type=float, default=0.06)
    p.add_argument("--exit-mode", type=str, default="n_day_low_exit")
    p.add_argument("--exit-lookback", type=int, default=20)
    p.add_argument("--breakout-lookback", type=int, default=None)
    p.add_argument("--volume-spike-multiplier", type=float, default=None)
    p.add_argument("--universe-semiconductors", type=str, default="data/tickers_semiconductors.txt")
    p.add_argument("--universe-nasdaq100", type=str, default="data/tickers_nasdaq100.txt")
    p.add_argument("--universe-sp500", type=str, default="data/tickers_sp500.txt")
    p.add_argument("--universe-top500-liquid", type=str, default=None, help="Opsiyonel: top 500 likidite evreni dosyası.")
    p.add_argument("--output", type=str, default="outputs/universe_bias_audit.csv")
    p.add_argument("--output-report", type=str, default="outputs/reports/universe_bias_audit.md")
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    run_universe_bias_audit(
        period=args.period,
        strategy_mode=args.strategy_mode,
        holding_days=args.holding_days,
        stop_loss=args.stop_loss,
        exit_mode=args.exit_mode,
        exit_lookback=args.exit_lookback,
        breakout_lookback=args.breakout_lookback,
        volume_spike_multiplier=args.volume_spike_multiplier,
        universe_semiconductors=args.universe_semiconductors,
        universe_nasdaq100=args.universe_nasdaq100,
        universe_sp500=args.universe_sp500,
        universe_top500_liquid=args.universe_top500_liquid,
        output_csv=args.output,
        output_report=args.output_report,
    )


if __name__ == "__main__":
    main()
