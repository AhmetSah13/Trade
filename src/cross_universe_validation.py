# -*- coding: utf-8 -*-
"""
Cross-Universe Validation.

Aynı stratejiyi birden fazla evrende çalıştırarak edge'in geniş mi yoksa
yarı iletken / büyüme odaklı mı olduğunu test eder. Araştırma aracıdır.
"""

from __future__ import annotations

import argparse
import logging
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

# Base strateji (roadmap ile uyumlu)
STRATEGY_MODE = "breakout_volume_momentum_exit"
EXIT_MODE = "n_day_low_exit"
HOLDING_DAYS = 20
STOP_LOSS = 0.06
BREAKOUT_LOOKBACK = 20
VOLUME_SPIKE_MULTIPLIER = 2.0
EXIT_LOOKBACK = 20

# Varsayılan evren seti: (görünen ad, olası dosya yolları)
DEFAULT_UNIVERSE_CANDIDATES: List[Tuple[str, List[str]]] = [
    ("semiconductors", ["data/tickers_semiconductors.txt"]),
    ("nasdaq100", ["data/tickers_nasdaq100.txt"]),
    ("sp500", ["data/tickers_sp500.txt"]),
    ("nasdaq100_ex_semis", ["data/tickers_nasdaq100_ex_semis.txt"]),
    ("technology", ["data/tickers_technology.txt", "data/tickers_tech.txt"]),
    ("healthcare", ["data/tickers_healthcare.txt"]),
    ("financials", ["data/tickers_financials.txt", "data/tickers_finance.txt"]),
    ("consumer_discretionary", ["data/tickers_consumer_discretionary.txt", "data/tickers_consumer.txt"]),
]


def derive_universe_name(ticker_file: str | Path) -> str:
    """
    Ticker dosya adından okunabilir evren adı türetir.
    Örn: tickers_semiconductors.txt -> semiconductors
    """
    stem = Path(ticker_file).stem
    if stem.lower().startswith("tickers_"):
        return stem[8:]
    return stem


def resolve_universe_files(
    use_default_universes: bool,
    ticker_file: Optional[str] = None,
    ticker_files: Optional[List[str]] = None,
) -> Tuple[List[Tuple[str, Path]], List[str]]:
    """
    CLI'den gelen seçeneklere göre (universe_name, path) listesi ve eksik varsayılanları döndürür.
    """
    missing: List[str] = []
    result: List[Tuple[str, Path]] = []

    if ticker_files:
        for f in ticker_files:
            p = Path(f)
            if p.exists():
                name = derive_universe_name(p)
                result.append((name, p))
            else:
                logger.warning("Ticker dosyası yok, atlanıyor: %s", p)
    elif ticker_file:
        p = Path(ticker_file)
        if p.exists():
            name = derive_universe_name(p)
            result.append((name, p))
        else:
            raise FileNotFoundError(f"Ticker dosyası bulunamadı: {p}")
    elif use_default_universes:
        for name, candidates in DEFAULT_UNIVERSE_CANDIDATES:
            found = False
            for rel in candidates:
                p = Path(rel)
                if p.exists():
                    result.append((name, p))
                    found = True
                    break
            if not found:
                missing.append(candidates[0])
        if not result:
            raise FileNotFoundError(
                "Varsayılan evren dosyalarından hiçbiri bulunamadı. "
                "data/ altında tickers_*.txt dosyalarını kontrol edin."
            )
    else:
        raise ValueError(
            "--use-default-universes, --ticker-file veya --ticker-files belirtin."
        )

    return result, missing


def _load_and_enrich(
    tickers: List[str],
    period: str,
    strategy_mode: str,
    breakout_lookback: int,
    volume_spike_multiplier: float,
    universe: str,
) -> Dict[str, pd.DataFrame]:
    """Ticker listesi için veriyi data store'dan yükler ve indikatörlerle zenginleştirir."""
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


def run_universe_backtest(
    data: Dict[str, pd.DataFrame],
    period: str,
    spy_return: float,
    strategy_mode: str = STRATEGY_MODE,
    exit_mode: str = EXIT_MODE,
    holding_days: int = HOLDING_DAYS,
    stop_loss: float = STOP_LOSS,
    volume_spike_multiplier: float = VOLUME_SPIKE_MULTIPLIER,
    exit_lookback: int = EXIT_LOOKBACK,
) -> Tuple[Dict[str, Any], Optional[pd.DataFrame]]:
    """
    Tek evren için backtest çalıştırır; özet metrikler ve isteğe bağlı trade listesi döner.
    """
    if not data:
        return _empty_metrics(spy_return), None

    atr_p = EXIT_SETTINGS.atr_period
    atr_m = EXIT_SETTINGS.atr_multiplier
    tp_pct = EXIT_SETTINGS.take_profit_pct

    summary, trades = run_simple_strategy_backtest(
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
        return_trades=True,
    )

    excess = summary.cumulative_return - spy_return if not pd.isna(spy_return) else float("nan")
    dd_adj = excess - 0.5 * abs(summary.max_drawdown) if not pd.isna(excess) else float("nan")

    avg_holding_days = float("nan")
    utilization_ratio = float("nan")
    same_day_competing = 0  # Basit backtest tek pozisyon; sinyal gün sayısı ayrı hesaplanmıyor

    total_holding_days_sum = 0
    if trades:
        holding_durations = []
        for t in trades:
            try:
                delta = (t.exit_date - t.entry_date).days
                holding_durations.append(delta)
                total_holding_days_sum += delta
            except (TypeError, AttributeError):
                pass
        if holding_durations:
            avg_holding_days = sum(holding_durations) / len(holding_durations)
        avg_concurrent = 1.0
    else:
        avg_concurrent = 0.0

    # utilization_ratio: pozisyonda geçen gün / dönem günü (yaklaşık)
    if total_holding_days_sum > 0:
        try:
            bench = load_benchmark_tickers_from_store(["SPY"], period=period)
            spy_df = bench.get("SPY")
            if spy_df is not None and len(spy_df) > 0:
                period_days = len(spy_df)
                utilization_ratio = min(1.0, total_holding_days_sum / period_days) if period_days else float("nan")
        except Exception:
            pass

    metrics = {
        "total_trades": summary.total_trades,
        "win_rate": summary.win_rate,
        "cumulative_return": summary.cumulative_return,
        "max_drawdown": summary.max_drawdown,
        "spy_return": spy_return,
        "excess_vs_spy": excess,
        "average_return_per_trade": summary.average_return,
        "average_holding_duration_days": avg_holding_days,
        "average_concurrent_positions": avg_concurrent if not trades else 1.0,
        "utilization_ratio": utilization_ratio,
        "same_day_competing_signals_days": same_day_competing,
        "dd_adjusted_score": dd_adj,
    }
    return metrics, None


def _empty_metrics(spy_return: float) -> Dict[str, Any]:
    return {
        "total_trades": 0,
        "win_rate": 0.0,
        "cumulative_return": 0.0,
        "max_drawdown": 0.0,
        "spy_return": spy_return,
        "excess_vs_spy": float("nan"),
        "average_return_per_trade": float("nan"),
        "average_holding_duration_days": float("nan"),
        "average_concurrent_positions": 0.0,
        "utilization_ratio": float("nan"),
        "same_day_competing_signals_days": 0,
        "dd_adjusted_score": float("nan"),
    }


def collect_metrics(
    universe_name: str,
    ticker_file: Path,
    period: str,
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """CSV satırı için sütunları toplar."""
    return {
        "universe_name": universe_name,
        "ticker_file": str(ticker_file),
        "period": period,
        "total_trades": metrics["total_trades"],
        "win_rate": metrics["win_rate"],
        "cumulative_return": metrics["cumulative_return"],
        "max_drawdown": metrics["max_drawdown"],
        "spy_return": metrics["spy_return"],
        "excess_vs_spy": metrics["excess_vs_spy"],
        "average_return_per_trade": metrics["average_return_per_trade"],
        "average_holding_duration_days": metrics["average_holding_duration_days"],
        "average_concurrent_positions": metrics["average_concurrent_positions"],
        "utilization_ratio": metrics["utilization_ratio"],
        "same_day_competing_signals_days": metrics["same_day_competing_signals_days"],
        "dd_adjusted_score": metrics["dd_adjusted_score"],
    }


def generate_report(
    df: pd.DataFrame,
    missing_universes: List[str],
    period: str,
    output_path: Path,
) -> None:
    """Markdown rapor üretir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        if pct:
            return f"{float(v):.2%}"
        return f"{float(v):.4f}"

    lines = [
        "# Cross-Universe Validation Raporu",
        "",
        "## 1. Strateji bağlamı",
        "",
        "- **Strateji modu:** " + STRATEGY_MODE,
        "- **Çıkış modu:** " + EXIT_MODE,
        f"- **holding_days:** {HOLDING_DAYS}",
        f"- **stop_loss:** {STOP_LOSS}",
        f"- **breakout_lookback:** {BREAKOUT_LOOKBACK}",
        f"- **volume_spike_multiplier:** {VOLUME_SPIKE_MULTIPLIER}",
        f"- **exit_lookback:** {EXIT_LOOKBACK}",
        f"- **Periyot:** {period}",
        "- **Amaç:** Edge'in birden fazla evrende geçerli mi, yoksa yarı iletken / büyüme odaklı mı olduğunu değerlendirmek.",
        "",
        "## 2. Evren karşılaştırma tablosu",
        "",
    ]

    if df.empty:
        lines.append("*Sonuç yok.*")
        lines.append("")
    else:
        cols = ["universe_name", "total_trades", "win_rate", "cumulative_return", "max_drawdown", "excess_vs_spy", "dd_adjusted_score"]
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines.append(header)
        lines.append(sep)
        for _, r in df.iterrows():
            cells = [
                str(r.get("universe_name", "")),
                str(int(r.get("total_trades", 0))),
                _fmt(r.get("win_rate"), pct=True),
                _fmt(r.get("cumulative_return"), pct=True),
                _fmt(r.get("max_drawdown"), pct=True),
                _fmt(r.get("excess_vs_spy"), pct=True),
                _fmt(r.get("dd_adjusted_score")),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## 3. Sıralı görünümler")
    lines.append("")
    if not df.empty:
        for sort_col, title in [
            ("excess_vs_spy", "excess_vs_spy (en yüksek önce)"),
            ("dd_adjusted_score", "dd_adjusted_score (en yüksek önce)"),
            ("cumulative_return", "cumulative_return (en yüksek önce)"),
        ]:
            if sort_col in df.columns:
                top = df.dropna(subset=[sort_col]).sort_values(sort_col, ascending=False).head(5)
                lines.append(f"### {title}")
                lines.append("")
                for _, r in top.iterrows():
                    lines.append(f"- **{r['universe_name']}**: {_fmt(r.get(sort_col), pct=(sort_col != 'dd_adjusted_score'))}")
                lines.append("")
    else:
        lines.append("*Veri yok.*")
        lines.append("")

    lines.append("## 4. Yorum")
    lines.append("")
    if df.empty:
        lines.append("Evren verisi olmadığı için yorum yapılamıyor.")
    else:
        semis = df[df["universe_name"].str.contains("semiconductor", case=False, na=False)]
        non_semis = df[~df["universe_name"].str.contains("semiconductor", case=False, na=False)]
        semis_excess = semis["excess_vs_spy"].dropna()
        non_semis_excess = non_semis["excess_vs_spy"].dropna()
        semis_positive = (semis_excess > 0).sum() if len(semis_excess) else 0
        non_semis_positive = (non_semis_excess > 0).sum() if len(non_semis_excess) else 0
        lines.append("- **Genişlik:** Birden fazla evrende pozitif excess_vs_spy ve makul dd_adjusted_score varsa edge geniş kabul edilebilir.")
        lines.append("- **Yarı iletken baskınlığı:** Semiconductors evreni diğerlerine göre belirgin şekilde öndeyse edge yarı iletkene özgü olabilir.")
        lines.append("- **Semis dışı edge:** Semiconductors dışı evrenlerde de pozitif excess varsa strateji daha genel geçerli görünür.")
        lines.append("- **Büyüme odaklılık:** NASDAQ100 / technology iyi, SP500 / healthcare / financials zayıfsa strateji büyüme momentum sistemine benzer.")
        lines.append("- **Genelleme zayıflığı:** Orijinal evren iyi, diğerleri kötüyse genelleme zayıf; strateji dar evrene özelleşmiş olabilir.")
        lines.append("")

    lines.append("## 5. Verdict")
    lines.append("")
    verdict = _verdict_logic(df)
    lines.append(verdict)
    lines.append("")

    lines.append("## 6. Eksik evrenler")
    lines.append("")
    if missing_universes:
        lines.append("Varsayılan listede olup bulunamayan dosyalar:")
        for m in missing_universes:
            lines.append(f"- `{m}`")
    else:
        lines.append("Tüm istenen evren dosyaları mevcut veya özel dosya listesi kullanıldı.")
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Rapor yazıldı: %s", output_path)


def _verdict_logic(df: pd.DataFrame) -> str:
    """Hafif heuristic verdict metni."""
    if df.empty or len(df) < 2:
        return "Yeterli evren sonucu yok; daha fazla doğrulama gerekli."

    excess = df["excess_vs_spy"].dropna()
    dd_adj = df["dd_adjusted_score"].dropna()
    if excess.empty:
        return "Excess vs SPY hesaplanamadı; verdict verilemiyor."

    semis_mask = df["universe_name"].str.contains("semiconductor", case=False, na=False)
    semis_df = df[semis_mask]
    non_semis_df = df[~semis_mask]

    semis_excess = semis_df["excess_vs_spy"].dropna()
    non_semis_excess = non_semis_df["excess_vs_spy"].dropna()

    n_positive_non_semis = (non_semis_excess > 0).sum()
    n_positive_semis = (semis_excess > 0).sum()
    mean_semis = semis_excess.mean() if len(semis_excess) else 0.0
    mean_non_semis = non_semis_excess.mean() if len(non_semis_excess) else 0.0

    # Geniş edge: semis dışında da birkaç evrende pozitif excess
    if n_positive_non_semis >= 2 and (non_semis_excess > 0).any():
        if mean_non_semis > 0.05 or (dd_adj > 0).sum() >= 2:
            return "**Edge birden fazla evrende görünüyor.** Semiconductors dışı evrenlerde de pozitif excess ve makul dd_adjusted_score var; edge yalnızca yarı iletkene özgü değil gibi."

    # Yarı iletken baskın
    if len(semis_excess) and len(non_semis_excess):
        if mean_semis > 0.15 and mean_non_semis < 0.05:
            return "**Edge büyük ölçüde yarı iletken / büyüme evrelerinde.** Diğer evrenlerde performans zayıf veya negatif; strateji dar evrene özelleşmiş olabilir."

    # Büyüme odaklı (nasdaq/tech iyi, diğerleri kötü)
    growth_names = ["nasdaq100", "technology", "tech"]
    growth_df = df[df["universe_name"].str.lower().isin(growth_names)]
    other_df = df[~df["universe_name"].str.lower().isin(growth_names)]
    if not growth_df.empty and not other_df.empty:
        g_ex = growth_df["excess_vs_spy"].dropna().mean()
        o_ex = other_df["excess_vs_spy"].dropna().mean()
        if g_ex > 0.05 and o_ex < 0:
            return "**Strateji büyüme / momentum evrelerinde daha iyi çalışıyor.** NASDAQ100 / technology evrenleri SP500 / healthcare / financials’tan daha güçlü; büyüme kırılımı momentum sistemine benzer davranış."

    # Zayıf genelleme
    if n_positive_semis >= 1 and n_positive_non_semis == 0 and len(non_semis_df) >= 2:
        return "**Genelleme zayıf.** Orijinal (yarı iletken) evren pozitif iken diğer evrenlerde edge belirgin değil; strateji dar evrene özelleşmiş olabilir, daha fazla doğrulama önerilir."

    return "**Sonuçlar karışık.** Edge hem geniş hem dar evren senaryolarıyla tam uyuşmuyor; daha fazla evren ve dönem ile test edilmesi önerilir."


def run_validation(
    period: str = "5y",
    use_default_universes: bool = False,
    ticker_file: Optional[str] = None,
    ticker_files: Optional[List[str]] = None,
    output_csv: str | Path = "outputs/cross_universe_validation.csv",
    output_report: str | Path = "outputs/reports/cross_universe_validation_report.md",
) -> pd.DataFrame:
    """Tüm evrenler için backtest çalıştırır, CSV ve rapor üretir."""
    universe_list, missing = resolve_universe_files(
        use_default_universes=use_default_universes,
        ticker_file=ticker_file,
        ticker_files=ticker_files,
    )

    spy_return = compute_spy_benchmark_return(period)
    spy_val = float(spy_return) if spy_return is not None else float("nan")

    rows: List[Dict[str, Any]] = []
    for universe_name, ticker_path in universe_list:
        logger.info("Evren işleniyor: %s (%s)", universe_name, ticker_path)
        try:
            tickers = read_tickers_file(ticker_path)
        except Exception as e:
            logger.warning("Ticker okunamadı %s: %s", ticker_path, e)
            continue
        if not tickers:
            logger.warning("Evren boş: %s", universe_name)
            continue

        store_universe = universe_name if universe_name in ("nasdaq100", "sp500") else "nasdaq100"
        data = _load_and_enrich(
            tickers,
            period,
            STRATEGY_MODE,
            BREAKOUT_LOOKBACK,
            VOLUME_SPIKE_MULTIPLIER,
            store_universe,
        )
        metrics, _ = run_universe_backtest(
            data,
            period,
            spy_val,
            strategy_mode=STRATEGY_MODE,
            exit_mode=EXIT_MODE,
            holding_days=HOLDING_DAYS,
            stop_loss=STOP_LOSS,
            volume_spike_multiplier=VOLUME_SPIKE_MULTIPLIER,
            exit_lookback=EXIT_LOOKBACK,
        )
        row = collect_metrics(universe_name, ticker_path, period, metrics)
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = Path(output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("Cross-universe CSV yazıldı: %s", out_csv)

    generate_report(df, missing, period, Path(output_report))
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-universe validation: aynı stratejiyi birden fazla evrende test eder.",
    )
    parser.add_argument("--period", type=str, default="5y", help="Backtest periyodu")
    parser.add_argument("--use-default-universes", action="store_true", help="Varsayılan evren setini kullan")
    parser.add_argument("--ticker-file", type=str, default=None, help="Tek ticker dosyası")
    parser.add_argument("--ticker-files", type=str, nargs="+", default=None, help="Birden fazla ticker dosyası")
    parser.add_argument("--output-csv", type=str, default="outputs/cross_universe_validation.csv", help="Çıktı CSV")
    parser.add_argument("--output-report", type=str, default="outputs/reports/cross_universe_validation_report.md", help="Çıktı rapor")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging()

    run_validation(
        period=args.period,
        use_default_universes=args.use_default_universes,
        ticker_file=args.ticker_file,
        ticker_files=args.ticker_files,
        output_csv=args.output_csv,
        output_report=args.output_report,
    )


if __name__ == "__main__":
    main()
