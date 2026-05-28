# -*- coding: utf-8 -*-
"""
Edge Decomposition Analysis.

Strateji performansını çıkış nedeni, tutma süresi, yıl, ticker, kazanan/kaybeden
profiline göre ayırarak edge'in nereden geldiğini araştırır.
Araştırma aracıdır; production kodu değildir.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .utils import resolve_trade_log_path

logger = logging.getLogger(__name__)

RETURN_COLUMNS = ("return_pct", "return")
DATE_COLUMNS = ("entry_date", "exit_date")
HOLDING_BUCKETS = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 9999)]


def load_inputs(
    experiment_path: Optional[str | Path] = None,
    trade_log_path: Optional[str | Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any], str]:
    """
    Deney klasöründen veya doğrudan trade log yolundan veri yükler.
    Döndürür: (trade_df, summary_dict, metadata_dict, experiment_name).
    """
    if trade_log_path is not None:
        csv_path = resolve_trade_log_path(trade_log_path)
        experiment_dir = csv_path.parent
        experiment_name = experiment_dir.name
    else:
        if experiment_path is None:
            raise ValueError("experiment_path veya trade_log_path gerekli")
        csv_path = resolve_trade_log_path(experiment_path)
        experiment_dir = csv_path.parent
        experiment_name = experiment_dir.name

    df = pd.read_csv(csv_path)
    if df.empty:
        logger.warning("Trade log boş: %s", csv_path)

    summary_path = experiment_dir / "summary.csv"
    summary_dict: Dict[str, Any] = {}
    if summary_path.exists():
        try:
            sum_df = pd.read_csv(summary_path)
            if not sum_df.empty:
                summary_dict = sum_df.iloc[0].to_dict()
        except Exception as e:
            logger.warning("summary.csv okunamadı: %s", e)

    meta_path = experiment_dir / "metadata.json"
    metadata_dict: Dict[str, Any] = {}
    if meta_path.exists():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                metadata_dict = json.load(f)
        except Exception as e:
            logger.warning("metadata.json okunamadı: %s", e)

    return df, summary_dict, metadata_dict, experiment_name


def _ensure_return_column(df: pd.DataFrame) -> str:
    """Getiri sütununu tespit eder veya hata verir."""
    for col in RETURN_COLUMNS:
        if col in df.columns:
            return col
    raise ValueError(f"Getiri sütunu yok. Beklenen: {RETURN_COLUMNS}. Mevcut: {list(df.columns)}")


def _ensure_holding_days(df: pd.DataFrame) -> pd.Series:
    """holding_days yoksa entry_date / exit_date'ten hesaplar."""
    if "holding_days" in df.columns:
        return pd.to_numeric(df["holding_days"], errors="coerce")
    if "entry_date" in df.columns and "exit_date" in df.columns:
        entry = pd.to_datetime(df["entry_date"], errors="coerce")
        exit_ = pd.to_datetime(df["exit_date"], errors="coerce")
        return (exit_ - entry).dt.days
    return pd.Series([float("nan")] * len(df), index=df.index)


def _segment_stats(
    g: pd.DataFrame,
    return_col: str,
    holding_series: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Bir grup için ortak istatistikler."""
    returns = pd.to_numeric(g[return_col], errors="coerce").dropna()
    n = len(returns)
    if n == 0:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "mean_return": float("nan"),
            "median_return": float("nan"),
            "cumulative_return": 0.0,
            "average_holding_days": float("nan"),
        }
    cum = float(returns.sum())
    win_rate = float((returns > 0).sum() / n)
    avg_hold = float("nan")
    if holding_series is not None:
        hold = holding_series.reindex(g.index).dropna()
        if len(hold) > 0:
            avg_hold = float(hold.mean())
    return {
        "total_trades": n,
        "win_rate": win_rate,
        "mean_return": float(returns.mean()),
        "median_return": float(returns.median()),
        "cumulative_return": cum,
        "average_holding_days": avg_hold,
    }


def compute_exit_reason_decomposition(
    df: pd.DataFrame,
    return_col: str,
    holding_series: Optional[pd.Series] = None,
) -> List[Dict[str, Any]]:
    """exit_reason'a göre ayrıştırma."""
    if "exit_reason" not in df.columns:
        return []
    rows = []
    for reason, g in df.groupby("exit_reason", dropna=False):
        stats = _segment_stats(g, return_col, holding_series)
        rows.append({
            "analysis_group": "exit_reason",
            "segment": str(reason) if pd.notna(reason) else "unknown",
            **stats,
        })
    return rows


def compute_holding_bucket_decomposition(
    df: pd.DataFrame,
    return_col: str,
    holding_series: pd.Series,
) -> List[Dict[str, Any]]:
    """holding_days kovalarına göre ayrıştırma."""
    rows = []
    for low, high in HOLDING_BUCKETS:
        if high >= 9999:
            mask = holding_series >= low
            label = f"{low}+"
        else:
            mask = (holding_series >= low) & (holding_series <= high)
            label = f"{low}-{high}"
        g = df.loc[mask]
        if g.empty:
            rows.append({
                "analysis_group": "holding_bucket",
                "segment": label,
                "total_trades": 0,
                "win_rate": 0.0,
                "mean_return": float("nan"),
                "median_return": float("nan"),
                "cumulative_return": 0.0,
                "average_holding_days": float("nan"),
            })
        else:
            stats = _segment_stats(g, return_col, holding_series.reindex(g.index))
            rows.append({"analysis_group": "holding_bucket", "segment": label, **stats})
    return rows


def compute_year_decomposition(
    df: pd.DataFrame,
    return_col: str,
    holding_series: Optional[pd.Series] = None,
) -> List[Dict[str, Any]]:
    """Giriş yılına göre ayrıştırma."""
    date_col = "entry_date" if "entry_date" in df.columns else "exit_date"
    if date_col not in df.columns:
        return []
    df = df.copy()
    df["_year"] = pd.to_datetime(df[date_col], errors="coerce").dt.year
    df = df.dropna(subset=["_year"])
    if df.empty:
        return []
    rows = []
    for year, g in df.groupby("_year"):
        stats = _segment_stats(g, return_col, holding_series.reindex(g.index) if holding_series is not None else None)
        rows.append({
            "analysis_group": "year",
            "segment": str(int(year)),
            **stats,
        })
    return rows


def compute_ticker_decomposition(
    df: pd.DataFrame,
    return_col: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """
    Ticker'a göre ayrıştırma ve konsantrasyon oranları.
    Döndürür: (segment satırları, {"top_1_ticker_contribution": ..., "top_3_...", "top_5_..."}).
    """
    if "ticker" not in df.columns:
        return [], {}
    rows = []
    for ticker, g in df.groupby("ticker", dropna=False):
        stats = _segment_stats(g, return_col, None)
        rows.append({
            "analysis_group": "ticker",
            "segment": str(ticker) if pd.notna(ticker) else "unknown",
            **stats,
        })
    # Konsantrasyon: kümülatif getirisi en yüksek N ticker'ın toplamı / tüm getiri
    total_cum = sum(r["cumulative_return"] for r in rows)
    if total_cum == 0:
        contrib = {"top_1_ticker_contribution": 0.0, "top_3_ticker_contribution": 0.0, "top_5_ticker_contribution": 0.0}
    else:
        sorted_rows = sorted(rows, key=lambda x: x["cumulative_return"], reverse=True)
        s1 = sum(r["cumulative_return"] for r in sorted_rows[:1])
        s3 = sum(r["cumulative_return"] for r in sorted_rows[:3])
        s5 = sum(r["cumulative_return"] for r in sorted_rows[:5])
        contrib = {
            "top_1_ticker_contribution": s1 / total_cum,
            "top_3_ticker_contribution": s3 / total_cum,
            "top_5_ticker_contribution": s5 / total_cum,
        }
    return rows, contrib


def compute_winner_loser_profile(
    df: pd.DataFrame,
    return_col: str,
    holding_series: Optional[pd.Series] = None,
) -> List[Dict[str, Any]]:
    """Kazanan / kaybeden trade profili."""
    returns = pd.to_numeric(df[return_col], errors="coerce")
    winners = df.loc[returns > 0]
    losers = df.loc[returns <= 0]
    rows = []
    for label, g in [("winners", winners), ("losers", losers)]:
        if g.empty:
            rows.append({
                "analysis_group": "winner_loser",
                "segment": label,
                "total_trades": 0,
                "win_rate": 0.0,
                "mean_return": float("nan"),
                "median_return": float("nan"),
                "cumulative_return": 0.0,
                "average_holding_days": float("nan"),
            })
        else:
            hold = holding_series.reindex(g.index) if holding_series is not None else None
            stats = _segment_stats(g, return_col, hold)
            rows.append({"analysis_group": "winner_loser", "segment": label, **stats})
    return rows


def compute_universe_from_metadata(metadata_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Trade log'ta sektör/evren sütunu yok; metadata'da sadece tek evren (ticker_file) var.
    Gerçek evren ayrıştırması için trade bazlı etiket gerekir; yoksa boş döner.
    """
    return []


def run_analysis(
    experiment_path: Optional[str | Path] = None,
    trade_log_path: Optional[str | Path] = None,
    output_csv: str | Path = "outputs/edge_decomposition_analysis.csv",
    output_report: str | Path = "outputs/reports/edge_decomposition_report.md",
) -> pd.DataFrame:
    """Tüm ayrıştırmaları çalıştırır, CSV ve rapor üretir."""
    df, summary_dict, metadata_dict, experiment_name = load_inputs(
        experiment_path=experiment_path,
        trade_log_path=trade_log_path,
    )
    if df.empty:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=[
            "analysis_group", "segment", "total_trades", "win_rate", "mean_return",
            "median_return", "cumulative_return", "average_holding_days",
        ]).to_csv(out_path, index=False)
        logger.warning("Trade log boş; boş CSV yazıldı.")
        return pd.DataFrame()

    return_col = _ensure_return_column(df)
    holding_series = _ensure_holding_days(df)

    all_rows: List[Dict[str, Any]] = []

    exit_rows = compute_exit_reason_decomposition(df, return_col, holding_series)
    all_rows.extend(exit_rows)

    hold_rows = compute_holding_bucket_decomposition(df, return_col, holding_series)
    all_rows.extend(hold_rows)

    year_rows = compute_year_decomposition(df, return_col, holding_series)
    all_rows.extend(year_rows)

    ticker_rows, concentration = compute_ticker_decomposition(df, return_col)
    all_rows.extend(ticker_rows)

    wl_rows = compute_winner_loser_profile(df, return_col, holding_series)
    all_rows.extend(wl_rows)

    compute_universe_from_metadata(metadata_dict)  # Şu an trade bazlı evren yok; boş

    out_df = pd.DataFrame(all_rows)
    col_order = [
        "analysis_group", "segment", "total_trades", "win_rate", "mean_return",
        "median_return", "cumulative_return", "average_holding_days",
    ]
    for c in col_order:
        if c not in out_df.columns:
            out_df[c] = None
    out_df = out_df[col_order]

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    logger.info("Edge decomposition CSV yazıldı: %s", out_path)

    generate_report(
        all_rows=all_rows,
        concentration=concentration,
        summary_dict=summary_dict,
        metadata_dict=metadata_dict,
        experiment_name=experiment_name,
        output_path=Path(output_report),
    )
    return out_df


def generate_report(
    all_rows: List[Dict[str, Any]],
    concentration: Dict[str, float],
    summary_dict: Dict[str, Any],
    metadata_dict: Dict[str, Any],
    experiment_name: str,
    output_path: Path,
) -> None:
    """Markdown rapor üretir."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _table(rows: List[Dict[str, Any]], keys: List[str], pct_keys: Optional[list] = None) -> List[str]:
        if not rows:
            return ["*Veri yok.*", ""]
        pct_keys = pct_keys or []
        header = "| " + " | ".join(keys) + " |"
        sep = "|" + "|".join(["---"] * len(keys)) + "|"
        lines = [header, sep]
        for r in rows:
            cells = []
            for k in keys:
                v = r.get(k)
                cells.append(_fmt(v, as_pct=(k in pct_keys)))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        return lines

    def _fmt(v: Any, as_pct: bool = False) -> str:
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        if as_pct and isinstance(v, (int, float)):
            return f"{float(v):.2%}"
        if isinstance(v, float):
            return f"{v:.4f}"
        if isinstance(v, int):
            return str(v)
        return str(v)

    lines = [
        "# Edge Decomposition Raporu",
        "",
        "## 1. Strateji bağlamı",
        "",
        f"- **Deney adı:** {experiment_name}",
    ]
    if summary_dict:
        lines.append(f"- **Toplam trade (özet):** {summary_dict.get('total_trades', '—')}")
        lines.append(f"- **Kazanma oranı (özet):** {_fmt(summary_dict.get('win_rate'))}")
        lines.append(f"- **Kümülatif getiri (özet):** {_fmt(summary_dict.get('cumulative_return'))}")
        lines.append(f"- **Max drawdown (özet):** {_fmt(summary_dict.get('max_drawdown'))}")
    if metadata_dict:
        lines.append(f"- **Strateji modu:** {metadata_dict.get('strategy_mode', '—')}")
        lines.append(f"- **Evren (ticker dosyası):** {metadata_dict.get('ticker_file', '—')}")
    lines.append("")

    exit_rows = [r for r in all_rows if r.get("analysis_group") == "exit_reason"]
    lines.append("## 2. Çıkış nedeni ayrıştırması")
    lines.append("")
    lines.extend(_table(exit_rows, ["segment", "total_trades", "win_rate", "mean_return", "median_return", "cumulative_return", "average_holding_days"], pct_keys=["win_rate"]))

    hold_rows = [r for r in all_rows if r.get("analysis_group") == "holding_bucket"]
    lines.append("## 3. Tutma süresi (holding bucket) ayrıştırması")
    lines.append("")
    lines.extend(_table(hold_rows, ["segment", "total_trades", "win_rate", "mean_return", "median_return", "cumulative_return", "average_holding_days"], pct_keys=["win_rate"]))

    year_rows = [r for r in all_rows if r.get("analysis_group") == "year"]
    lines.append("## 4. Zaman / rejim (yıl) ayrıştırması")
    lines.append("")
    lines.extend(_table(year_rows, ["segment", "total_trades", "win_rate", "mean_return", "median_return", "cumulative_return"], pct_keys=["win_rate"]))

    ticker_rows = [r for r in all_rows if r.get("analysis_group") == "ticker"]
    top_tickers = sorted(ticker_rows, key=lambda x: x.get("cumulative_return", 0), reverse=True)[:15]
    lines.append("## 5. Ticker konsantrasyonu")
    lines.append("")
    lines.extend(_table(top_tickers, ["segment", "total_trades", "win_rate", "mean_return", "cumulative_return"], pct_keys=["win_rate"]))
    lines.append("**Konsantrasyon oranları:**")
    lines.append(f"- Top 1 ticker katkısı: {concentration.get('top_1_ticker_contribution', 0):.2%}")
    lines.append(f"- Top 3 ticker katkısı: {concentration.get('top_3_ticker_contribution', 0):.2%}")
    lines.append(f"- Top 5 ticker katkısı: {concentration.get('top_5_ticker_contribution', 0):.2%}")
    lines.append("")

    universe_rows = [r for r in all_rows if r.get("analysis_group") == "universe"]
    if universe_rows:
        lines.append("## 6. Evren / sektör (metadata)")
        lines.append("")
        lines.extend(_table(universe_rows, ["segment"]))
    else:
        lines.append("## 6. Evren / sektör ayrıştırması")
        lines.append("")
        lines.append("*Trade log veya metadata'da evren/sektör bilgisi yok; atlandı.*")
        lines.append("")

    wl_rows = [r for r in all_rows if r.get("analysis_group") == "winner_loser"]
    lines.append("## 7. Kazanan vs kaybeden profili")
    lines.append("")
    lines.extend(_table(wl_rows, ["segment", "total_trades", "mean_return", "median_return", "average_holding_days"], pct_keys=[]))

    lines.append("## 8. Verdict")
    lines.append("")
    verdict_parts = []

    if concentration.get("top_5_ticker_contribution", 0) > 0.6:
        verdict_parts.append("**Ticker konsantrasyonu:** Edge, az sayıda ticker'a yoğunlaşmış görünüyor (top 5 katkısı > %60).")

    if exit_rows:
        total_cum = sum(r.get("cumulative_return", 0) for r in exit_rows)
        if total_cum != 0:
            max_exit = max(exit_rows, key=lambda x: x.get("cumulative_return", 0))
            contrib = abs(max_exit.get("cumulative_return", 0)) / abs(total_cum) if total_cum else 0
            if contrib > 0.7:
                verdict_parts.append(f"**Çıkış bağımlılığı:** Strateji getirisi büyük ölçüde tek bir çıkış davranışına bağlı (segment: {max_exit.get('segment', '?')}).")

    if hold_rows:
        cum_by_hold = [(r.get("segment"), r.get("cumulative_return", 0)) for r in hold_rows]
        best_bucket = max(cum_by_hold, key=lambda x: x[1])
        if best_bucket[1] > 0:
            verdict_parts.append(f"**Tutma süresi:** Getiri özellikle '{best_bucket[0]}' gün kovasında toplanıyor; edge daha çok trend yakalama (uzun tutma) veya kısa tutmadan geliyor olabilir.")

    if year_rows:
        cum_by_year = [(r.get("segment"), r.get("cumulative_return", 0)) for r in year_rows]
        total_yr = sum(c for _, c in cum_by_year)
        if total_yr != 0:
            top_years = sorted(cum_by_year, key=lambda x: x[1], reverse=True)[:2]
            top_contrib = sum(c for _, c in top_years) / total_yr if total_yr else 0
            if top_contrib > 0.7:
                verdict_parts.append("**Rejim bağımlılığı:** Getirinin büyük kısmı bir veya iki yıla ait; strateji rejime hassas olabilir.")

    if not verdict_parts:
        verdict_parts.append("Edge, çıkış tipi, tutma süresi ve yıl bazında görece yayılmış görünüyor; tek bir faktöre aşırı bağımlılık tespit edilmedi. Yine de ticker konsantrasyonu ve rejim duyarlılığı izlenmeye devam edilmeli.")

    lines.append("\n".join(verdict_parts))
    lines.append("")

    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Edge decomposition raporu yazıldı: %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Edge decomposition: strateji performansını çıkış nedeni, tutma süresi, yıl, ticker ve kazanan/kaybeden profiline göre ayrıştırır.",
    )
    parser.add_argument("--experiment", type=str, default=None, help="Deney klasörü (örn. outputs/experiments/my_experiment)")
    parser.add_argument("--input", type=str, default=None, help="Doğrudan trade_log.csv yolu")
    parser.add_argument("--output-csv", type=str, default="outputs/edge_decomposition_analysis.csv", help="Çıktı CSV")
    parser.add_argument("--output-report", type=str, default="outputs/reports/edge_decomposition_report.md", help="Çıktı rapor")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.input:
        trade_log_path = Path(args.input)
        experiment_path = None
    elif args.experiment:
        experiment_path = Path(args.experiment)
        trade_log_path = None
    else:
        raise SystemExit("--experiment veya --input belirtin.")

    run_analysis(
        experiment_path=experiment_path,
        trade_log_path=trade_log_path,
        output_csv=args.output_csv,
        output_report=args.output_report,
    )


if __name__ == "__main__":
    main()
