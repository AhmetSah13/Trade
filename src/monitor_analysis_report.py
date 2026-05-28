"""
Monitor history analiz raporu.

outputs/reports/monitor/current_thesis_monitor_history.csv dosyasını okuyup tez davranışına dair
özet istatistikler ve yorum üretir. Salt okuma; history dosyasını veya monitörü değiştirmez.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .utils import setup_logging


logger = logging.getLogger(__name__)

HISTORY_PATH = Path("outputs/reports/monitor/current_thesis_monitor_history.csv")
REPORT_PATH = Path("outputs/reports/monitor/monitor_analysis_report.md")

# Son N benzersiz run'a göre "recent" özeti
RECENT_RUNS_COUNT = 5


def _safe_read_history(path: Path) -> Optional[pd.DataFrame]:
    """History CSV'yi okur; yoksa veya boşsa None döner, hata durumunda loglayıp None."""
    if not path.exists():
        logger.warning("Monitor history dosyası bulunamadı: %s", path)
        return None
    try:
        df = pd.read_csv(path)
        if df.empty:
            logger.warning("Monitor history dosyası boş: %s", path)
            return None
        return df
    except Exception as exc:  # pylint: disable=broad-except
        logger.exception("History CSV okunurken hata: %s | %s", path, exc)
        return None


def _bool_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Kolonu boolean seriye çevirir; yoksa False dolu seri döner."""
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    s = df[col]
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def _section_basic_summary(df: pd.DataFrame) -> str:
    """Temel history özeti."""
    lines = []
    lines.append(f"- Toplam satır: {len(df)}")
    if "monitor_run_timestamp" in df.columns:
        unique_runs = df["monitor_run_timestamp"].dropna().nunique()
        lines.append(f"- Benzersiz monitor run: {unique_runs}")
        ts_min = df["monitor_run_timestamp"].min()
        ts_max = df["monitor_run_timestamp"].max()
        if pd.notna(ts_min) and pd.notna(ts_max):
            lines.append(f"- Zaman aralığı: {ts_min} — {ts_max}")
    if "period" in df.columns:
        periods = df["period"].dropna().unique().tolist()
        lines.append(f"- Gözlemlenen periodlar: {sorted(periods)}")
    if "ticker" in df.columns:
        tickers = df["ticker"].dropna().unique().tolist()
        lines.append(f"- Benzersiz ticker: {len(tickers)}")
    if "thesis_name" in df.columns:
        names = df["thesis_name"].dropna().unique().tolist()
        lines.append(f"- Tez ad(lar)ı: {names}")
    return "\n".join(lines) + "\n"


def _section_exact_matches(df: pd.DataFrame) -> str:
    """Exact thesis match istatistikleri."""
    lines = []
    if "thesis_match" not in df.columns or "data_status" not in df.columns:
        return "Gerekli sütunlar (thesis_match, data_status) yok.\n"
    try:
        ok_mask = df["data_status"].astype(str).str.strip().str.lower() == "ok"
    except Exception:
        ok_mask = pd.Series(False, index=df.index)
    match_series = _bool_series(df, "thesis_match")
    exact_mask = match_series & ok_mask
    total_exact = int(exact_mask.sum())
    lines.append(f"- Tarihsel toplam exact match: {total_exact}")
    if total_exact == 0:
        lines.append("- Hiç exact thesis match kaydı yok.")
    else:
        if "period" in df.columns:
            by_period = df.loc[exact_mask].groupby("period", dropna=False).size()
            lines.append("- Period bazında exact match:")
            for p, c in by_period.items():
                lines.append(f"  - {p}: {c}")
        if "ticker" in df.columns:
            by_ticker = df.loc[exact_mask].groupby("ticker", dropna=False).size().sort_values(ascending=False)
            lines.append("- Ticker bazında exact match (tümü):")
            lines.append(by_ticker.head(15).to_string())
    return "\n".join(lines) + "\n"


def _section_near_misses(df: pd.DataFrame) -> str:
    """Near miss istatistikleri."""
    lines = []
    if "near_miss_flag" not in df.columns:
        return "near_miss_flag sütunu yok.\n"
    nm_series = _bool_series(df, "near_miss_flag")
    total_nm = int(nm_series.sum())
    lines.append(f"- Toplam near miss: {total_nm}")
    if total_nm > 0 and "period" in df.columns:
        by_period = df.loc[nm_series].groupby("period", dropna=False).size()
        lines.append("- Period bazında near miss:")
        for p, c in by_period.items():
            lines.append(f"  - {p}: {c}")
    if "near_miss_reason" in df.columns and total_nm > 0:
        reasons = df.loc[nm_series, "near_miss_reason"].fillna("(boş)").astype(str)
        dist = reasons.value_counts()
        lines.append("- Near miss sebep dağılımı:")
        for r, c in dist.items():
            lines.append(f"  - {r}: {c}")
    if total_nm > 0 and "ticker" in df.columns:
        by_ticker = df.loc[nm_series].groupby("ticker", dropna=False).size().sort_values(ascending=False)
        lines.append("- En çok near miss alan ticker'lar (ilk 10):")
        lines.append(by_ticker.head(10).to_string())
    return "\n".join(lines) + "\n"


def _section_ticker_behavior(df: pd.DataFrame) -> str:
    """Ticker bazında özet (görünüm sayısı, exact, near miss, ortalama skor)."""
    lines = []
    if "ticker" not in df.columns:
        return "ticker sütunu yok.\n"
    match_col = "thesis_match" in df.columns
    nm_col = "near_miss_flag" in df.columns
    score_col = "score" in df.columns
    try:
        g = df.groupby("ticker", dropna=False)
        if match_col:
            exact = g.apply(lambda x: _bool_series(x, "thesis_match").sum()).astype(int)
        else:
            exact = None
        if nm_col:
            nm = g.apply(lambda x: _bool_series(x, "near_miss_flag").sum()).astype(int)
        else:
            nm = None
        cnt = g.size()
        avg_score = g["score"].mean() if score_col else None
        out = pd.DataFrame({"appearances": cnt})
        if exact is not None:
            out["exact_matches"] = exact
        if nm is not None:
            out["near_misses"] = nm
        if avg_score is not None:
            out["avg_score"] = avg_score.round(2)
        out = out.sort_values(by="appearances", ascending=False)
        lines.append(out.head(15).to_string())
    except Exception as exc:  # pylint: disable=broad-except
        lines.append(f"Ticker özeti hesaplanamadı: {exc}")
    return "\n".join(lines) + "\n"


def _section_score_behavior(df: pd.DataFrame) -> str:
    """Skor davranışı: period bazında ortalama, en yüksek skorlu ticker'lar."""
    lines = []
    if "score" not in df.columns:
        return "score sütunu yok.\n"
    try:
        score_series = pd.to_numeric(df["score"], errors="coerce").fillna(0)
    except Exception:
        score_series = df["score"]
    if "period" in df.columns:
        by_period = df.assign(_score=score_series).groupby("period", dropna=False)["_score"].agg(["mean", "count"]).round(2)
        by_period.columns = ["avg_score", "count"]
        lines.append("- Period bazında ortalama skor:")
        lines.append(by_period.to_string())
    if "ticker" in df.columns:
        ticker_avg = df.assign(_score=score_series).groupby("ticker", dropna=False)["_score"].mean().sort_values(ascending=False)
        lines.append("- En yüksek ortalama skorlu ticker'lar (ilk 10):")
        lines.append(ticker_avg.head(10).to_string())
    return "\n".join(lines) + "\n"


def _section_recent_behavior(df: pd.DataFrame) -> str:
    """Son birkaç run'a göre exact match ve near miss özeti."""
    lines = []
    if "monitor_run_timestamp" not in df.columns:
        return "monitor_run_timestamp sütunu yok.\n"
    unique_ts = df["monitor_run_timestamp"].dropna().unique()
    if len(unique_ts) == 0:
        return "Hiç run zamanı yok.\n"
    recent_ts = sorted(unique_ts)[-RECENT_RUNS_COUNT:]
    recent_df = df[df["monitor_run_timestamp"].isin(recent_ts)]
    lines.append(f"- Son {len(recent_ts)} benzersiz run için özet:")
    if "thesis_match" in recent_df.columns:
        match_series = _bool_series(recent_df, "thesis_match")
        total_recent_exact = int(match_series.sum())
        lines.append(f"  - Toplam exact match: {total_recent_exact}")
    nm_series = pd.Series(False, index=recent_df.index)
    if "near_miss_flag" in recent_df.columns:
        nm_series = _bool_series(recent_df, "near_miss_flag")
        lines.append(f"  - Toplam near miss: {int(nm_series.sum())}")
    if "near_miss_reason" in recent_df.columns and nm_series.sum() > 0:
        reasons = recent_df.loc[nm_series, "near_miss_reason"].fillna("(boş)").value_counts()
        lines.append("  - Son run'larda near miss sebepleri:")
        for r, c in reasons.items():
            lines.append(f"    - {r}: {c}")
    return "\n".join(lines) + "\n"


def _section_interpretation(df: pd.DataFrame) -> str:
    """Kısa, ihtiyatlı araştırma yorumu."""
    lines = []
    if "thesis_match" not in df.columns:
        return "Yorum için yeterli veri yok.\n"
    match_series = _bool_series(df, "thesis_match")
    total_exact = int(match_series.sum())
    total_rows = len(df)
    nm_series = _bool_series(df, "near_miss_flag") if "near_miss_flag" in df.columns else pd.Series(0, index=df.index)
    total_nm = int(nm_series.sum())
    if total_exact == 0:
        lines.append("- Tarihsel logda şu ana kadar hiç exact thesis match görülmemiş. Bu, tezin geçersiz olduğu anlamına gelmez; yalnızca seçilen evren ve periodlarda 'breakout + volume_spike' aynı anda nadiren oluşmuş.")
    else:
        lines.append(f"- Toplam {total_exact} exact match kaydedilmiş. Tez zaman zaman tetikleniyor.")
    if total_nm > 0:
        lines.append(f"- Near miss sayısı ({total_nm}) exact match'ten fazla; birçok ticker tez koşuluna yaklaşıp tetikleyemiyor.")
    if "near_miss_reason" in df.columns and total_nm > 0:
        reasons = df.loc[nm_series, "near_miss_reason"].value_counts()
        top_reason = reasons.index[0] if len(reasons) else ""
        if top_reason:
            lines.append(f"- En sık near miss sebebi: {top_reason}. Buna göre (ör. sadece trend güçlü, kırılma/hacim eksik) yorum yapılabilir.")
    if "period" in df.columns and "score" in df.columns:
        try:
            score_num = pd.to_numeric(df["score"], errors="coerce")
            by_period = df.assign(_s=score_num).groupby("period")["_s"].mean()
            if len(by_period) >= 2:
                best_p = by_period.idxmax()
                lines.append(f"- Ortalama skor açısından en yüksek period: {best_p}. Farklı periodlar farklı pencere uzunlukları kullandığı için doğrudan kıyas dikkatle yapılmalı.")
        except Exception:
            pass
    lines.append("- Bu özet yalnızca mevcut history verisine dayalı betimleyici bir rapordur; gelecek performans iddiası taşımaz.")
    return "\n".join(lines) + "\n"


def generate_report(history_path: Optional[Path] = None, report_path: Optional[Path] = None) -> None:
    """
    Monitor history CSV'yi okuyup terminal özeti yazdırır ve markdown raporu kaydeder.
    Dosya yoksa veya boşsa uygun mesaj verir, çökmez.
    """
    history_path = history_path or HISTORY_PATH
    report_path = report_path or REPORT_PATH
    df = _safe_read_history(history_path)
    if df is None:
        msg = (
            f"Monitor analiz raporu üretilemedi: {history_path} bulunamadı veya boş. "
            "Önce 'python -m src.current_thesis_monitor' (veya --period 3mo/6mo/1y) ile history doldurulmalı."
        )
        print(msg)
        logger.warning("%s", msg)
        return
    sections = []
    sections.append("# Monitor History Analiz Raporu\n")
    sections.append("## 1. Temel history özeti\n")
    sections.append(_section_basic_summary(df))
    sections.append("## 2. Exact thesis match istatistikleri\n")
    sections.append(_section_exact_matches(df))
    sections.append("## 3. Near miss istatistikleri\n")
    sections.append(_section_near_misses(df))
    sections.append("## 4. Ticker davranış özeti\n")
    sections.append(_section_ticker_behavior(df))
    sections.append("## 5. Skor davranışı\n")
    sections.append(_section_score_behavior(df))
    sections.append("## 6. Son run davranışı\n")
    sections.append(_section_recent_behavior(df))
    sections.append("## 7. Araştırma yorumu\n")
    sections.append(_section_interpretation(df))
    report_content = "\n".join(sections)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_content, encoding="utf-8")
    logger.info("Monitor analiz raporu kaydedildi: %s", report_path)
    print(report_content)


def main() -> None:
    setup_logging()
    generate_report()


if __name__ == "__main__":
    main()
