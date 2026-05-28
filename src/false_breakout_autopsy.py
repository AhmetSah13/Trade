from __future__ import annotations

"""
False breakout autopsy aracı.

Amaç:
- Mevcut replay çıktılarındaki trade_history.csv dosyalarını okuyup
  kazanan / kaybeden / stop_loss trade'leri gruplamak,
- Basit ama açıklayıcı özet istatistikler üretmek,
- False breakout'ları ayırmaya aday feature alanlarını ortaya çıkarmak.

Not:
- Strateji mantığını değiştirmez, tamamen read-only analiz yapar.
- V1'de sadece trade_history.csv içindeki alanlar kullanılır
  (ticker, entry/exit tarihleri, return_pct, exit_reason, holding_days).
"""

import argparse
import csv
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd


logger = logging.getLogger(__name__)


@dataclass
class AutopsyConfig:
    trade_files: List[str]
    output_dir: str = "outputs/false_breakout_autopsy"


def _load_trade_history(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(path)
    except Exception as e:  # noqa: BLE001
        logger.warning("trade_history okunamadı (%s): %s", str(path), str(e))
        return None

    required = {"ticker", "entry_date", "exit_date", "entry_price", "exit_price", "holding_days", "return_pct", "exit_reason"}
    missing = required - set(df.columns)
    if missing:
        logger.warning("trade_history sütunları eksik (%s): %s", str(path), ", ".join(sorted(missing)))
        return None

    # Temel temizlik
    df["return_pct"] = pd.to_numeric(df["return_pct"], errors="coerce")
    df["holding_days"] = pd.to_numeric(df["holding_days"], errors="coerce")
    df["exit_reason"] = df["exit_reason"].astype(str)
    df["source_file"] = str(path)
    return df


def _classify_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Kazanan / kaybeden / stop_loss gibi outcome etiketleri ekle."""
    d = df.copy()
    d["outcome_group"] = "unknown"
    d.loc[d["return_pct"] > 0, "outcome_group"] = "winner"
    d.loc[d["return_pct"] < 0, "outcome_group"] = "loser"
    d.loc[d["return_pct"] == 0, "outcome_group"] = "flat"

    d["is_stop_loss"] = d["exit_reason"].str.contains("stop", case=False, na=False)
    d["is_time_exit"] = d["exit_reason"].str.contains("time", case=False, na=False)
    d["is_n_day_low_exit"] = d["exit_reason"].str.contains("n_day_low", case=False, na=False)

    d["abs_return"] = d["return_pct"].abs()
    d["big_loss"] = d["return_pct"] <= -0.05
    d["big_win"] = d["return_pct"] >= 0.05
    return d


def _summarize_group(df: pd.DataFrame, group_name: str) -> Dict[str, Any]:
    if df.empty:
        return {
            "group": group_name,
            "n_trades": 0,
            "win_rate": None,
            "avg_return": None,
            "median_return": None,
            "share_stop_loss": None,
            "avg_holding_days": None,
            "median_holding_days": None,
            "big_loss_rate": None,
            "big_win_rate": None,
        }

    rets = df["return_pct"].astype(float)
    wins = rets[rets > 0]
    stop_mask = df["is_stop_loss"].astype(bool)

    n = len(rets)
    win_rate = float(len(wins) / n) if n > 0 else None
    share_stop = float(stop_mask.mean()) if n > 0 else None

    big_loss_rate = float(df["big_loss"].mean()) if n > 0 else None
    big_win_rate = float(df["big_win"].mean()) if n > 0 else None

    return {
        "group": group_name,
        "n_trades": int(n),
        "win_rate": win_rate,
        "avg_return": float(rets.mean()) if n > 0 else None,
        "median_return": float(rets.median()) if n > 0 else None,
        "share_stop_loss": share_stop,
        "avg_holding_days": float(df["holding_days"].mean()),
        "median_holding_days": float(df["holding_days"].median()),
        "big_loss_rate": big_loss_rate,
        "big_win_rate": big_win_rate,
    }


def run_autopsy(cfg: AutopsyConfig) -> Dict[str, Any]:
    all_trades: List[pd.DataFrame] = []
    for p in cfg.trade_files:
        path = Path(p)
        df = _load_trade_history(path)
        if df is None or df.empty:
            continue
        all_trades.append(df)

    if not all_trades:
        raise RuntimeError("Hiç trade_history okunamadı; trade_files listesini ve yolları kontrol edin.")

    trades = pd.concat(all_trades, ignore_index=True)
    trades = _classify_outcomes(trades)

    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Grup bazlı özetler
    groups = {
        "all": trades,
        "winners": trades[trades["outcome_group"] == "winner"],
        "losers": trades[trades["outcome_group"] == "loser"],
        "stop_loss": trades[trades["is_stop_loss"]],
        "non_stop_loss": trades[~trades["is_stop_loss"]],
    }

    summary_rows: List[Dict[str, Any]] = []
    for name, df in groups.items():
        summary_rows.append(_summarize_group(df, name))

    # CSV summary
    summary_csv = out_root / "false_breakout_group_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "group",
                "n_trades",
                "win_rate",
                "avg_return",
                "median_return",
                "share_stop_loss",
                "avg_holding_days",
                "median_holding_days",
                "big_loss_rate",
                "big_win_rate",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    # Exit reason dağılımı
    exit_counts = Counter(trades["exit_reason"].astype(str))
    outcome_exit_counts: Dict[str, Counter] = {}
    for name, df in groups.items():
        outcome_exit_counts[name] = Counter(df["exit_reason"].astype(str))

    # Basit markdown rapor
    md_path = out_root / "false_breakout_autopsy_report.md"
    lines: List[str] = []
    lines.append("# False Breakout Autopsy (V1)")
    lines.append("")
    lines.append("## 1. Data used")
    lines.append("")
    lines.append(f"- Toplam trade sayısı: **{len(trades)}**")
    lines.append(f"- Trade history kaynak dosyaları: ")
    for src in sorted(trades["source_file"].unique()):
        lines.append(f"  - `{src}`")
    lines.append("")

    lines.append("## 2. Outcome groups (özet)")
    lines.append("")
    lines.append("| group | n_trades | win_rate | avg_return | share_stop_loss | big_loss_rate | big_win_rate |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary_rows:
        def fmt(v: Any, pct: bool = False) -> str:
            if v is None:
                return ""
            if pct:
                return f"{float(v) * 100.0:.1f}%"
            return f"{float(v):.4f}"

        lines.append(
            "| "
            + " | ".join(
                [
                    row["group"],
                    str(row["n_trades"]),
                    fmt(row["win_rate"], pct=True),
                    fmt(row["avg_return"], pct=True),
                    fmt(row["share_stop_loss"], pct=True),
                    fmt(row["big_loss_rate"], pct=True),
                    fmt(row["big_win_rate"], pct=True),
                ]
            )
            + " |"
        )
    lines.append("")

    lines.append("## 3. Exit reason dağılımları")
    lines.append("")
    lines.append("### 3.1 Genel exit_reason frekansları")
    lines.append("")
    for reason, cnt in exit_counts.most_common():
        lines.append(f"- **{reason}**: {cnt}")
    lines.append("")

    lines.append("### 3.2 Outcome group bazında exit_reason dağılımı")
    lines.append("")
    for name, cnts in outcome_exit_counts.items():
        lines.append(f"#### Grup: {name}")
        lines.append("")
        total = sum(cnts.values()) or 1
        for reason, cnt in cnts.most_common():
            share = cnt / total
            lines.append(f"- **{reason}**: {cnt} ({share*100.0:.1f}%)")
        lines.append("")

    lines.append("## 4. Candidate discriminator features (V1 yorumu)")
    lines.append("")
    lines.append(
        "- V1 analiz yalnızca trade_history.csv içindeki alanlara dayalıdır "
        "(return_pct, holding_days, exit_reason). Entry anındaki breakout / volume / RS "
        "gibi sinyal özellikleri doğrudan bu dosyada bulunmadığı için burada ölçülmemiştir."
    )
    lines.append(
        "- Yine de stop_loss ve büyük kayıp oranlarının yüksek olduğu gruplar, "
        "aşağıdaki tipte feature'lar için güçlü aday göstergelerdir:"
    )
    lines.append("  - **recent_return tabanlı filtreler** (örn. min_recent_return) – zayıf momentumlu entry'ler")
    lines.append("  - **breakout mesafesi** (close, breakout seviyesine çok yakınsa veya aşırı uzaktaysa)")
    lines.append("  - **volume spike gücü** (zayıf hacim eşliğinde breakout yapan entry'ler)")
    lines.append("  - **close vs SMA20/SMA50** (özellikle SMA50 altında kalan, ama breakout sinyali üretenler)")
    lines.append("")

    lines.append("## 5. Önerilen sonraki deneyler (V1)")
    lines.append("")
    lines.append(
        "1. **Zayıf momentum entry'lerini dışlayan min_recent_return eşiği**:\n"
        "   - Short-breakout ve canonical baseline deneyleri, min_recent_return >= 0.01 "
        "bandının umut verici olduğunu gösterdi.\n"
        "   - Bir sonraki adımda, özellikle stop_loss ile kapanan trade'lerde recent_return "
        "dağılımını ölçüp, bu eşik etrafında daha rafine bir filtre veya skorlayıcı faktör "
        "tasarlamak mantıklı görünüyor."
    )
    lines.append("")
    lines.append(
        "2. **Breakout mesafesi / aşırı yakın entry'ler için kalite filtresi**:\n"
        "   - False breakout'ların önemli kısmı, breakout seviyesine çok yakın (veya çok uzakta) "
        "yapılan entry'lerden geliyorsa, 'min breakout_distance' veya 'buffer' benzeri bir "
        "filtreyi test etmek değerli olur."
    )
    lines.append("")
    lines.append(
        "3. **Zayıf hacimle gelen breakout'ları cezalandıran volume spike filtresi**:\n"
        "   - Mevcut volume_spike multiplier ayarları sinyal sayısını çok etkiliyor; "
        "kaybeden trade'lerde volume spike gücünü winners ile karşılaştırmak, "
        "hacim tabanlı bir kalite filtresini güçlendirmek için iyi bir sonraki adım."
    )
    lines.append("")

    lines.append("## 6. Caveats")
    lines.append("")
    lines.append(
        "- Bu rapor trade_history.csv üzerinde tek değişkenli özetler sunar; "
        "entry anındaki tüm sinyal feature'larını içermediği için 'kanıt' değil, "
        "sonraki araştırmalar için yön gösterici bir otopsi olarak görülmelidir."
    )
    lines.append(
        "- Özellikle breakout mesafesi, volume spike gücü, rs_score, trend_quality gibi "
        "alanlar için ek join/analiz adımları gerekir; V1 bunu bilinçli olarak "
        "minimal tutmaktadır."
    )

    md_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "n_trades": int(len(trades)),
        "summary_csv": str(summary_csv),
        "report_md": str(md_path),
    }


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.false_breakout_autopsy",
        description="Replay trade_history.csv dosyalarından false breakout otopsi analizi üretir.",
    )
    p.add_argument(
        "--trade-files",
        nargs="+",
        required=True,
        help="Analize dahil edilecek trade_history.csv dosya yolları.",
    )
    p.add_argument(
        "--output-dir",
        default="outputs/false_breakout_autopsy",
        help="Özet CSV ve markdown raporunun yazılacağı klasör.",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        help="Log seviyesi (INFO, DEBUG vb.).",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    cfg = AutopsyConfig(
        trade_files=[str(Path(p)) for p in args.trade_files],
        output_dir=str(Path(args.output_dir)),
    )
    result = run_autopsy(cfg)
    logger.info(
        "False breakout autopsy tamamlandı. n_trades=%d, csv=%s, md=%s",
        result["n_trades"],
        result["summary_csv"],
        result["report_md"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

