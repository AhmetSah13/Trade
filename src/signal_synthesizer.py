"""
Sinyal Sentezleyici

Amaç:
- Teknik skor (daily_signals.csv içinden) ile EDGAR fundamental skor
  (fundamental_scores_YYYYMMDD.json) birleştirmek.
- Final skoru:
    final = 0.7 * technical + 0.3 * fundamental

Çıktı:
  outputs/daily_run/synthesized_scores_YYYYMMDD.json
  {
    "TICKER": {
      "technical_score": float,
      "fundamental_score": float,
      "final_score": float,
      "notes": str
    }
  }
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from config.paths import DAILY_RUN_OUTPUT, OUTPUTS_ROOT

logger = logging.getLogger(__name__)


def _clip01(x: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    if v != v:  # NaN
        return 0.0
    return max(0.0, min(1.0, v))


@dataclass(frozen=True)
class SynthWeights:
    technical_weight: float = 0.7
    fundamental_weight: float = 0.3


def _extract_technical_score_from_row(row: pd.Series) -> float:
    """
    Öncelik:
    - quality_score varsa onu kullan
    - yoksa ranking_score kullan
    """
    if "quality_score" in row.index and pd.notna(row.get("quality_score")):
        return _clip01(row.get("quality_score"))
    if "ranking_score" in row.index and pd.notna(row.get("ranking_score")):
        return _clip01(row.get("ranking_score"))
    return 0.0


def load_technical_scores(
    signals_csv_path: Path,
    signal_date: date,
) -> Dict[str, float]:
    """
    daily_signals.csv'den signal_date satırlarını alıp ticker->technical_score mapping üretir.
    """
    df = pd.read_csv(signals_csv_path)
    if df.empty:
        return {}

    # Column isimleri string olabilir; güvenli filtre:
    if "signal_date" in df.columns:
        df = df[df["signal_date"].astype(str) == signal_date.isoformat()]

    if df.empty:
        return {}

    out: Dict[str, float] = {}
    for _, row in df.iterrows():
        ticker = str(row.get("ticker") or "").upper().strip()
        if not ticker:
            continue
        out[ticker] = _extract_technical_score_from_row(row)
    return out


def load_fundamental_scores(fundamental_scores_path: Path) -> Dict[str, float]:
    """
    fundamental_scores_YYYYMMDD.json -> ticker->final_score mapping.
    """
    if not fundamental_scores_path.exists():
        return {}
    payload = json.loads(fundamental_scores_path.read_text(encoding="utf-8"))
    out: Dict[str, float] = {}
    for ticker, item in payload.items():
        if not isinstance(item, dict):
            continue
        final_score = item.get("final_score", 0.0)
        out[str(ticker).upper().strip()] = _clip01(final_score)
    return out


def synthesize_scores(
    *,
    technical_scores: Dict[str, float],
    fundamental_scores: Dict[str, float],
    weights: SynthWeights = SynthWeights(),
) -> Dict[str, Dict[str, Any]]:
    tickers = sorted({*technical_scores.keys(), *fundamental_scores.keys()})
    results: Dict[str, Dict[str, Any]] = {}

    for t in tickers:
        tech = _clip01(technical_scores.get(t, 0.0))
        fund = _clip01(fundamental_scores.get(t, 0.0))
        final = _clip01(weights.technical_weight * tech + weights.fundamental_weight * fund)

        notes_parts = []
        notes_parts.append(f"tech={tech:.4f}")
        notes_parts.append(f"fund={fund:.4f}")
        if t in technical_scores and t in fundamental_scores:
            notes_parts.append("both_present")
        elif t in technical_scores:
            notes_parts.append("fund_missing")
        else:
            notes_parts.append("tech_missing")

        results[t] = {
            "technical_score": tech,
            "fundamental_score": fund,
            "final_score": final,
            "notes": ";".join(notes_parts),
        }
    return results


def write_scores(out_path: Path, data: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Teknik + EDGAR fundamental skorlarini birlestir.")
    parser.add_argument("--date", type=str, default=None, help="Signal as-of tarih: YYYY-MM-DD (varsayılan: today).")
    parser.add_argument(
        "--signals-csv",
        type=str,
        default=str(OUTPUTS_ROOT / "daily_signals.csv"),
        help="Teknik sinyaller CSV yolu (default: outputs/daily_signals.csv).",
    )
    args = parser.parse_args()

    signal_date = date.today() if args.date is None else datetime.strptime(args.date, "%Y-%m-%d").date()

    signals_csv_path = Path(args.signals_csv)
    technical_scores = load_technical_scores(signals_csv_path, signal_date)

    fundamental_scores_path = DAILY_RUN_OUTPUT / f"fundamental_scores_{signal_date.strftime('%Y%m%d')}.json"
    fundamental_scores = load_fundamental_scores(fundamental_scores_path)

    data = synthesize_scores(
        technical_scores=technical_scores,
        fundamental_scores=fundamental_scores,
        weights=SynthWeights(),
    )

    out_path = DAILY_RUN_OUTPUT / f"synthesized_scores_{signal_date.strftime('%Y%m%d')}.json"
    write_scores(out_path, data)
    print(f"OK: synthesized skor yazildi: {out_path} (ticker={len(data)})")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    main()


class SignalSynthesizer:
    """
    Orchestrator entegrasyonu için ince sarmalayıcı.

    Kullanım:
      synthesizer = SignalSynthesizer()
      data = synthesizer.synthesize(date=run_date)
    """

    def __init__(self) -> None:
        # Şimdilik ağırlıklar sabit (0.7 / 0.3).
        self.weights = SynthWeights()

    def synthesize(self, date: date) -> Dict[str, Dict[str, Any]]:
        signals_csv_path = OUTPUTS_ROOT / "daily_signals.csv"
        technical_scores = load_technical_scores(signals_csv_path, signal_date=date)

        fundamental_scores_path = DAILY_RUN_OUTPUT / f"fundamental_scores_{date.strftime('%Y%m%d')}.json"
        fundamental_scores = load_fundamental_scores(fundamental_scores_path)

        data = synthesize_scores(
            technical_scores=technical_scores,
            fundamental_scores=fundamental_scores,
            weights=self.weights,
        )

        out_path = DAILY_RUN_OUTPUT / f"synthesized_scores_{date.strftime('%Y%m%d')}.json"
        write_scores(out_path, data)
        return data

