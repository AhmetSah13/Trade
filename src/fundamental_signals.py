"""
Fundamental Signals (MVP)

Hedef:
- Her ticker için SEC EDGAR submissions JSON'undan en son Form 4 ve 8-K olayını bul.
- Recency'e göre score üret.
- Çıktı:
  outputs/daily_run/fundamental_scores_YYYYMMDD.json

Çıktı şeması:
{
  "AAPL": {
    "form4_score": float,
    "eightk_score": float,
    "final_score": float,
    "notes": str
  },
  ...
}
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml

from config.paths import DAILY_RUN_OUTPUT, BASELINE_CONFIG, DATA_ROOT
from .edgar_client import EdgarClient, EdgarClientConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EdgarFundamentalConfig:
    lookback_days: int
    form4_weight: float
    eightk_weight: float
    tickers: list[str]
    cache_dir: Path


def _load_edgar_cfg_from_baseline() -> EdgarFundamentalConfig:
    with open(BASELINE_CONFIG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    edgar = (cfg.get("edgar") or {}) or {}
    raw_cache_dir = str(edgar.get("cache_dir") or "data/edgar_cache")
    # baseline değeri genelde "data/edgar_cache" (proje-relatif).
    # Bunu kesin yol'a çevirelim.
    cache_dir_path = Path(raw_cache_dir)
    if str(cache_dir_path).startswith("data/"):
        # data/<...> -> DATA_ROOT/<...>
        cache_dir = DATA_ROOT / Path(str(cache_dir_path).split("data/")[1])
    else:
        cache_dir = cache_dir_path
    return EdgarFundamentalConfig(
        lookback_days=int(edgar.get("lookback_days", 30)),
        form4_weight=float(edgar.get("form4_weight", 0.6)),
        eightk_weight=float(edgar.get("eightk_weight", 0.4)),
        tickers=list(edgar.get("tickers") or []),
        cache_dir=cache_dir,
    )


def _parse_sec_date(s: Any) -> Optional[date]:
    if s is None:
        return None
    try:
        # SEC date alanı genelde "YYYY-MM-DD"
        return datetime.strptime(str(s), "%Y-%m-%d").date()
    except Exception:
        return None


def _match_form(form: str, kind: str) -> bool:
    """
    kind:
      - "form4"  => "4" veya "4/A"
      - "eightk" => "8-K" veya "8-K/A"
    """
    f = (form or "").strip().upper()
    if kind == "form4":
        return f.startswith("4")
    if kind == "eightk":
        return f.startswith("8-K") or f.startswith("8K")
    return False


def _score_by_recency(as_of: date, event_date: date, lookback_days: int) -> tuple[float, str]:
    days_since = (as_of - event_date).days
    if days_since < 0:
        return 0.0, "event_date_greater_than_as_of"
    if lookback_days <= 0:
        return 0.0, "invalid_lookback_days"
    # score = max(0, 1 - days_since/lookback_days)
    score = 1.0 - (days_since / float(lookback_days))
    score = max(0.0, float(score))
    note = f"last_event_date={event_date.isoformat()} days_since={days_since}"
    return score, note


def _extract_last_event(submissions: dict[str, Any], as_of: date, kind: str) -> tuple[Optional[date], str]:
    filings = (submissions or {}).get("filings") or {}
    recent = filings.get("recent") or {}
    forms = recent.get("form") or []
    filing_dates = recent.get("filingDate") or []

    if not forms or not filing_dates:
        return None, "no_recent_filings"

    # Son olay => son tarihli olan (as_of <= filtre)
    last_dt: Optional[date] = None
    last_note = "not_found"

    for form, d in zip(forms, filing_dates):
        if not _match_form(str(form), kind):
            continue
        dt = _parse_sec_date(d)
        if dt is None:
            continue
        if dt <= as_of:
            if last_dt is None or dt > last_dt:
                last_dt = dt
                last_note = f"found {kind} at {dt.isoformat()}"

    return last_dt, last_note


def build_fundamental_scores(
    *,
    edgar_client: EdgarClient,
    tickers: list[str],
    as_of_date: date,
    lookback_days: int,
    form4_weight: float,
    eightk_weight: float,
) -> dict[str, dict[str, Any]]:
    """
    EDGAR submissions çekip form4/eightk recency score'larını üretir.
    """
    results: dict[str, dict[str, Any]] = {}

    for ticker in tickers:
        ticker = str(ticker).upper().strip()
        notes: list[str] = []

        try:
            submissions = edgar_client.fetch_submissions(ticker)
        except Exception as exc:  # noqa: BLE001
            logger.warning("EDGAR fetch başarısız: %s — %s", ticker, exc)
            results[ticker] = {
                "form4_score": 0.0,
                "eightk_score": 0.0,
                "final_score": 0.0,
                "notes": f"fetch_error={exc}",
            }
            continue

        form4_dt, form4_note = _extract_last_event(
            submissions=submissions, as_of=as_of_date, kind="form4"
        )
        eightk_dt, eightk_note = _extract_last_event(
            submissions=submissions, as_of=as_of_date, kind="eightk"
        )

        if form4_dt is None:
            form4_score = 0.0
            notes.append(f"form4_not_found ({form4_note})")
        else:
            form4_score, s_note = _score_by_recency(as_of_date, form4_dt, lookback_days)
            notes.append(f"form4 ({s_note})")

        if eightk_dt is None:
            eightk_score = 0.0
            notes.append(f"eightk_not_found ({eightk_note})")
        else:
            eightk_score, s_note = _score_by_recency(as_of_date, eightk_dt, lookback_days)
            notes.append(f"eightk ({s_note})")

        final_score = float(form4_weight) * float(form4_score) + float(eightk_weight) * float(eightk_score)

        results[ticker] = {
            "form4_score": float(form4_score),
            "eightk_score": float(eightk_score),
            "final_score": float(final_score),
            "notes": "; ".join(notes) if notes else "no_notes",
        }

    return results


def _write_scores(out_path: Path, data: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EDGAR temel sinyaller (Form4 + 8-K) MVP.")
    parser.add_argument("--date", type=str, default=None, help="As-of tarih YYYY-MM-DD. Varsayılan: bugün (UTC).")
    parser.add_argument("--tickers", type=str, default=None, help="Virgülle ayrilmis ticker listesi. Varsayilan: baseline.")
    parser.add_argument("--no-cache", action="store_true", help="Cache'i kullanma.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    cfg = _load_edgar_cfg_from_baseline()

    as_of = datetime.now(timezone.utc).date() if args.date is None else datetime.strptime(args.date, "%Y-%m-%d").date()

    tickers = cfg.tickers
    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]

    cache_dir = cfg.cache_dir
    client_cfg = EdgarClientConfig(
        cache_dir=cache_dir,
        use_cache=(not args.no_cache),
        rate_limit_seconds=0.5,
    )
    edgar_client = EdgarClient(config=client_cfg)

    results = build_fundamental_scores(
        edgar_client=edgar_client,
        tickers=tickers,
        as_of_date=as_of,
        lookback_days=cfg.lookback_days,
        form4_weight=cfg.form4_weight,
        eightk_weight=cfg.eightk_weight,
    )

    out_path = DAILY_RUN_OUTPUT / f"fundamental_scores_{as_of.strftime('%Y%m%d')}.json"
    _write_scores(out_path, results)
    logger.info("Fundamental scores yazildi: %s", out_path)


class FundamentalSignalScorer:
    """
    Orchestrator entegrasyonu için ince sarmalayıcı.

    Kullanım:
      scorer = FundamentalSignalScorer()
      scores = scorer.score_all(as_of_date=run_date)
    """

    def __init__(self) -> None:
        self._cfg = _load_edgar_cfg_from_baseline()

    def score_all(self, as_of_date: date) -> dict[str, dict[str, Any]]:
        client_cfg = EdgarClientConfig(
            cache_dir=self._cfg.cache_dir,
            use_cache=True,
            rate_limit_seconds=0.5,
        )
        edgar_client = EdgarClient(config=client_cfg)

        tickers = list(self._cfg.tickers)
        results = build_fundamental_scores(
            edgar_client=edgar_client,
            tickers=tickers,
            as_of_date=as_of_date,
            lookback_days=self._cfg.lookback_days,
            form4_weight=self._cfg.form4_weight,
            eightk_weight=self._cfg.eightk_weight,
        )

        out_path = DAILY_RUN_OUTPUT / f"fundamental_scores_{as_of_date.strftime('%Y%m%d')}.json"
        _write_scores(out_path, results)
        return results


if __name__ == "__main__":
    main()

