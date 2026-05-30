from __future__ import annotations

from pathlib import Path

import pandas as pd


LABEL_COLUMNS = [
    "event_id",
    "ticker",
    "event_date",
    "event_type",
    "kap_label",
    "label_confidence",
    "needs_human_review",
    "label_reason",
    "label_method",
    "source_hash",
]

POSITIVE_TERMS = (
    "kar payi",
    "temettu",
    "yeni is",
    "ihale kazan",
    "sozlesme",
    "geri alim",
    "yatirim tesvik",
)
NEGATIVE_TERMS = (
    "zarar",
    "dava",
    "ceza",
    "borc yapilandirma",
    "faaliyet durdur",
    "iptal",
    "iflas",
)


def label_kap_events(events: pd.DataFrame, cache_path: Path) -> pd.DataFrame:
    cache = _load_cache(cache_path)
    rows: list[dict[str, object]] = []
    for _, event in events.iterrows():
        event_id = str(event.get("event_id", ""))
        cached = cache.get(event_id)
        if cached is not None:
            rows.append(cached)
            continue
        rows.append(_label_event(event))
    labels = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(cache_path, index=False)
    return labels


def _label_event(event: pd.Series) -> dict[str, object]:
    text = f"{event.get('event_type', '')} {event.get('title', '')} {event.get('summary', '')}".lower()
    ascii_text = _ascii_fold(text)
    positive_hit = next((term for term in POSITIVE_TERMS if term in ascii_text), "")
    negative_hit = next((term for term in NEGATIVE_TERMS if term in ascii_text), "")
    if positive_hit and not negative_hit:
        label = "POTENTIALLY_POSITIVE"
        confidence = 0.55
        reason = f"Disclosure text contains event language associated with {positive_hit}."
        review = True
    elif negative_hit and not positive_hit:
        label = "POTENTIALLY_NEGATIVE"
        confidence = 0.55
        reason = f"Disclosure text contains risk language associated with {negative_hit}."
        review = True
    elif positive_hit and negative_hit:
        label = "MIXED_OR_COMPLEX"
        confidence = 0.45
        reason = "Disclosure text contains both positive and risk-oriented language."
        review = True
    else:
        label = "NEEDS_REVIEW"
        confidence = 0.25
        reason = "No high-confidence offline label rule matched."
        review = True
    return {
        "event_id": str(event.get("event_id", "")),
        "ticker": str(event.get("ticker", "")),
        "event_date": str(event.get("event_date", "")),
        "event_type": str(event.get("event_type", "")),
        "kap_label": label,
        "label_confidence": confidence,
        "needs_human_review": review or bool(event.get("needs_human_review", False)),
        "label_reason": reason,
        "label_method": "cached_offline_llm_assist_stub",
        "source_hash": str(event.get("source_hash", "")),
    }


def _load_cache(path: Path) -> dict[str, dict[str, object]]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    if "event_id" not in frame.columns:
        return {}
    return {
        str(row["event_id"]): {column: row.get(column, "") for column in LABEL_COLUMNS}
        for _, row in frame.iterrows()
    }


def _ascii_fold(value: str) -> str:
    return (
        value.replace("ı", "i")
        .replace("İ", "i")
        .replace("ğ", "g")
        .replace("Ğ", "g")
        .replace("ü", "u")
        .replace("Ü", "u")
        .replace("ş", "s")
        .replace("Ş", "s")
        .replace("ö", "o")
        .replace("Ö", "o")
        .replace("ç", "c")
        .replace("Ç", "c")
    )
