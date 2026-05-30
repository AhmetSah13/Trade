from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


KAP_EVENT_COLUMNS = [
    "event_id",
    "ticker",
    "company_name",
    "event_date",
    "event_time",
    "event_type",
    "title",
    "summary",
    "source_url",
    "source_hash",
    "raw_payload_path",
    "ingestion_method",
    "data_quality_status",
    "needs_human_review",
]

REQUIRED_INPUT_COLUMNS = ("ticker", "event_date", "title")

MANUAL_REAL_DATA_COLUMNS = (
    "notification_id",
    "ticker",
    "company_name",
    "published_at",
    "disclosure_type",
    "subject",
    "summary_text",
    "raw_text",
    "source_url",
    "source_hash",
    "collected_at",
    "ingestion_method",
)

MANUAL_COLUMN_ALIASES = {
    "notification_id": "event_id",
    "published_at": "event_date",
    "disclosure_type": "event_type",
    "subject": "title",
    "summary_text": "summary",
    "raw_text": "raw_payload",
}

SYNTHETIC_INGESTION_METHODS = frozenset(
    {"synthetic", "synthetic_fixture", "test_fixture", "fixture"}
)


@dataclass(frozen=True)
class KapEvent:
    event_id: str
    ticker: str
    company_name: str
    event_date: str
    event_time: str
    event_type: str
    title: str
    summary: str
    source_url: str
    source_hash: str
    raw_payload_path: str
    ingestion_method: str
    data_quality_status: str
    needs_human_review: bool


def map_manual_input_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    normalized = frame.copy()
    normalized.columns = [str(column).strip().lower() for column in normalized.columns]
    rename_map = {
        source: target
        for source, target in MANUAL_COLUMN_ALIASES.items()
        if source in normalized.columns and target not in normalized.columns
    }
    if rename_map:
        normalized = normalized.rename(columns=rename_map)
    return normalized


def validate_manual_real_data_schema(frame: pd.DataFrame) -> None:
    if frame.empty:
        return
    normalized = frame.copy()
    normalized.columns = [str(column).strip().lower() for column in normalized.columns]
    missing = [column for column in MANUAL_REAL_DATA_COLUMNS if column not in normalized.columns]
    if missing:
        raise ValueError(f"KAP manual real-data input missing required columns: {missing}")


def normalize_kap_events(
    frame: pd.DataFrame,
    ingestion_method: str = "manual_csv",
    require_explicit_provenance: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if frame.empty:
        return pd.DataFrame(columns=KAP_EVENT_COLUMNS)

    normalized = map_manual_input_columns(frame)
    missing_required = [column for column in REQUIRED_INPUT_COLUMNS if column not in normalized.columns]
    if missing_required:
        raise ValueError(f"KAP event input missing required columns: {missing_required}")

    for _, row in normalized.iterrows():
        ticker = _clean(row.get("ticker")).upper()
        event_date = _date_string(row.get("event_date"))
        title = _clean(row.get("title"))
        summary = _clean(row.get("summary"))
        source_url = _clean(row.get("source_url"))
        raw_payload = _clean(row.get("raw_payload"))
        row_ingestion_method = _clean(row.get("ingestion_method")) or ingestion_method
        source_hash = _clean(row.get("source_hash"))
        if not source_hash and not require_explicit_provenance:
            source_hash = hash_event_payload(
                "|".join([ticker, event_date, title, summary, source_url, raw_payload])
            )
        event_id = _clean(row.get("event_id")) or _clean(row.get("notification_id"))
        if not event_id:
            event_id = hash_event_payload("|".join([ticker, event_date, title, source_hash or ""]))[:16]
        event_time = _clean(row.get("event_time"))
        event_type = _clean(row.get("event_type")) or "UNCLASSIFIED"
        company_name = _clean(row.get("company_name"))
        raw_payload_path = _clean(row.get("raw_payload_path"))
        warnings = []
        if not ticker:
            warnings.append("MISSING_TICKER")
        if not event_date:
            warnings.append("MISSING_EVENT_DATE")
        if not title:
            warnings.append("MISSING_TITLE")
        if not source_url:
            warnings.append("MISSING_SOURCE_URL")
        if not source_hash:
            warnings.append("MISSING_SOURCE_HASH")
        if _is_synthetic_ingestion(row_ingestion_method):
            warnings.append("SYNTHETIC_EVENT")
        if not source_url and not source_hash:
            warnings.append("MISSING_SOURCE_TRACE")
        rows.append(
            {
                "event_id": event_id,
                "ticker": ticker,
                "company_name": company_name,
                "event_date": event_date,
                "event_time": event_time,
                "event_type": event_type.upper(),
                "title": title,
                "summary": summary,
                "source_url": source_url,
                "source_hash": source_hash,
                "raw_payload_path": raw_payload_path,
                "ingestion_method": row_ingestion_method,
                "data_quality_status": "OK" if not warnings else "WARNING",
                "needs_human_review": bool(warnings),
            }
        )
    return pd.DataFrame(rows, columns=KAP_EVENT_COLUMNS)


def assess_kap_event_provenance(events: pd.DataFrame) -> dict[str, int]:
    if events.empty:
        return {
            "event_count": 0,
            "missing_source_url_count": 0,
            "missing_source_hash_count": 0,
            "synthetic_event_count": 0,
            "needs_human_review_count": 0,
        }
    missing_source_url = events["source_url"].apply(_field_is_blank).sum()
    missing_source_hash = events["source_hash"].apply(_field_is_blank).sum()
    synthetic_count = int(
        events["ingestion_method"].apply(lambda value: _is_synthetic_ingestion(str(value))).sum()
    )
    needs_review = int(events["needs_human_review"].astype(bool).sum()) if "needs_human_review" in events.columns else 0
    return {
        "event_count": int(len(events)),
        "missing_source_url_count": int(missing_source_url),
        "missing_source_hash_count": int(missing_source_hash),
        "synthetic_event_count": synthetic_count,
        "needs_human_review_count": needs_review,
    }


def hash_event_payload(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_normalized_events(path: Path, events: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(path, index=False)


def _is_synthetic_ingestion(value: str) -> bool:
    return value.strip().lower() in SYNTHETIC_INGESTION_METHODS


def _field_is_blank(value: object) -> bool:
    if value is None or pd.isna(value):
        return True
    return not str(value).strip()


def _clean(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _date_string(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    try:
        return pd.Timestamp(value).date().isoformat()
    except (TypeError, ValueError):
        return str(value).strip()
