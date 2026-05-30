from __future__ import annotations

import pandas as pd

from src.stock_scoring.kap_events import KAP_EVENT_COLUMNS, normalize_kap_events


def test_normalize_kap_events_tracks_source_hash_and_review_flags() -> None:
    raw = pd.DataFrame(
        {
            "ticker": ["THYAO"],
            "event_date": ["2026-01-02"],
            "event_type": ["material_disclosure"],
            "title": ["Yeni is iliskisi"],
            "summary": ["Sirket yeni sozlesme acikladi."],
            "source_url": ["https://kap.org.tr/fixture"],
        }
    )

    events = normalize_kap_events(raw)

    assert list(events.columns) == KAP_EVENT_COLUMNS
    assert events.loc[0, "ticker"] == "THYAO"
    assert events.loc[0, "event_type"] == "MATERIAL_DISCLOSURE"
    assert len(events.loc[0, "source_hash"]) == 64
    assert events.loc[0, "data_quality_status"] == "OK"
    assert bool(events.loc[0, "needs_human_review"]) is False


def test_normalize_kap_events_requires_minimum_schema() -> None:
    raw = pd.DataFrame({"ticker": ["THYAO"], "title": ["Eksik tarih"]})

    try:
        normalize_kap_events(raw)
    except ValueError as exc:
        assert "event_date" in str(exc)
    else:
        raise AssertionError("Expected missing schema ValueError.")
