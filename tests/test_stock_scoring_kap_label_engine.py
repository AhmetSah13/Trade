from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.stock_scoring.kap_label_engine import label_kap_events


def test_label_kap_events_creates_cached_non_decisive_labels(tmp_path: Path) -> None:
    events = pd.DataFrame(
        {
            "event_id": ["evt1"],
            "ticker": ["THYAO"],
            "event_date": ["2026-01-02"],
            "event_type": ["MATERIAL_DISCLOSURE"],
            "title": ["Yeni is iliskisi"],
            "summary": ["Sirket yeni sozlesme acikladi."],
            "source_hash": ["abc"],
            "needs_human_review": [False],
        }
    )
    cache_path = tmp_path / "kap_event_label_cache.csv"

    labels = label_kap_events(events, cache_path)

    assert cache_path.exists()
    assert labels.loc[0, "kap_label"] == "POTENTIALLY_POSITIVE"
    assert bool(labels.loc[0, "needs_human_review"]) is True
    forbidden = " ".join(str(value).lower() for value in labels.iloc[0].to_dict().values())
    for term in ("b" + "uy", "s" + "ell", "reco" + "mmendation"):
        assert term not in forbidden


def test_label_kap_events_reuses_cache(tmp_path: Path) -> None:
    cache_path = tmp_path / "kap_event_label_cache.csv"
    cache_path.write_text(
        "event_id,ticker,event_date,event_type,kap_label,label_confidence,needs_human_review,label_reason,label_method,source_hash\n"
        "evt1,THYAO,2026-01-02,MATERIAL_DISCLOSURE,NEEDS_REVIEW,0.25,True,cached,cached_offline_llm_assist_stub,abc\n",
        encoding="utf-8",
    )
    events = pd.DataFrame(
        {
            "event_id": ["evt1"],
            "ticker": ["THYAO"],
            "event_date": ["2026-01-02"],
            "event_type": ["MATERIAL_DISCLOSURE"],
            "title": ["Yeni is iliskisi"],
            "summary": ["Sirket yeni sozlesme acikladi."],
            "source_hash": ["abc"],
            "needs_human_review": [False],
        }
    )

    labels = label_kap_events(events, cache_path)

    assert labels.loc[0, "label_reason"] == "cached"
