from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.stock_scoring.config import KapEventResearchConfig
from src.stock_scoring.kap_event_study import build_kap_event_study


def test_build_kap_event_study_calculates_benchmark_relative_returns(tmp_path: Path) -> None:
    market_dir = tmp_path / "bist"
    market_dir.mkdir()
    dates = pd.bdate_range("2026-01-01", periods=10)
    pd.DataFrame(
        {
            "Date": [date.date().isoformat() for date in dates],
            "Close": [100, 101, 103, 104, 106, 108, 110, 111, 112, 114],
        }
    ).to_csv(market_dir / "THYAO.csv", index=False)
    pd.DataFrame(
        {
            "Date": [date.date().isoformat() for date in dates],
            "Close": [200, 201, 202, 203, 204, 205, 206, 207, 208, 209],
        }
    ).to_csv(market_dir / "XU100.csv", index=False)

    events = pd.DataFrame(
        {
            "event_id": ["evt1"],
            "ticker": ["THYAO"],
            "event_date": ["2026-01-02"],
            "event_type": ["MATERIAL_DISCLOSURE"],
        }
    )
    labels = pd.DataFrame({"event_id": ["evt1"], "kap_label": ["POTENTIALLY_POSITIVE"]})
    config = KapEventResearchConfig(
        market_data_dir=str(market_dir),
        benchmark_file=str(market_dir / "XU100.csv"),
        horizons=(1, 5),
    )

    detail, summary = build_kap_event_study(events, labels, config)

    assert set(detail["return_status"]) == {"OK"}
    assert set(detail["horizon_days"]) == {1, 5}
    one_day = detail[detail["horizon_days"] == 1].iloc[0]
    assert round(float(one_day["forward_return"]), 6) == round((103 / 101) - 1, 6)
    assert "average_excess_return" in summary.columns
    assert int(summary["event_count"].sum()) == 2


def test_build_kap_event_study_marks_missing_price_data(tmp_path: Path) -> None:
    events = pd.DataFrame(
        {
            "event_id": ["evt1"],
            "ticker": ["THYAO"],
            "event_date": ["2026-01-02"],
            "event_type": ["MATERIAL_DISCLOSURE"],
        }
    )
    labels = pd.DataFrame({"event_id": ["evt1"], "kap_label": ["NEEDS_REVIEW"]})
    config = KapEventResearchConfig(
        market_data_dir=str(tmp_path),
        benchmark_file=str(tmp_path / "XU100.csv"),
        horizons=(1,),
    )

    detail, summary = build_kap_event_study(events, labels, config)

    assert detail.loc[0, "return_status"] == "MISSING_PRICE_DATA"
    assert summary.empty
