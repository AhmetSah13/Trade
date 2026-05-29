from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from dashboard.ui_labels import (
    DASHBOARD_TABS,
    READ_ONLY_BANNER,
    display_explanation_text,
    display_factor,
    display_forward_status,
    display_label,
    display_label_with_canonical,
    display_missing_factor,
    display_model_limitation,
    display_pit_status,
    display_read_only_scope,
    display_sample_note,
    display_survivorship_status,
    display_universe_note,
    find_forbidden_ui_language,
    find_forbidden_ui_language_in_views,
    sanitize_for_forbidden_scan,
)
from dashboard.views.model_metadata import render_model_metadata, render_model_metadata_summary
from dashboard.views.summary import label_distribution_chart_data
import pandas as pd


def test_label_display_mapping() -> None:
    assert display_label("Candidate") == "Aday"
    assert display_label("Watchlist") == "İzleme"
    assert display_label("Avoid") == "Kaçın"
    assert display_label("Insufficient Data") == "Yetersiz Veri"
    assert display_label_with_canonical("Candidate") == "Aday (Candidate)"


def test_dashboard_tabs_order() -> None:
    assert DASHBOARD_TABS == ["Genel Bakış", "Skorlar", "Veri Güvenilirliği", "Gözlemler"]


def test_factor_and_missing_factor_display_names() -> None:
    assert display_factor("relative_momentum_score") == "Göreli Momentum"
    assert display_missing_factor("volatility_20") == "20G Volatilite"


def test_label_distribution_chart_uses_turkish_display_labels() -> None:
    scores = pd.DataFrame({"label": ["Watchlist", "Candidate", "Avoid", "Watchlist"]})
    chart_data = label_distribution_chart_data(scores)

    assert list(chart_data["Label"]) == ["Aday", "İzleme", "Kaçın", "Yetersiz Veri"]


def test_forbidden_ui_language_not_in_dashboard_views() -> None:
    assert find_forbidden_ui_language_in_views() == []


def test_forbidden_scan_allows_negated_disclaimer_phrases() -> None:
    disclaimer = "Salt okunur · Yatırım tavsiyesi değildir · Emir yok"
    assert find_forbidden_ui_language(disclaimer) == []
    assert "tavsiye" not in sanitize_for_forbidden_scan(disclaimer)


def test_read_only_banner_turkish() -> None:
    assert "Yatırım tavsiyesi değildir" in READ_ONLY_BANNER
    assert "Emir yok" in READ_ONLY_BANNER


def test_model_metadata_render_functions_importable() -> None:
    assert callable(render_model_metadata)
    assert callable(render_model_metadata_summary)


def test_app_py_does_not_call_render_model_metadata_with_summary_true() -> None:
    app_source = Path("dashboard/app.py").read_text(encoding="utf-8")
    assert "render_model_metadata(st, data.model_metadata, summary=True)" not in app_source
    assert "render_model_metadata_summary(st, data.model_metadata)" in app_source


def test_render_model_metadata_summary_skips_raw_json() -> None:
    st = MagicMock()
    metadata = {
        "model_name": "cross_momentum",
        "model_version": "1.0",
        "run_date": "2026-05-29",
        "universe": "semis_20",
        "benchmark": "QQQ",
        "read_only_scope": "research_classification_only",
        "factor_groups": ["relative_momentum_score"],
        "scoring_weights": {"relative_momentum_score": 0.25},
    }
    render_model_metadata_summary(st, metadata)
    st.json.assert_not_called()


def test_status_and_scope_display_mappings() -> None:
    assert display_read_only_scope("NO_ORDERS_NO_BROKER_NO_EXECUTION_NO_LIVE_GATE") == (
        "Emir yok · Broker yok · Execution yok · Live gate yok"
    )
    assert display_pit_status("LOCAL_SNAPSHOT_ONLY") == "Yalnızca yerel snapshot"
    assert display_survivorship_status("NOT_CONTROLLED") == "Tam kontrol edilmemiş"
    assert display_forward_status("TRACKING") == "İzleniyor"
    assert display_forward_status("PENDING") == "Bekliyor"
    assert display_forward_status("INSUFFICIENT_DATA_AT_ENTRY") == "Başlangıçta yetersiz veri"
    assert display_sample_note("NO_COMPLETED_OBSERVATIONS_YET") == "Henüz tamamlanmış gözlem yok"


def test_explanation_and_limitation_display_mappings() -> None:
    assert "Göreli momentum" in display_explanation_text(
        "Relative momentum is strong versus benchmark. Trend quality is strong."
    )
    assert display_model_limitation("Uses OHLCV and benchmark context only.").startswith("Yalnızca")
    assert "sp500 olarak yapılandırıldı" in display_universe_note(
        "Configured as sp500; scored tickers reflect the currently available local "
        "market-data subset, not the full index membership."
    )
