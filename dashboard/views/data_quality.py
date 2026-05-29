from __future__ import annotations

import pandas as pd

from dashboard.ui_labels import display_missing_factor, display_universe_note, display_data_quality_status


def render_data_quality(st, data_quality: dict) -> None:
    st.subheader("Veri Kalitesi")
    summary = data_quality.get("integrity_summary") or {}
    cols_top = st.columns(3)
    cols_top[0].metric("Durum", display_data_quality_status(summary.get("status", "Bilinmiyor")))
    cols_top[1].metric("Ticker sayısı", data_quality.get("ticker_count", "Bilinmiyor"))
    cols_top[2].metric("Skorlanan", data_quality.get("scored_ticker_count", "Bilinmiyor"))
    cols_bottom = st.columns(2)
    cols_bottom[0].metric("Yetersiz veri", data_quality.get("insufficient_data_count", "Bilinmiyor"))
    cols_bottom[1].metric("Bayat veri", data_quality.get("stale_ticker_count", "Bilinmiyor"))

    note = data_quality.get("universe_note")
    if note:
        st.caption(display_universe_note(note))

    st.write("Yetersiz veri ticker'ları")
    _render_list(st, data_quality.get("insufficient_tickers") or ["Yok"])
    st.write("Bayat veri ticker'ları")
    _render_list(st, data_quality.get("stale_tickers") or ["Yok"])

    missing = data_quality.get("missing_factor_by_ticker") or {}
    if missing:
        st.write("Ticker bazında eksik faktörler")
        st.dataframe(missing_factor_table(missing), use_container_width=True, hide_index=True)


def missing_factor_table(missing: dict[str, list[str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Ticker": ticker,
                "Eksik Faktörler": ", ".join(readable_missing_factors(factors)),
            }
            for ticker, factors in sorted(missing.items())
        ]
    )


def readable_missing_factors(factors: list[str]) -> list[str]:
    return [display_missing_factor(factor) for factor in factors]


def _render_list(st, values: list[str]) -> None:
    for value in values:
        st.markdown(f"- {value}")
