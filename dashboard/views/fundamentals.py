from __future__ import annotations

import pandas as pd

from dashboard.ui_labels import (
    display_fundamental_data_status,
    display_fundamental_input_status,
    display_fundamental_metric,
)

UNAVAILABLE_MESSAGE = (
    "Temel veri girdi dosyası bulunamadı veya devre dışı. "
    "Bu paneli görmek için opsiyonel yerel fundamentals CSV dosyasını yapılandırın; "
    "export sırasında ağdan veri çekilmez."
)


def render_fundamentals(
    st,
    snapshot: pd.DataFrame | None,
    coverage: dict | None,
    selected_ticker: str | None,
) -> None:
    st.subheader("Temel Veri")
    st.caption(
        "Salt okunur temel veri zenginleştirmesi. Kapsam ve ham metrikler yalnızca araştırma görünürlüğü içindir."
    )
    if snapshot is None or snapshot.empty:
        if coverage is None:
            st.caption(UNAVAILABLE_MESSAGE)
            return
        _render_coverage_only(st, coverage)
        return

    report = coverage or {}
    _render_coverage_summary(st, report, snapshot)
    _render_missing_field_counts(st, report)
    _render_missing_tickers(st, report)
    st.write("Temel veri snapshot")
    st.dataframe(format_snapshot_table(snapshot), use_container_width=True, hide_index=True)
    if selected_ticker:
        detail = prepare_ticker_fundamentals(snapshot, selected_ticker)
        if detail is not None:
            st.write(f"{selected_ticker} temel veri detayı")
            st.dataframe(detail, use_container_width=True, hide_index=True)


def _render_coverage_only(st, coverage: dict) -> None:
    input_status = str(coverage.get("input_status", ""))
    if input_status in {"MISSING_INPUT_FILE", "DISABLED"}:
        st.caption(UNAVAILABLE_MESSAGE)
    _render_coverage_summary(st, coverage, pd.DataFrame())


def _render_coverage_summary(st, coverage: dict, snapshot: pd.DataFrame) -> None:
    cols = st.columns(4)
    cols[0].metric("Kapsam oranı", _format_rate(coverage.get("coverage_rate")))
    cols[1].metric("Tam veri ticker", int(coverage.get("available_count", 0)))
    cols[2].metric("Kısmi veri ticker", int(coverage.get("partial_count", 0)))
    cols[3].metric("Eksik ticker", int(coverage.get("missing_count", 0)))
    st.caption(
        f"Girdi dosyası: {coverage.get('input_file', 'yok')} · "
        f"Girdi durumu: {display_fundamental_input_status(coverage.get('input_status', 'yok'))}"
    )
    if snapshot.empty:
        return
    status_counts = snapshot["fundamental_data_status"].value_counts().to_dict()
    st.write("Temel veri durum sayımları")
    status_rows = [
        {"Durum": display_fundamental_data_status(status), "Adet": count}
        for status, count in status_counts.items()
    ]
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)
    with st.expander("Gelişmiş ham veri"):
        st.json(status_counts)


def _render_missing_field_counts(st, coverage: dict) -> None:
    counts = coverage.get("missing_field_counts") or {}
    if not counts:
        return
    rows = [{"Alan": field, "Eksik sayısı": int(count)} for field, count in sorted(counts.items()) if int(count) > 0]
    if not rows:
        return
    st.write("Eksik alan sayımları")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_missing_tickers(st, coverage: dict) -> None:
    missing = coverage.get("missing_tickers") or []
    if not missing:
        return
    st.write("Tam temel veri kapsamı olmayan ticker'lar")
    st.write(", ".join(str(ticker) for ticker in missing))


def format_snapshot_table(snapshot: pd.DataFrame) -> pd.DataFrame:
    table = snapshot.copy()
    display_columns = [
        "ticker",
        "fundamental_data_status",
        "has_fundamental_data",
        "as_of_date",
        "source",
        "market_cap",
        "pe_ratio",
        "forward_pe",
        "price_to_sales",
        "price_to_book",
        "revenue_growth",
        "eps_growth",
        "gross_margin",
        "operating_margin",
        "free_cash_flow_yield",
        "debt_to_equity",
        "roe",
        "missing_fundamental_fields",
    ]
    existing = [column for column in display_columns if column in table.columns]
    out = table[existing].rename(
        columns={
            "ticker": "Ticker",
            "fundamental_data_status": "Durum",
            "has_fundamental_data": "Veri var",
            "as_of_date": "Tarih",
            "source": "Kaynak",
            "market_cap": "Piyasa değeri",
            "pe_ratio": "F/K",
            "forward_pe": "İleri F/K",
            "price_to_sales": "F/S",
            "price_to_book": "F/Defter",
            "revenue_growth": "Gelir büyümesi",
            "eps_growth": "EPS büyümesi",
            "gross_margin": "Brüt marj",
            "operating_margin": "Faaliyet marjı",
            "free_cash_flow_yield": "Serbest nakit akışı verimi",
            "debt_to_equity": "Borç/Özsermaye",
            "roe": "Özkaynak karlılığı",
            "missing_fundamental_fields": "Eksik alanlar",
        }
    )
    if "Durum" in out.columns:
        out["Durum"] = out["Durum"].astype(str).map(display_fundamental_data_status)
    numeric_cols = [
        "Piyasa değeri",
        "F/K",
        "İleri F/K",
        "F/S",
        "F/Defter",
        "Gelir büyümesi",
        "EPS büyümesi",
        "Brüt marj",
        "Faaliyet marjı",
        "Serbest nakit akışı verimi",
        "Borç/Özsermaye",
        "Özkaynak karlılığı",
    ]
    for column in numeric_cols:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").round(4)
    return out


def prepare_ticker_fundamentals(snapshot: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    if snapshot.empty or "ticker" not in snapshot.columns:
        return None
    selected = snapshot[snapshot["ticker"].astype(str) == str(ticker)]
    if selected.empty:
        return None
    row = selected.iloc[-1]
    metrics = [
        "fundamental_data_status",
        "has_fundamental_data",
        "as_of_date",
        "source",
        "market_cap",
        "pe_ratio",
        "forward_pe",
        "price_to_sales",
        "price_to_book",
        "revenue_growth",
        "eps_growth",
        "gross_margin",
        "operating_margin",
        "free_cash_flow_yield",
        "debt_to_equity",
        "roe",
        "missing_fundamental_fields",
    ]
    data = {"Metrik": [], "Değer": []}
    for metric in metrics:
        if metric not in row.index:
            continue
        value = row[metric]
        if metric == "fundamental_data_status":
            value = display_fundamental_data_status(value)
        data["Metrik"].append(display_fundamental_metric(metric))
        data["Değer"].append(value)
    return pd.DataFrame(data)


def _format_rate(value: object) -> str:
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "yok"
