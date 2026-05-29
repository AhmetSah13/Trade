from __future__ import annotations

import pandas as pd

UNAVAILABLE_MESSAGE = (
    "Fundamental data is not available yet. Configure an optional local fundamentals input file "
    "to enable this panel."
)


def render_fundamentals(
    st,
    snapshot: pd.DataFrame | None,
    coverage: dict | None,
    selected_ticker: str | None,
) -> None:
    st.subheader("Fundamental Data")
    st.caption(
        "Read-only fundamental metric enrichment. Coverage and raw metrics are shown for research visibility only."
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
    st.write("Fundamental snapshot")
    st.dataframe(format_snapshot_table(snapshot), use_container_width=True, hide_index=True)
    if selected_ticker:
        detail = prepare_ticker_fundamentals(snapshot, selected_ticker)
        if detail is not None:
            st.write(f"Fundamental detail for {selected_ticker}")
            st.dataframe(detail, use_container_width=True, hide_index=True)


def _render_coverage_only(st, coverage: dict) -> None:
    input_status = str(coverage.get("input_status", ""))
    if input_status in {"MISSING_INPUT_FILE", "DISABLED"}:
        st.caption(UNAVAILABLE_MESSAGE)
    _render_coverage_summary(st, coverage, pd.DataFrame())


def _render_coverage_summary(st, coverage: dict, snapshot: pd.DataFrame) -> None:
    cols = st.columns(4)
    cols[0].metric("Coverage rate", _format_rate(coverage.get("coverage_rate")))
    cols[1].metric("Available tickers", int(coverage.get("available_count", 0)))
    cols[2].metric("Partial tickers", int(coverage.get("partial_count", 0)))
    cols[3].metric("Missing tickers", int(coverage.get("missing_count", 0)))
    st.caption(f"Input file: {coverage.get('input_file', 'n/a')} | Input status: {coverage.get('input_status', 'n/a')}")
    if snapshot.empty:
        return
    status_counts = snapshot["fundamental_data_status"].value_counts().to_dict()
    st.write("Fundamental data status counts")
    st.json(status_counts)


def _render_missing_field_counts(st, coverage: dict) -> None:
    counts = coverage.get("missing_field_counts") or {}
    if not counts:
        return
    rows = [{"Field": field, "Missing count": int(count)} for field, count in sorted(counts.items()) if int(count) > 0]
    if not rows:
        return
    st.write("Missing field counts")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_missing_tickers(st, coverage: dict) -> None:
    missing = coverage.get("missing_tickers") or []
    if not missing:
        return
    st.write("Tickers without full fundamental coverage")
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
            "fundamental_data_status": "Status",
            "has_fundamental_data": "Has data",
            "as_of_date": "As of date",
            "source": "Source",
            "market_cap": "Market cap",
            "pe_ratio": "P/E",
            "forward_pe": "Forward P/E",
            "price_to_sales": "P/S",
            "price_to_book": "P/B",
            "revenue_growth": "Revenue growth",
            "eps_growth": "EPS growth",
            "gross_margin": "Gross margin",
            "operating_margin": "Operating margin",
            "free_cash_flow_yield": "FCF yield",
            "debt_to_equity": "Debt to equity",
            "roe": "ROE",
            "missing_fundamental_fields": "Missing fields",
        }
    )
    numeric_cols = [
        "Market cap",
        "P/E",
        "Forward P/E",
        "P/S",
        "P/B",
        "Revenue growth",
        "EPS growth",
        "Gross margin",
        "Operating margin",
        "FCF yield",
        "Debt to equity",
        "ROE",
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
    data = {"Metric": [], "Value": []}
    for metric in metrics:
        if metric not in row.index:
            continue
        data["Metric"].append(metric)
        data["Value"].append(row[metric])
    return pd.DataFrame(data)


def _format_rate(value: object) -> str:
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "n/a"
