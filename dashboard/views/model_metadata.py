from __future__ import annotations

import pandas as pd


def render_model_metadata(st, model_metadata: dict) -> None:
    st.subheader("Model Metadata")
    top = st.columns(3)
    top[0].metric("Model", model_metadata.get("model_name", "Unknown"))
    top[1].metric("Version", model_metadata.get("model_version", "Unknown"))
    top[2].metric("Run date", model_metadata.get("run_date", "Unknown"))

    mid = st.columns(2)
    mid[0].metric("Universe", model_metadata.get("universe_display_name") or model_metadata.get("universe", "Unknown"))
    mid[1].metric("Benchmark", model_metadata.get("benchmark", "Unknown"))
    note = model_metadata.get("universe_note")
    if note:
        st.caption(note)
    st.caption(f"Read-only scope: {model_metadata.get('read_only_scope', 'Unknown')}")

    st.write("Factor groups and scoring weights")
    weights = factor_weights_table(model_metadata)
    if not weights.empty:
        st.dataframe(weights, use_container_width=True, hide_index=True)

    st.write("Label rules")
    rules = label_rules_table(model_metadata)
    if not rules.empty:
        st.dataframe(rules, use_container_width=True, hide_index=True)

    st.write("Normalization method")
    st.caption(model_metadata.get("normalization_method", "Not provided."))

    st.write("Model limitations")
    for limitation in model_metadata.get("model_limitations") or []:
        st.markdown(f"- {limitation}")

    with st.expander("Advanced model metadata"):
        st.json(model_metadata)


def factor_weights_table(model_metadata: dict) -> pd.DataFrame:
    weights = model_metadata.get("scoring_weights") or {}
    descriptions = model_metadata.get("factor_group_descriptions") or {}
    rows = []
    for factor in model_metadata.get("factor_groups") or list(weights.keys()):
        rows.append(
            {
                "Factor Group": _friendly_factor_name(factor),
                "Weight": round(float(weights.get(factor, 0.0)), 4),
                "Description": descriptions.get(factor, ""),
            }
        )
    return pd.DataFrame(rows)


def label_rules_table(model_metadata: dict) -> pd.DataFrame:
    rules = model_metadata.get("label_rules") or {}
    return pd.DataFrame([{"Label": label, "Rule": rule} for label, rule in rules.items()])


def _friendly_factor_name(factor: str) -> str:
    labels = {
        "relative_momentum_score": "Relative Momentum",
        "trend_quality_score": "Trend Quality",
        "risk_volatility_score": "Risk / Volatility",
        "liquidity_score": "Liquidity",
        "pullback_extension_score": "Pullback / Extension",
    }
    return labels.get(factor, factor.replace("_", " ").title())
