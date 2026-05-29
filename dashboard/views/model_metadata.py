from __future__ import annotations

import pandas as pd

from dashboard.ui_labels import (
    display_label_with_canonical,
    display_factor,
    display_read_only_scope,
    display_pit_status,
    display_survivorship_status,
    display_universe_display_name,
    display_universe_note,
    display_model_limitation,
    display_factor_description,
    display_label_rule,
    display_normalization_method,
)


def render_model_metadata_summary(st, model_metadata: dict) -> None:
    st.subheader("Model Metadata (Özet)")
    cols = st.columns(3)
    cols[0].metric("Model", model_metadata.get("model_name", "Bilinmiyor"))
    cols[1].metric("Sürüm", model_metadata.get("model_version", "Bilinmiyor"))
    cols[2].metric("Çalıştırma tarihi", model_metadata.get("run_date", "Bilinmiyor"))

    mid = st.columns(2)
    mid[0].metric(
        "Evren",
        display_universe_display_name(
            model_metadata.get("universe_display_name") or model_metadata.get("universe", "Bilinmiyor")
        ),
    )
    mid[1].metric("Benchmark", model_metadata.get("benchmark", "Bilinmiyor"))
    st.caption(f"Salt okunur kapsam: {display_read_only_scope(model_metadata.get('read_only_scope', 'Bilinmiyor'))}")

    pit_status = model_metadata.get("point_in_time_status")
    survivorship = model_metadata.get("survivorship_risk_status")
    if pit_status or survivorship:
        st.caption(
            f"Point-in-time durumu: {display_pit_status(pit_status or 'n/a')} · "
            f"Survivorship riski: {display_survivorship_status(survivorship or 'n/a')}"
        )

    weights = factor_weights_table(model_metadata)
    if not weights.empty:
        st.write("Faktör ağırlıkları (özet)")
        st.dataframe(
            weights[["Faktör Grubu", "Ağırlık"]],
            use_container_width=True,
            hide_index=True,
        )


def render_model_metadata(st, model_metadata: dict) -> None:
    st.subheader("Model Metadata")
    top = st.columns(3)
    top[0].metric("Model", model_metadata.get("model_name", "Bilinmiyor"))
    top[1].metric("Sürüm", model_metadata.get("model_version", "Bilinmiyor"))
    top[2].metric("Çalıştırma tarihi", model_metadata.get("run_date", "Bilinmiyor"))

    mid = st.columns(2)
    mid[0].metric(
        "Evren",
        display_universe_display_name(
            model_metadata.get("universe_display_name") or model_metadata.get("universe", "Bilinmiyor")
        ),
    )
    mid[1].metric("Benchmark", model_metadata.get("benchmark", "Bilinmiyor"))
    note = model_metadata.get("universe_note")
    if note:
        st.caption(display_universe_note(note))
    st.caption(f"Salt okunur kapsam: {display_read_only_scope(model_metadata.get('read_only_scope', 'Bilinmiyor'))}")

    st.write("Faktör grupları ve skor ağırlıkları")
    weights = factor_weights_table(model_metadata)
    if not weights.empty:
        st.dataframe(weights, use_container_width=True, hide_index=True)

    st.write("Etiket kuralları")
    rules = label_rules_table(model_metadata)
    if not rules.empty:
        st.dataframe(rules, use_container_width=True, hide_index=True)

    st.write("Normalizasyon yöntemi")
    st.caption(display_normalization_method(model_metadata.get("normalization_method", "Belirtilmedi.")))

    st.write("Model sınırları")
    for limitation in model_metadata.get("model_limitations") or []:
        st.markdown(f"- {display_model_limitation(limitation)}")

    with st.expander("Gelişmiş model metadata"):
        st.json(model_metadata)


def factor_weights_table(model_metadata: dict) -> pd.DataFrame:
    weights = model_metadata.get("scoring_weights") or {}
    descriptions = model_metadata.get("factor_group_descriptions") or {}
    rows = []
    for factor in model_metadata.get("factor_groups") or list(weights.keys()):
        rows.append(
            {
                "Faktör Grubu": display_factor(factor),
                "Ağırlık": round(float(weights.get(factor, 0.0)), 4),
                "Açıklama": display_factor_description(descriptions.get(factor, "")),
            }
        )
    return pd.DataFrame(rows)


def label_rules_table(model_metadata: dict) -> pd.DataFrame:
    rules = model_metadata.get("label_rules") or {}
    return pd.DataFrame(
        [{"Etiket": display_label_with_canonical(label), "Kural": display_label_rule(rule)} for label, rule in rules.items()]
    )
