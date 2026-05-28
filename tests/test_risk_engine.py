# -*- coding: utf-8 -*-
"""
Risk engine: sektör, korelasyon vekil, tier_reason tekrarı ve PortfolioEngine entegrasyonu.
"""

from __future__ import annotations

import json
import pandas as pd

from src.portfolio_engine import PortfolioEngine
from src.risk_engine import (
    _apply_cutoff_boundary_guard,
    build_risk_engine_from_returns,
    merge_risk_engine_config,
    select_diversified_portfolio,
    violates_risk_rules,
    write_latest_risk_checks,
)


def test_returns_engine_drawdown_kapali_iken_durdurma_yok() -> None:
    eng = build_risk_engine_from_returns([-0.2, -0.3], {"enabled": False})
    assert eng.should_stop_trading() is False
    assert eng.compute_drawdown() >= 0.0


def test_returns_engine_max_drawdown_durdurur() -> None:
    eng = build_risk_engine_from_returns(
        [-0.05] * 30,
        {"enabled": True, "max_drawdown": 0.10, "lookback_trades": 20, "min_avg_return": -1.0},
    )
    assert eng.should_stop_trading() is True


def test_write_latest_risk_checks_onay_ve_slot(tmp_path) -> None:
    import pandas as pd

    d = tmp_path / "st"
    d.mkdir()
    pd.DataFrame(
        [
            {"ticker": "A", "ranking_score": 1.0, "tier": 1},
            {"ticker": "B", "ranking_score": 9.0, "tier": 1},
        ]
    ).to_csv(d / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "OPEN"}]).to_csv(d / "open_positions.csv", index=False)
    rows, halt = write_latest_risk_checks(
        d,
        max_positions=2,
        risk_cfg={"enabled": False},
        trade_returns=[],
    )
    assert halt is False
    by_t = {r["ticker"]: r for r in rows}
    assert by_t["B"]["decision"] == "APPROVE"
    assert by_t["A"]["decision"] == "REJECT"
    assert by_t["A"]["reason"] == "MAX_POSITIONS_REACHED"


def test_sector_cap() -> None:
    rc = merge_risk_engine_config({"enabled": True, "max_per_sector": 1})
    a = {"ticker": "A", "sector": "Tech", "ranking_score": 10.0, "rs_score": 0.5, "trend_strength": 0.5, "tier_reason": "x"}
    b = {"ticker": "B", "sector": "Tech", "ranking_score": 9.0, "rs_score": 0.9, "trend_strength": 0.9, "tier_reason": "y"}
    sel = [a]
    bad, reason = violates_risk_rules(b, sel, rc)
    assert bad is True
    assert reason == "sector"


def test_correlation_proxy() -> None:
    rc = merge_risk_engine_config(
        {"max_similar_rs_gap": 0.05, "max_similar_trend_gap": 0.05, "max_per_sector": 99}
    )
    a = {"ticker": "A", "sector": "X", "ranking_score": 10.0, "rs_score": 0.5, "trend_strength": 0.5, "tier_reason": "t"}
    b = {"ticker": "B", "sector": "Y", "ranking_score": 9.0, "rs_score": 0.52, "trend_strength": 0.51, "tier_reason": "t"}
    bad, reason = violates_risk_rules(b, [a], rc)
    assert bad is True
    assert reason == "correlation"


def test_pattern_cap() -> None:
    rc = merge_risk_engine_config({"max_same_reason": 1, "max_per_sector": 99, "max_similar_rs_gap": 0.01})
    a = {"ticker": "A", "rs_score": 0.1, "trend_strength": 0.9, "tier_reason": "same", "ranking_score": 10.0}
    b = {"ticker": "B", "rs_score": 0.9, "trend_strength": 0.1, "tier_reason": "same", "ranking_score": 9.0}
    bad, _ = violates_risk_rules(b, [a], rc)
    assert bad is True


def test_select_diversified_orders_by_ranking() -> None:
    rc = merge_risk_engine_config({"enabled": True, "max_per_sector": 5})
    sigs = [
        {"ticker": "L", "ranking_score": 1.0, "rs_score": 0.2, "trend_strength": 0.2, "tier_reason": "a"},
        {"ticker": "H", "ranking_score": 99.0, "rs_score": 0.8, "trend_strength": 0.8, "tier_reason": "b"},
    ]
    picked, st = select_diversified_portfolio(signals=sigs, max_positions=2, risk_config=rc)
    assert picked[0]["ticker"] == "H"
    assert st["selected_count"] == 2


def test_portfolio_engine_disabled_same_as_before() -> None:
    df = pd.DataFrame(
        [
            {"ticker": f"T{i}", "strategy_type": "breakout", "signal_date": "2026-03-24", "ranking_score": float(i)}
            for i in range(10)
        ]
    )
    engine = PortfolioEngine({"max_positions": 5, "capital": 1.0, "risk_engine": merge_risk_engine_config(None)})
    out = engine.select_positions(df)
    assert len(out) == 5


def test_portfolio_engine_enabled_ranking_weights() -> None:
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 10.0,
                "rs_score": 0.1,
                "trend_strength": 0.9,
                "tier_reason": "r1",
            },
            {
                "ticker": "B",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 30.0,
                "rs_score": 0.9,
                "trend_strength": 0.1,
                "tier_reason": "r2",
            },
        ]
    )
    engine = PortfolioEngine(
        {
            "max_positions": 5,
            "capital": 100.0,
            "risk_engine": merge_risk_engine_config({"enabled": True, "max_per_sector": 2}),
        }
    )
    sel = engine.select_positions(df)
    alloc = engine.allocate_capital(sel)
    assert abs(float(alloc["weight"].sum()) - 1.0) < 1e-9
    assert abs(float(alloc["allocated_capital"].sum()) - 100.0) < 1e-6
    w_a = float(alloc.loc[alloc["ticker"] == "A", "weight"].iloc[0])
    w_b = float(alloc.loc[alloc["ticker"] == "B", "weight"].iloc[0])
    assert w_b > w_a


def test_post_risk_weight_cap_disabled_keeps_ratio() -> None:
    """Risk yolu açık, post cap kapalı: 0.25 / 0.75 oranı korunur."""
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 10.0,
                "rs_score": 0.1,
                "trend_strength": 0.9,
                "tier_reason": "r1",
            },
            {
                "ticker": "B",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 30.0,
                "rs_score": 0.9,
                "trend_strength": 0.1,
                "tier_reason": "r2",
            },
        ]
    )
    engine = PortfolioEngine(
        {
            "max_positions": 5,
            "capital": 100.0,
            "risk_engine": merge_risk_engine_config(
                {"enabled": True, "max_per_sector": 2, "use_post_risk_weight_cap": False}
            ),
        }
    )
    sel = engine.select_positions(df)
    alloc = engine.allocate_capital(sel)
    w_a = float(alloc.loc[alloc["ticker"] == "A", "weight"].iloc[0])
    w_b = float(alloc.loc[alloc["ticker"] == "B", "weight"].iloc[0])
    assert abs(w_a - 0.25) < 1e-9
    assert abs(w_b - 0.75) < 1e-9
    assert bool(alloc["risk_weight_cap_applied"].iloc[0]) is False


def test_post_risk_weight_cap_applies_when_feasible() -> None:
    """Dört pozisyon, cap=0.40: hiçbiri tavanı aşmaz, toplam 1."""
    idx = pd.Index([0, 1, 2, 3])
    raw = pd.Series([0.60, 0.20, 0.10, 0.10], index=idx)
    out, applied, feasible = PortfolioEngine._apply_post_risk_weight_cap(raw, 0.40)
    assert feasible is True
    assert applied is True
    assert abs(float(out.sum()) - 1.0) < 1e-8
    assert float(out.max()) <= 0.40 + 1e-6


def test_post_risk_weight_cap_feasibility_failure_falls_back() -> None:
    """İki pozisyon, cap=0.35: uygulanamaz; oransal ağırlıklar korunur."""
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 10.0,
                "rs_score": 0.1,
                "trend_strength": 0.9,
                "tier_reason": "r1",
            },
            {
                "ticker": "B",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 30.0,
                "rs_score": 0.9,
                "trend_strength": 0.1,
                "tier_reason": "r2",
            },
        ]
    )
    engine = PortfolioEngine(
        {
            "max_positions": 5,
            "capital": 100.0,
            "risk_engine": merge_risk_engine_config(
                {
                    "enabled": True,
                    "max_per_sector": 2,
                    "use_post_risk_weight_cap": True,
                    "post_risk_max_weight_per_position": 0.35,
                    "post_risk_cap_mode": "hard_cap",
                }
            ),
        }
    )
    sel = engine.select_positions(df)
    alloc = engine.allocate_capital(sel)
    w_a = float(alloc.loc[alloc["ticker"] == "A", "weight"].iloc[0])
    w_b = float(alloc.loc[alloc["ticker"] == "B", "weight"].iloc[0])
    assert abs(w_a - 0.25) < 1e-9
    assert abs(w_b - 0.75) < 1e-9
    assert bool(alloc["risk_weight_cap_feasible"].iloc[0]) is False
    assert bool(alloc["risk_weight_cap_applied"].iloc[0]) is False


def test_post_risk_weight_cap_iterative_redistribution() -> None:
    """İkinci turda yeni ihlal: iteratif clip + dağıtım."""
    idx = pd.Index([0, 1, 2])
    raw = pd.Series([0.50, 0.35, 0.15], index=idx)
    out, applied, feasible = PortfolioEngine._apply_post_risk_weight_cap(raw, 0.40)
    assert feasible is True
    assert applied is True
    assert abs(float(out.sum()) - 1.0) < 1e-7
    assert float(out.max()) <= 0.40 + 1e-6


def test_risk_engine_json_output_includes_post_cap_info() -> None:
    """Motor snapshot'ında post_risk_weight_cap alanları."""
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 10.0,
                "rs_score": 0.1,
                "trend_strength": 0.9,
                "tier_reason": "r1",
            },
            {
                "ticker": "B",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 30.0,
                "rs_score": 0.9,
                "trend_strength": 0.1,
                "tier_reason": "r2",
            },
        ]
    )
    engine = PortfolioEngine(
        {
            "max_positions": 5,
            "capital": 100.0,
            "risk_engine": merge_risk_engine_config(
                {
                    "enabled": True,
                    "max_per_sector": 2,
                    "use_post_risk_weight_cap": True,
                    "post_risk_max_weight_per_position": 0.35,
                }
            ),
        }
    )
    sel = engine.select_positions(df)
    engine.allocate_capital(sel)
    snap = getattr(engine, "_last_post_risk_weight_cap", None)
    assert isinstance(snap, dict)
    assert "enabled" in snap
    assert "mode" in snap
    assert "max_weight" in snap
    assert "applied" in snap
    assert "feasible" in snap


def test_unknown_post_risk_cap_mode_falls_back() -> None:
    """Bilinmeyen mod: tavan uygulanmaz, oran korunur."""
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 10.0,
                "rs_score": 0.1,
                "trend_strength": 0.9,
                "tier_reason": "r1",
            },
            {
                "ticker": "B",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 30.0,
                "rs_score": 0.9,
                "trend_strength": 0.1,
                "tier_reason": "r2",
            },
        ]
    )
    engine = PortfolioEngine(
        {
            "max_positions": 5,
            "capital": 100.0,
            "risk_engine": merge_risk_engine_config(
                {
                    "enabled": True,
                    "max_per_sector": 2,
                    "use_post_risk_weight_cap": True,
                    "post_risk_cap_mode": "soft_cap",
                    "post_risk_max_weight_per_position": 0.20,
                }
            ),
        }
    )
    sel = engine.select_positions(df)
    alloc = engine.allocate_capital(sel)
    assert abs(float(alloc.loc[alloc["ticker"] == "A", "weight"].iloc[0]) - 0.25) < 1e-9
    assert abs(float(alloc.loc[alloc["ticker"] == "B", "weight"].iloc[0]) - 0.75) < 1e-9
    assert bool(alloc["risk_weight_cap_applied"].iloc[0]) is False


def test_dataframe_includes_risk_weight_cap_columns() -> None:
    df = pd.DataFrame(
        [
            {
                "ticker": "A",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 10.0,
                "rs_score": 0.1,
                "trend_strength": 0.9,
                "tier_reason": "r1",
            },
            {
                "ticker": "B",
                "strategy_type": "breakout",
                "signal_date": "2026-03-24",
                "ranking_score": 30.0,
                "rs_score": 0.9,
                "trend_strength": 0.1,
                "tier_reason": "r2",
            },
        ]
    )
    engine = PortfolioEngine(
        {
            "max_positions": 5,
            "capital": 1.0,
            "risk_engine": merge_risk_engine_config({"enabled": True, "max_per_sector": 2}),
        }
    )
    sel = engine.select_positions(df)
    alloc = engine.allocate_capital(sel)
    assert "risk_weight_cap_applied" in alloc.columns
    assert "risk_weight_cap_feasible" in alloc.columns


def test_write_latest_risk_checks_same_ticker_higher_score_wins(tmp_path) -> None:
    d = tmp_path / "st_higher_score"
    d.mkdir()
    pd.DataFrame(
        [
            {"ticker": "AAA", "ranking_score": 0.70, "breakout_strength": 0.2, "volume_ratio": 1.1, "trend_strength": 0.3},
            {"ticker": "AAA", "ranking_score": 0.90, "breakout_strength": 0.1, "volume_ratio": 1.0, "trend_strength": 0.2},
            {"ticker": "BBB", "ranking_score": 0.80, "breakout_strength": 0.2, "volume_ratio": 1.0, "trend_strength": 0.2},
        ]
    ).to_csv(d / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(d / "open_positions.csv", index=False)
    rows, halt = write_latest_risk_checks(d, max_positions=2, risk_cfg={"enabled": False}, trade_returns=[])
    assert halt is False
    dedup_rows = [r for r in rows if r["reason"] == "DEDUPED_BY_TICKER" and r["ticker"] == "AAA"]
    assert len(dedup_rows) == 1
    approved = [r for r in rows if r["decision"] == "APPROVE"]
    assert {r["ticker"] for r in approved} == {"AAA", "BBB"}
    aaa_row = next(r for r in approved if r["ticker"] == "AAA")
    assert abs(float(aaa_row["ranking_score"]) - 0.90) < 1e-9
    assert aaa_row["dedupe_status"] == "selected_as_ticker_representative"


def test_write_latest_risk_checks_same_ticker_tie_break_deterministic(tmp_path) -> None:
    d = tmp_path / "st_tie_break"
    d.mkdir()
    pd.DataFrame(
        [
            {"ticker": "AAA", "ranking_score": 0.90, "strategy_name": "zeta", "breakout_strength": 0.3, "volume_ratio": 1.1, "trend_strength": 0.2},
            {"ticker": "AAA", "ranking_score": 0.90, "strategy_name": "alpha", "breakout_strength": 0.3, "volume_ratio": 1.3, "trend_strength": 0.4},
            {"ticker": "BBB", "ranking_score": 0.85, "strategy_name": "base", "breakout_strength": 0.2, "volume_ratio": 1.0, "trend_strength": 0.2},
        ]
    ).to_csv(d / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(d / "open_positions.csv", index=False)
    rows, _ = write_latest_risk_checks(d, max_positions=2, risk_cfg={"enabled": False}, trade_returns=[])
    aaa_approved = [r for r in rows if r["ticker"] == "AAA" and r["decision"] == "APPROVE"]
    assert len(aaa_approved) == 1
    assert aaa_approved[0]["strategy_name"] == "alpha"


def test_write_latest_risk_checks_different_tickers_not_affected(tmp_path) -> None:
    d = tmp_path / "st_no_cross_impact"
    d.mkdir()
    pd.DataFrame(
        [
            {"ticker": "AAA", "ranking_score": 0.95},
            {"ticker": "BBB", "ranking_score": 0.90},
            {"ticker": "CCC", "ranking_score": 0.85},
        ]
    ).to_csv(d / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(d / "open_positions.csv", index=False)
    rows, _ = write_latest_risk_checks(d, max_positions=2, risk_cfg={"enabled": False}, trade_returns=[])
    dedup_rows = [r for r in rows if r["reason"] == "DEDUPED_BY_TICKER"]
    assert dedup_rows == []
    by_t = {r["ticker"]: r for r in rows}
    assert by_t["AAA"]["decision"] == "APPROVE"
    assert by_t["BBB"]["decision"] == "APPROVE"
    assert by_t["CCC"]["reason"] == "MAX_POSITIONS_REACHED"


def test_write_latest_risk_checks_no_duplicates_backward_compatible_count(tmp_path) -> None:
    d = tmp_path / "st_backward_count"
    d.mkdir()
    pd.DataFrame(
        [
            {"ticker": "A", "ranking_score": 1.0, "tier": 1},
            {"ticker": "B", "ranking_score": 9.0, "tier": 1},
        ]
    ).to_csv(d / "latest_signals.csv", index=False)
    pd.DataFrame([{"ticker": "OPEN"}]).to_csv(d / "open_positions.csv", index=False)
    rows, _ = write_latest_risk_checks(d, max_positions=2, risk_cfg={"enabled": False}, trade_returns=[])
    assert len(rows) == 2
    assert all(r.get("dedupe_group_size", 1) == 1 for r in rows)


def test_write_latest_risk_checks_dedupe_audit_fields_written(tmp_path) -> None:
    d = tmp_path / "st_audit_fields"
    d.mkdir()
    pd.DataFrame(
        [
            {"ticker": "AAA", "ranking_score": 0.80, "strategy_name": "s1"},
            {"ticker": "AAA", "ranking_score": 0.70, "strategy_name": "s2"},
        ]
    ).to_csv(d / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(d / "open_positions.csv", index=False)
    rows, _ = write_latest_risk_checks(d, max_positions=1, risk_cfg={"enabled": False}, trade_returns=[])
    dedup = [r for r in rows if r["reason"] == "DEDUPED_BY_TICKER"]
    assert len(dedup) == 1
    assert dedup[0]["dedupe_status"] == "deduped_by_ticker"
    assert dedup[0]["dedupe_group_size"] == 2
    assert dedup[0]["dedupe_representative_ticker"] == "AAA"


def test_write_latest_risk_checks_includes_signal_date_and_source_metadata(tmp_path) -> None:
    d = tmp_path / "st_lineage_meta"
    d.mkdir()
    pd.DataFrame(
        [
            {"ticker": "AAA", "signal_date": "2026-04-24", "ranking_score": 0.8, "strategy_name": "s1"},
            {"ticker": "BBB", "signal_date": "2026-04-24", "ranking_score": 0.7, "strategy_name": "s1"},
        ]
    ).to_csv(d / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(d / "open_positions.csv", index=False)
    rows, _ = write_latest_risk_checks(d, max_positions=1, risk_cfg={"enabled": False}, trade_returns=[])
    assert rows
    for r in rows:
        assert r.get("signal_date") == "2026-04-24"
        assert isinstance(r.get("risk_generated_at_utc"), str) and r.get("risk_generated_at_utc")
        assert isinstance(r.get("source_latest_signals_path"), str) and r.get("source_latest_signals_path")
        assert "latest_signals.csv" in r.get("source_latest_signals_path")


def test_cutoff_boundary_guard_violation_detected() -> None:
    rows = [
        {"ticker": "APP_LOW", "signal_date": "2026-04-24", "decision": "APPROVE", "reason": "NONE", "ranking_score": 0.5},
        {"ticker": "CAP_HIGH", "signal_date": "2026-04-24", "decision": "REJECT", "reason": "MAX_POSITIONS_REACHED", "ranking_score": 0.6},
    ]
    _apply_cutoff_boundary_guard(rows)
    assert rows[0]["cutoff_boundary_status"] == "violation"
    assert rows[1]["cutoff_boundary_status"] == "violation"
    assert float(rows[0]["cutoff_boundary_gap"]) > 0.0


def test_cutoff_boundary_guard_no_violation_when_equal(tmp_path) -> None:
    d = tmp_path / "st_cutoff_equal"
    d.mkdir()
    pd.DataFrame(
        [
            {"ticker": "A", "signal_date": "2026-04-24", "ranking_score": 0.5, "tier": 1},
            {"ticker": "B", "signal_date": "2026-04-24", "ranking_score": 0.5, "tier": 1},
            {"ticker": "C", "signal_date": "2026-04-24", "ranking_score": 0.5, "tier": 1},
        ]
    ).to_csv(d / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(d / "open_positions.csv", index=False)
    audit_path = d / "risk_cutoff_boundary_audit.json"
    rows, _ = write_latest_risk_checks(
        d,
        max_positions=1,
        risk_cfg={"enabled": False},
        trade_returns=[],
        audit_output_path=audit_path,
    )
    assert all(r.get("cutoff_boundary_status") in {"no_violation", "no_capacity_reject"} for r in rows)
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    assert payload["total_violation_count"] == 0


def test_cutoff_boundary_guard_no_capacity_reject(tmp_path) -> None:
    d = tmp_path / "st_cutoff_no_capacity"
    d.mkdir()
    pd.DataFrame(
        [
            {"ticker": "A", "signal_date": "2026-04-24", "ranking_score": 0.8, "tier": 1},
            {"ticker": "B", "signal_date": "2026-04-24", "ranking_score": 0.7, "tier": 1},
        ]
    ).to_csv(d / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(d / "open_positions.csv", index=False)
    rows, _ = write_latest_risk_checks(
        d,
        max_positions=5,
        risk_cfg={"enabled": False},
        trade_returns=[],
        audit_output_path=d / "risk_cutoff_boundary_audit.json",
    )
    assert all(r.get("cutoff_boundary_status") == "no_capacity_reject" for r in rows)


def test_cutoff_boundary_guard_missing_ranking_score_safe(tmp_path) -> None:
    d = tmp_path / "st_cutoff_missing_score"
    d.mkdir()
    pd.DataFrame(
        [
            {"ticker": "A", "signal_date": "2026-04-24", "tier": 1},
            {"ticker": "B", "signal_date": "2026-04-24", "tier": 1},
        ]
    ).to_csv(d / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(d / "open_positions.csv", index=False)
    rows, _ = write_latest_risk_checks(
        d,
        max_positions=1,
        risk_cfg={"enabled": False},
        trade_returns=[],
        audit_output_path=d / "risk_cutoff_boundary_audit.json",
    )
    # ranking_score yoksa _safe_float default 0 ile güvenli çalışır, status kolonları yazılmalı
    assert all("cutoff_boundary_status" in r for r in rows)


def test_cutoff_boundary_guard_no_signal_date_single_batch_note(tmp_path) -> None:
    d = tmp_path / "st_cutoff_no_signal_date"
    d.mkdir()
    pd.DataFrame(
        [
            {"ticker": "A", "ranking_score": 0.9, "tier": 1},
            {"ticker": "B", "ranking_score": 0.8, "tier": 1},
            {"ticker": "C", "ranking_score": 0.7, "tier": 1},
        ]
    ).to_csv(d / "latest_signals.csv", index=False)
    pd.DataFrame(columns=["ticker"]).to_csv(d / "open_positions.csv", index=False)
    audit_path = d / "risk_cutoff_boundary_audit.json"
    rows, _ = write_latest_risk_checks(
        d,
        max_positions=1,
        risk_cfg={"enabled": False},
        trade_returns=[],
        audit_output_path=audit_path,
    )
    assert all("__single_batch__" in str(r.get("cutoff_boundary_note", "")) or "single_batch" in str(r.get("cutoff_boundary_note", "")) for r in rows)
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    assert "__single_batch__" in payload.get("per_date_summary", {})
