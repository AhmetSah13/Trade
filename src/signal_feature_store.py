# -*- coding: utf-8 -*-
"""
Signal Snapshot / Feature Store Layer.

Her sinyal için özellik anlık görüntüsü ve yaşam döngüsü (risk → guardrail → execution → trade)
izlenebilir; sinyal bazlı analiz ve tekrarlanabilirlik için temel sağlar.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)

# Yaşam döngüsü aşamaları (en ileri aşama kaydedilir)
LIFECYCLE_SIGNAL_ONLY = "SIGNAL_ONLY"
LIFECYCLE_RISK_REJECTED = "RISK_REJECTED"
LIFECYCLE_GUARDRAIL_BLOCKED = "GUARDRAIL_BLOCKED"
LIFECYCLE_EXECUTION_FAILED = "EXECUTION_FAILED"
LIFECYCLE_GUARDRAIL_PASSED = "GUARDRAIL_PASSED"
LIFECYCLE_EXECUTED = "EXECUTED"
LIFECYCLE_OPEN_POSITION = "OPEN_POSITION"
LIFECYCLE_CLOSED_TRADE_LINKED = "CLOSED_TRADE_LINKED"

# Dosya adları
LATEST_SIGNAL_FEATURES_CSV = "latest_signal_features.csv"
SIGNAL_FEATURE_SNAPSHOTS_CSV = "signal_feature_snapshots.csv"
SIGNAL_OUTCOME_LINKS_CSV = "signal_outcome_links.csv"

# Snapshot'ta bulunacak minimum kolonlar
SNAPSHOT_COLUMNS = [
    "signal_id",
    "ticker",
    "signal_date",
    "strategy_name",
    "ranking_score",
    "raw_signal_flag",
    "signal_source",
    "position_weight",
    "risk_decision",
    "risk_reason",
    "guardrail_decision",
    "guardrail_reason",
    "execution_status",
    "execution_price_source",
    "match_notes",
    "lifecycle_stage_final",
    "snapshot_timestamp_utc",
]


def _str_na(v: Any) -> str:
    """Değeri string yap; None/NaN boş string."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    return str(v).strip()


def generate_signal_id(
    ticker: str,
    signal_date: Union[str, pd.Timestamp],
    strategy_name: str = "default",
    ranking_score: Union[float, str, None] = None,
) -> str:
    """
    Deterministik signal_id: ticker + signal_date + strategy_name + ranking_score hash.
    Aynı girdi her zaman aynı ID üretir.
    """
    d = _str_na(signal_date)
    if hasattr(d, "normalize"):
        d = str(pd.Timestamp(d).normalize().date()) if pd.notna(d) else ""
    else:
        d = str(pd.Timestamp(d).date()) if d else "" if isinstance(d, str) else str(d)
    r = _str_na(ranking_score) if ranking_score is not None else ""
    key = f"{_str_na(ticker)}|{d}|{_str_na(strategy_name)}|{r}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def merge_signal_lifecycle_status(
    base_df: pd.DataFrame,
    risk_df: Optional[pd.DataFrame] = None,
    guardrail_df: Optional[pd.DataFrame] = None,
    exec_df: Optional[pd.DataFrame] = None,
    open_df: Optional[pd.DataFrame] = None,
    trade_history_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Sinyal tabanlı DataFrame'e risk, guardrail, execution ve (opsiyonel) açık/kapanmış trade
    bilgisini birleştirir; lifecycle_stage_final atar.
    base_df en az ticker, signal_date içermeli; strategy_name varsa kullanılır.
    """
    if base_df.empty:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS + list(base_df.columns))

    out = base_df.copy()
    out["_ticker"] = out["ticker"].astype(str)
    out["_signal_date"] = pd.to_datetime(out["signal_date"], errors="coerce")
    out["_signal_date_str"] = out["_signal_date"].dt.strftime("%Y-%m-%d").fillna("")
    if "strategy_name" in out.columns:
        out["_strategy"] = out["strategy_name"].fillna("default").astype(str)
    else:
        out["_strategy"] = "default"

    # Risk: (ticker, strategy_name) ile eşleştir
    risk_decision = []
    risk_reason = []
    position_weight_assumed = []
    for _, r in out.iterrows():
        t, s = r["_ticker"], r["_strategy"]
        match = None
        if risk_df is not None and not risk_df.empty:
            rn = risk_df.get("strategy_name")
            if rn is None:
                rn = pd.Series("default", index=risk_df.index)
            m = (risk_df["ticker"].astype(str) == t) & (rn.fillna("default").astype(str) == s)
            if m.any():
                match = risk_df.loc[m].iloc[0]
        risk_decision.append(match["decision"] if match is not None and "decision" in match else None)
        risk_reason.append(match["reason"] if match is not None and "reason" in match else None)
        position_weight_assumed.append(
            match["position_weight_assumed"] if match is not None and "position_weight_assumed" in match else None
        )
    out["risk_decision"] = risk_decision
    out["risk_reason"] = risk_reason
    out["position_weight_assumed"] = position_weight_assumed

    # Guardrail: (ticker, signal_date) ile eşleştir
    guardrail_decision = []
    guardrail_reason = []
    for _, r in out.iterrows():
        t, d = r["_ticker"], r["_signal_date_str"]
        match = None
        if guardrail_df is not None and not guardrail_df.empty and "signal_date" in guardrail_df.columns:
            sd = pd.to_datetime(guardrail_df["signal_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
            m = (guardrail_df["ticker"].astype(str) == t) & (sd == d)
            if m.any():
                match = guardrail_df.loc[m].iloc[0]
        elif guardrail_df is not None and not guardrail_df.empty:
            m = guardrail_df["ticker"].astype(str) == t
            if m.any():
                match = guardrail_df.loc[m].iloc[0]
        guardrail_decision.append(match["guardrail_decision"] if match is not None and "guardrail_decision" in match else None)
        guardrail_reason.append(match["guardrail_reason"] if match is not None and "guardrail_reason" in match else None)
    out["guardrail_decision"] = guardrail_decision
    out["guardrail_reason"] = guardrail_reason

    # Execution: (ticker, signal_date, strategy_name) ile eşleştir
    execution_status = []
    execution_price_source = []
    for _, r in out.iterrows():
        t, d, s = r["_ticker"], r["_signal_date_str"], r["_strategy"]
        match = None
        if exec_df is not None and not exec_df.empty:
            ed = pd.to_datetime(exec_df["signal_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
            m = (
                (exec_df["ticker"].astype(str) == t)
                & (ed == d)
                & (exec_df.get("strategy_name", "default").fillna("default").astype(str) == s)
            )
            if m.any():
                match = exec_df.loc[m].iloc[0]
        execution_status.append(match["execution_status"] if match is not None and "execution_status" in match else None)
        execution_price_source.append(
            match["execution_price_source"] if match is not None and "execution_price_source" in match else None
        )
    out["execution_status"] = execution_status
    out["execution_price_source"] = execution_price_source

    # Lifecycle kuralları (en ileri aşama kazanır)
    def life_stage(row: pd.Series) -> str:
        risk_d = _str_na(row.get("risk_decision", "")).upper()
        guard_d = _str_na(row.get("guardrail_decision", "")).upper()
        exec_s = _str_na(row.get("execution_status", "")).upper()
        if risk_d and risk_d != "APPROVE":
            return LIFECYCLE_RISK_REJECTED
        if not risk_d:
            return LIFECYCLE_SIGNAL_ONLY
        if guard_d == "BLOCK":
            return LIFECYCLE_GUARDRAIL_BLOCKED
        if guard_d != "ALLOW":
            return LIFECYCLE_SIGNAL_ONLY
        if not exec_s:
            return LIFECYCLE_GUARDRAIL_PASSED
        if exec_s in ("FILLED", "PARTIAL_FILL"):
            return LIFECYCLE_EXECUTED
        return LIFECYCLE_EXECUTION_FAILED

    out["lifecycle_stage_final"] = out.apply(life_stage, axis=1)

    # Opsiyonel: açık pozisyon / kapanmış trade (EXECUTED olanlar için)
    if open_df is not None and not open_df.empty and "ticker" in open_df.columns:
        open_tickers = set(open_df["ticker"].astype(str).tolist())
        out["_in_open"] = out["_ticker"].isin(open_tickers)
        out.loc[out["_in_open"] & (out["lifecycle_stage_final"] == LIFECYCLE_EXECUTED), "lifecycle_stage_final"] = LIFECYCLE_OPEN_POSITION
        out = out.drop(columns=["_in_open"], errors="ignore")

    if trade_history_df is not None and not trade_history_df.empty and "ticker" in trade_history_df.columns:
        closed_tickers = set(trade_history_df["ticker"].astype(str).tolist())
        mask = out["lifecycle_stage_final"].isin([LIFECYCLE_EXECUTED, LIFECYCLE_OPEN_POSITION]) & out["_ticker"].isin(closed_tickers)
        out.loc[mask, "lifecycle_stage_final"] = LIFECYCLE_CLOSED_TRADE_LINKED

    out["snapshot_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    out["match_notes"] = ""
    out["raw_signal_flag"] = True
    out["signal_source"] = out["strategy_version"].fillna("v2") if "strategy_version" in out.columns else "v2"
    out["position_weight"] = out["position_weight_assumed"] if "position_weight_assumed" in out.columns else None
    for c in ("_ticker", "_signal_date", "_signal_date_str", "_strategy"):
        out = out.drop(columns=[c], errors="ignore")
    return out


def build_signal_feature_snapshot(
    sig_df: pd.DataFrame,
    risk_df: Optional[pd.DataFrame] = None,
    guardrail_df: Optional[pd.DataFrame] = None,
    exec_df: Optional[pd.DataFrame] = None,
    open_df: Optional[pd.DataFrame] = None,
    trade_history_df: Optional[pd.DataFrame] = None,
    regime_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Sinyal + risk + guardrail + execution (ve opsiyonel open/trade_history, regime) birleştirilerek
    tek bir snapshot DataFrame üretilir. regime_df verilirse signal_date için benchmark rejimi regime_label olarak eklenir.
    """
    if sig_df is None or sig_df.empty:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)

    if "ticker" not in sig_df.columns or "signal_date" not in sig_df.columns:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)

    merged = merge_signal_lifecycle_status(
        sig_df,
        risk_df=risk_df,
        guardrail_df=guardrail_df,
        exec_df=exec_df,
        open_df=open_df,
        trade_history_df=trade_history_df,
    )

    # signal_id ekle
    def make_id(r: pd.Series) -> str:
        return generate_signal_id(
            r.get("ticker"),
            r.get("signal_date"),
            r.get("strategy_name", "default"),
            r.get("ranking_score"),
        )

    merged["signal_id"] = merged.apply(make_id, axis=1)

    # regime_engine çıktısı: signal_date'e göre rejim etiketi (benchmark rejimi)
    if regime_df is not None and not regime_df.empty:
        try:
            from .regime_engine import get_regime_for_date
            regime_col = "combined_regime" if "combined_regime" in regime_df.columns else "trend_regime" if "trend_regime" in regime_df.columns else "regime_trend"
            merged["regime_label"] = merged["signal_date"].apply(
                lambda d: get_regime_for_date(d, regime_df, regime_col=regime_col)
            )
        except Exception:  # pylint: disable=broad-except
            merged["regime_label"] = None
    else:
        merged["regime_label"] = None

    # Kolon sırası: önce zorunlu alanlar, sonra diğer özellikler
    priority = [
        "signal_id", "ticker", "signal_date", "strategy_name", "ranking_score",
        "raw_signal_flag", "signal_source", "position_weight",
        "risk_decision", "risk_reason", "guardrail_decision", "guardrail_reason",
        "execution_status", "execution_price_source",
        "match_notes", "lifecycle_stage_final", "snapshot_timestamp_utc", "regime_label",
    ]
    priority_present = [c for c in priority if c in merged.columns]
    rest = [c for c in merged.columns if c not in priority_present]
    return merged[priority_present + rest]


def write_signal_feature_snapshot(
    snapshot_df: pd.DataFrame,
    state_dir: Union[Path, str],
    *,
    overwrite_latest: bool = True,
    append_history: bool = True,
) -> None:
    """
    latest_signal_features.csv (OVERWRITE) ve signal_feature_snapshots.csv (APPEND) yazar.
    snapshot_df boşsa latest'i boş schema ile overwrite eder; history'ye ekleme yapılmaz.
    """
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    if snapshot_df is None or snapshot_df.empty:
        pd.DataFrame(columns=SNAPSHOT_COLUMNS).to_csv(state_dir / LATEST_SIGNAL_FEATURES_CSV, index=False)
        logger.debug("Boş snapshot: latest_signal_features.csv sıfırlandı.")
        return
    if overwrite_latest:
        snapshot_df.to_csv(state_dir / LATEST_SIGNAL_FEATURES_CSV, index=False)
        logger.debug("latest_signal_features.csv yazıldı (OVERWRITE).")
    if append_history:
        hist_path = state_dir / SIGNAL_FEATURE_SNAPSHOTS_CSV
        if hist_path.exists() and hist_path.stat().st_size > 0:
            try:
                existing = pd.read_csv(hist_path)
                combined = pd.concat([existing, snapshot_df], ignore_index=True)
            except Exception:  # pylint: disable=broad-except
                combined = snapshot_df
        else:
            combined = snapshot_df
        combined.to_csv(hist_path, index=False)
        logger.debug("signal_feature_snapshots.csv güncellendi (APPEND).")


def load_signal_feature_snapshot(
    state_dir: Union[Path, str],
    which: str = "latest",
) -> pd.DataFrame:
    """
    which == "latest" → latest_signal_features.csv
    which == "history" → signal_feature_snapshots.csv
    """
    state_dir = Path(state_dir)
    if which == "latest":
        path = state_dir / LATEST_SIGNAL_FEATURES_CSV
    else:
        path = state_dir / SIGNAL_FEATURE_SNAPSHOTS_CSV
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    try:
        return pd.read_csv(path)
    except Exception:  # pylint: disable=broad-except
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)


def link_snapshot_to_trade_outcomes(
    snapshot_df: pd.DataFrame,
    open_df: Optional[pd.DataFrame] = None,
    trade_history_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Snapshot satırlarını açık pozisyon ve trade_history ile eşleştirir.
    Çıktı: signal_id, ticker, signal_date, trade_open_flag, trade_closed_flag, exit_reason, realized_return, realized_pnl.
    Mevcut değilse kolonlar null/False.
    """
    if snapshot_df is None or snapshot_df.empty:
        return pd.DataFrame(columns=[
            "signal_id", "ticker", "signal_date", "trade_open_flag", "trade_closed_flag",
            "exit_reason", "realized_return", "realized_pnl",
        ])

    out_cols = [
        "signal_id", "ticker", "signal_date", "strategy_name", "lifecycle_stage_final",
        "trade_open_flag", "trade_closed_flag", "exit_reason", "realized_return", "realized_pnl",
    ]
    rows: List[Dict[str, Any]] = []
    open_tickers = set()
    if open_df is not None and not open_df.empty and "ticker" in open_df.columns:
        open_tickers = set(open_df["ticker"].astype(str).tolist())

    closed_by_ticker: Dict[str, Dict[str, Any]] = {}
    if trade_history_df is not None and not trade_history_df.empty:
        for _, r in trade_history_df.iterrows():
            t = str(r.get("ticker", ""))
            closed_by_ticker[t] = {
                "exit_reason": r.get("exit_reason"),
                "realized_return": r.get("realized_return") or r.get("return_pct"),
                "realized_pnl": r.get("realized_pnl"),
            }

    for _, row in snapshot_df.iterrows():
        sid = row.get("signal_id")
        ticker = str(row.get("ticker", ""))
        signal_date = row.get("signal_date")
        strategy_name = row.get("strategy_name", "default")
        lifecycle = row.get("lifecycle_stage_final", "")
        trade_open = ticker in open_tickers
        closed = closed_by_ticker.get(ticker, {})
        trade_closed = bool(closed)
        rows.append({
            "signal_id": sid,
            "ticker": ticker,
            "signal_date": signal_date,
            "strategy_name": strategy_name,
            "lifecycle_stage_final": lifecycle,
            "trade_open_flag": trade_open,
            "trade_closed_flag": trade_closed,
            "exit_reason": closed.get("exit_reason") if trade_closed else None,
            "realized_return": closed.get("realized_return") if trade_closed else None,
            "realized_pnl": closed.get("realized_pnl") if trade_closed else None,
        })
    return pd.DataFrame(rows)[out_cols]


def build_and_write_signal_feature_snapshot(
    state_dir: Union[Path, str],
    *,
    sig_df: Optional[pd.DataFrame] = None,
    risk_df: Optional[pd.DataFrame] = None,
    guardrail_df: Optional[pd.DataFrame] = None,
    exec_df: Optional[pd.DataFrame] = None,
    open_df: Optional[pd.DataFrame] = None,
    trade_history_df: Optional[pd.DataFrame] = None,
    regime_df: Optional[pd.DataFrame] = None,
    regime_series_path: Optional[Union[Path, str]] = None,
    overwrite_latest: bool = True,
    append_history: bool = True,
    write_outcome_links: bool = False,
) -> Optional[pd.DataFrame]:
    """
    state_dir altındaki CSV'leri (varsa) okuyup snapshot oluşturur, yazar.
    regime_series_path verilirse market_regime_series.csv'den rejim yüklenip regime_label eklenir.
    """
    state_dir = Path(state_dir)
    try:
        if sig_df is None:
            sig_path = state_dir / "latest_signals.csv"
            sig_df = pd.read_csv(sig_path) if sig_path.exists() and sig_path.stat().st_size > 0 else pd.DataFrame()
        if sig_df.empty:
            write_signal_feature_snapshot(pd.DataFrame(columns=SNAPSHOT_COLUMNS), state_dir, overwrite_latest=True, append_history=False)
            return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
        if risk_df is None:
            rp = state_dir / "latest_risk_checks.csv"
            risk_df = pd.read_csv(rp) if rp.exists() and rp.stat().st_size > 0 else None
        if guardrail_df is None:
            gp = state_dir / "portfolio_guardrail_checks.csv"
            guardrail_df = pd.read_csv(gp) if gp.exists() and gp.stat().st_size > 0 else None
        if exec_df is None:
            ep = state_dir / "execution_log.csv"
            exec_df = pd.read_csv(ep) if ep.exists() and ep.stat().st_size > 0 else None
        if open_df is None:
            op = state_dir / "open_positions.csv"
            open_df = pd.read_csv(op) if op.exists() and op.stat().st_size > 0 else None
        if trade_history_df is None:
            tp = state_dir / "trade_history.csv"
            trade_history_df = pd.read_csv(tp) if tp.exists() and tp.stat().st_size > 0 else None
        if regime_df is None and regime_series_path:
            rp = Path(regime_series_path)
            if rp.exists() and rp.stat().st_size > 0:
                regime_df = pd.read_csv(rp)

        snapshot = build_signal_feature_snapshot(
            sig_df,
            risk_df=risk_df,
            guardrail_df=guardrail_df,
            exec_df=exec_df,
            open_df=open_df,
            trade_history_df=trade_history_df,
            regime_df=regime_df,
        )
        write_signal_feature_snapshot(snapshot, state_dir, overwrite_latest=overwrite_latest, append_history=append_history)
        if write_outcome_links and not snapshot.empty:
            links = link_snapshot_to_trade_outcomes(snapshot, open_df=open_df, trade_history_df=trade_history_df)
            if not links.empty:
                link_path = state_dir / SIGNAL_OUTCOME_LINKS_CSV
                if link_path.exists() and link_path.stat().st_size > 0:
                    existing = pd.read_csv(link_path)
                    links = pd.concat([existing, links], ignore_index=True)
                links.to_csv(link_path, index=False)
        return snapshot
    except Exception as e:  # pylint: disable=broad-except
        logger.warning("Signal feature snapshot atlandı: %s", e)
        return None
