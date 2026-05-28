# -*- coding: utf-8 -*-
"""
Outcome Engine.

Amaç:
- Execution sonrası outcome verisini tek, standart ve idempotent bir artefakta toplamak.
- Execution truth = execution_log.csv
- Outcome truth = state_dir/signal_outcomes.csv

Notlar:
- Core trading mantığını değiştirmez.
- Unified decision otoritesine dokunmaz; sadece sonuçları normalize eder.
- Kaynak dosyalar eksikse güvenli şekilde boş veya kısmi çıktı üretir.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import pandas as pd

from .signal_feature_store import generate_signal_id

logger = logging.getLogger(__name__)


OUTCOME_CSV = "signal_outcomes.csv"


SCHEMA_COLUMNS = [
    # Kimlik / bağlam
    "signal_id",
    "ticker",
    "signal_date",
    "signal_quality_band",
    # Execution truth
    "execution_status",
    "execution_date",
    "execution_price",
    "filled_qty",
    "fill_ratio",
    # Outcome
    "outcome_status",  # pending / realized / failed / no_execution
    "no_execution_reason",
    "global_block_reason",
    "edge_block_reason",
    "realized_return",
    "forward_return_1d",
    "forward_return_3d",
    "forward_return_5d",
    "mfe",
    "mae",
    "holding_days",
    "close_date",
    "close_price",
    "close_reason",
    # Sermaye / karar izleri
    "capital_multiplier",
    "final_capital",
    "unified_status",
    "adaptive_expand_state",
    "adaptive_expand_action",
    # Metaveri
    "source_run_id",
    "created_at_utc",
    "updated_at_utc",
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        logger.debug("CSV okunamadı %s: %s", path, exc)
        return pd.DataFrame()


def _safe_read_json(path: Path) -> Dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}


def _normalize_str(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    if s.lower() in {"nan", "none"}:
        return ""
    return s


def _truthy(x: Any) -> bool:
    if x is None:
        return False
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    return s in {"1", "true", "yes", "y", "on"}


def _build_risk_lookup(risk_df: pd.DataFrame) -> Dict[str, str]:
    if risk_df is None or risk_df.empty or "ticker" not in risk_df.columns:
        return {}
    dec_col = "decision" if "decision" in risk_df.columns else None
    if dec_col is None:
        return {}
    out: Dict[str, str] = {}
    for _, r in risk_df.iterrows():
        t = _normalize_str(r.get("ticker")).upper()
        d = _normalize_str(r.get(dec_col)).upper()
        if t:
            out[t] = d
    return out


def _build_order_lookup(order_df: pd.DataFrame) -> Dict[str, bool]:
    if order_df is None or order_df.empty or "ticker" not in order_df.columns:
        return {}
    out: Dict[str, bool] = {}
    for _, r in order_df.iterrows():
        t = _normalize_str(r.get("ticker")).upper()
        if t:
            out[t] = True
    return out


def _extract_unified_block_info(unified_decision: Mapping[str, Any]) -> Tuple[bool, bool]:
    if not unified_decision:
        return False, False
    final = unified_decision.get("final") if isinstance(unified_decision.get("final"), dict) else {}
    status = _normalize_str(final.get("status")).upper()
    is_global_block = status == "BLOCK"
    summ = unified_decision.get("summary") if isinstance(unified_decision.get("summary"), dict) else {}
    req = summ.get("requested_positions")
    try:
        requested_positions_zero = int(req) == 0
    except Exception:  # noqa: BLE001
        requested_positions_zero = False
    return is_global_block, requested_positions_zero


def _resolve_no_execution_reason(
    *,
    ticker: str,
    signal_date: Any,
    unified_decision: Mapping[str, Any],
    risk_lookup: Mapping[str, str],
    order_lookup: Mapping[str, bool],
    is_global_block: bool,
    requested_positions_zero: bool,
) -> Optional[str]:
    """
    Öncelik:
    1) global_block
    2) requested_positions_zero
    3) risk_rejected
    4) approved_but_not_selected
    5) no_order_created
    """
    _ = unified_decision
    _ = signal_date  # v1: lookup sadece ticker bazında; arayüz ileri uyumlu
    tk = _normalize_str(ticker).upper()

    if is_global_block:
        return "global_block"
    if requested_positions_zero:
        return "requested_positions_zero"
    if tk and _normalize_str(risk_lookup.get(tk)).upper() == "REJECT":
        return "risk_rejected"
    if tk and _normalize_str(risk_lookup.get(tk)).upper() == "APPROVE" and not _truthy(order_lookup.get(tk)):
        return "approved_but_not_selected"
    if tk and not _truthy(order_lookup.get(tk)):
        return "no_order_created"
    return None


def _collect_text_blobs(obj: Any, *, limit: int = 2000) -> str:
    """
    unified_decision.json gibi nested yapılardan güvenli bir şekilde metin çıkar.
    Amaç: zayıf sinyalleri sadece destekleyici olarak kullanmak.
    """
    parts: list[str] = []

    def _walk(x: Any) -> None:
        if len(parts) >= limit:
            return
        if x is None:
            return
        if isinstance(x, (str, int, float, bool)):
            s = _normalize_str(x)
            if s:
                parts.append(s)
            return
        if isinstance(x, dict):
            for k, v in x.items():
                ks = _normalize_str(k)
                if ks:
                    parts.append(ks)
                _walk(v)
            return
        if isinstance(x, (list, tuple, set)):
            for it in x:
                _walk(it)
            return

    try:
        _walk(obj)
    except Exception:  # noqa: BLE001
        return ""

    return " ".join(parts)[:50000]


def _extract_global_block_reason(unified_decision_payload: Dict[str, Any]) -> Optional[str]:
    """
    Öncelik:
    1) edge_block
    2) trading_control_pause
    3) risk_engine_halt
    4) drawdown_guard
    5) portfolio_guardrail_block
    6) global_block_unspecified
    """
    if not unified_decision_payload:
        return "global_block_unspecified"

    final = unified_decision_payload.get("final") if isinstance(unified_decision_payload.get("final"), dict) else {}
    status = _normalize_str(final.get("status")).upper()
    if status and status != "BLOCK":
        return None

    text = _collect_text_blobs(unified_decision_payload).lower()

    # 1) edge_block (daha güçlü sinyaller)
    edge = unified_decision_payload.get("intermediate", {}).get("edge") if isinstance(unified_decision_payload.get("intermediate"), dict) else {}
    if isinstance(edge, dict):
        os_ = _normalize_str(edge.get("overall_status")).lower()
        if os_ in {"do_not_trade", "block", "blocked"}:
            return "edge_block"
    if "edge" in text and ("do_not_trade" in text or "do not trade" in text or "edge_block" in text):
        return "edge_block"

    # 2) trading_control_pause
    tc = unified_decision_payload.get("intermediate", {}).get("trading_control") if isinstance(unified_decision_payload.get("intermediate"), dict) else {}
    if isinstance(tc, dict):
        if _truthy(tc.get("paused")) or _truthy(tc.get("pause")) or _truthy(tc.get("is_paused")):
            return "trading_control_pause"
        st = _normalize_str(tc.get("status")).lower()
        if st in {"paused", "pause", "halted"}:
            return "trading_control_pause"
    if "trading_control" in text and ("paused" in text or "pause" in text):
        return "trading_control_pause"
    if "kill_switch" in text and ("on" in text or "enabled" in text or "true" in text):
        return "trading_control_pause"

    # 3) risk_engine_halt
    risk = unified_decision_payload.get("intermediate", {}).get("risk") if isinstance(unified_decision_payload.get("intermediate"), dict) else {}
    if isinstance(risk, dict):
        if _truthy(risk.get("global_halt")) or _truthy(risk.get("halt")) or _truthy(risk.get("risk_halt")):
            return "risk_engine_halt"
        st = _normalize_str(risk.get("status")).lower()
        if st in {"halt", "halted", "block", "blocked"}:
            return "risk_engine_halt"
    if "risk_engine" in text and ("halt" in text or "halted" in text):
        return "risk_engine_halt"
    if "global_halt" in text or "risk_halt" in text:
        return "risk_engine_halt"

    # 4) drawdown_guard
    dd = unified_decision_payload.get("intermediate", {}).get("drawdown") if isinstance(unified_decision_payload.get("intermediate"), dict) else {}
    if isinstance(dd, dict):
        if _truthy(dd.get("blocked")) or _truthy(dd.get("halt")) or _truthy(dd.get("exceeded")):
            return "drawdown_guard"
        st = _normalize_str(dd.get("status")).lower()
        if st in {"block", "blocked", "halt", "halted", "exceeded"}:
            return "drawdown_guard"
    if "drawdown" in text and ("exceeded" in text or "halt" in text or "blocked" in text or "block" in text):
        return "drawdown_guard"

    # 5) portfolio_guardrail_block
    pf = unified_decision_payload.get("intermediate", {}).get("portfolio") if isinstance(unified_decision_payload.get("intermediate"), dict) else {}
    if isinstance(pf, dict):
        if _truthy(pf.get("all_blocked")) or _truthy(pf.get("guardrail_all_blocked")):
            return "portfolio_guardrail_block"
        st = _normalize_str(pf.get("status")).lower()
        if st in {"all_blocked", "blocked"}:
            return "portfolio_guardrail_block"
    if "guardrail" in text and ("all blocked" in text or "all_blocked" in text or "portfolio" in text and "blocked" in text):
        return "portfolio_guardrail_block"

    return "global_block_unspecified"


def _extract_edge_block_reason(unified_decision_payload: Dict[str, Any]) -> Optional[str]:
    """
    Öncelik:
    1) do_not_trade
    2) paper_only
    3) small_capital
    4) scale_disallowed
    5) edge_block_unspecified
    """
    if not unified_decision_payload:
        return "edge_block_unspecified"

    text = _collect_text_blobs(unified_decision_payload).lower()

    edge = {}
    try:
        inter = unified_decision_payload.get("intermediate") if isinstance(unified_decision_payload.get("intermediate"), dict) else {}
        if isinstance(inter, dict):
            edge = inter.get("edge") if isinstance(inter.get("edge"), dict) else {}
    except Exception:  # noqa: BLE001
        edge = {}

    if isinstance(edge, dict):
        os_ = _normalize_str(edge.get("overall_status")).lower()
        if os_ == "do_not_trade":
            return "do_not_trade"
        if os_ == "paper_only":
            return "paper_only"
        if os_ == "small_capital":
            return "small_capital"

        # Bazı şemalarda reason/notes olabilir
        rs = _normalize_str(edge.get("reason")).lower()
        if rs in {"do_not_trade", "paper_only", "small_capital"}:
            return rs

    # 1) do_not_trade (en güçlü)
    if "do_not_trade" in text or "do not trade" in text:
        return "do_not_trade"

    # 2) paper_only
    if "paper_only" in text or "paper only" in text or "paper-trade" in text or "paper trade" in text:
        return "paper_only"

    # 3) small_capital
    if "small_capital" in text or "small capital" in text:
        return "small_capital"
    if "capital_multiplier" in text and ("0.0" in text or "0,0" in text) and "small" in text:
        return "small_capital"

    # 4) scale_disallowed
    if "allow_position_increase" in text and ("false" in text or "0" in text):
        return "scale_disallowed"
    if "allow_new_trades" in text and ("true" in text or "1" in text) and ("increase" in text or "scale" in text) and ("false" in text or "disallow" in text):
        return "scale_disallowed"
    if "scale" in text and ("disallowed" in text or "not allowed" in text or "cannot" in text or "blocked" in text):
        return "scale_disallowed"

    return "edge_block_unspecified"


def _safe_to_date_series(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").dt.date


def _upper_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper()


def _lower_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def _ensure_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy() if df is not None else pd.DataFrame()
    for c in SCHEMA_COLUMNS:
        if c not in out.columns:
            out[c] = None
    out = out[SCHEMA_COLUMNS]

    # Tip normalizasyonu (idempotent upsert için kritik):
    # - date alanları: ISO string (YYYY-MM-DD) veya ""
    # - ticker/signal_id/outcome_status: string
    # Bu sayede mevcut CSV (string) ile yeni in-memory (date) çatışmaz.
    for c in (
        "ticker",
        "signal_id",
        "execution_status",
        "signal_quality_band",
        "outcome_status",
        "unified_status",
        "no_execution_reason",
        "global_block_reason",
        "edge_block_reason",
    ):
        if c in out.columns:
            out[c] = out[c].astype(str).where(out[c].notna(), None)
            # pandas "nan" stringlerini temizle
            out[c] = out[c].replace({"nan": None, "NaN": None})

    for c in ("signal_date", "execution_date", "close_date"):
        if c in out.columns:
            s = pd.to_datetime(out[c], errors="coerce")
            out[c] = s.dt.strftime("%Y-%m-%d")
            out[c] = out[c].where(out[c].notna(), None)

    for c in (
        "execution_price",
        "filled_qty",
        "fill_ratio",
        "realized_return",
        "forward_return_1d",
        "forward_return_3d",
        "forward_return_5d",
        "mfe",
        "mae",
        "holding_days",
        "close_price",
        "capital_multiplier",
        "final_capital",
    ):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    for c in ("created_at_utc", "updated_at_utc", "source_run_id", "close_reason", "adaptive_expand_state", "adaptive_expand_action"):
        if c in out.columns:
            out[c] = out[c].astype(str).where(out[c].notna(), None)
            out[c] = out[c].replace({"nan": None, "NaN": None})

    return out


def _build_composite_key(df: pd.DataFrame) -> pd.Series:
    """
    signal_id yoksa veya boşsa idempotency için composite key üret.
    Öncelik: ticker + signal_date + execution_date.
    """
    t = df.get("ticker", pd.Series([], dtype=str)).astype(str).str.upper()
    sd = pd.to_datetime(df.get("signal_date", pd.Series([], dtype=object)), errors="coerce").dt.strftime("%Y-%m-%d")
    ed = pd.to_datetime(df.get("execution_date", pd.Series([], dtype=object)), errors="coerce").dt.strftime("%Y-%m-%d")
    sd = sd.fillna("")
    ed = ed.fillna("")
    return (t.fillna("") + "|" + sd + "|" + ed).astype(str)


def _infer_outcome_status(row: Mapping[str, Any]) -> str:
    """
    outcome_status:
    - no_execution: execution_status boş/NaN
    - failed: execution_status FAILED_* veya SKIPPED
    - realized: realized_return veya close_date dolu
    - pending: execution başarılı ama close yok
    """
    ex = str(row.get("execution_status") or "").strip().upper()
    if not ex:
        return "no_execution"
    if ex.startswith("FAILED") or ex == "SKIPPED":
        return "failed"
    rr = row.get("realized_return")
    cd = row.get("close_date")
    if rr is not None and rr == rr:
        return "realized"
    if cd is not None and str(cd).strip():
        return "realized"
    return "pending"


def build_signal_outcomes(
    *,
    state_dir: Path,
    reports_dir: Optional[Path] = None,
    unified_position_decisions_path: Optional[Path] = None,
    source_run_id: Optional[str] = None,
) -> pd.DataFrame:
    """
    Kaynakları okuyup signal_outcomes tablosunu üretir.

    Öncelik:
    1) execution_log.csv (execution truth)
    2) unified_position_decisions.csv (signal band + sermaye + unified/adaptive alanlar)
    3) signal_feature_snapshots.csv (signal_id bağlama, strategy_name/ranking_score bağlamı)
    4) signal_outcome_links.csv (realized/forward/close info varsa)
    5) trade_history.csv (destekleyici close bilgisi; primary değil)
    """
    state_dir = Path(state_dir)
    reports_dir = Path(reports_dir) if reports_dir is not None else (Path(__file__).resolve().parent.parent / "reports")

    # -------- Ek girdiler: no_execution_reason sınıflaması (fail-safe) --------
    unified_decision = _safe_read_json(reports_dir / "unified_decision.json")
    is_global_block, requested_positions_zero = _extract_unified_block_info(unified_decision)
    global_block_reason = _extract_global_block_reason(unified_decision)
    edge_block_reason = _extract_edge_block_reason(unified_decision)
    risk_lookup = _build_risk_lookup(_safe_read_csv(state_dir / "latest_risk_checks.csv"))
    order_lookup = _build_order_lookup(_safe_read_csv(state_dir / "order_log.csv"))

    # -------- Unified position decisions (reports) --------
    if unified_position_decisions_path is None:
        unified_position_decisions_path = reports_dir / "unified_position_decisions.csv"
    uni_df = _safe_read_csv(Path(unified_position_decisions_path))
    if not uni_df.empty:
        uni_df = uni_df.copy()
        if "ticker" in uni_df.columns:
            uni_df["ticker"] = _upper_series(uni_df["ticker"])
        if "signal_date" in uni_df.columns:
            uni_df["signal_date"] = _safe_to_date_series(uni_df["signal_date"])
        else:
            uni_df["signal_date"] = None
        if "signal_quality_band" in uni_df.columns:
            uni_df["signal_quality_band"] = _lower_series(uni_df["signal_quality_band"])
        if "status" in uni_df.columns:
            uni_df["unified_status"] = uni_df["status"].astype(str)

    # -------- Feature snapshots (state_dir) --------
    feats_df = _safe_read_csv(state_dir / "signal_feature_snapshots.csv")
    if not feats_df.empty:
        feats_df = feats_df.copy()
        if "ticker" in feats_df.columns:
            feats_df["ticker"] = _upper_series(feats_df["ticker"])
        if "signal_date" in feats_df.columns:
            feats_df["signal_date"] = _safe_to_date_series(feats_df["signal_date"])
        if "snapshot_timestamp_utc" in feats_df.columns:
            feats_df["snapshot_timestamp_utc"] = pd.to_datetime(feats_df["snapshot_timestamp_utc"], errors="coerce")
            feats_df = feats_df.sort_values("snapshot_timestamp_utc").groupby(["ticker", "signal_date"], dropna=False).tail(1)

    # -------- Outcome links (state_dir) --------
    links_df = _safe_read_csv(state_dir / "signal_outcome_links.csv")
    if not links_df.empty:
        links_df = links_df.copy()
        if "ticker" in links_df.columns:
            links_df["ticker"] = _upper_series(links_df["ticker"])
        if "signal_date" in links_df.columns:
            links_df["signal_date"] = _safe_to_date_series(links_df["signal_date"])
        for c in ("realized_return", "forward_return_1d", "forward_return_3d", "forward_return_5d", "mfe", "mae"):
            if c in links_df.columns:
                links_df[c] = pd.to_numeric(links_df[c], errors="coerce")

    # -------- trade_history (state_dir, destekleyici) --------
    trade_df = _safe_read_csv(state_dir / "trade_history.csv")
    if not trade_df.empty:
        trade_df = trade_df.copy()
        if "ticker" in trade_df.columns:
            trade_df["ticker"] = _upper_series(trade_df["ticker"])
        if "exit_date" in trade_df.columns:
            trade_df["exit_date"] = _safe_to_date_series(trade_df["exit_date"])
        if "entry_date" in trade_df.columns:
            trade_df["entry_date"] = _safe_to_date_series(trade_df["entry_date"])
        if "realized_return" in trade_df.columns:
            trade_df["realized_return"] = pd.to_numeric(trade_df["realized_return"], errors="coerce")
        elif "return_pct" in trade_df.columns:
            trade_df["realized_return"] = pd.to_numeric(trade_df["return_pct"], errors="coerce")

    exec_df = _safe_read_csv(state_dir / "execution_log.csv")
    if exec_df.empty:
        # Execution truth yok: unified karar satırlarını "no_execution" olarak normalize et (varsa).
        if uni_df.empty or "ticker" not in uni_df.columns:
            # Unified karar da yoksa: en azından latest_signals üzerinden no_execution satırları üret.
            # Bu sayede signal_outcomes.csv header-only kalmaz (signal var ama execution yok senaryosu).
            sig_df = _safe_read_csv(state_dir / "latest_signals.csv")
            if sig_df.empty or "ticker" not in sig_df.columns:
                return _ensure_schema(pd.DataFrame())

            base = sig_df.copy()
            base["ticker"] = _upper_series(base["ticker"])
            if "signal_date" in base.columns:
                base["signal_date"] = _safe_to_date_series(base["signal_date"])
            else:
                base["signal_date"] = None

            if "signal_quality_band" in base.columns:
                base["signal_quality_band"] = _lower_series(base["signal_quality_band"])

            # Sermaye/unified alanları yok: None bırak (şema enforce edecek).
            base["execution_status"] = None
            base["execution_date"] = None
            base["execution_price"] = None
            base["filled_qty"] = None
            base["fill_ratio"] = None
            base["unified_status"] = None
            base["capital_multiplier"] = None
            base["final_capital"] = None
            base["adaptive_expand_state"] = None
            base["adaptive_expand_action"] = None

            # signal_id: varsa kullan, yoksa deterministic üret
            if "signal_id" not in base.columns:
                base["signal_id"] = None
            if base["signal_id"].isna().any():
                # strategy_name + ranking_score varsa daha iyi hash; yoksa default
                if "strategy_name" not in base.columns:
                    base["strategy_name"] = None
                if "ranking_score" not in base.columns:
                    base["ranking_score"] = None
                for i in range(len(base)):
                    if pd.isna(base.at[i, "signal_id"]) or not str(base.at[i, "signal_id"]).strip():
                        base.at[i, "signal_id"] = generate_signal_id(
                            str(base.at[i, "ticker"]),
                            str(base.at[i, "signal_date"]) if base.at[i, "signal_date"] is not None else "",
                            str(base.at[i, "strategy_name"] or "default"),
                            base.at[i, "ranking_score"] if "ranking_score" in base.columns else None,
                        )

            base["outcome_status"] = "no_execution"
            base["no_execution_reason"] = base.apply(
                lambda r: _resolve_no_execution_reason(
                    ticker=str(r.get("ticker") or ""),
                    signal_date=r.get("signal_date"),
                    unified_decision=unified_decision,
                    risk_lookup=risk_lookup,
                    order_lookup=order_lookup,
                    is_global_block=is_global_block,
                    requested_positions_zero=requested_positions_zero,
                ),
                axis=1,
            )
            base["global_block_reason"] = None
            base["edge_block_reason"] = None
            try:
                gb_mask = base["no_execution_reason"].astype(str).str.lower() == "global_block"
                if gb_mask.any():
                    base.loc[gb_mask, "global_block_reason"] = global_block_reason or "global_block_unspecified"
            except Exception:  # noqa: BLE001
                pass
            try:
                eb_mask = (
                    (base["no_execution_reason"].astype(str).str.lower() == "global_block")
                    & (base["global_block_reason"].astype(str).str.lower() == "edge_block")
                )
                if eb_mask.any():
                    base.loc[eb_mask, "edge_block_reason"] = edge_block_reason or "edge_block_unspecified"
            except Exception:  # noqa: BLE001
                pass
            now = _now_iso()
            base["source_run_id"] = source_run_id
            base["created_at_utc"] = now
            base["updated_at_utc"] = now
            return _ensure_schema(base)

        base = uni_df.copy()
        if "ticker" not in base.columns:
            return _ensure_schema(pd.DataFrame())
        if "signal_date" not in base.columns:
            base["signal_date"] = None
        base["execution_status"] = None
        base["execution_date"] = None
        base["execution_price"] = None
        base["filled_qty"] = None
        base["fill_ratio"] = None

        # signal_id bağlama
        if not feats_df.empty and "signal_id" in feats_df.columns:
            base = base.merge(
                feats_df[["ticker", "signal_date", "signal_id"]].dropna(subset=["ticker", "signal_date"]),
                on=["ticker", "signal_date"],
                how="left",
            )
        else:
            base["signal_id"] = None

        if base["signal_id"].isna().any():
            # Fallback: deterministic üret (strategy_name/ranking_score yoksa default)
            strat = None
            rk = None
            if not feats_df.empty:
                if "strategy_name" in feats_df.columns:
                    strat = feats_df[["ticker", "signal_date", "strategy_name"]]
                if "ranking_score" in feats_df.columns:
                    rk = feats_df[["ticker", "signal_date", "ranking_score"]]
            if strat is not None:
                base = base.merge(strat, on=["ticker", "signal_date"], how="left")
            if rk is not None:
                base = base.merge(rk, on=["ticker", "signal_date"], how="left")
            base["strategy_name"] = base.get("strategy_name")
            base["ranking_score"] = base.get("ranking_score")

            for i in range(len(base)):
                if pd.isna(base.at[i, "signal_id"]) or not str(base.at[i, "signal_id"]).strip():
                    base.at[i, "signal_id"] = generate_signal_id(
                        str(base.at[i, "ticker"]),
                        str(base.at[i, "signal_date"]) if base.at[i, "signal_date"] is not None else "",
                        str(base.at[i, "strategy_name"] or "default"),
                        base.at[i, "ranking_score"] if "ranking_score" in base.columns else None,
                    )

        # outcome links join (realized vs no_execution ayrımı için)
        if not links_df.empty:
            if "signal_id" in links_df.columns:
                links_df["signal_id"] = links_df["signal_id"].astype(str)
                base = base.merge(
                    links_df[
                        [c for c in ("signal_id", "realized_return", "exit_reason", "forward_return_1d", "forward_return_3d", "forward_return_5d", "mfe", "mae") if c in links_df.columns]
                    ],
                    on=["signal_id"],
                    how="left",
                )
            else:
                base = base.merge(
                    links_df[
                        [c for c in ("ticker", "signal_date", "realized_return", "exit_reason", "forward_return_1d", "forward_return_3d", "forward_return_5d", "mfe", "mae") if c in links_df.columns]
                    ],
                    on=["ticker", "signal_date"],
                    how="left",
                )

        # trade_history destek
        if not trade_df.empty:
            th = trade_df.sort_values(["exit_date"], na_position="last").groupby("ticker", dropna=False).tail(1)
            cols = [c for c in ("ticker", "exit_date", "exit_price", "exit_reason", "holding_days", "realized_return") if c in th.columns]
            if cols and "ticker" in cols:
                th2 = th[cols].rename(columns={"exit_date": "close_date", "exit_price": "close_price", "exit_reason": "close_reason"})
                base = base.merge(th2, on=["ticker"], how="left", suffixes=("", "_th"))
                if "realized_return_th" in base.columns:
                    base["realized_return"] = base["realized_return"].where(base["realized_return"].notna(), base["realized_return_th"])
                    base = base.drop(columns=["realized_return_th"], errors="ignore")

        if "exit_reason" in base.columns:
            base["close_reason"] = base.get("close_reason")
            base["close_reason"] = base["close_reason"].where(base["close_reason"].notna(), base["exit_reason"])
        else:
            base["close_reason"] = base.get("close_reason")

        if "close_date" not in base.columns:
            base["close_date"] = None
        if "close_price" not in base.columns:
            base["close_price"] = None
        if "holding_days" not in base.columns:
            base["holding_days"] = None

        base["outcome_status"] = base.apply(lambda r: _infer_outcome_status(r.to_dict()), axis=1)
        base["no_execution_reason"] = None
        base["global_block_reason"] = None
        base["edge_block_reason"] = None
        try:
            noex_mask = base["outcome_status"].astype(str).str.lower() == "no_execution"
            if noex_mask.any():
                base.loc[noex_mask, "no_execution_reason"] = base.loc[noex_mask].apply(
                    lambda r: _resolve_no_execution_reason(
                        ticker=str(r.get("ticker") or ""),
                        signal_date=r.get("signal_date"),
                        unified_decision=unified_decision,
                        risk_lookup=risk_lookup,
                        order_lookup=order_lookup,
                        is_global_block=is_global_block,
                        requested_positions_zero=requested_positions_zero,
                    ),
                    axis=1,
                )
        except Exception:  # noqa: BLE001
            pass
        try:
            gb_mask = base["no_execution_reason"].astype(str).str.lower() == "global_block"
            if gb_mask.any():
                base.loc[gb_mask, "global_block_reason"] = global_block_reason or "global_block_unspecified"
        except Exception:  # noqa: BLE001
            pass
        try:
            eb_mask = (
                (base["no_execution_reason"].astype(str).str.lower() == "global_block")
                & (base["global_block_reason"].astype(str).str.lower() == "edge_block")
            )
            if eb_mask.any():
                base.loc[eb_mask, "edge_block_reason"] = edge_block_reason or "edge_block_unspecified"
        except Exception:  # noqa: BLE001
            pass
        now = _now_iso()
        base["source_run_id"] = source_run_id
        base["created_at_utc"] = now
        base["updated_at_utc"] = now
        return _ensure_schema(base)

    exec_df = exec_df.copy()
    if "ticker" not in exec_df.columns:
        return _ensure_schema(pd.DataFrame())

    exec_df["ticker"] = _upper_series(exec_df["ticker"])
    if "signal_date" in exec_df.columns:
        exec_df["signal_date"] = _safe_to_date_series(exec_df["signal_date"])
    else:
        exec_df["signal_date"] = None

    # execution_date: actual_execution_date tercih; yoksa intended_execution_date
    if "actual_execution_date" in exec_df.columns:
        exec_df["_execution_date"] = _safe_to_date_series(exec_df["actual_execution_date"])
    elif "intended_execution_date" in exec_df.columns:
        exec_df["_execution_date"] = _safe_to_date_series(exec_df["intended_execution_date"])
    else:
        exec_df["_execution_date"] = None

    # execution_price: effective_fill_price -> fill_price -> raw_fill_price
    price_col = None
    for c in ("effective_fill_price", "fill_price", "raw_fill_price"):
        if c in exec_df.columns:
            price_col = c
            break
    if price_col:
        exec_df["_execution_price"] = pd.to_numeric(exec_df[price_col], errors="coerce")
    else:
        exec_df["_execution_price"] = None

    if "execution_status" in exec_df.columns:
        exec_df["_execution_status"] = exec_df["execution_status"].astype(str).str.strip().str.upper()
    else:
        exec_df["_execution_status"] = ""

    # filled_qty: filled_shares -> requested_shares; fill_ratio: PARTIAL ise oran, yoksa 1.0
    filled_qty = pd.to_numeric(exec_df.get("filled_shares"), errors="coerce") if "filled_shares" in exec_df.columns else pd.Series([None] * len(exec_df))
    req_qty = pd.to_numeric(exec_df.get("requested_shares"), errors="coerce") if "requested_shares" in exec_df.columns else pd.Series([None] * len(exec_df))
    exec_df["_filled_qty"] = filled_qty
    exec_df["_req_qty"] = req_qty
    exec_df["_fill_ratio"] = None
    try:
        partial_mask = exec_df["_execution_status"] == "PARTIAL_FILL"
        with pd.option_context("mode.use_inf_as_na", True):
            exec_df.loc[partial_mask, "_fill_ratio"] = (exec_df.loc[partial_mask, "_filled_qty"] / exec_df.loc[partial_mask, "_req_qty"]).astype(float)
    except Exception:  # noqa: BLE001
        pass
    exec_df.loc[exec_df["_execution_status"] == "FILLED", "_fill_ratio"] = 1.0

    # -------- Base outcome table: execution rows --------
    base = pd.DataFrame(
        {
            "ticker": exec_df["ticker"],
            "signal_date": exec_df["signal_date"],
            "execution_status": exec_df["_execution_status"],
            "execution_date": exec_df["_execution_date"],
            "execution_price": exec_df["_execution_price"],
            "filled_qty": exec_df["_filled_qty"],
            "fill_ratio": exec_df["_fill_ratio"],
        }
    )

    # signal_id: öncelik feature snapshot; yoksa deterministic generator (ticker + signal_date + strategy_name + ranking_score)
    # execution_log’da strategy_name/ranking_score varsa kullanarak üret, yoksa default.
    if not feats_df.empty and "signal_id" in feats_df.columns:
        base = base.merge(
            feats_df[["ticker", "signal_date", "signal_id"]].dropna(subset=["ticker", "signal_date"]),
            on=["ticker", "signal_date"],
            how="left",
        )
    else:
        base["signal_id"] = None

    if base["signal_id"].isna().any():
        strat = exec_df.get("strategy_name")
        if strat is None:
            strat = pd.Series(["default"] * len(exec_df))
        rk = exec_df.get("ranking_score")
        if rk is None:
            rk = pd.Series([None] * len(exec_df))

        def _make_id(i: int) -> str:
            return generate_signal_id(
                str(base.iloc[i]["ticker"]),
                str(base.iloc[i]["signal_date"]) if base.iloc[i]["signal_date"] is not None else "",
                str(strat.iloc[i]) if i < len(strat) else "default",
                rk.iloc[i] if i < len(rk) else None,
            )

        for i in range(len(base)):
            if pd.isna(base.at[i, "signal_id"]) or not str(base.at[i, "signal_id"]).strip():
                base.at[i, "signal_id"] = _make_id(i)

    # Unified decisions join: ticker+signal_date
    if not uni_df.empty and "ticker" in uni_df.columns:
        keep_cols = [
            "ticker",
            "signal_date",
            "signal_quality_band",
            "capital_multiplier",
            "final_capital",
            "unified_status",
            "adaptive_expand_state",
            "adaptive_expand_action",
        ]
        present = [c for c in keep_cols if c in uni_df.columns]
        base = base.merge(uni_df[present], on=["ticker", "signal_date"], how="left")
    else:
        base["signal_quality_band"] = None
        base["capital_multiplier"] = None
        base["final_capital"] = None
        base["unified_status"] = None
        base["adaptive_expand_state"] = None
        base["adaptive_expand_action"] = None

    # Outcome links join: signal_id tercih; yoksa ticker+signal_date
    if not links_df.empty:
        if "signal_id" in links_df.columns:
            links_df["signal_id"] = links_df["signal_id"].astype(str)
            base = base.merge(
                links_df[
                    [c for c in ("signal_id", "realized_return", "exit_reason", "forward_return_1d", "forward_return_3d", "forward_return_5d", "mfe", "mae") if c in links_df.columns]
                ],
                on=["signal_id"],
                how="left",
            )
        else:
            base = base.merge(
                links_df[
                    [c for c in ("ticker", "signal_date", "realized_return", "exit_reason", "forward_return_1d", "forward_return_3d", "forward_return_5d", "mfe", "mae") if c in links_df.columns]
                ],
                on=["ticker", "signal_date"],
                how="left",
            )

    # trade_history destek: close_date/price/reason/holding_days
    if not trade_df.empty:
        # Not: trade_history signal_date ile bire bir bağ kurmuyor; bu nedenle “best effort”.
        # Basit eşleme: ticker üzerinden en son exit kaydı.
        th = trade_df.sort_values(["exit_date"], na_position="last").groupby("ticker", dropna=False).tail(1)
        cols = []
        for c in ("ticker", "exit_date", "exit_price", "exit_reason", "holding_days", "realized_return"):
            if c in th.columns:
                cols.append(c)
        if cols and "ticker" in cols:
            th2 = th[cols].rename(
                columns={
                    "exit_date": "close_date",
                    "exit_price": "close_price",
                    "exit_reason": "close_reason",
                }
            )
            base = base.merge(th2, on=["ticker"], how="left", suffixes=("", "_th"))
            # realized_return: links yoksa trade_history’den doldur
            if "realized_return_th" in base.columns:
                base["realized_return"] = base["realized_return"].where(base["realized_return"].notna(), base["realized_return_th"])
                base = base.drop(columns=["realized_return_th"], errors="ignore")

    # close_reason: links exit_reason varsa onu tercih et; yoksa close_reason
    if "exit_reason" in base.columns:
        base["close_reason"] = base.get("close_reason")
        base["close_reason"] = base["close_reason"].where(base["close_reason"].notna(), base["exit_reason"])
    else:
        base["close_reason"] = base.get("close_reason")

    # close_date/close_price placeholder: links tarafında yoksa trade_history’den gelen (close_date/close_price)
    if "close_date" not in base.columns:
        base["close_date"] = None
    if "close_price" not in base.columns:
        base["close_price"] = None

    # holding_days: varsa trade_history’den; yoksa None
    if "holding_days" not in base.columns:
        base["holding_days"] = None

    # Outcome status
    base["outcome_status"] = base.apply(lambda r: _infer_outcome_status(r.to_dict()), axis=1)

    # no_execution_reason: sadece no_execution satırlarında set edilir
    base["no_execution_reason"] = None
    base["global_block_reason"] = None
    base["edge_block_reason"] = None
    try:
        noex_mask2 = base["outcome_status"].astype(str).str.lower() == "no_execution"
        if noex_mask2.any():
            base.loc[noex_mask2, "no_execution_reason"] = base.loc[noex_mask2].apply(
                lambda r: _resolve_no_execution_reason(
                    ticker=str(r.get("ticker") or ""),
                    signal_date=r.get("signal_date"),
                    unified_decision=unified_decision,
                    risk_lookup=risk_lookup,
                    order_lookup=order_lookup,
                    is_global_block=is_global_block,
                    requested_positions_zero=requested_positions_zero,
                ),
                axis=1,
            )
    except Exception:  # noqa: BLE001
        pass
    try:
        gb_mask2 = base["no_execution_reason"].astype(str).str.lower() == "global_block"
        if gb_mask2.any():
            base.loc[gb_mask2, "global_block_reason"] = global_block_reason or "global_block_unspecified"
    except Exception:  # noqa: BLE001
        pass
    try:
        eb_mask2 = (
            (base["no_execution_reason"].astype(str).str.lower() == "global_block")
            & (base["global_block_reason"].astype(str).str.lower() == "edge_block")
        )
        if eb_mask2.any():
            base.loc[eb_mask2, "edge_block_reason"] = edge_block_reason or "edge_block_unspecified"
    except Exception:  # noqa: BLE001
        pass

    # Metaveri timestamps
    now = _now_iso()
    base["source_run_id"] = source_run_id
    base["created_at_utc"] = now
    base["updated_at_utc"] = now

    # Şema uyumu
    out = _ensure_schema(base)
    return out


def maybe_update_existing_outcomes(
    *,
    existing_df: pd.DataFrame,
    new_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Idempotent upsert:
    - Primary key: signal_id (doluysa)
    - Fallback key: ticker+signal_date+execution_date composite
    - Aynı key varsa: yeni satır non-null alanlarla mevcutu günceller.
    """
    existing = _ensure_schema(existing_df if existing_df is not None else pd.DataFrame())
    new = _ensure_schema(new_df if new_df is not None else pd.DataFrame())
    if existing.empty:
        # Yeni veri kendi içinde duplicate içeriyorsa (örn. aynı execution satırı birden fazla kez),
        # idempotency için önce tekilleştir.
        nw = new.copy()
        nw["signal_id"] = nw["signal_id"].astype(str).fillna("")
        nw["_k"] = nw["signal_id"].where(nw["signal_id"].str.strip() != "", _build_composite_key(nw))
        nw = nw.drop_duplicates(subset=["_k"], keep="last").reset_index(drop=True)
        nw = nw.drop(columns=["_k"], errors="ignore")
        return _ensure_schema(nw)
    if new.empty:
        return existing

    ex = existing.copy()
    nw = new.copy()

    ex["signal_id"] = ex["signal_id"].astype(str).fillna("")
    nw["signal_id"] = nw["signal_id"].astype(str).fillna("")

    ex["_k"] = ex["signal_id"].where(ex["signal_id"].str.strip() != "", _build_composite_key(ex))
    nw["_k"] = nw["signal_id"].where(nw["signal_id"].str.strip() != "", _build_composite_key(nw))

    ex = ex.drop_duplicates(subset=["_k"], keep="last").set_index("_k")
    nw = nw.drop_duplicates(subset=["_k"], keep="last").set_index("_k")

    # Update: var olan indexlerde non-null alanlarla overwrite
    for k, row in nw.iterrows():
        if k in ex.index:
            for c in SCHEMA_COLUMNS:
                v = row.get(c)
                if v is None:
                    continue
                # pandas NaN kontrolü
                if isinstance(v, float) and v != v:
                    continue
                if (isinstance(v, str) and v.strip() == "") and (ex.at[k, c] is not None):
                    continue
                ex.at[k, c] = v
        else:
            ex.loc[k] = row

    out = ex.reset_index(drop=True)
    out = out.drop(columns=["_k"], errors="ignore")
    return _ensure_schema(out)


def write_signal_outcomes(
    *,
    state_dir: Path,
    outcomes_df: pd.DataFrame,
) -> Path:
    """
    state_dir/signal_outcomes.csv yazar (idempotent upsert ile).
    """
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / OUTCOME_CSV

    existing = _safe_read_csv(path)
    merged = maybe_update_existing_outcomes(existing_df=existing, new_df=outcomes_df)
    merged.to_csv(path, index=False)
    return path


def summarize_signal_outcomes(outcomes_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Monitoring/adaptive için kısa özet.
    """
    df = _ensure_schema(outcomes_df if outcomes_df is not None else pd.DataFrame())
    if df.empty:
        return {
            "total_rows": 0,
            "realized_count": 0,
            "pending_count": 0,
            "failed_count": 0,
            "no_execution_count": 0,
            "avg_realized_return": None,
            "avg_forward_return_1d": None,
            "avg_forward_return_3d": None,
            "avg_forward_return_5d": None,
            "expand_count": 0,
            "expand_realized_count": 0,
            "no_execution_reason_counts": {},
            "global_block_reason_counts": {},
            "edge_block_reason_counts": {},
        }

    st = df["outcome_status"].astype(str).str.strip().str.lower()
    realized = st == "realized"
    pending = st == "pending"
    failed = st == "failed"
    noex = st == "no_execution"

    rr = pd.to_numeric(df["realized_return"], errors="coerce")
    f1 = pd.to_numeric(df["forward_return_1d"], errors="coerce")
    f3 = pd.to_numeric(df["forward_return_3d"], errors="coerce")
    f5 = pd.to_numeric(df["forward_return_5d"], errors="coerce")

    band = df["signal_quality_band"].astype(str).str.strip().str.lower()
    is_expand = band == "expand"

    def _mean_or_none(s: pd.Series) -> Optional[float]:
        s2 = s.dropna()
        if s2.empty:
            return None
        return float(s2.mean())

    noex_counts: Dict[str, int] = {}
    if int(noex.sum()) > 0:
        try:
            s = df.loc[noex, "no_execution_reason"].astype(str) if "no_execution_reason" in df.columns else pd.Series([], dtype=str)
            s = s.replace({"nan": "", "None": ""}).astype(str)
            s = s[s.str.strip() != ""]
            noex_counts = {str(k): int(v) for k, v in s.value_counts().to_dict().items()}
        except Exception:  # noqa: BLE001
            noex_counts = {}

    gb_counts: Dict[str, int] = {}
    try:
        if "no_execution_reason" in df.columns and "global_block_reason" in df.columns:
            gb_mask = df["no_execution_reason"].astype(str).str.lower() == "global_block"
            if gb_mask.any():
                s2 = df.loc[gb_mask, "global_block_reason"].astype(str).replace({"nan": "", "None": ""})
                s2 = s2[s2.str.strip() != ""]
                gb_counts = {str(k): int(v) for k, v in s2.value_counts().to_dict().items()}
    except Exception:  # noqa: BLE001
        gb_counts = {}

    eb_counts: Dict[str, int] = {}
    try:
        if "global_block_reason" in df.columns and "edge_block_reason" in df.columns:
            eb_mask = df["global_block_reason"].astype(str).str.lower() == "edge_block"
            if eb_mask.any():
                s3 = df.loc[eb_mask, "edge_block_reason"].astype(str).replace({"nan": "", "None": ""})
                s3 = s3[s3.str.strip() != ""]
                eb_counts = {str(k): int(v) for k, v in s3.value_counts().to_dict().items()}
    except Exception:  # noqa: BLE001
        eb_counts = {}

    return {
        "total_rows": int(len(df)),
        "realized_count": int(realized.sum()),
        "pending_count": int(pending.sum()),
        "failed_count": int(failed.sum()),
        "no_execution_count": int(noex.sum()),
        "avg_realized_return": _mean_or_none(rr[realized]),
        "avg_forward_return_1d": _mean_or_none(f1),
        "avg_forward_return_3d": _mean_or_none(f3),
        "avg_forward_return_5d": _mean_or_none(f5),
        "expand_count": int(is_expand.sum()),
        "expand_realized_count": int((is_expand & realized).sum()),
        "no_execution_reason_counts": noex_counts,
        "global_block_reason_counts": gb_counts,
        "edge_block_reason_counts": eb_counts,
    }


def write_outcome_engine_summary(
    *,
    summary: Mapping[str, Any],
    reports_dir: Path,
    filename: str = "outcome_engine_summary.json",
) -> Path:
    """
    Küçük opsiyonel rapor: reports/outcome_engine_summary.json
    """
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / filename
    payload = dict(summary)
    payload["generated_at_utc"] = _now_iso()
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def build_no_execution_diagnostics(outcomes_df: pd.DataFrame) -> Dict[str, Any]:
    df = _ensure_schema(outcomes_df if outcomes_df is not None else pd.DataFrame())
    total_rows = int(len(df))
    if total_rows == 0:
        return {
            "generated_at_utc": _now_iso(),
            "total_rows": 0,
            "no_execution_rows": 0,
            "no_execution_ratio": 0.0,
            "reason_counts": {},
            "global_block_reason_counts": {},
            "edge_block_reason_counts": {},
            "top_tickers": [],
            "top_signal_dates": [],
            "examples": {},
        }

    st = df.get("outcome_status", pd.Series([], dtype=str)).astype(str).str.strip().str.lower()
    noex_mask = st == "no_execution"
    noex_df = df.loc[noex_mask].copy() if bool(noex_mask.any()) else df.iloc[0:0].copy()
    no_execution_rows = int(len(noex_df))
    ratio = float(no_execution_rows / total_rows) if total_rows > 0 else 0.0

    def _vc_dict(series: pd.Series) -> Dict[str, int]:
        if series is None:
            return {}
        try:
            s = series.astype(str).replace({"nan": "", "None": ""})
            s = s[s.str.strip() != ""]
            return {str(k): int(v) for k, v in s.value_counts().to_dict().items()}
        except Exception:  # noqa: BLE001
            return {}

    reason_counts = _vc_dict(noex_df.get("no_execution_reason")) if "no_execution_reason" in noex_df.columns else {}

    gb_counts: Dict[str, int] = {}
    try:
        if "no_execution_reason" in noex_df.columns and "global_block_reason" in noex_df.columns:
            gb_mask = noex_df["no_execution_reason"].astype(str).str.lower() == "global_block"
            gb_counts = _vc_dict(noex_df.loc[gb_mask, "global_block_reason"]) if bool(gb_mask.any()) else {}
    except Exception:  # noqa: BLE001
        gb_counts = {}

    eb_counts: Dict[str, int] = {}
    try:
        if "global_block_reason" in noex_df.columns and "edge_block_reason" in noex_df.columns:
            eb_mask = noex_df["global_block_reason"].astype(str).str.lower() == "edge_block"
            eb_counts = _vc_dict(noex_df.loc[eb_mask, "edge_block_reason"]) if bool(eb_mask.any()) else {}
    except Exception:  # noqa: BLE001
        eb_counts = {}

    top_tickers: list[Dict[str, Any]] = []
    if "ticker" in noex_df.columns:
        try:
            vc = noex_df["ticker"].astype(str).str.strip().replace({"nan": "", "None": ""})
            vc = vc[vc != ""].value_counts().head(10)
            top_tickers = [{"ticker": str(k), "count": int(v)} for k, v in vc.to_dict().items()]
        except Exception:  # noqa: BLE001
            top_tickers = []

    top_signal_dates: list[Dict[str, Any]] = []
    if "signal_date" in noex_df.columns:
        try:
            vc2 = noex_df["signal_date"].astype(str).str.strip().replace({"nan": "", "None": ""})
            vc2 = vc2[vc2 != ""].value_counts().head(10)
            top_signal_dates = [{"signal_date": str(k), "count": int(v)} for k, v in vc2.to_dict().items()]
        except Exception:  # noqa: BLE001
            top_signal_dates = []

    examples: Dict[str, Any] = {}
    if no_execution_rows > 0 and "no_execution_reason" in noex_df.columns:
        try:
            reasons = (
                noex_df["no_execution_reason"]
                .astype(str)
                .replace({"nan": "", "None": ""})
                .map(lambda x: x.strip())
            )
            uniq = [r for r in reasons.unique().tolist() if isinstance(r, str) and r.strip()]
            for r in uniq:
                sub = noex_df.loc[reasons == r]
                rows = []
                for _, row in sub.head(3).iterrows():
                    rows.append(
                        {
                            "ticker": row.get("ticker") if "ticker" in noex_df.columns else None,
                            "signal_date": row.get("signal_date") if "signal_date" in noex_df.columns else None,
                            "signal_id": row.get("signal_id") if "signal_id" in noex_df.columns else None,
                            "global_block_reason": row.get("global_block_reason") if "global_block_reason" in noex_df.columns else None,
                            "edge_block_reason": row.get("edge_block_reason") if "edge_block_reason" in noex_df.columns else None,
                        }
                    )
                examples[r] = rows
        except Exception:  # noqa: BLE001
            examples = {}

    return {
        "generated_at_utc": _now_iso(),
        "total_rows": total_rows,
        "no_execution_rows": no_execution_rows,
        "no_execution_ratio": float(ratio),
        "reason_counts": reason_counts,
        "global_block_reason_counts": gb_counts,
        "edge_block_reason_counts": eb_counts,
        "top_tickers": top_tickers,
        "top_signal_dates": top_signal_dates,
        "examples": examples,
    }


def write_no_execution_diagnostics(outcomes_df: pd.DataFrame, reports_dir: Path | str) -> Dict[str, Any]:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    payload = build_no_execution_diagnostics(outcomes_df)
    payload["generated_at_utc"] = _now_iso()
    path = reports_dir / "no_execution_diagnostics.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return payload


__all__ = [
    "OUTCOME_CSV",
    "SCHEMA_COLUMNS",
    "build_signal_outcomes",
    "maybe_update_existing_outcomes",
    "write_signal_outcomes",
    "summarize_signal_outcomes",
    "write_outcome_engine_summary",
    "build_no_execution_diagnostics",
    "write_no_execution_diagnostics",
]

