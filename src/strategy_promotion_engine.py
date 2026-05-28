from __future__ import annotations

"""
Strategy Promotion / Gating Engine (v1).

Amaç:
- Stratejilerin yaşam döngüsünde (research → candidate → paper → approved) deterministik,
  denetlenebilir kararlar üretmek.
- Araştırma kanıtı (edge skorları / senaryo özetleri) ile paper kanıtını (monitoring history,
  trade_history, equity curve) birleştirerek ad-hoc kararları azaltmak.

Bu modül:
- Harici API / ML / canlı broker içermez.
- Dosyalar eksikse crash etmez; "insufficient evidence" ile HOLD üretir ve nedenleri yazar.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import json
import math

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]


def _require_pandas() -> "pd":  # type: ignore[name-defined]
    if pd is None:  # pragma: no cover
        raise RuntimeError(
            "Bu modülü çalıştırmak için pandas gereklidir. "
            "Lütfen sanal ortamınızda pandas kurun (örn. `pip install pandas`)."
        )
    return pd


STAGE_REJECT = "REJECT"
STAGE_HOLD = "HOLD"
STAGE_CANDIDATE = "CANDIDATE"
STAGE_PROMOTE_TO_PAPER = "PROMOTE_TO_PAPER"
STAGE_KEEP_IN_PAPER = "KEEP_IN_PAPER"
STAGE_APPROVED = "APPROVED"
STAGE_DEMOTE = "DEMOTE"


@dataclass
class StrategyPromotionConfig:
    """Promosyon / gating eşiği ve ayarları (v1)."""

    # Research thresholds
    min_edge_score_for_candidate: float = 0.65
    min_edge_score_for_paper: float = 0.70
    min_return_score: float = 0.50
    min_risk_score: float = 0.40
    min_stability_score: float = 0.45
    min_walk_forward_score: float = 0.45
    min_regime_score: float = 0.45
    min_research_trades: int = 30
    max_research_drawdown: float = -0.35  # daha kötüsü otomatik fail

    # Paper thresholds
    min_paper_trades: int = 20
    min_paper_win_rate: float = 0.45
    min_paper_avg_return: float = -0.001  # paper negatif olsa bile çok hafif tolerans
    max_paper_drawdown: float = -0.20

    # Operational thresholds
    min_monitoring_days: int = 5
    max_recent_block_days: int = 3
    require_operational_cleanliness: bool = False

    # Deterioration / demotion
    demote_if_recent_win_rate_below: float = 0.35
    demote_if_drawdown_below: float = -0.25


def _safe_read_csv(path: Path) -> pd.DataFrame:
    _require_pandas()
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()  # type: ignore[union-attr]
    try:
        return pd.read_csv(path)  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        return pd.DataFrame()  # type: ignore[union-attr]


def _safe_float(val: Any, default: float = float("nan")) -> float:
    try:
        if val is None:
            return default
        v = float(val)
        if math.isnan(v):
            return default
        return v
    except (TypeError, ValueError):
        return default


def _clip01(x: float) -> float:
    if math.isnan(x):
        return 0.0
    return max(0.0, min(1.0, x))


def load_strategy_evidence(
    *,
    research_summary_csv: Optional[str | Path] = None,
    edge_ranking_csv: Optional[str | Path] = None,
    paper_state_dir: Optional[str | Path] = None,
    paper_strategy_name: str = "paper_default",
) -> Dict[str, Any]:
    """
    Dosyalardan kanıtları yükler (eksikse boş döner).

    Research tarafı:
    - edge_ranking.csv (varsa) veya scenario_runs_summary.csv
    Paper tarafı:
    - monitor_history.csv, trade_history.csv, daily_equity_curve.csv, risk_state_history.csv
    """
    evidence: Dict[str, Any] = {
        "research": {},
        "paper": {},
        "operational": {},
        "warnings": [],
    }

    # Research: edge ranking öncelikli
    if edge_ranking_csv is not None:
        p = Path(edge_ranking_csv)
        df = _safe_read_csv(p)
        if not df.empty:
            evidence["research"]["edge_ranking"] = df
        else:
            evidence["warnings"].append(f"edge_ranking_bos_veya_yok:{p}")

    if "edge_ranking" not in evidence["research"]:
        if research_summary_csv is not None:
            p = Path(research_summary_csv)
        else:
            p = Path("outputs/experiments/scenario_runs_summary.csv")
        df = _safe_read_csv(p)
        if not df.empty:
            evidence["research"]["scenario_runs_summary"] = df
        else:
            evidence["warnings"].append(f"scenario_runs_summary_bos_veya_yok:{p}")

    # Paper
    if paper_state_dir is not None:
        sdir = Path(paper_state_dir)
        evidence["paper"]["state_dir"] = str(sdir)
        evidence["paper"]["strategy_name"] = paper_strategy_name

        monitor_hist = _safe_read_csv(sdir / "monitor_history.csv")
        trade_hist = _safe_read_csv(sdir / "trade_history.csv")
        equity_curve = _safe_read_csv(sdir / "daily_equity_curve.csv")
        risk_hist = _safe_read_csv(sdir / "risk_state_history.csv")

        evidence["paper"]["monitor_history"] = monitor_hist
        evidence["paper"]["trade_history"] = trade_hist
        evidence["paper"]["daily_equity_curve"] = equity_curve
        evidence["paper"]["risk_state_history"] = risk_hist
    else:
        evidence["warnings"].append("paper_state_dir_yok:paper_kaniti_yok")

    return evidence


def _extract_research_rows(evidence: Dict[str, Any]) -> pd.DataFrame:
    _require_pandas()
    """
    Research kanıtını normalize bir tabloya indirger.
    En iyi durum: edge_ranking.csv (edge_score + alt skorlar).
    Fallback: scenario_runs_summary.csv (kısıtlı metriklerle).
    """
    research = evidence.get("research", {})
    if "edge_ranking" in research:
        df = research["edge_ranking"].copy()
        # Beklenen kolonlar zaten: edge_score, return_score, risk_score, stability_score, walk_forward_score, regime_score
        # Ek olarak total_trades, max_drawdown gibi alanlar edge_ranking içinde yoksa join edilemez; v1'de direkt kullanıyoruz.
        return df

    if "scenario_runs_summary" in research:
        df = research["scenario_runs_summary"].copy()
        # scenario_runs_summary içinde edge_score yok; basit bir pseudo edge_score üretelim
        # (mevcut metriklerle deterministik):
        # - excess_return_vs_spy (iyi)
        # - max_drawdown (az negatif iyi)
        # - discovery/validation tutarlılığı (varsa)
        if "excess_return_vs_spy" in df.columns:
            excess = df["excess_return_vs_spy"].astype(float)
        else:
            excess = pd.Series([0.0] * len(df))
        if "max_drawdown" in df.columns:
            mdd = df["max_drawdown"].astype(float)
        else:
            mdd = pd.Series([0.0] * len(df))

        # Normalize: excess için 0.2 iyi, mdd için -0.25 iyi
        excess_score = (excess / 0.20).clip(lower=0.0, upper=1.0)
        risk_score = (1.0 - (mdd.abs() / 0.25)).clip(lower=0.0, upper=1.0)

        wf = pd.Series([0.5] * len(df))
        if "discovery_cumulative_return" in df.columns and "validation_cumulative_return" in df.columns:
            disc = df["discovery_cumulative_return"].astype(float)
            val = df["validation_cumulative_return"].astype(float)
            gap = (disc - val).abs()
            wf = (1.0 - (gap / 0.10)).clip(lower=0.0, upper=1.0)

        edge_score = (0.5 * excess_score + 0.3 * risk_score + 0.2 * wf).clip(lower=0.0, upper=1.0)
        df["edge_score"] = edge_score
        # Alt skor placeholder
        df["return_score"] = excess_score
        df["risk_score"] = risk_score
        df["stability_score"] = 0.5
        df["walk_forward_score"] = wf
        df["regime_score"] = 0.5

        return df

    return pd.DataFrame()


def _paper_metrics_from_state(
    evidence: Dict[str, Any],
    cfg: StrategyPromotionConfig,
) -> Dict[str, Any]:
    paper = evidence.get("paper", {})
    monitor_hist = paper.get("monitor_history")
    trade_hist = paper.get("trade_history")
    equity_curve = paper.get("daily_equity_curve")
    risk_hist = paper.get("risk_state_history")

    # Monitoring days
    monitoring_days = int(len(monitor_hist)) if isinstance(monitor_hist, pd.DataFrame) and not monitor_hist.empty else 0

    # Paper trades
    paper_trades = 0
    paper_win_rate = None
    paper_avg_return = None
    if isinstance(trade_hist, pd.DataFrame) and not trade_hist.empty:
        col = "realized_return" if "realized_return" in trade_hist.columns else "return_pct" if "return_pct" in trade_hist.columns else None
        if col is not None:
            rets = trade_hist[col].astype(float).tolist()
            paper_trades = len(rets)
            if rets:
                paper_win_rate = sum(1 for r in rets if r > 0) / len(rets)
                paper_avg_return = sum(rets) / len(rets)

    # Equity drawdown
    paper_drawdown = None
    paper_cum_return = None
    latest_equity = None
    if isinstance(equity_curve, pd.DataFrame) and not equity_curve.empty and "equity" in equity_curve.columns:
        eq = equity_curve["equity"].astype(float).reset_index(drop=True)
        latest_equity = float(eq.iloc[-1])
        paper_cum_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0) if len(eq) >= 2 and eq.iloc[0] != 0 else None
        run_max = eq.cummax()
        dd = (eq - run_max) / run_max.replace(0, float("nan"))
        paper_drawdown = float(dd.min())

    # Risk BLOCK sayısı (son N gün)
    recent_block_days = 0
    if isinstance(risk_hist, pd.DataFrame) and not risk_hist.empty and "risk_decision" in risk_hist.columns:
        last_n = risk_hist.tail(cfg.min_monitoring_days)
        recent_block_days = int((last_n["risk_decision"].astype(str).str.upper() == "BLOCK").sum())

    return {
        "monitoring_days": monitoring_days,
        "paper_trades": paper_trades,
        "paper_win_rate": paper_win_rate,
        "paper_avg_return": paper_avg_return,
        "paper_drawdown": paper_drawdown,
        "paper_cumulative_return": paper_cum_return,
        "latest_equity": latest_equity,
        "recent_block_days": recent_block_days,
    }


def score_strategy_lifecycle(
    research_row: pd.Series,
    paper_metrics: Optional[Dict[str, Any]],
    cfg: StrategyPromotionConfig,
) -> Dict[str, Any]:
    """
    Tek bir strateji/parametre satırı için research + paper + operational pass bayrakları ve skor üretir.
    """
    reasons: List[str] = []

    edge_score = _safe_float(research_row.get("edge_score"), float("nan"))
    return_score = _safe_float(research_row.get("return_score"), float("nan"))
    risk_score = _safe_float(research_row.get("risk_score"), float("nan"))
    stability_score = _safe_float(research_row.get("stability_score"), float("nan"))
    wf_score = _safe_float(research_row.get("walk_forward_score"), float("nan"))
    regime_score = _safe_float(research_row.get("regime_score"), float("nan"))

    total_trades = int(_safe_float(research_row.get("total_trades"), 0.0))
    max_dd = _safe_float(research_row.get("max_drawdown"), float("nan"))

    # Research pass
    research_pass = True
    if math.isnan(edge_score) or edge_score < cfg.min_edge_score_for_candidate:
        research_pass = False
        reasons.append("research_edge_score_yetersiz")
    if not math.isnan(return_score) and return_score < cfg.min_return_score:
        research_pass = False
        reasons.append("research_return_score_yetersiz")
    if not math.isnan(risk_score) and risk_score < cfg.min_risk_score:
        research_pass = False
        reasons.append("research_risk_score_yetersiz")
    if not math.isnan(stability_score) and stability_score < cfg.min_stability_score:
        research_pass = False
        reasons.append("research_stability_score_yetersiz")
    if not math.isnan(wf_score) and wf_score < cfg.min_walk_forward_score:
        research_pass = False
        reasons.append("research_walk_forward_score_yetersiz")
    if not math.isnan(regime_score) and regime_score < cfg.min_regime_score:
        research_pass = False
        reasons.append("research_regime_score_yetersiz")
    if total_trades and total_trades < cfg.min_research_trades:
        research_pass = False
        reasons.append("research_trade_sayisi_yetersiz")
    if not math.isnan(max_dd) and max_dd < cfg.max_research_drawdown:
        research_pass = False
        reasons.append("research_drawdown_cok_derin")

    # Paper pass
    paper_pass = False
    operational_pass = False
    next_required: List[str] = []

    if paper_metrics is None:
        next_required.append("paper_kaniti_yok")
        # operational da yok kabul
    else:
        monitoring_days = int(paper_metrics.get("monitoring_days", 0))
        recent_block_days = int(paper_metrics.get("recent_block_days", 0))

        # operational
        operational_pass = monitoring_days >= cfg.min_monitoring_days
        if not operational_pass:
            next_required.append("monitoring_days_yetersiz")
        if recent_block_days > cfg.max_recent_block_days:
            operational_pass = False
            reasons.append("son_gunlerde_cok_fazla_BLOCK")

        # paper quality
        paper_trades = int(paper_metrics.get("paper_trades", 0))
        paper_win_rate = paper_metrics.get("paper_win_rate")
        paper_avg_return = paper_metrics.get("paper_avg_return")
        paper_dd = paper_metrics.get("paper_drawdown")

        if paper_trades < cfg.min_paper_trades:
            next_required.append("paper_trade_sayisi_yetersiz")
        else:
            # eşikler
            pass_flags = []
            if paper_win_rate is None or float(paper_win_rate) < cfg.min_paper_win_rate:
                pass_flags.append(False)
                reasons.append("paper_win_rate_yetersiz")
            else:
                pass_flags.append(True)
            if paper_avg_return is None or float(paper_avg_return) < cfg.min_paper_avg_return:
                pass_flags.append(False)
                reasons.append("paper_avg_return_yetersiz")
            else:
                pass_flags.append(True)
            if paper_dd is None or float(paper_dd) < cfg.max_paper_drawdown:
                pass_flags.append(False)
                reasons.append("paper_drawdown_cok_derin")
            else:
                pass_flags.append(True)
            paper_pass = all(pass_flags) if pass_flags else False

    # Promotion score (0–1): research ağırlıklı, paper varsa ek bonus
    base = _clip01(edge_score) if not math.isnan(edge_score) else 0.0
    paper_bonus = 0.15 if paper_pass else 0.0
    op_bonus = 0.05 if operational_pass else 0.0
    promo_score = _clip01(base + paper_bonus + op_bonus)

    return {
        "promotion_score": promo_score,
        "research_pass_flag": research_pass,
        "paper_pass_flag": paper_pass,
        "operational_pass_flag": operational_pass,
        "decision_reasons": sorted(set(reasons)) if reasons else ["ok"],
        "next_required_evidence": sorted(set(next_required)) if next_required else [],
    }


def decide_promotion_stage(
    lifecycle_score: Dict[str, Any],
    research_row: pd.Series,
    paper_metrics: Optional[Dict[str, Any]],
    cfg: StrategyPromotionConfig,
) -> str:
    """
    Yaşam döngüsü stage kararını deterministik olarak üretir.
    """
    research_pass = bool(lifecycle_score.get("research_pass_flag"))
    paper_pass = bool(lifecycle_score.get("paper_pass_flag"))
    operational_pass = bool(lifecycle_score.get("operational_pass_flag"))

    edge_score = _safe_float(research_row.get("edge_score"), float("nan"))

    if not research_pass:
        # Yetersiz research kanıtı: REJECT (ama evidence eksikse HOLD'a düş)
        if math.isnan(edge_score):
            return STAGE_HOLD
        return STAGE_REJECT

    # Research güçlü ama paper yoksa → PROMOTE_TO_PAPER / CANDIDATE
    if paper_metrics is None:
        # Paper'a çıkmak için daha yüksek edge eşiği
        if not math.isnan(edge_score) and edge_score >= cfg.min_edge_score_for_paper:
            return STAGE_PROMOTE_TO_PAPER
        return STAGE_CANDIDATE

    # Paper var ama yeterli değil → KEEP_IN_PAPER veya HOLD
    if not paper_pass or not operational_pass:
        return STAGE_KEEP_IN_PAPER

    # Paper + research geçildi → APPROVED
    return STAGE_APPROVED


def evaluate_strategy_promotion(
    *,
    research_summary_csv: Optional[str | Path] = None,
    edge_ranking_csv: Optional[str | Path] = None,
    paper_state_dir: Optional[str | Path] = None,
    paper_strategy_name: str = "paper_default",
    cfg: Optional[StrategyPromotionConfig] = None,
    top_n: int = 30,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    _require_pandas()
    """
    Tüm strateji/parametre satırlarını değerlendirir ve stage + karar alanlarını ekler.
    Döndürür:
    - summary_df: strategy_promotion_summary.csv formatında DataFrame
    - meta: rapor için özet ve uyarılar
    """
    cfg = cfg or StrategyPromotionConfig()
    evidence = load_strategy_evidence(
        research_summary_csv=research_summary_csv,
        edge_ranking_csv=edge_ranking_csv,
        paper_state_dir=paper_state_dir,
        paper_strategy_name=paper_strategy_name,
    )

    research_df = _extract_research_rows(evidence)
    if research_df.empty:
        # tamamen evidence yoksa
        out = pd.DataFrame(
            [
                {
                    "strategy_name": paper_strategy_name,
                    "lifecycle_stage": STAGE_HOLD,
                    "promotion_decision": STAGE_HOLD,
                    "promotion_score": 0.0,
                    "research_pass_flag": False,
                    "paper_pass_flag": False,
                    "operational_pass_flag": False,
                    "decision_reasons": "insufficient_research_evidence",
                    "next_required_evidence": "scenario_runs_summary_or_edge_ranking_gerekli",
                }
            ]
        )
        return out, {"warnings": evidence.get("warnings", [])}

    # Paper metrikleri (tek paper state dir → tek strateji kanıtı; v1)
    paper_metrics = None
    if paper_state_dir is not None:
        paper_metrics = _paper_metrics_from_state(evidence, cfg)

    rows: List[Dict[str, Any]] = []
    # En iyi top_n research satırını değerlendir (deterministik: edge_score varsa ona göre)
    df_eval = research_df.copy()
    if "edge_score" in df_eval.columns:
        df_eval = df_eval.sort_values("edge_score", ascending=False)
    df_eval = df_eval.head(int(top_n)).reset_index(drop=True)

    for _, r in df_eval.iterrows():
        lifecycle = score_strategy_lifecycle(r, paper_metrics, cfg)
        stage = decide_promotion_stage(lifecycle, r, paper_metrics, cfg)

        strategy_name = str(r.get("experiment_name") or r.get("strategy_name") or r.get("scenario_name") or r.get("strategy_mode") or "unknown")

        rows.append(
            {
                "strategy_name": strategy_name,
                "params": json.dumps(
                    {
                        "ticker_file": r.get("ticker_file"),
                        "period": r.get("period"),
                        "strategy_mode": r.get("strategy_mode"),
                        "holding_days": r.get("holding_days"),
                        "stop_loss": r.get("stop_loss"),
                        "breakout_lookback": r.get("breakout_lookback"),
                        "volume_spike_multiplier": r.get("volume_spike_multiplier"),
                    },
                    ensure_ascii=False,
                ),
                "lifecycle_stage": stage,
                "promotion_decision": stage,
                "promotion_score": float(lifecycle["promotion_score"]),
                "research_pass_flag": bool(lifecycle["research_pass_flag"]),
                "paper_pass_flag": bool(lifecycle["paper_pass_flag"]),
                "operational_pass_flag": bool(lifecycle["operational_pass_flag"]),
                "decision_reasons": ";".join(lifecycle["decision_reasons"]),
                "next_required_evidence": ";".join(lifecycle["next_required_evidence"]),
                "edge_score": _safe_float(r.get("edge_score"), float("nan")),
                "return_score": _safe_float(r.get("return_score"), float("nan")),
                "risk_score": _safe_float(r.get("risk_score"), float("nan")),
                "stability_score": _safe_float(r.get("stability_score"), float("nan")),
                "walk_forward_score": _safe_float(r.get("walk_forward_score"), float("nan")),
                "regime_score": _safe_float(r.get("regime_score"), float("nan")),
                "total_trades": int(_safe_float(r.get("total_trades"), 0.0)),
                "max_drawdown": _safe_float(r.get("max_drawdown"), float("nan")),
                # paper snapshot
                "paper_trades": (paper_metrics or {}).get("paper_trades") if paper_metrics else None,
                "paper_win_rate": (paper_metrics or {}).get("paper_win_rate") if paper_metrics else None,
                "paper_avg_return": (paper_metrics or {}).get("paper_avg_return") if paper_metrics else None,
                "paper_drawdown": (paper_metrics or {}).get("paper_drawdown") if paper_metrics else None,
                "monitoring_days": (paper_metrics or {}).get("monitoring_days") if paper_metrics else None,
                "recent_block_days": (paper_metrics or {}).get("recent_block_days") if paper_metrics else None,
            }
        )

    out_df = pd.DataFrame(rows)

    meta = {
        "warnings": evidence.get("warnings", []),
        "paper_state_dir": str(paper_state_dir) if paper_state_dir is not None else None,
        "top_n_evaluated": int(len(out_df)),
    }
    return out_df, meta


def _render_promotion_report_md(df: pd.DataFrame, meta: Dict[str, Any], cfg: StrategyPromotionConfig) -> str:
    _require_pandas()
    if df.empty:
        return "# Strategy Promotion Report\n\nVeri yok."

    def _top(section_df: pd.DataFrame, n: int = 10) -> List[str]:
        lines: List[str] = []
        sub = section_df.head(n)
        if sub.empty:
            lines.append("*Yok.*")
            return lines
        lines.append("| strategy_name | stage | edge_score | promotion_score | paper_trades | paper_win_rate | paper_drawdown | reasons |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        for _, r in sub.iterrows():
            lines.append(
                "| {name} | {stage} | {edge:.2f} | {ps:.2f} | {pt} | {pwr} | {pdd} | {reasons} |".format(
                    name=str(r.get("strategy_name")),
                    stage=str(r.get("lifecycle_stage")),
                    edge=_safe_float(r.get("edge_score"), float("nan")),
                    ps=_safe_float(r.get("promotion_score"), 0.0),
                    pt=int(_safe_float(r.get("paper_trades"), 0.0)) if r.get("paper_trades") is not None else 0,
                    pwr=f"{_safe_float(r.get('paper_win_rate'), float('nan')):.2%}" if r.get("paper_win_rate") is not None else "—",
                    pdd=f"{_safe_float(r.get('paper_drawdown'), float('nan')):.2%}" if r.get("paper_drawdown") is not None else "—",
                    reasons=str(r.get("decision_reasons", ""))[:120],
                )
            )
        return lines

    promote = df[df["lifecycle_stage"] == STAGE_PROMOTE_TO_PAPER].sort_values("promotion_score", ascending=False)
    keep = df[df["lifecycle_stage"] == STAGE_KEEP_IN_PAPER].sort_values("promotion_score", ascending=False)
    approved = df[df["lifecycle_stage"] == STAGE_APPROVED].sort_values("promotion_score", ascending=False)
    rejected = df[df["lifecycle_stage"] == STAGE_REJECT].sort_values("promotion_score", ascending=False)
    hold = df[df["lifecycle_stage"] == STAGE_HOLD].sort_values("promotion_score", ascending=False)

    lines: List[str] = [
        "# Strategy Promotion Report (v1)",
        "",
        "## 1. Konfigürasyon (özet)",
        "",
        f"- min_edge_score_for_candidate: {cfg.min_edge_score_for_candidate:.2f}",
        f"- min_edge_score_for_paper: {cfg.min_edge_score_for_paper:.2f}",
        f"- min_paper_trades: {cfg.min_paper_trades}",
        f"- min_paper_win_rate: {cfg.min_paper_win_rate:.2%}",
        f"- max_paper_drawdown: {cfg.max_paper_drawdown:.2%}",
        f"- min_monitoring_days: {cfg.min_monitoring_days}",
        f"- max_recent_block_days: {cfg.max_recent_block_days}",
        "",
        "## 2. Promotion-ready (PROMOTE_TO_PAPER)",
        "",
        *(_top(promote, 10)),
        "",
        "## 3. Paper'da kalsın (KEEP_IN_PAPER)",
        "",
        *(_top(keep, 10)),
        "",
        "## 4. Approved",
        "",
        *(_top(approved, 10)),
        "",
        "## 5. Rejected",
        "",
        *(_top(rejected, 10)),
        "",
        "## 6. Hold (kanıt yetersiz / operasyonel blokaj)",
        "",
        *(_top(hold, 10)),
        "",
        "## 7. Uyarılar",
        "",
    ]
    warns = meta.get("warnings", []) or []
    if not warns:
        lines.append("- Uyarı yok.")
    else:
        for w in warns:
            lines.append(f"- {w}")
    lines.append("")

    lines.append("## 8. Önerilen sonraki aksiyonlar")
    lines.append("")
    if not promote.empty:
        lines.append("- `PROMOTE_TO_PAPER` olan stratejiler için paper trading başlatıp minimum trade sayısına ulaşacak kadar kanıt toplayın.")
    if not keep.empty:
        lines.append("- `KEEP_IN_PAPER` olanlar için: paper trade sayısını artırın ve drawdown/win-rate eşiğini geçip geçmediğini izleyin.")
    if not approved.empty:
        lines.append("- `APPROVED` olanlar için: risk/drawdown motoru ve monitoring uyarılarını takip ederek stabiliteyi doğrulayın.")
    if promote.empty and approved.empty:
        lines.append("- Şu an paper'a çıkmaya hazır strateji görünmüyor; scenario koşularını genişletin veya edge skoru yüksek adayları artırın.")
    lines.append("")
    return "\n".join(lines)


def write_promotion_outputs(
    df: pd.DataFrame,
    meta: Dict[str, Any],
    cfg: StrategyPromotionConfig,
    output_dir: str | Path = "outputs/experiments",
) -> Dict[str, str]:
    _require_pandas()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "strategy_promotion_summary.csv"
    md_path = out_dir / "strategy_promotion_report.md"
    json_path = out_dir / "strategy_promotion_report.json"

    df.to_csv(csv_path, index=False)
    md_path.write_text(_render_promotion_report_md(df, meta, cfg), encoding="utf-8")

    payload = {
        "meta": meta,
        "counts": df["lifecycle_stage"].value_counts().to_dict() if not df.empty and "lifecycle_stage" in df.columns else {},
        "rows": df.to_dict("records"),
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return {
        "csv": str(csv_path),
        "md": str(md_path),
        "json": str(json_path),
    }


def main() -> None:
    """
    CLI (basit v1):
    - Research: outputs/experiments/scenario_runs_summary.csv (varsayılan)
    - Paper: opsiyonel, --paper-state-dir verilirse ek kanıt kullanır.
    Çıktılar: outputs/experiments/strategy_promotion_*.*
    """
    import argparse

    parser = argparse.ArgumentParser(description="Strategy Promotion / Gating Engine (v1).")
    parser.add_argument("--scenario-summary-csv", type=str, default="outputs/experiments/scenario_runs_summary.csv")
    parser.add_argument("--edge-ranking-csv", type=str, default=None)
    parser.add_argument("--paper-state-dir", type=str, default=None)
    parser.add_argument("--paper-strategy-name", type=str, default="paper_default")
    parser.add_argument("--top-n", type=int, default=30)
    args = parser.parse_args()

    cfg = StrategyPromotionConfig()
    df, meta = evaluate_strategy_promotion(
        research_summary_csv=args.scenario_summary_csv,
        edge_ranking_csv=args.edge_ranking_csv,
        paper_state_dir=args.paper_state_dir,
        paper_strategy_name=args.paper_strategy_name,
        cfg=cfg,
        top_n=args.top_n,
    )
    paths = write_promotion_outputs(df, meta, cfg)
    print(f"Promotion summary yazıldı: {paths['csv']}")
    print(f"Promotion raporu yazıldı: {paths['md']}")


if __name__ == "__main__":
    main()

