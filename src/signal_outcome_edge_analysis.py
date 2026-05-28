# -*- coding: utf-8 -*-
"""
Signal Outcome Edge Analysis (v1).

Amaç:
- state_dir/signal_outcomes.csv üzerinden band / segment bazlı performans ve edge kanıtı üretmek.
- Expectancy, win_rate, ortalama realized/forward getiri gibi metriklerle
  her segment için edge_state (strong/weak/negative/no_data) sınıflaması yapmak.

Notlar:
- Core trading / unified decision mantığını DEĞİŞTİRMEZ; yalnızca analiz/raporlama katmanıdır.
- signal_outcomes.csv yoksa veya boşsa crash etmez; boş ama şemalı özet üretir.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import math
import pandas as pd


@dataclass
class EdgeThresholds:
    """
    Edge state eşiği (v1, sabit constant; ileride config'e taşınabilir).

    Basit mantık:
    - realized_count < min_trades_for_data -> no_data
    - expectancy > strong_expectancy AND win_rate >= strong_win_rate -> strong
    - expectancy > 0 -> weak
    - expectancy <= 0 -> negative
    """

    min_trades_for_data: int = 10
    strong_expectancy: float = 0.003  # ~%0.3 trade başına
    strong_win_rate: float = 0.55


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _segment_key_from_filters(filters: Mapping[str, Any]) -> str:
    """
    Segment değerini JSON string olarak encode et (tek alan da olsa).
    Böylece hem tek alanlı hem çok alanlı segmentler aynı CSV şemasını kullanır.
    """
    # Küçük ve deterministik bir anahtar: sıralı dict
    items = sorted(filters.items())
    return json.dumps({k: v for k, v in items}, ensure_ascii=False, sort_keys=True)


def _compute_segment_metrics(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Tek bir segment için metrikleri hesaplar.
    Beklenen kolonlar: outcome_status, realized_return, forward_return_{1,3,5}d, mfe, mae, holding_days.
    """
    out: Dict[str, Any] = {}
    n_total = int(len(df))
    if n_total == 0:
        out.update(
            {
                "trade_count": 0,
                "realized_count": 0,
                "pending_count": 0,
                "failed_count": 0,
                "no_execution_count": 0,
                "win_rate": None,
                "avg_realized_return": None,
                "median_realized_return": None,
                "avg_forward_return_1d": None,
                "avg_forward_return_3d": None,
                "avg_forward_return_5d": None,
                "expectancy": None,
                "avg_mfe": None,
                "avg_mae": None,
                "avg_holding_days": None,
            }
        )
        return out

    status = df.get("outcome_status")
    if status is None:
        status = pd.Series(["unknown"] * n_total, index=df.index)
    status = status.astype(str).str.lower().fillna("unknown")

    realized_mask = status.eq("realized")
    pending_mask = status.eq("pending")
    failed_mask = status.eq("failed")
    no_ex_mask = status.eq("no_execution")

    realized_df = df.loc[realized_mask].copy()

    out["trade_count"] = n_total
    out["realized_count"] = int(realized_mask.sum())
    out["pending_count"] = int(pending_mask.sum())
    out["failed_count"] = int(failed_mask.sum())
    out["no_execution_count"] = int(no_ex_mask.sum())

    if realized_df.empty:
        out.update(
            {
                "win_rate": None,
                "avg_realized_return": None,
                "median_realized_return": None,
                "avg_forward_return_1d": None,
                "avg_forward_return_3d": None,
                "avg_forward_return_5d": None,
                "expectancy": None,
                "avg_mfe": None,
                "avg_mae": None,
                "avg_holding_days": None,
            }
        )
        return out

    rr = _safe_numeric(realized_df.get("realized_return", pd.Series([], dtype=float))).dropna()
    f1 = _safe_numeric(realized_df.get("forward_return_1d", pd.Series([], dtype=float))).dropna()
    f3 = _safe_numeric(realized_df.get("forward_return_3d", pd.Series([], dtype=float))).dropna()
    f5 = _safe_numeric(realized_df.get("forward_return_5d", pd.Series([], dtype=float))).dropna()
    mfe = _safe_numeric(realized_df.get("mfe", pd.Series([], dtype=float))).dropna()
    mae = _safe_numeric(realized_df.get("mae", pd.Series([], dtype=float))).dropna()
    hd = _safe_numeric(realized_df.get("holding_days", pd.Series([], dtype=float))).dropna()

    # Expectancy: realized_return ortalaması (baseline tanım).
    # Eğer realized_return yoksa None.
    avg_rr = float(rr.mean()) if not rr.empty else None
    median_rr = float(rr.median()) if not rr.empty else None
    win_rate = None
    if not rr.empty:
        wins = int((rr > 0).sum())
        win_rate = wins / float(len(rr))

    def _avg_or_none(s: pd.Series) -> Optional[float]:
        return float(s.mean()) if not s.empty else None

    out["win_rate"] = win_rate
    out["avg_realized_return"] = avg_rr
    out["median_realized_return"] = median_rr
    out["avg_forward_return_1d"] = _avg_or_none(f1)
    out["avg_forward_return_3d"] = _avg_or_none(f3)
    out["avg_forward_return_5d"] = _avg_or_none(f5)
    out["expectancy"] = avg_rr
    out["avg_mfe"] = _avg_or_none(mfe)
    out["avg_mae"] = _avg_or_none(mae)
    out["avg_holding_days"] = _avg_or_none(hd)
    return out


def _classify_edge_state(
    metrics: Mapping[str, Any],
    thresholds: EdgeThresholds,
) -> str:
    """
    Edge state sınıflaması:
    - realized_count < min_trades_for_data -> no_data
    - expectancy > strong_expectancy and win_rate >= strong_win_rate -> strong
    - expectancy > 0 -> weak
    - expectancy <= 0 -> negative
    """
    realized_count = int(metrics.get("realized_count") or 0)
    expectancy = metrics.get("expectancy")
    win_rate = metrics.get("win_rate")

    if realized_count < thresholds.min_trades_for_data:
        return "no_data"
    if expectancy is None or (isinstance(expectancy, float) and math.isnan(expectancy)):
        return "no_data"

    exp_val = float(expectancy)
    wr_val = float(win_rate) if win_rate is not None else 0.0

    if exp_val > thresholds.strong_expectancy and wr_val >= thresholds.strong_win_rate:
        return "strong"
    if exp_val > 0.0:
        return "weak"
    return "negative"


def _build_segments_for_df(
    df: pd.DataFrame,
    thresholds: EdgeThresholds,
) -> List[Dict[str, Any]]:
    """
    Tüm segmentleri üretir:
    - overall
    - by_signal_quality_band (varsa)
    Diğer segment tipleri (score_bucket, execution_bucket, feature bucket) ileride eklenebilir.
    """
    segments: List[Dict[str, Any]] = []

    # 1) overall
    base_metrics = _compute_segment_metrics(df)
    edge_state = _classify_edge_state(base_metrics, thresholds)
    seg_overall = {
        "segment_type": "overall",
        "segment_value": _segment_key_from_filters({}),
        "edge_state": edge_state,
        **base_metrics,
    }
    segments.append(seg_overall)

    # 2) by_signal_quality_band
    if "signal_quality_band" in df.columns:
        band_col = df["signal_quality_band"].astype(str).str.lower().fillna("")
        for band_value, sub in df.groupby(band_col, dropna=False):
            filt = {"signal_quality_band": band_value or "unknown"}
            metrics = _compute_segment_metrics(sub)
            es = _classify_edge_state(metrics, thresholds)
            segments.append(
                {
                    "segment_type": "by_signal_quality_band",
                    "segment_value": _segment_key_from_filters(filt),
                    "edge_state": es,
                    **metrics,
                }
            )

    # Gelecek sürümler için yer tutucu: score_bucket / execution_bucket / feature buckets
    # Şimdilik yalnızca mevcut kolonları kontrol edip yoksa atlıyoruz.
    # Örneğin: eğer signal_outcomes içinde hazır bir "score_bucket" kolonu varsa, onu kullanabiliriz.
    if "score_bucket" in df.columns:
        sb = df["score_bucket"].astype(str).fillna("")
        for bucket, sub in df.groupby(sb, dropna=False):
            filt = {"score_bucket": bucket or "unknown"}
            metrics = _compute_segment_metrics(sub)
            es = _classify_edge_state(metrics, thresholds)
            segments.append(
                {
                    "segment_type": "by_score_bucket",
                    "segment_value": _segment_key_from_filters(filt),
                    "edge_state": es,
                    **metrics,
                }
            )

    if "execution_bucket" in df.columns:
        eb = df["execution_bucket"].astype(str).fillna("")
        for bucket, sub in df.groupby(eb, dropna=False):
            filt = {"execution_bucket": bucket or "unknown"}
            metrics = _compute_segment_metrics(sub)
            es = _classify_edge_state(metrics, thresholds)
            segments.append(
                {
                    "segment_type": "by_execution_bucket",
                    "segment_value": _segment_key_from_filters(filt),
                    "edge_state": es,
                    **metrics,
                }
            )

    return segments


def build_signal_outcome_edge_summary(
    *,
    state_dir: Path,
    thresholds: Optional[EdgeThresholds] = None,
) -> Dict[str, Any]:
    """
    state_dir/signal_outcomes.csv'den segment bazlı edge özetini üretir.
    Dosya yoksa/boşsa: zero/None metriklerle nötr bir özet döner.
    """
    thresholds = thresholds or EdgeThresholds()
    state_dir = Path(state_dir)
    path = state_dir / "signal_outcomes.csv"

    if not path.exists() or path.stat().st_size == 0:
        # Boş ama şemalı özet
        empty_seg = {
            "segment_type": "overall",
            "segment_value": _segment_key_from_filters({}),
            "edge_state": "no_data",
            "trade_count": 0,
            "realized_count": 0,
            "pending_count": 0,
            "failed_count": 0,
            "no_execution_count": 0,
            "win_rate": None,
            "avg_realized_return": None,
            "median_realized_return": None,
            "avg_forward_return_1d": None,
            "avg_forward_return_3d": None,
            "avg_forward_return_5d": None,
            "expectancy": None,
            "avg_mfe": None,
            "avg_mae": None,
            "avg_holding_days": None,
        }
        summary = {
            "generated_at_utc": _now_utc_iso(),
            "state_dir": str(state_dir),
            "total_rows": 0,
            "overall": empty_seg,
            "by_signal_quality_band": {},
            "by_score_bucket": {},
            "by_execution_bucket": {},
            "thresholds": asdict(thresholds),
            "segments": [empty_seg],
        }
        return summary

    try:
        df = pd.read_csv(path)
    except Exception:  # noqa: BLE001
        # Okuma hatasında da boş şema döndür
        return build_signal_outcome_edge_summary(state_dir=state_dir, thresholds=thresholds)  # type: ignore[arg-type]

    if df.empty:
        return build_signal_outcome_edge_summary(state_dir=state_dir, thresholds=thresholds)  # type: ignore[arg-type]

    segments = _build_segments_for_df(df, thresholds)

    # overall segmenti yakala
    overall_seg = next((s for s in segments if s.get("segment_type") == "overall"), None)

    # band dictionary'si
    by_band: Dict[str, Any] = {}
    for s in segments:
        if s.get("segment_type") == "by_signal_quality_band":
            try:
                val = json.loads(str(s.get("segment_value") or "{}"))
            except json.JSONDecodeError:
                val = {}
            band = str(val.get("signal_quality_band") or "unknown")
            by_band[band] = s

    by_score: Dict[str, Any] = {}
    for s in segments:
        if s.get("segment_type") == "by_score_bucket":
            try:
                val = json.loads(str(s.get("segment_value") or "{}"))
            except json.JSONDecodeError:
                val = {}
            bucket = str(val.get("score_bucket") or "unknown")
            by_score[bucket] = s

    by_exec: Dict[str, Any] = {}
    for s in segments:
        if s.get("segment_type") == "by_execution_bucket":
            try:
                val = json.loads(str(s.get("segment_value") or "{}"))
            except json.JSONDecodeError:
                val = {}
            bucket = str(val.get("execution_bucket") or "unknown")
            by_exec[bucket] = s

    summary = {
        "generated_at_utc": _now_utc_iso(),
        "state_dir": str(state_dir),
        "total_rows": int(len(df)),
        "overall": overall_seg,
        "by_signal_quality_band": by_band,
        "by_score_bucket": by_score,
        "by_execution_bucket": by_exec,
        "thresholds": asdict(thresholds),
        "segments": segments,
    }
    return summary


def write_signal_outcome_edge_artifacts(
    *,
    summary: Mapping[str, Any],
    reports_dir: Path,
) -> Dict[str, str]:
    """
    Özet JSON + segment CSV + Markdown raporu yazar.
    """
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    json_path = reports_dir / "signal_outcome_edge_summary.json"
    csv_path = reports_dir / "signal_outcome_edge_segments.csv"
    md_path = reports_dir / "signal_outcome_edge_report.md"

    # JSON
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # CSV (segmentler)
    segs = summary.get("segments") or []
    if segs:
        seg_df = pd.DataFrame(list(segs))
    else:
        seg_df = pd.DataFrame(
            [
                {
                    "segment_type": "overall",
                    "segment_value": _segment_key_from_filters({}),
                    "edge_state": "no_data",
                    "trade_count": 0,
                    "realized_count": 0,
                    "pending_count": 0,
                    "failed_count": 0,
                    "no_execution_count": 0,
                    "win_rate": None,
                    "avg_realized_return": None,
                    "median_realized_return": None,
                    "avg_forward_return_1d": None,
                    "avg_forward_return_3d": None,
                    "avg_forward_return_5d": None,
                    "expectancy": None,
                    "avg_mfe": None,
                    "avg_mae": None,
                    "avg_holding_days": None,
                }
            ]
        )
    seg_df.to_csv(csv_path, index=False)

    # Markdown rapor
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")

    return {"json": str(json_path), "csv": str(csv_path), "md": str(md_path)}


def render_markdown_report(summary: Mapping[str, Any]) -> str:
    def _v(x: Any) -> str:
        if x is None:
            return "—"
        if isinstance(x, float):
            return f"{x:.6g}"
        return str(x)

    lines: List[str] = []
    lines.append("# Signal Outcome Edge Report")
    lines.append("")
    lines.append("## Genel Özet")
    lines.append("")
    lines.append(f"- **generated_at_utc:** {_v(summary.get('generated_at_utc'))}")
    lines.append(f"- **state_dir:** {_v(summary.get('state_dir'))}")
    lines.append(f"- **total_rows:** {_v(summary.get('total_rows'))}")
    lines.append("")

    overall = summary.get("overall") or {}
    lines.append("### Overall segment")
    lines.append("")
    for k in (
        "edge_state",
        "trade_count",
        "realized_count",
        "pending_count",
        "failed_count",
        "no_execution_count",
        "win_rate",
        "expectancy",
        "avg_realized_return",
        "median_realized_return",
        "avg_forward_return_1d",
        "avg_forward_return_3d",
        "avg_forward_return_5d",
    ):
        if k in overall:
            lines.append(f"- **{k}:** {_v(overall.get(k))}")
    lines.append("")

    # Core vs expand karşılaştırması (band bazında)
    bands = summary.get("by_signal_quality_band") or {}
    lines.append("## Band Bazlı Özet (core vs expand)")
    lines.append("")
    if not bands:
        lines.append("*signal_quality_band verisi bulunamadı.*")
    else:
        lines.append("| band | edge_state | trade_count | realized_count | win_rate | expectancy | avg_realized_return |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for band_name in sorted(bands.keys()):
            seg = bands[band_name] or {}
            lines.append(
                f"| {band_name} | "
                f"{_v(seg.get('edge_state'))} | "
                f"{_v(seg.get('trade_count'))} | "
                f"{_v(seg.get('realized_count'))} | "
                f"{_v(seg.get('win_rate'))} | "
                f"{_v(seg.get('expectancy'))} | "
                f"{_v(seg.get('avg_realized_return'))} |"
            )
    lines.append("")

    # Dikkat gerektiren segmentler
    segs = summary.get("segments") or []
    lines.append("## Dikkat Gerektiren Segmentler")
    lines.append("")
    attention: List[Mapping[str, Any]] = []
    for s in segs:
        if s.get("segment_type") == "overall":
            continue
        es = str(s.get("edge_state") or "")
        if es in {"negative", "no_data"}:
            attention.append(s)
    if not attention:
        lines.append("*Belirgin negative/no_data segment yok veya örneklem çok küçük.*")
    else:
        lines.append("| segment_type | segment_value | edge_state | trade_count | realized_count | expectancy | win_rate |")
        lines.append("|---|---|---|---:|---:|---:|---:|")
        for s in attention:
            lines.append(
                f"| {_v(s.get('segment_type'))} | "
                f"`{_v(s.get('segment_value'))}` | "
                f"{_v(s.get('edge_state'))} | "
                f"{_v(s.get('trade_count'))} | "
                f"{_v(s.get('realized_count'))} | "
                f"{_v(s.get('expectancy'))} | "
                f"{_v(s.get('win_rate'))} |"
            )
    lines.append("")

    lines.append("## Expectancy Tanımı")
    lines.append("")
    lines.append(
        "Bu raporda **expectancy**, yalnızca realized trades üzerinde hesaplanan **ortalama realized_return** olarak tanımlanır.\n"
        "Formül:\n\n"
        "`expectancy = sum(realized_return_i) / N_realized`\n"
    )
    lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Signal outcomes tabanlı edge analizi.")
    p.add_argument(
        "--state-dir",
        type=str,
        default="outputs/paper_trading_pipeline",
        help="signal_outcomes.csv dosyasını içeren state klasörü.",
    )
    p.add_argument(
        "--reports-dir",
        type=str,
        default="reports",
        help="Raporların yazılacağı klasör.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    state_dir = Path(args.state_dir)
    reports_dir = Path(args.reports_dir)

    summary = build_signal_outcome_edge_summary(state_dir=state_dir)
    paths = write_signal_outcome_edge_artifacts(summary=summary, reports_dir=reports_dir)
    print(f"Yazıldı: {paths['json']}")  # noqa: T201
    print(f"Yazıldı: {paths['csv']}")  # noqa: T201
    print(f"Yazıldı: {paths['md']}")  # noqa: T201


if __name__ == "__main__":
    main()

