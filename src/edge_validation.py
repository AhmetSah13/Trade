"""
Edge validation / edge robustness engine.

Amaç:
- Mevcut deney özet CSV çıktılarından (scenario/sector/semis vb.)
  kenarın (edge) ne kadar **sağlam** olduğunu incelemek.
- Tamamen deterministik, açıklanabilir kurallarla çalışır;
  sinyal veya backtest mantığına dokunmaz.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


MIN_TRADES_FOR_CONFIDENCE = 10


@dataclass
class NormalizedSchema:
    """Normalize edilmiş kolon isimleri ve eksik alan bilgileri."""

    universe_col: Optional[str]
    period_col: Optional[str]
    holding_col: Optional[str]
    stop_loss_col: Optional[str]
    val_excess_col: Optional[str]
    val_trades_col: Optional[str]


def load_experiment_summary(path: Path) -> Optional[pd.DataFrame]:
    """CSV deney özetini güvenli şekilde yükler."""
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except Exception:  # pylint: disable=broad-except
        return None
    if df.empty:
        return None
    return df


def normalize_experiment_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, NormalizedSchema]:
    """
    Farklı runner çıktılarındaki kolon adlarını basit bir şemaya indirger.

    Girdi DataFrame değiştirilmez; kopya üzerinde çalışılır.
    """
    df2 = df.copy()

    def _first_existing(cols: List[str]) -> Optional[str]:
        for c in cols:
            if c in df2.columns:
                return c
        return None

    universe_col = _first_existing(["universe", "universe_name", "universe_label"])
    period_col = _first_existing(["period"])
    holding_col = _first_existing(["holding_days"])
    stop_loss_col = _first_existing(["stop_loss"])
    val_excess_col = _first_existing(
        ["validation_excess_vs_spy", "excess_return_vs_spy"]
    )
    val_trades_col = _first_existing(
        ["validation_total_trades", "total_trades"]
    )

    # Kanonik kolon adlarını ekle (mümkünse)
    if universe_col:
        df2["__universe"] = df2[universe_col]
    if period_col:
        df2["__period"] = df2[period_col]
    if holding_col:
        df2["__holding_days"] = df2[holding_col]
    if stop_loss_col:
        df2["__stop_loss"] = df2[stop_loss_col]
    if val_excess_col:
        df2["__val_excess"] = pd.to_numeric(
            df2[val_excess_col], errors="coerce"
        )
    if val_trades_col:
        df2["__val_trades"] = pd.to_numeric(
            df2[val_trades_col], errors="coerce"
        )

    schema = NormalizedSchema(
        universe_col=universe_col,
        period_col=period_col,
        holding_col=holding_col,
        stop_loss_col=stop_loss_col,
        val_excess_col=val_excess_col,
        val_trades_col=val_trades_col,
    )
    return df2, schema


def compute_time_stability(
    df: pd.DataFrame, schema: NormalizedSchema
) -> Dict[str, Any]:
    """Period bazında ortalama excess ve trade sayısı."""
    result: Dict[str, Any] = {"rows": [], "multi_period_positive": False}
    if "__period" not in df.columns or "__val_excess" not in df.columns:
        return result

    g = (
        df.groupby("__period", dropna=False)
        .agg(
            runs=("__period", "count"),
            avg_excess=("__val_excess", "mean"),
            avg_trades=(
                "__val_trades",
                "mean",
            )
            if "__val_trades" in df.columns
            else ("__period", "size"),
        )
        .reset_index()
    )
    g = g.sort_values("__period")
    rows: List[Dict[str, Any]] = []
    for _, r in g.iterrows():
        rows.append(
            {
                "period": r["__period"],
                "runs": int(r["runs"]),
                "avg_excess": float(r["avg_excess"])
                if pd.notna(r["avg_excess"])
                else None,
                "avg_trades": float(r["avg_trades"])
                if pd.notna(r["avg_trades"])
                else None,
            }
        )
    result["rows"] = rows

    # En az iki periodda pozitif excess varsa time stabilitesi güçlü kabul edilir.
    positive_periods = [
        r for r in rows if r["avg_excess"] is not None and r["avg_excess"] > 0
    ]
    result["multi_period_positive"] = len(positive_periods) >= 2
    return result


def compute_parameter_stability(
    df: pd.DataFrame, schema: NormalizedSchema
) -> Dict[str, Any]:
    """holding_days bazında stabilite analizi."""
    result: Dict[str, Any] = {"rows": [], "plateau": False}
    if "__holding_days" not in df.columns or "__val_excess" not in df.columns:
        return result
    g = (
        df.groupby("__holding_days", dropna=False)
        .agg(
            runs=("__holding_days", "count"),
            avg_excess=("__val_excess", "mean"),
            avg_trades=(
                "__val_trades",
                "mean",
            )
            if "__val_trades" in df.columns
            else ("__holding_days", "size"),
        )
        .reset_index()
    )
    g = g.sort_values("__holding_days")
    rows: List[Dict[str, Any]] = []
    positive_count = 0
    for _, r in g.iterrows():
        avg_ex = float(r["avg_excess"]) if pd.notna(r["avg_excess"]) else None
        if avg_ex is not None and avg_ex > 0:
            positive_count += 1
        rows.append(
            {
                "holding_days": int(r["__holding_days"])
                if pd.notna(r["__holding_days"])
                else None,
                "runs": int(r["runs"]),
                "avg_excess": avg_ex,
                "avg_trades": float(r["avg_trades"])
                if pd.notna(r["avg_trades"])
                else None,
            }
        )
    result["rows"] = rows
    # Plateau: birden fazla holding_days değeri pozitif ise
    result["plateau"] = positive_count >= 2
    return result


def compute_stop_loss_sensitivity(
    df: pd.DataFrame, schema: NormalizedSchema
) -> Dict[str, Any]:
    """stop_loss bazında stabilite analizi."""
    result: Dict[str, Any] = {"rows": [], "plateau": False}
    if "__stop_loss" not in df.columns or "__val_excess" not in df.columns:
        return result
    g = (
        df.groupby("__stop_loss", dropna=False)
        .agg(
            runs=("__stop_loss", "count"),
            avg_excess=("__val_excess", "mean"),
            avg_trades=(
                "__val_trades",
                "mean",
            )
            if "__val_trades" in df.columns
            else ("__stop_loss", "size"),
        )
        .reset_index()
    )
    g = g.sort_values("__stop_loss")
    rows: List[Dict[str, Any]] = []
    positive_count = 0
    for _, r in g.iterrows():
        avg_ex = float(r["avg_excess"]) if pd.notna(r["avg_excess"]) else None
        if avg_ex is not None and avg_ex > 0:
            positive_count += 1
        rows.append(
            {
                "stop_loss": float(r["__stop_loss"])
                if pd.notna(r["__stop_loss"])
                else None,
                "runs": int(r["runs"]),
                "avg_excess": avg_ex,
                "avg_trades": float(r["avg_trades"])
                if pd.notna(r["avg_trades"])
                else None,
            }
        )
    result["rows"] = rows
    result["plateau"] = positive_count >= 2
    return result


def compute_universe_stability(
    df: pd.DataFrame, schema: NormalizedSchema
) -> Dict[str, Any]:
    """Universe bazında performans; edge geniş mi, dar mı."""
    result: Dict[str, Any] = {"rows": [], "broad": False}
    if "__universe" not in df.columns or "__val_excess" not in df.columns:
        return result
    g = (
        df.groupby("__universe", dropna=False)
        .agg(
            runs=("__universe", "count"),
            avg_excess=("__val_excess", "mean"),
            avg_trades=(
                "__val_trades",
                "mean",
            )
            if "__val_trades" in df.columns
            else ("__universe", "size"),
        )
        .reset_index()
    )
    rows: List[Dict[str, Any]] = []
    positive_universes = 0
    for _, r in g.iterrows():
        avg_ex = float(r["avg_excess"]) if pd.notna(r["avg_excess"]) else None
        if avg_ex is not None and avg_ex > 0:
            positive_universes += 1
        rows.append(
            {
                "universe": r["__universe"],
                "runs": int(r["runs"]),
                "avg_excess": avg_ex,
                "avg_trades": float(r["avg_trades"])
                if pd.notna(r["avg_trades"])
                else None,
            }
        )
    result["rows"] = rows
    # Birden fazla universe pozitif ise edge geniş kabul edilebilir.
    result["broad"] = positive_universes >= 2
    return result


def compute_trade_count_diagnostics(
    df: pd.DataFrame, schema: NormalizedSchema
) -> Dict[str, Any]:
    """Trade sayısı istatistikleri ve güven sinyali."""
    stats: Dict[str, Any] = {
        "avg": None,
        "median": None,
        "min": None,
        "max": None,
        "pct_below_threshold": None,
        "sufficient": False,
    }
    if "__val_trades" not in df.columns:
        return stats

    s = pd.to_numeric(df["__val_trades"], errors="coerce").dropna()
    if s.empty:
        return stats

    stats["avg"] = float(s.mean())
    stats["median"] = float(s.median())
    stats["min"] = float(s.min())
    stats["max"] = float(s.max())
    below = (s < MIN_TRADES_FOR_CONFIDENCE).sum()
    stats["pct_below_threshold"] = float(below) / float(len(s))
    stats["sufficient"] = stats["median"] >= MIN_TRADES_FOR_CONFIDENCE
    return stats


def compute_edge_robustness_score(
    df: pd.DataFrame,
    time_info: Dict[str, Any],
    param_info: Dict[str, Any],
    stop_info: Dict[str, Any],
    universe_info: Dict[str, Any],
    trade_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    0–5 arası deterministik skor ve kategori üretir.

    Puanlama:
    - +2: Birden fazla periodda pozitif excess
    - +1: holding_days tarafında plateau (birden fazla pozitif seviye)
    - +1: stop_loss tarafında plateau
    - +1: Trade medyanı yeterli
    - +1: Genel ortalama excess pozitif
    Skor 0–5 arası kırpılır.
    """
    score = 0
    reasons: List[str] = []

    # Zaman
    if time_info.get("rows"):
        if time_info.get("multi_period_positive"):
            score += 2
            reasons.append("Birden fazla periodda pozitif excess gözleniyor.")
        else:
            reasons.append(
                "Period bilgisi var ancak pozitif excess sadece sınırlı periodlarda."
            )
    else:
        reasons.append("Period bazlı analiz için yeterli veri yok.")

    # Parametre plateau
    if param_info.get("rows"):
        if param_info.get("plateau"):
            score += 1
            reasons.append(
                "Holding günleri arasında bir plateau var; edge tek noktaya sıkışmamış."
            )
        else:
            reasons.append(
                "Holding günleri açısından plateau görünmüyor; edge tek noktaya yakın olabilir."
            )
    else:
        reasons.append("Holding_days bilgisi yok; parametre stabilitesi sınırlı.")

    # Stop loss plateau
    if stop_info.get("rows"):
        if stop_info.get("plateau"):
            score += 1
            reasons.append(
                "Stop loss seviyeleri arasında plateau var; edge tek stop seviyesine bağlı değil."
            )
        else:
            reasons.append(
                "Stop loss açısından plateau görünmüyor; edge tek seviyeye duyarlı olabilir."
            )
    else:
        reasons.append("Stop loss bilgisi yok; stop-loss hassasiyeti değerlendirilemiyor.")

    # Trade güveni
    if trade_info.get("median") is not None:
        if trade_info.get("sufficient"):
            score += 1
            reasons.append(
                f"Medyan trade sayısı {MIN_TRADES_FOR_CONFIDENCE} ve üzeri; istatistiksel güven daha yüksek."
            )
        else:
            reasons.append(
                f"Medyan trade sayısı {MIN_TRADES_FOR_CONFIDENCE}'ın altında; istatistiksel güven sınırlı."
            )
    else:
        reasons.append("Trade sayısı bilgisi eksik; güven değerlendirmesi zayıf.")

    # Genel excess
    avg_excess = None
    if "__val_excess" in df.columns:
        s = pd.to_numeric(df["__val_excess"], errors="coerce").dropna()
        if not s.empty:
            avg_excess = float(s.mean())
    if avg_excess is not None and avg_excess > 0:
        score += 1
        reasons.append("Genel ortalama excess pozitif.")
    elif avg_excess is not None:
        reasons.append("Genel ortalama excess pozitif değil.")
    else:
        reasons.append("Excess metrikleri eksik; genel edge yönü belirsiz.")

    # Skoru sınırla
    if score < 0:
        score = 0
    if score > 5:
        score = 5

    if score <= 1:
        category = "çok zayıf / fragile"
    elif score == 2:
        category = "fragile"
    elif score == 3:
        category = "orta"
    elif score == 4:
        category = "güçlü"
    else:
        category = "çok güçlü"

    return {
        "score": int(score),
        "category": category,
        "reasons": reasons,
        "avg_excess": avg_excess,
    }


def build_edge_validation_summary(
    df: pd.DataFrame,
    schema: NormalizedSchema,
) -> str:
    """
    Tüm analiz fonksiyonlarını kullanarak Markdown edge robustness raporu üretir.
    """
    lines: List[str] = []
    lines.append("# Edge Validation / Edge Robustness Raporu\n")

    # A. Dataset Summary
    lines.append("## A. Dataset Summary\n")
    lines.append(f"- Satır sayısı: {len(df)}")
    if schema.universe_col:
        universes = sorted(set(map(str, df[schema.universe_col].dropna().unique())))
        lines.append(f"- Universe kolonı: `{schema.universe_col}`")
        lines.append(f"- Universe değerleri: {', '.join(universes) if universes else 'yok'}")
    else:
        lines.append("- Universe kolonı bulunamadı.")
    if schema.period_col:
        periods = sorted(set(map(str, df[schema.period_col].dropna().unique())))
        lines.append(f"- Period kolonı: `{schema.period_col}`")
        lines.append(f"- Period değerleri: {', '.join(periods) if periods else 'yok'}")
    else:
        lines.append("- Period kolonı bulunamadı.")
    if schema.holding_col:
        holds = sorted(set(df[schema.holding_col].dropna().unique()))
        lines.append(f"- Holding_days kolonı: `{schema.holding_col}`")
        lines.append(f"- Holding_days değerleri: {holds}")
    else:
        lines.append("- Holding_days kolonı bulunamadı.")
    if schema.stop_loss_col:
        sls = sorted(set(df[schema.stop_loss_col].dropna().unique()))
        lines.append(f"- Stop_loss kolonı: `{schema.stop_loss_col}`")
        lines.append(f"- Stop_loss değerleri: {sls}")
    else:
        lines.append("- Stop_loss kolonı bulunamadı.")
    lines.append("")

    # B. Time Stability
    lines.append("## B. Time Stability\n")
    time_info = compute_time_stability(df, schema)
    if not time_info["rows"]:
        lines.append("Period bazlı analiz için yeterli veri bulunamadı.\n")
    else:
        lines.append("| Period | Runs | Avg Excess vs SPY | Avg Trades |")
        lines.append("|--------|-----:|------------------:|-----------:|")
        for r in time_info["rows"]:
            avg_ex = "n/a" if r.get("avg_excess") is None else f"{r['avg_excess']:.4f}"
            avg_tr = (
                "n/a" if r.get("avg_trades") is None else f"{r['avg_trades']:.1f}"
            )
            lines.append(
                f"| {r['period']} | {r['runs']} | {avg_ex} | {avg_tr} |"
            )
        if not time_info["multi_period_positive"]:
            lines.append(
                "\nNot: Birden fazla periodda net pozitif excess görünmüyor; zaman stabilitesi sınırlı olabilir."
            )
    lines.append("")

    # C. Parameter Stability (holding_days)
    lines.append("## C. Parameter Stability (Holding Days)\n")
    param_info = compute_parameter_stability(df, schema)
    if not param_info["rows"]:
        lines.append("Holding_days bazlı analiz için yeterli veri bulunamadı.\n")
    else:
        lines.append("| Holding Days | Runs | Avg Excess vs SPY | Avg Trades |")
        lines.append("|-------------:|-----:|------------------:|-----------:|")
        for r in param_info["rows"]:
            avg_ex = "n/a" if r.get("avg_excess") is None else f"{r['avg_excess']:.4f}"
            avg_tr = (
                "n/a" if r.get("avg_trades") is None else f"{r['avg_trades']:.1f}"
            )
            lines.append(
                f"| {r['holding_days']} | {r['runs']} | {avg_ex} | {avg_tr} |"
            )
        if param_info["plateau"]:
            lines.append(
                "\nYorum: Birden fazla holding_days değerinde pozitif excess görülüyor; bu plateau lehine bir sinyal."
            )
        else:
            lines.append(
                "\nYorum: Pozitif excess yalnızca sınırlı holding_days değerlerinde görülüyor; parametrik fragility riski olabilir."
            )
    lines.append("")

    # D. Stop Loss Sensitivity
    lines.append("## D. Stop Loss Sensitivity\n")
    stop_info = compute_stop_loss_sensitivity(df, schema)
    if not stop_info["rows"]:
        lines.append("Stop_loss bazlı analiz için yeterli veri bulunamadı.\n")
    else:
        lines.append("| Stop Loss | Runs | Avg Excess vs SPY | Avg Trades |")
        lines.append("|----------:|-----:|------------------:|-----------:|")
        for r in stop_info["rows"]:
            avg_ex = "n/a" if r.get("avg_excess") is None else f"{r['avg_excess']:.4f}"
            avg_tr = (
                "n/a" if r.get("avg_trades") is None else f"{r['avg_trades']:.1f}"
            )
            lines.append(
                f"| {r['stop_loss']:.3f} | {r['runs']} | {avg_ex} | {avg_tr} |"
            )
        if stop_info["plateau"]:
            lines.append(
                "\nYorum: Birden fazla stop_loss seviyesinde pozitif excess görülüyor; stop-loss hassasiyeti düşük, bu sağlamlık lehine."
            )
        else:
            lines.append(
                "\nYorum: Pozitif excess yalnızca belirli stop_loss seviyelerinde görülüyor; aşırı hassasiyet/overfit riski olabilir."
            )
    lines.append("")

    # E. Universe Stability
    lines.append("## E. Universe Stability\n")
    universe_info = compute_universe_stability(df, schema)
    if not universe_info["rows"]:
        lines.append(
            "Universe bazlı analiz için universe/universe_name/universe_label kolonları bulunamadı.\n"
        )
    else:
        lines.append("| Universe | Runs | Avg Excess vs SPY | Avg Trades |")
        lines.append("|----------|-----:|------------------:|-----------:|")
        for r in universe_info["rows"]:
            avg_ex = "n/a" if r.get("avg_excess") is None else f"{r['avg_excess']:.4f}"
            avg_tr = (
                "n/a" if r.get("avg_trades") is None else f"{r['avg_trades']:.1f}"
            )
            lines.append(
                f"| {r['universe']} | {r['runs']} | {avg_ex} | {avg_tr} |"
            )
        if universe_info["broad"]:
            lines.append(
                "\nYorum: Birden fazla universe üzerinde pozitif excess; edge görece geniş kapsamlı görünüyor."
            )
        else:
            lines.append(
                "\nYorum: Edge büyük ihtimalle belirli bir universe/alt evrene özgü; bu kötü olmak zorunda değil ama kapsama alanı dar."
            )
    lines.append("")

    # F. Trade Count Diagnostics
    lines.append("## F. Trade Count Diagnostics\n")
    trade_info = compute_trade_count_diagnostics(df, schema)
    if trade_info["avg"] is None:
        lines.append(
            "Trade sayısı metrikleri için validation_total_trades / total_trades kolonları bulunamadı veya veri yok.\n"
        )
    else:
        lines.append(f"- Ortalama trade sayısı: {trade_info['avg']:.1f}")
        lines.append(f"- Medyan trade sayısı: {trade_info['median']:.1f}")
        lines.append(
            f"- Minimum trade sayısı: {trade_info['min']:.0f}, maksimum trade sayısı: {trade_info['max']:.0f}"
        )
        pct_below = trade_info["pct_below_threshold"]
        if pct_below is not None:
            lines.append(
                f"- {MIN_TRADES_FOR_CONFIDENCE} trade altındaki koşuların oranı: {pct_below * 100:.1f}%"
            )
        if trade_info["sufficient"]:
            lines.append(
                f"\nYorum: Medyan trade sayısı {MIN_TRADES_FOR_CONFIDENCE} ve üzeri; istatistiksel güven açısından olumlu."
            )
        else:
            lines.append(
                f"\nYorum: Medyan trade sayısı {MIN_TRADES_FOR_CONFIDENCE}'ın altında; bu edge için istatistiksel güven sınırlı."
            )
    lines.append("")

    # G. Edge Robustness Score
    lines.append("## G. Edge Robustness Score\n")
    robustness = compute_edge_robustness_score(
        df=df,
        time_info=time_info,
        param_info=param_info,
        stop_info=stop_info,
        universe_info=universe_info,
        trade_info=trade_info,
    )
    lines.append(
        f"- Skor: {robustness['score']}/5 — Kategori: **{robustness['category']}**"
    )
    for r in robustness["reasons"]:
        lines.append(f"- {r}")
    lines.append("")

    # H. Edge Interpretation
    lines.append("## H. Edge Interpretation\n")
    score = robustness["score"]
    interp_lines: List[str] = []
    if score <= 1:
        interp_lines.append(
            "Veriler, edge'in şu an için oldukça kırılgan olduğunu ve parametre/period değişimlerine duyarlı olabileceğini gösteriyor."
        )
    elif score == 2:
        interp_lines.append(
            "Edge, anlamlı ancak kırılgan bir aday; ek testler, farklı dönemler ve alternatif parametreler ile doğrulama önerilir."
        )
    elif score == 3:
        interp_lines.append(
            "Edge orta düzeyde sağlam görünüyor; tradeable aday olabilir ancak risk yönetimi ve ek stres testleri kritik."
        )
    elif score == 4:
        interp_lines.append(
            "Edge, mevcut verilere göre güçlü bir aday; yine de canlı piyasada kademeli sermaye tahsisi ile ilerlemek daha güvenli olacaktır."
        )
    else:
        interp_lines.append(
            "Edge, birden fazla boyutta (zaman, parametre, stop-loss, trade sayısı) oldukça tutarlı görünüyor; tradeable strateji adayı olarak değerlendirilebilir."
        )

    # Basit rejim benzeri yorum (mevcut veriye göre; gerçek rejim modeli değil)
    if time_info["rows"]:
        unique_periods = {str(r["period"]) for r in time_info["rows"]}
        if len(unique_periods) == 1:
            interp_lines.append(
                "Not: Analiz tek bir perioda dayanıyor; piyasa rejimi değişikliklerine karşı dayanıklılık bu veriyle değerlendirilemez."
            )
        else:
            interp_lines.append(
                "Periodler arasında pozitif sonuçların devam etmesi, zayıf da olsa rejim-benzeri dayanıklılık lehine bir sinyal sunuyor."
            )
    else:
        interp_lines.append(
            "Period ayrımı olmadığı için rejim-benzeri bir analiz yapmak şu an mümkün değil."
        )

    for t in interp_lines:
        lines.append(f"- {t}")
    lines.append("")

    return "\n".join(lines)


def generate_edge_validation_report(
    input_path: Path, output_path: Optional[Path] = None
) -> Tuple[Optional[Path], str]:
    """
    CSV deney özetini okuyup edge robustness raporu üretir.
    Hata durumunda Path None döner ve açıklayıcı mesaj üretir.
    """
    df = load_experiment_summary(input_path)
    if df is None:
        msg = (
            f"Girdi CSV okunamadı veya boş: {input_path}. "
            "Önce deney koşucularından (scenario/sector/semis vb.) özet CSV üretin."
        )
        return None, msg

    df_norm, schema = normalize_experiment_columns(df)
    report_text = build_edge_validation_summary(df_norm, schema)

    out = output_path or Path("outputs/reports/edge/edge_validation_report.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_text, encoding="utf-8")
    return out, "Edge validation raporu üretildi."

