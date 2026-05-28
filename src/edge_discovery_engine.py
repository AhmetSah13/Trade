from __future__ import annotations

"""
Edge Discovery Engine (v1).

Amaç:
- Var olan senaryo / deney çıktılarından (özellikle scenario_runs_summary.csv) yola çıkarak
  strateji + parametre kombinasyonlarının "edge kalitesini" çok boyutlu olarak puanlamak.
- Sadece ham getiriye değil; risk, istikrar, walk-forward başarısı, evren ve rejim dayanıklılığına
  göre deterministik bir "edge_score" üretmek.

Notlar:
- Bu modül sadece mevcut CSV çıktılarından beslenir; strateji mantığını veya backtest motorunu değiştirmez.
- ML yoktur; tamamen kural tabanlı ve açıklanabilir bir skorlama kullanır.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import math
import pandas as pd


@dataclass
class EdgeScoringConfig:
    """Edge skorlaması için ağırlıklar ve eşikler."""

    # Ağırlıklar (0–1, toplamı 1 olacak şekilde kalibre edilmeli)
    w_return: float = 0.30
    w_risk: float = 0.25
    w_stability: float = 0.20
    w_walk_forward: float = 0.15
    w_regime: float = 0.10

    # Normalizasyon için tipik aralık varsayımları
    target_excess_return: float = 0.20  # %20 excess iyi kabul edilir
    target_profit_factor: float = 1.8
    target_max_drawdown: float = -0.25  # -%25
    target_excess_stability_gap: float = 0.10  # discovery vs validation makul gap

    # Walk-forward için minimum trade sayısı vb.
    min_validation_trades: int = 10
    min_discovery_trades: int = 10


def _safe_float(val: Any) -> float:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _compute_return_score(row: pd.Series, cfg: EdgeScoringConfig) -> float:
    """
    Getiri odaklı skor:
    - cumulative_return
    - excess_return_vs_spy
    - basit profit factor tahmini (varsa trade-level metriklerden gelebilir; burada
      senaryo özeti sınırlı olduğu için excess ve win_rate üzerinden yaklaşılır).
    """
    cum_ret = _safe_float(row.get("cumulative_return"))
    excess = _safe_float(row.get("excess_return_vs_spy"))
    win_rate = _safe_float(row.get("win_rate"))

    # 1) Excess vs SPY normalizasyonu
    if cfg.target_excess_return > 0:
        excess_score = _clip01(excess / cfg.target_excess_return)
    else:
        excess_score = 0.0

    # 2) Win rate katkısı (kabaca %50 → 0.5, %65+ → 1.0)
    win_score = 0.0
    if win_rate > 0:
        win_score = _clip01((win_rate - 0.5) / 0.15)  # 0.50→0, 0.65→1

    # 3) Cumulative return katkısı (tamamen optional; excess zaten ana sinyal)
    cum_score = 0.0
    if abs(cum_ret) > 0:
        # 0.3 üzerinde ise iyi, 0–0.3 arası lineer
        cum_score = _clip01(cum_ret / 0.30)

    # Ağırlıklı ortalama
    return _clip01(0.5 * excess_score + 0.3 * win_score + 0.2 * cum_score)


def _compute_risk_score(row: pd.Series, cfg: EdgeScoringConfig) -> float:
    """
    Risk skorlaması:
    - max_drawdown ne kadar kontrollü?
    - total_trades ve basit varyans sezgisi (burada sadece dd kullanılıyor, çünkü CSV sınırlı).
    """
    max_dd = _safe_float(row.get("max_drawdown"))  # negatif beklenir

    # Daha az negatif drawdown daha iyi; target_max_drawdown ile normalize edelim.
    # Örnek: target = -0.25; dd = -0.25 → skor 0.5; dd = -0.10 → ~0.9; dd = -0.5 → ~0.
    if cfg.target_max_drawdown >= 0:
        return 0.0

    dd_ratio = 1.0 - abs(max_dd) / abs(cfg.target_max_drawdown)
    return _clip01(dd_ratio)


def _compute_stability_score(row: pd.Series, df: pd.DataFrame, cfg: EdgeScoringConfig) -> float:
    """
    Parametre duyarlılığına dayalı kaba bir istikrar metriği.

    Aynı scenario_name + ticker_file + period + strategy_mode grubu içinde:
    - bu satırın excess_return_vs_spy değeri,
    - grubun medyan excess değeri,
    - grubun IQR / std gibi saçılma ölçüsüne göre normalize edilir.
    """
    scenario_name = row.get("scenario_name")
    ticker_file = row.get("ticker_file")
    period = row.get("period")
    strategy_mode = row.get("strategy_mode")

    mask = (
        (df["scenario_name"] == scenario_name)
        & (df["ticker_file"] == ticker_file)
        & (df["period"] == period)
        & (df["strategy_mode"] == strategy_mode)
    )
    group = df[mask]
    if len(group) <= 1:
        return 0.5  # veri yoksa nötr skor

    excess_vals = group["excess_return_vs_spy"].astype(float)
    med = float(excess_vals.median())
    std = float(excess_vals.std()) if len(excess_vals) > 1 else 0.0
    this_excess = _safe_float(row.get("excess_return_vs_spy"))

    if std == 0.0:
        # Tüm parametreler çok benzer sonuç veriyorsa, istikrar iyi.
        return 1.0

    # Bu satır medyana ne kadar uzak? 1 std içi iyidir, daha uzağa ceza.
    z = abs(this_excess - med) / (std + 1e-9)
    if z <= 0.5:
        base = 1.0
    elif z <= 1.0:
        base = 0.8
    elif z <= 1.5:
        base = 0.6
    elif z <= 2.0:
        base = 0.4
    else:
        base = 0.2

    return _clip01(base)


def _compute_walk_forward_score(row: pd.Series, cfg: EdgeScoringConfig) -> float:
    """
    Walk-forward tutarlılığı:
    - discovery vs validation getirilerinin yönsel uyumu,
    - gap'in büyüklüğü,
    - her iki tarafta trade sayısı yeterli mi?
    """
    disc_ret = _safe_float(row.get("discovery_cumulative_return"))
    val_ret = _safe_float(row.get("validation_cumulative_return"))
    disc_trades = int(_safe_float(row.get("discovery_total_trades")))
    val_trades = int(_safe_float(row.get("validation_total_trades")))

    if disc_trades < cfg.min_discovery_trades or val_trades < cfg.min_validation_trades:
        # Walk-forward örneklemi zayıfsa skor sınırlı.
        return 0.3

    # Yön uyumu (ikisi de pozitif, ikisi de negatif, vs.)
    same_sign = (disc_ret >= 0 and val_ret >= 0) or (disc_ret <= 0 and val_ret <= 0)

    # Excess gap büyüklüğü (normalize)
    gap = abs(disc_ret - val_ret)
    if cfg.target_excess_stability_gap > 0:
        gap_score = 1.0 - min(1.0, gap / cfg.target_excess_stability_gap)
    else:
        gap_score = 0.5

    base = 0.0
    if same_sign and disc_ret > 0 and val_ret > 0:
        base = 0.8
    elif same_sign:
        base = 0.6
    else:
        base = 0.3

    return _clip01(0.7 * base + 0.3 * gap_score)


def _compute_regime_score(row: pd.Series) -> float:
    """
    Rejim dayanıklılığı:
    - scenario_runs_summary.csv içinde doğrudan rejim kırılımı yok, ancak
      scenario_name / universe_label kombinasyonları tipik olarak farklı koşulları temsil eder.
    - Bu v1'de, tek satır üzerinden saf bir rejim metriği hesaplamak mümkün değil;
      bu nedenle basit bir "proxy" kullanılır:
        * discovery_excess_vs_spy ve validation_excess_vs_spy birlikte pozitifse → yüksek skor.
        * biri pozitif diğeri hafif negatifse → orta skor.
        * ikisi de belirgin negatifse → düşük skor.
    """
    disc_excess = _safe_float(row.get("discovery_excess_vs_spy"))
    val_excess = _safe_float(row.get("validation_excess_vs_spy"))

    if disc_excess > 0 and val_excess > 0:
        return 0.9
    if (disc_excess > 0 and val_excess > -0.05) or (val_excess > 0 and disc_excess > -0.05):
        return 0.7
    if disc_excess > -0.05 or val_excess > -0.05:
        return 0.5
    return 0.3


def compute_edge_scores_for_scenarios(
    df: pd.DataFrame,
    cfg: Optional[EdgeScoringConfig] = None,
) -> pd.DataFrame:
    """
    Var olan scenario_runs_summary benzeri bir DataFrame için edge skorlarını hesaplar.

    Beklenen temel kolonlar:
    - scenario_name, experiment_name, ticker_file, period, universe_label, strategy_mode
    - cumulative_return, excess_return_vs_spy, max_drawdown, win_rate, total_trades
    - discovery_cumulative_return, validation_cumulative_return
    - discovery_excess_vs_spy, validation_excess_vs_spy
    - discovery_total_trades, validation_total_trades
    """
    if df.empty:
        return df.copy()

    cfg = cfg or EdgeScoringConfig()
    df = df.copy()

    return_scores: List[float] = []
    risk_scores: List[float] = []
    stability_scores: List[float] = []
    wf_scores: List[float] = []
    regime_scores: List[float] = []
    edge_scores: List[float] = []

    for _, row in df.iterrows():
        rs = _compute_return_score(row, cfg)
        rks = _compute_risk_score(row, cfg)
        ss = _compute_stability_score(row, df, cfg)
        wfs = _compute_walk_forward_score(row, cfg)
        regs = _compute_regime_score(row)

        edge = (
            cfg.w_return * rs
            + cfg.w_risk * rks
            + cfg.w_stability * ss
            + cfg.w_walk_forward * wfs
            + cfg.w_regime * regs
        )

        return_scores.append(rs)
        risk_scores.append(rks)
        stability_scores.append(ss)
        wf_scores.append(wfs)
        regime_scores.append(regs)
        edge_scores.append(_clip01(edge))

    df["return_score"] = return_scores
    df["risk_score"] = risk_scores
    df["stability_score"] = stability_scores
    df["walk_forward_score"] = wf_scores
    df["regime_score"] = regime_scores
    df["edge_score"] = edge_scores

    return df


def rank_strategies_by_edge(
    df: pd.DataFrame,
    cfg: Optional[EdgeScoringConfig] = None,
) -> pd.DataFrame:
    """
    Edge skorları üzerinden strateji / parametre kombinasyonlarını sıralar.

    İdeal kullanım:
    - Girdi: scenario_runs_summary.csv
    - Çıktı: edge_score'a göre azalan sıralanmış DataFrame
    """
    scored = compute_edge_scores_for_scenarios(df, cfg)
    if scored.empty:
        return scored
    cols = list(scored.columns)
    if "edge_score" in cols:
        order_cols = [
            "edge_score",
            "return_score",
            "risk_score",
            "stability_score",
            "walk_forward_score",
            "regime_score",
        ]
        # Edge analizinde faydalı olabilecek tipik kolonlar
        extra = [
            "scenario_name",
            "experiment_name",
            "ticker_file",
            "universe_label",
            "period",
            "strategy_mode",
            "holding_days",
            "stop_loss",
            "breakout_lookback",
            "volume_spike_multiplier",
        ]
        # Mevcut değilse sorun etme
        order_cols = [c for c in order_cols + extra if c in cols]
        scored = scored[order_cols + [c for c in cols if c not in order_cols]]
    return scored.sort_values("edge_score", ascending=False).reset_index(drop=True)


def load_scenario_summary_csv(path: str | Path) -> pd.DataFrame:
    """scenario_runs_summary.csv benzeri bir CSV'yi okur."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Senaryo özeti CSV bulunamadı: {p}")
    return pd.read_csv(p)


def save_edge_ranking_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Edge skorları ile sıralanmış DataFrame'i CSV olarak yazar."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def main() -> None:
    """
    Basit CLI:
    - Girdi: outputs/experiments/scenario_runs_summary.csv
    - Çıktı: outputs/experiments/edge_ranking.csv
    """
    default_input = Path("outputs/experiments/scenario_runs_summary.csv")
    default_output = Path("outputs/experiments/edge_ranking.csv")

    if not default_input.exists():
        raise FileNotFoundError(f"Girdi CSV bulunamadı: {default_input}")

    df = load_scenario_summary_csv(default_input)
    ranked = rank_strategies_by_edge(df)
    save_edge_ranking_csv(ranked, default_output)
    print(f"Edge ranking CSV yazıldı: {default_output}")


if __name__ == "__main__":
    main()

