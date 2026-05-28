# -*- coding: utf-8 -*-
"""
İşlem günlüklerinde volume_ratio ve breakout_strength ile birleşik sıralama skoru
hesaplar; gün bazında üst K işlemi seçerek özet metrikleri orijinal setle karşılaştırır.

Kullanım (proje kökünden):
  venv\\Scripts\\python.exe scripts/siralama_skoru_portfoy_karsilastirma.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

_KOK = Path(__file__).resolve().parents[1]
if str(_KOK) not in sys.path:
    sys.path.insert(0, str(_KOK))

import numpy as np
import pandas as pd
import yaml

from config.paths import BASELINE_CONFIG, PROJECT_ROOT
from src.portfolio_backtest_runner import load_strategy_data_from_store


def _z_score(ser: pd.Series) -> pd.Series:
    """Sütun içi z-skor; std=0 ise sıfır vektör."""
    mu = ser.mean()
    sigma = ser.std(ddof=0)
    if sigma == 0 or np.isnan(sigma):
        return pd.Series(0.0, index=ser.index)
    return (ser - mu) / sigma


def _max_drawdown_cumulative(returns: Iterable[float]) -> float:
    """Ardışık bileşik getiri serisinden maksimum drawdown (negatif oran)."""
    arr = np.array(list(returns), dtype=float)
    if arr.size == 0:
        return 0.0
    equity = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(equity)
    trough_ratio = np.where(peak > 0, equity / peak - 1.0, 0.0)
    return float(trough_ratio.min())


def _ozellik_satir(
    data: dict[str, pd.DataFrame], ticker: str, entry_date: pd.Timestamp
) -> dict[str, float] | None:
    dff = data.get(ticker)
    if dff is None or entry_date not in dff.index:
        return None
    row = dff.loc[entry_date]
    vr = row.get("volume_ratio")
    bs = row.get("breakout_strength")
    return {
        "volume_ratio": float(vr) if pd.notna(vr) else float("nan"),
        "breakout_strength": float(bs) if pd.notna(bs) else float("nan"),
    }


def _yukle_islemler_ve_skor(
    csv_yolu: Path,
    agirlik_hacim: float,
    agirlik_kirilim: float,
) -> pd.DataFrame:
    tr = pd.read_csv(csv_yolu)
    tr["entry_date"] = pd.to_datetime(tr["entry_date"])
    tr["exit_date"] = pd.to_datetime(tr["exit_date"])

    with open(BASELINE_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    sig = cfg["signals"]
    bl = int(sig["breakout_lookback"])
    ticker_dosya = PROJECT_ROOT / cfg["data"]["ticker_file"]

    data = load_strategy_data_from_store(
        ticker_dosya,
        universe="nasdaq100",
        period="2y",
        breakout_lookback=bl,
    )

    kayitlar: list[dict] = []
    for _, r in tr.iterrows():
        f = _ozellik_satir(data, str(r["ticker"]), r["entry_date"])
        if f is None:
            continue
        kayitlar.append(
            {
                "ticker": r["ticker"],
                "entry_date": r["entry_date"],
                "exit_date": r["exit_date"],
                "return_pct": float(r["return_pct"]),
                "volume_ratio": f["volume_ratio"],
                "breakout_strength": f["breakout_strength"],
            }
        )
    d = pd.DataFrame(kayitlar)
    if d.empty:
        return d

    d["volume_ratio_z"] = _z_score(d["volume_ratio"])
    d["breakout_strength_z"] = _z_score(d["breakout_strength"])
    d["rank_skoru"] = (
        agirlik_hacim * d["volume_ratio_z"] + agirlik_kirilim * d["breakout_strength_z"]
    )
    return d


def _gunluk_ust_k_sec(d: pd.DataFrame, k: int) -> pd.DataFrame:
    """Her entry_date içinde rank_skoru'na göre azalan sırada ilk k satır."""
    if d.empty:
        return d
    d = d.sort_values(["entry_date", "rank_skoru"], ascending=[True, False])
    return d.groupby("entry_date", group_keys=False).head(k)


def _metrikler(alt: pd.DataFrame) -> dict[str, float | int]:
    if alt.empty:
        return {
            "islem_sayisi": 0,
            "kazanma_orani": float("nan"),
            "ortalama_getiri": float("nan"),
            "bilesik_getiri": float("nan"),
            "max_drawdown": float("nan"),
        }
    r = alt["return_pct"].astype(float)
    siralı = alt.sort_values("exit_date")
    bilesik = float((1.0 + siralı["return_pct"]).prod() - 1.0)
    return {
        "islem_sayisi": int(len(alt)),
        "kazanma_orani": float((r > 0).mean()),
        "ortalama_getiri": float(r.mean()),
        "bilesik_getiri": bilesik,
        "max_drawdown": _max_drawdown_cumulative(siralı["return_pct"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sıralama skoru ile günlük üst-K seçimi")
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT
        / "outputs"
        / "historical_edge_validation_90d_analytics"
        / "portfolio_trades_window.csv",
    )
    parser.add_argument("--a", type=float, default=1.0, help="volume_ratio (z) ağırlığı")
    parser.add_argument("--b", type=float, default=1.0, help="breakout_strength (z) ağırlığı")
    parser.add_argument(
        "--cikti-json",
        type=Path,
        default=None,
        help="Özet metrikleri JSON olarak yaz",
    )
    parser.add_argument(
        "--cikti-islemler",
        type=Path,
        default=None,
        help="Tüm işlemler + skor CSV (varsayılan: analytics klasörü)",
    )
    args = parser.parse_args()

    d = _yukle_islemler_ve_skor(args.csv, args.a, args.b)
    if d.empty:
        raise SystemExit("İşlem veya özellik verisi boş.")

    cikti_dir = args.csv.parent
    islem_csv = args.cikti_islemler or (cikti_dir / "rank_skoru_zengin_islemler.csv")
    d.to_csv(islem_csv, index=False)

    orijinal = _metrikler(d)
    senaryolar = {
        "orijinal_tum_islemler": orijinal,
        "gunluk_ust_1": _metrikler(_gunluk_ust_k_sec(d, 1)),
        "gunluk_ust_3": _metrikler(_gunluk_ust_k_sec(d, 3)),
        "gunluk_ust_5": _metrikler(_gunluk_ust_k_sec(d, 5)),
    }

    ozet = {
        "normalizasyon": "z_score_tum_orneklem_ici",
        "formul": f"rank_skoru = {args.a} * z(volume_ratio) + {args.b} * z(breakout_strength)",
        "kaynak_csv": str(args.csv.resolve()),
        "zengin_csv": str(islem_csv.resolve()),
        "senaryolar": senaryolar,
    }

    json_yol = args.cikti_json or (cikti_dir / "rank_skoru_karsilastirma_ozet.json")
    json_yol.write_text(json.dumps(ozet, indent=2, ensure_ascii=False), encoding="utf-8")

    # Konsol özeti
    print(json.dumps(ozet, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
