# -*- coding: utf-8 -*-
"""
Çok stratejili araştırma giriş noktası.

Örnek:
  python -m src.run_research --strategy pullback_trend --config config/pullback.yaml
  python -m src.run_research --strategy momentum_breakout --config config/momentum_amplified.yaml
  python -m src.run_research --strategy multi_edge --config config/multi_mr_momo.yaml
  python -m src.run_research --strategy cross_sectional_momentum --config config/cross_momentum.yaml
  python -m src.run_research --strategy earnings_drift --config config/earnings.yaml --walkforward
  python -m src.run_research --strategy pullback_trend --config config/pullback_grid.yaml --grid
  python -m src.run_research --strategy pullback_trend --config config/pullback.yaml --walkforward
"""

from __future__ import annotations

import argparse
import json
import logging
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import numpy as np
import pandas as pd

from config.paths import PROJECT_ROOT

from src.core.backtester import Backtester
from src.core.capital_constrained_simulator import sermaye_kisitli_calistir
from src.core.data_loader import load_universe_frames
from src.core.portfolio import combine_ticker_trades, trades_to_dataframe
from src.core.selection import sinyalleri_gunluk_top_k_ile_kirp
from src.research.metrics import (
    equity_curve,
    max_drawdown_from_equity,
    sharpe,
    summarize_returns,
)
from src.research.portfolio_metrics import portfoy_ozet_raporu
from src.research.tail_kuyruk_analizi import kuyruk_konsantrasyonu
from src.research.parameter_grid import generate_grid
from src.research.walkforward import (
    konfig_test_giris_araligi,
    yaml_pencereleri_al,
)
from src.strategies.base_strategy import BaseStrategy
from src.strategies.mean_reversion import MeanReversionStrategy
from src.strategies.cross_sectional_momentum import CrossSectionalMomentumStrategy
from src.strategies.regime_momentum_only import RegimeMomentumStrategy
from src.strategies.regime_switching import RegimeSwitchingStrategy
from src.strategies.momentum_breakout import MomentumBreakoutStrategy
from src.strategies.multi_edge import MultiEdgeStrategy
from src.strategies.pullback_trend import PullbackTrendStrategy
from src.strategies.volatility_squeeze import VolatilitySqueezeStrategy
from src.strategies.multi_factor_rank import MultiFactorRankStrategy
from src.strategies.earnings_drift import EarningsDriftStrategy
from src.strategies.mvp_system import MVPSystemStrategy
from src.utils import setup_logging
from src.utils.config_loader import load_config

logger = logging.getLogger(__name__)

STRATEGY_MAP: Dict[str, Type[BaseStrategy]] = {
    "cross_sectional_momentum": CrossSectionalMomentumStrategy,
    "regime_momentum": RegimeMomentumStrategy,
    "regime_switching": RegimeSwitchingStrategy,
    "mean_reversion": MeanReversionStrategy,
    "momentum_breakout": MomentumBreakoutStrategy,
    "multi_edge": MultiEdgeStrategy,
    "pullback_trend": PullbackTrendStrategy,
    "volatility_squeeze": VolatilitySqueezeStrategy,
    "multi_factor_rank": MultiFactorRankStrategy,
    "earnings_drift": EarningsDriftStrategy,
    "mvp_system": MVPSystemStrategy,
}


def _birlesik_konfig(ham: Dict[str, Any]) -> Dict[str, Any]:
    """Üst seviye + backtest + portfolio + strategy alt sözlüklerini düzleştirir."""
    out = dict(ham)
    for alt_anahtar in ("backtest", "portfolio"):
        alt = out.pop(alt_anahtar, None)
        if isinstance(alt, dict):
            for k, v in alt.items():
                if k not in out:
                    out[k] = v
    strat = out.pop("strategy", None)
    if isinstance(strat, dict):
        for k, v in strat.items():
            out[k] = v
    rej = out.pop("regime", None)
    if isinstance(rej, dict):
        for k, v in rej.items():
            anahtar = f"regime_{k}"
            if anahtar not in out:
                out[anahtar] = v
    out.setdefault("max_hold", 30)
    out.setdefault("take_profit_pct", 0.02)
    out.setdefault("stop_loss_pct", 0.02)
    out.setdefault("use_atr_exit", True)
    out.setdefault("atr_k", 1.5)
    out.setdefault("R", 2.0)
    out.setdefault("top_k", 10)
    return out


def _sermaye_kisitli_mi(cfg: Dict[str, Any]) -> bool:
    """portfolio birleşiminde capital + max_positions varsa gerçek portföy simülasyonu."""
    return cfg.get("capital") is not None and cfg.get("max_positions") is not None


def _islem_getiri_debug_yaz(tumu: List[Dict[str, Any]]) -> None:
    """En iyi / en kötü işlem getirileri (ölçekleme var mı diye bakış)."""
    rets = sorted([float(x["return_pct"]) for x in tumu])
    if not rets:
        print("İşlem yok — debug listesi atlandı.")
        return
    print("En iyi 10 işlem getirisi:", [round(x, 5) for x in rets[-10:][::-1]])
    print("En kötü 10 işlem getirisi:", [round(x, 5) for x in rets[:10]])


def _json_guvenli(obj: Any) -> Any:
    """JSON için float nan/inf temizliği."""
    if isinstance(obj, dict):
        return {k: _json_guvenli(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_guvenli(x) for x in obj]
    if isinstance(obj, float):
        if not np.isfinite(obj):
            return None
    return obj


def _zaman_damgali_cikti_klasoru(strateji: str) -> Path:
    """Her çalıştırmada benzersiz klasör; üzerine yazılmaz."""
    damga = datetime.now().strftime("%Y%m%d_%H%M%S")
    return PROJECT_ROOT / "outputs" / "research" / f"{strateji}_{damga}"


def _grid_parametreleri(ham: Dict[str, Any]) -> Optional[Dict[str, List[Any]]]:
    g = ham.get("grid")
    if not isinstance(g, dict):
        return None
    filtre: Dict[str, List[Any]] = {}
    for k, v in g.items():
        if isinstance(v, list) and v:
            filtre[k] = v
    return filtre or None


def _rapor_md(
    strateji: str,
    cfg_yol: Path,
    ozet: Dict[str, Any],
    islem_sayisi: int,
    ek_notlar: Optional[List[str]] = None,
) -> str:
    ow = ozet.get("ortalama_kazanc", float("nan"))
    ol = ozet.get("ortalama_kayip", float("nan"))
    satirlar = [
        "# Araştırma raporu",
        "",
        f"- **Strateji:** `{strateji}`",
        f"- **Konfigürasyon:** `{cfg_yol}`",
        f"- **Toplam işlem:** {islem_sayisi}",
        "",
        "## Özet metrikler (çıkış tarihine göre sıralı bileşik)",
        "",
        f"- Kazanma oranı: **{ozet.get('kazanma_orani', 0):.4f}**",
        f"- Ortalama getiri: **{ozet.get('ortalama_getiri', 0):.6f}**",
        f"- Ortalama kazanç (kazananlar): **{ow}**",
        f"- Ortalama kayıp (kaybedenler): **{ol}**",
        f"- Bileşik getiri: **{ozet.get('bilesik_getiri', 0):.6f}**",
        f"- Sharpe (basit): **{ozet.get('sharpe_orani', 0):.4f}**",
        f"- Maks. drawdown (equity eğrisi): **{ozet.get('max_drawdown', 0):.4f}**",
        f"- Equity son değer: **{ozet.get('equity_son', 1.0):.6f}**",
        f"- CAGR: **{ozet.get('cagr', float('nan'))}**",
        f"- Sharpe günlük (yıllık): **{ozet.get('sharpe_gunluk_yillik', float('nan'))}**",
        f"- Kalite senaryosu: **{ozet.get('kalite_senaryo_kodu', '')}** — {ozet.get('kalite_senaryo_aciklama', '')}",
    ]
    if ozet.get("tail_ust20_kazanca_oran") is not None:
        satirlar.extend(
            [
                f"- Kuyruk: ust-20 kazanan PnL / brut kazanan PnL: **{ozet.get('tail_ust20_kazanca_oran')}**",
                f"- Oran yorumlanabilir (kazanan sayisi > 20): **{ozet.get('kuyruk_orani_anlamli')}**",
                f"- Kuyruk-odakli aday (oran>=0.8 ve yeterli kazanan): **{ozet.get('tail_driven_adayi')}**",
            ]
        )
    if ozet.get("max_es_zamanli_pozisyon") is not None:
        satirlar.extend(
            [
                f"- En fazla eş zamanlı pozisyon: **{ozet.get('max_es_zamanli_pozisyon')}**",
                f"- Ortalama eş zamanlı pozisyon: **{ozet.get('ort_es_zamanli_pozisyon', 0):.4f}**",
                f"- Günlük Sharpe: **{ozet.get('gunluk_sharpe', 0):.4f}**",
                f"- Sermaye DD (normalize equity): **{ozet.get('max_drawdown_sermaye', 0):.4f}**",
                f"- Sermaye son (USD): **{ozet.get('sermaye_son', 0):.2f}**",
            ]
        )
    satirlar.extend(
        [
        "",
        "## Notlar",
        "",
        "- Çıkış: ATR tabanlı risk birimi (`atr_k` × ATR14 = stop mesafesi; TP = entry + birim × R).",
        "- `use_atr_exit: false` ile sabit yüzde TP/SL kullanılır.",
        "- Günlük `top_k`: aday havuzu; gerçek giriş `max_positions` slot ile sınırlı.",
        "- Sermaye kısıtlı mod: günlük equity, eş zamanlı pozisyon ve nakit.",
        "",
        ]
    )
    if ek_notlar:
        satirlar.extend(ek_notlar)
    return "\n".join(satirlar)


def tek_calistirma(
    cfg: Dict[str, Any],
    ham_cfg: Dict[str, Any],
    strateji_adi: str,
    cfg_path: Path,
    cikti: Path,
    veri_on_yuklu: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """Tek konfigürasyon + tek çıktı klasörü."""
    cikti.mkdir(parents=True, exist_ok=True)
    veri = veri_on_yuklu if veri_on_yuklu is not None else load_universe_frames(cfg)
    if not veri:
        raise RuntimeError("Yüklenecek sembol kalmadı.")

    sinif = STRATEGY_MAP[strateji_adi]
    strateji = sinif(cfg)
    top_k = int(cfg.get("top_k", 0))

    islenmis: Dict[str, pd.DataFrame] = {}
    evren_sinyal = getattr(strateji, "generate_signals_universe", None)
    if callable(evren_sinyal):
        islenmis = evren_sinyal(veri)
        for sembol, df in list(islenmis.items()):
            islenmis[sembol] = strateji.compute_score(df)
    else:
        for sembol, df in veri.items():
            hazir = strateji.generate_signals(df)
            hazir = strateji.compute_score(hazir)
            islenmis[sembol] = hazir

    sermaye_modu = _sermaye_kisitli_mi(cfg)
    if not sermaye_modu and top_k > 0:
        sinyalleri_gunluk_top_k_ile_kirp(islenmis, top_k)

    if sermaye_modu:
        sonuc = sermaye_kisitli_calistir(islenmis, cfg)
        tumu = sonuc.islemler
        tumu.sort(key=lambda x: str(x.get("exit_date", "")))
        bas = float(cfg.get("capital", 100_000.0))
        eq_norm = [float(x) / bas for x in sonuc.gunluk_equity] if sonuc.gunluk_equity else [1.0]
        pd.DataFrame(
            {
                "tarih": [str(t.date()) for t in sonuc.gunluk_tarih],
                "equity": sonuc.gunluk_equity,
                "equity_normalize": eq_norm,
                "gunluk_getiri": sonuc.gunluk_getiri,
                "es_zamanli_pozisyon": sonuc.gunluk_es_zamanli,
            }
        ).to_csv(cikti / "equity_curve.csv", index=False)

        getiriler = [float(x["return_pct"]) for x in tumu]
        ozet = summarize_returns(getiriler)
        ozet["bilesik_getiri_islemler_zinciri"] = ozet["bilesik_getiri"]
        toplam_sermaye_oran = (sonuc.gunluk_equity[-1] / bas - 1.0) if sonuc.gunluk_equity and bas else 0.0
        ozet["bilesik_getiri"] = float(toplam_sermaye_oran)
        ozet["ortalama_gunluk_getiri"] = (
            float(np.mean(sonuc.gunluk_getiri)) if sonuc.gunluk_getiri else 0.0
        )
        ozet["gunluk_sharpe"] = sharpe(sonuc.gunluk_getiri)
        ozet["max_drawdown_sermaye"] = max_drawdown_from_equity(eq_norm)
        ozet["max_drawdown"] = ozet["max_drawdown_sermaye"]
        ozet["sermaye_son"] = sonuc.gunluk_equity[-1] if sonuc.gunluk_equity else bas
        ozet["sermaye_baslangic"] = bas
        ozet["equity_son"] = eq_norm[-1] if eq_norm else 1.0
        ozet["max_es_zamanli_pozisyon"] = sonuc.max_es_zamanli
        ozet["ort_es_zamanli_pozisyon"] = sonuc.ort_es_zamanli

        pm = portfoy_ozet_raporu(
            sonuc.gunluk_tarih,
            sonuc.gunluk_equity,
            sonuc.gunluk_getiri,
            bas,
            float(ozet["max_drawdown_sermaye"]),
        )
        ozet.update(pm)
        if sonuc.gunluk_getiri:
            ozet["gunluk_getiri_std"] = float(np.std(sonuc.gunluk_getiri))
            ozet["equity_smooth_notu"] = (
                "daha puruzsuz" if float(np.std(sonuc.gunluk_getiri)) < 0.015 else "daha oynak"
            )
        logger.info(
            "Sharpe(günlük,yıllık)=%.4f | MaxDD(sermaye)=%.4f | CAGR=%.4f | Senaryo=%s",
            pm.get("sharpe_gunluk_yillik", 0.0),
            ozet["max_drawdown_sermaye"],
            pm.get("cagr", float("nan")),
            pm.get("kalite_senaryo_kodu", "?"),
        )
        print(
            "Sharpe (günlük, yıllık):",
            round(float(pm.get("sharpe_gunluk_yillik", 0.0)), 4),
        )
        print("MaxDD (sermaye):", round(float(ozet["max_drawdown_sermaye"]), 4))
        print("CAGR:", pm.get("cagr"))
        print("Kalite senaryosu:", pm.get("kalite_senaryo_kodu"), "-", pm.get("kalite_senaryo_aciklama"))

        logger.info("En fazla eş zamanlı pozisyon: %s", sonuc.max_es_zamanli)
        logger.info("Ortalama eş zamanlı pozisyon: %s", sonuc.ort_es_zamanli)
        print("En fazla eş zamanlı pozisyon:", sonuc.max_es_zamanli)
        print("Ortalama eş zamanlı pozisyon:", round(sonuc.ort_es_zamanli, 4))
    else:
        backtester = Backtester(cfg)
        sembol_bazli: Dict[str, List[Dict[str, Any]]] = {}
        for sembol, hazir in islenmis.items():
            sembol_bazli[sembol] = backtester.run(hazir, ticker=sembol)

        tumu = combine_ticker_trades(sembol_bazli)
        tumu.sort(key=lambda x: str(x.get("exit_date", "")))
        getiriler = [float(x["return_pct"]) for x in tumu]
        ozet = summarize_returns(getiriler)
        ec = equity_curve(getiriler)
        pd.DataFrame({"equity": ec}).to_csv(cikti / "equity_curve.csv", index=False)

    tablo = trades_to_dataframe(tumu)
    csv_yol = cikti / "islemler.csv"
    tablo.to_csv(csv_yol, index=False)

    ow, ol = ozet.get("ortalama_kazanc"), ozet.get("ortalama_kayip")
    logger.info("Ortalama kazanç (kazanan): %s", ow)
    logger.info("Ortalama kayıp (kaybeden): %s", ol)
    print("Ortalama kazanç (kazanan):", ow)
    print("Ortalama kayıp (kaybeden):", ol)
    if np.isfinite(ow) and np.isfinite(ol) and ol != 0:
        print("Kazanç / |kayıp| oranı:", ow / abs(ol))

    if sermaye_modu:
        _islem_getiri_debug_yaz(tumu)
        tail = kuyruk_konsantrasyonu(tumu, ust_n=20)
        ozet["tail_ust20_kazanca_oran"] = tail.get("ust_n_kazanca_oran")
        ozet["tail_driven_adayi"] = tail.get("tail_driven_adayi")
        ozet["kuyruk_orani_anlamli"] = tail.get("kuyruk_orani_anlamli")
        ozet["tail_detay"] = tail
        logger.info(
            "Kuyruk analizi: ust20 / brut kazanan PnL orani=%s kuyruk_odakli_aday=%s anlamli=%s",
            tail.get("ust_n_kazanca_oran"),
            tail.get("tail_driven_adayi"),
            tail.get("kuyruk_orani_anlamli"),
        )
        print(
            "Kuyruk (ust 20 kazanan PnL / brut kazanan PnL):",
            tail.get("ust_n_kazanca_oran"),
            "| kuyruk_odakli_aday:",
            tail.get("tail_driven_adayi"),
            "| oran_anlamli (kazanan>20):",
            tail.get("kuyruk_orani_anlamli"),
        )

    ozet_kayit = {
        "strateji": strateji_adi,
        "konfig": str(cfg_path),
        "cikti_csv": str(csv_yol),
        "equity_csv": str(cikti / "equity_curve.csv"),
        "sermaye_kisitli_mod": sermaye_modu,
        **ozet,
    }
    (cikti / "ozet.json").write_text(
        json.dumps(_json_guvenli(ozet_kayit), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (cikti / "rapor.md").write_text(
        _rapor_md(strateji_adi, cfg_path, ozet, len(tumu)),
        encoding="utf-8",
    )
    return ozet_kayit


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Araştırma: strateji + store + rapor")
    parser.add_argument("--strategy", required=True, choices=list(STRATEGY_MAP.keys()))
    parser.add_argument("--config", required=True, help="YAML (örn. config/pullback.yaml)")
    parser.add_argument("--grid", action="store_true", help="YAML içindeki grid listesini tara")
    parser.add_argument(
        "--walkforward",
        action="store_true",
        help="Walk-forward test pencereleri (YAML veya varsayılan)",
    )
    parser.add_argument(
        "--random-baseline",
        action="store_true",
        help="Aynı veri/çıkış ile rastgele giriş baseline (alpha kontrolü)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path

    ham_cfg = load_config(cfg_path)

    if args.grid:
        grid_dict = _grid_parametreleri(ham_cfg)
        if not grid_dict:
            raise SystemExit("YAML içinde geçerli 'grid:' bölümü yok.")

        ana_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        ust_klasor = PROJECT_ROOT / "outputs" / "research" / f"{args.strategy}_grid_{ana_ts}"
        ust_klasor.mkdir(parents=True, exist_ok=True)

        kombinasyonlar = list(generate_grid(grid_dict))
        logger.info("Grid kombinasyon sayısı: %d", len(kombinasyonlar))

        ham_temel = {k: v for k, v in ham_cfg.items() if k != "grid"}
        veri_cache: Optional[Dict[str, pd.DataFrame]] = None
        data_sig = None

        for idx, combo in enumerate(kombinasyonlar):
            birlesik_ham = deepcopy(ham_temel)
            birlesik_ham.update(combo)
            cfg = _birlesik_konfig(birlesik_ham)
            data_anahtari = json.dumps(cfg.get("data") or {}, sort_keys=True)
            if veri_cache is None or data_sig != data_anahtari:
                veri_cache = load_universe_frames(cfg)
                data_sig = data_anahtari

            alt = ust_klasor / f"combo_{idx:04d}"
            parca = "_".join(f"{k}={v}" for k, v in sorted(combo.items()) if len(str(v)) < 24)
            if len(parca) > 80:
                parca = parca[:77] + "..."
            alt = ust_klasor / f"combo_{idx:04d}_{parca}"
            try:
                oz = tek_calistirma(
                    cfg,
                    birlesik_ham,
                    args.strategy,
                    cfg_path,
                    alt,
                    veri_on_yuklu=veri_cache,
                )
                logger.info("Combo %d: işlem=%s bilesik=%s", idx, oz.get("islem_sayisi"), oz.get("bilesik_getiri"))
            except Exception as exc:  # pylint: disable=broad-except
                logger.exception("Combo %d hata: %s", idx, exc)

        ozet_tumu = {"ust_klasor": str(ust_klasor), "kombinasyon": len(kombinasyonlar)}
        (ust_klasor / "grid_ozet.json").write_text(
            json.dumps(ozet_tumu, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(ozet_tumu, indent=2, ensure_ascii=False))
        return

    if args.walkforward:
        pencereler = yaml_pencereleri_al(ham_cfg)
        ana_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        ust_klasor = PROJECT_ROOT / "outputs" / "research" / f"{args.strategy}_walkforward_{ana_ts}"
        ust_klasor.mkdir(parents=True, exist_ok=True)

        temel_cfg = _birlesik_konfig(deepcopy(ham_cfg))
        veri_cache = load_universe_frames(temel_cfg)

        for pen in pencereler:
            cfg_test = _birlesik_konfig(konfig_test_giris_araligi(temel_cfg, pen))
            alt = ust_klasor / f"test_{pen['ad']}"
            tek_calistirma(
                cfg_test,
                ham_cfg,
                args.strategy,
                cfg_path,
                alt,
                veri_on_yuklu=veri_cache,
            )
        print(json.dumps({"ust_klasor": str(ust_klasor), "pencere_sayisi": len(pencereler)}, indent=2, ensure_ascii=False))
        return

    cfg = _birlesik_konfig(deepcopy(ham_cfg))
    cikti = _zaman_damgali_cikti_klasoru(args.strategy)
    logger.info("Çıktı klasörü: %s", cikti)
    ozet_kayit = tek_calistirma(cfg, ham_cfg, args.strategy, cfg_path, cikti)
    print(json.dumps(_json_guvenli(ozet_kayit), indent=2, ensure_ascii=False))

    if args.random_baseline and _sermaye_kisitli_mi(cfg):
        cfg_r = deepcopy(cfg)
        cfg_r["baseline_random_entry"] = True
        alt = cikti / "rastgele_giris_baseline"
        print("--- Rastgele giriş baseline (aynı çıkış kuralları) ---")
        oz_r = tek_calistirma(cfg_r, ham_cfg, args.strategy, cfg_path, alt, veri_on_yuklu=None)
        print("Strateji CAGR:", ozet_kayit.get("cagr"), "| Rastgele CAGR:", oz_r.get("cagr"))
        print(
            "Strateji Sharpe(yıllık):",
            ozet_kayit.get("sharpe_gunluk_yillik"),
            "| Rastgele:",
            oz_r.get("sharpe_gunluk_yillik"),
        )
        if oz_r.get("sermaye_son") and ozet_kayit.get("sermaye_son"):
            fark_oran = abs(float(oz_r["sermaye_son"]) - float(ozet_kayit["sermaye_son"])) / float(
                ozet_kayit["sermaye_son"]
            )
            if fark_oran < 0.08:
                print(
                    "Uyarı: Sonuçlar çok yakın → sinyal seçiminin ek alpha katkısı zayıf olabilir (örneklem tek başına yeterli değil)."
                )


if __name__ == "__main__":
    main()
