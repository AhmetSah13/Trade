# -*- coding: utf-8 -*-
"""
Phase 8: Multi-Strategy Runner.

strategies.yaml'daki stratejiler için sinyal üretir, strategy_name ekleyip birleştirir,
tek latest_signals.csv yazar.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd
import yaml

from .daily_signal_generator import generate_signals_dataframe

logger = logging.getLogger(__name__)

DEFAULT_STRATEGIES_PATH = Path("configs/strategies.yaml")


def load_strategies_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """strategies.yaml yükler; geçersizse boş dict veya tek default strateji döner."""
    p = Path(path or DEFAULT_STRATEGIES_PATH)
    if not p.exists():
        logger.warning("Strateji config bulunamadı: %s", p)
        return {}
    try:
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception:  # pylint: disable=broad-except
        logger.warning("strategies.yaml okunamadı")
        return {}
    if not data or not isinstance(data, dict):
        return {}
    return data


def normalize_allocation_weights(strategies: Dict[str, Any]) -> Dict[str, Any]:
    """allocation_weight toplamı 1.0 olacak şekilde normalize eder."""
    total = 0.0
    for name, cfg in strategies.items():
        if isinstance(cfg, dict):
            w = float(cfg.get("allocation_weight", 0.0))
            total += w
    if total <= 0:
        n = len([c for c in strategies.values() if isinstance(c, dict)])
        if n > 0:
            w = 1.0 / n
            out = {}
            for name, cfg in strategies.items():
                if isinstance(cfg, dict):
                    out[name] = {**cfg, "allocation_weight": w}
                else:
                    out[name] = cfg
            return out
    if total <= 0:
        return strategies
    out = {}
    for name, cfg in strategies.items():
        if isinstance(cfg, dict):
            out[name] = {**cfg, "allocation_weight": cfg.get("allocation_weight", 0.0) / total}
        else:
            out[name] = cfg
    return out


def run_multi_strategy_signals(
    strategies_path: Optional[Path] = None,
    as_of_date: Optional[str] = None,
    period: Optional[str] = None,
    output_csv: Optional[Path] = None,
    state_dir: Optional[Path] = None,
    signal_quality_bands_cfg: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """
    Her strateji için sinyal üretir, strategy_name ekleyip birleştirir.
    output_csv veya state_dir verilirse latest_signals.csv yazar.
    Döndürür: birleşik sinyal DataFrame (strategy_name kolonu ile).
    """
    data = load_strategies_config(strategies_path)
    strategies = data.get("strategies") if isinstance(data.get("strategies"), dict) else {}
    if not strategies:
        logger.warning("Hiç strateji tanımı yok; boş sinyal döndürülüyor.")
        return pd.DataFrame(columns=["ticker", "signal_date", "ranking_score", "strategy_name"])

    strategies = normalize_allocation_weights(strategies)
    frames: List[pd.DataFrame] = []
    for strategy_name, cfg in strategies.items():
        if not isinstance(cfg, dict):
            continue
        df = generate_signals_dataframe(cfg, as_of_date=as_of_date, period=period)
        if df.empty:
            continue
        df["strategy_name"] = strategy_name
        frames.append(df)
    if not frames:
        combined = pd.DataFrame(columns=["ticker", "signal_date", "ranking_score", "strategy_name"])
    else:
        combined = pd.concat(frames, ignore_index=True)

    # Sinyal quality band kolonlarını, multi-strateji birleşiminde de üret.
    # (Günlük tek-strateji generator ile aynı davranış hedeflenir.)
    try:
        from .signal_quality_band import (
            assign_signal_quality_bands_to_dataframe,
            merge_signal_quality_band_config,
        )

        sq_cfg = merge_signal_quality_band_config(signal_quality_bands_cfg)
        if bool(sq_cfg.get("enabled", False)) and not combined.empty:
            combined = assign_signal_quality_bands_to_dataframe(
                combined,
                {"signal_quality_bands": dict(sq_cfg)},
            )
    except Exception:
        # Band üretimi isteğe bağlıdır; başarısızsa sinyal üretimi bozulmamalı.
        pass
    out_path = None
    if output_csv is not None:
        out_path = Path(output_csv)
    elif state_dir is not None:
        out_path = Path(state_dir) / "latest_signals.csv"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out_path, index=False)
        logger.info("Birleşik sinyaller yazıldı: %s (%d satır)", out_path, len(combined))
    return combined
