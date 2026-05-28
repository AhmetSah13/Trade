"""
Senaryo orkestrasyon katmanı.

YAML/JSON senaryo tanımlarını okur, parametre ızgarasını genişletir.
Deney çalıştırması experiment_runner.run_single_experiment ile yapılır;
bu modül sadece senaryo modeli ve grid üretiminden sorumludur.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Scenario:
    """Tek bir senaryo tanımı."""

    name: str
    ticker_files: List[str]
    periods: List[str]
    strategy_modes: List[str]
    holding_days: List[int]
    stop_loss: List[float]
    walk_forward: bool = True
    breakout_lookback: Optional[List[int]] = None
    volume_spike_multiplier: Optional[List[float]] = None
    # İsteğe bağlı: sinyal sıralama modu (portföy / aynı gün rakip sinyaller). Verilmezse baseline.
    ranking_mode: Optional[str] = None
    # İsteğe bağlı: çıkış modu ızgarası (exit_research). Verilmezse backtest eski strategy_mode çıkışını kullanır.
    exit_modes: Optional[List[str]] = None
    atr_period: Optional[List[int]] = None
    atr_multiplier: Optional[List[float]] = None
    exit_lookback: Optional[List[int]] = None
    take_profit_pct: Optional[List[Optional[float]]] = None
    # İsteğe bağlı: tam CSV'ye ek olarak en iyi N adayı ayrı dosyaya yaz (validation_total_trades >= 30 filtresi ile)
    top_n_candidates: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.ticker_files:
            raise ValueError("Senaryo en az bir ticker_files içermelidir.")
        if not self.periods:
            raise ValueError("Senaryo en az bir period içermelidir.")
        if not self.strategy_modes:
            raise ValueError("Senaryo en az bir strategy_mode içermelidir.")
        if not self.holding_days:
            raise ValueError("Senaryo en az bir holding_days değeri içermelidir.")
        if not self.stop_loss:
            raise ValueError("Senaryo en az bir stop_loss değeri içermelidir.")


def _ensure_list(x: Any) -> List[Any]:
    """Tek değeri [x], zaten liste ise olduğu gibi döndürür."""
    if isinstance(x, list):
        return x
    return [x]


def _parse_scenario(raw: dict) -> Scenario:
    """Ham sözlükten Scenario üretir; eksik alanlarda hata fırlatır."""
    name = raw.get("name")
    if not name or not isinstance(name, str):
        raise ValueError("Senaryo 'name' alanı zorunludur ve string olmalıdır.")
    ticker_files = _ensure_list(raw.get("ticker_files", []))
    periods = _ensure_list(raw.get("periods", []))
    strategy_modes = _ensure_list(raw.get("strategy_modes", []))
    holding_days = _ensure_list(raw.get("holding_days", []))
    stop_loss = _ensure_list(raw.get("stop_loss", []))
    walk_forward = raw.get("walk_forward", True)
    if isinstance(walk_forward, str):
        walk_forward = walk_forward.strip().lower() in ("true", "1", "yes")
    breakout_lookback = raw.get("breakout_lookback")
    if breakout_lookback is not None:
        breakout_lookback = [int(x) for x in _ensure_list(breakout_lookback)]
    volume_spike_multiplier = raw.get("volume_spike_multiplier")
    if volume_spike_multiplier is not None:
        volume_spike_multiplier = [float(x) for x in _ensure_list(volume_spike_multiplier)]
    ranking_mode = raw.get("ranking_mode")
    if ranking_mode is not None:
        ranking_mode = str(ranking_mode).strip().lower()
    else:
        ranking_mode = "baseline"
    exit_modes = raw.get("exit_modes")
    if exit_modes is not None:
        exit_modes = [str(x).strip().lower() for x in _ensure_list(exit_modes)]
    atr_period = raw.get("atr_period")
    if atr_period is not None:
        atr_period = [int(x) for x in _ensure_list(atr_period)]
    atr_multiplier = raw.get("atr_multiplier")
    if atr_multiplier is not None:
        atr_multiplier = [float(x) for x in _ensure_list(atr_multiplier)]
    exit_lookback = raw.get("exit_lookback")
    if exit_lookback is not None:
        exit_lookback = [int(x) for x in _ensure_list(exit_lookback)]
    take_profit_pct = raw.get("take_profit_pct")
    if take_profit_pct is not None:
        take_profit_pct = [float(x) if x is not None else None for x in _ensure_list(take_profit_pct)]
    top_n_candidates = raw.get("top_n_candidates")
    if top_n_candidates is not None:
        top_n_candidates = int(top_n_candidates)
    return Scenario(
        name=name.strip(),
        ticker_files=[str(f).strip() for f in ticker_files],
        periods=[str(p).strip() for p in periods],
        strategy_modes=[str(m).strip() for m in strategy_modes],
        holding_days=[int(h) for h in holding_days],
        stop_loss=[float(s) for s in stop_loss],
        walk_forward=bool(walk_forward),
        breakout_lookback=breakout_lookback,
        volume_spike_multiplier=volume_spike_multiplier,
        ranking_mode=ranking_mode,
        exit_modes=exit_modes,
        atr_period=atr_period,
        atr_multiplier=atr_multiplier,
        exit_lookback=exit_lookback,
        take_profit_pct=take_profit_pct,
        top_n_candidates=top_n_candidates,
    )


def load_scenarios(config_path: str | Path) -> List[Scenario]:
    """
    YAML veya JSON senaryo dosyasını okur, Scenario listesi döndürür.
    Dosya yoksa veya format hatası varsa açıklayıcı hata fırlatır.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Senaryo dosyası bulunamadı: {path}")

    try:
        import yaml
    except ImportError:
        raise ImportError(
            "YAML desteği için PyYAML gerekir: pip install pyyaml"
        ) from None

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        raise ValueError("Senaryo dosyası boş veya geçersiz YAML.")

    if not isinstance(data, dict):
        raise ValueError("Senaryo dosyası üst seviyede bir sözlük (dict) olmalıdır.")

    scenarios_key = data.get("scenarios")
    if scenarios_key is None:
        raise ValueError("Senaryo dosyasında 'scenarios' anahtarı bulunamalıdır.")

    scenario_list = _ensure_list(scenarios_key)
    result: List[Scenario] = []
    for i, block in enumerate(scenario_list):
        if not isinstance(block, dict):
            raise ValueError(f"Senaryo #{i+1} bir sözlük (dict) olmalıdır; alınan: {type(block)}")
        try:
            result.append(_parse_scenario(block))
        except (ValueError, TypeError) as e:
            raise ValueError(f"Senaryo #{i+1} ({block.get('name', '?')}) geçersiz: {e}") from e
    return result


def expand_scenario(scenario: Scenario) -> List[dict]:
    """
    Bir senaryoyu tüm parametre kombinasyonlarına genişletir.
    breakout_lookback ve volume_spike_multiplier verilmemişse config varsayılanları kullanılır.
    Her öğe: scenario_name, ticker_file, period, strategy_mode, holding_days, stop_loss,
    walk_forward, breakout_lookback, volume_spike_multiplier, ranking_mode,
    exit_mode, atr_period, atr_multiplier, exit_lookback, take_profit_pct (opsiyonel).
    """
    from config.settings import DATA_SETTINGS, EXIT_SETTINGS
    rows: List[dict] = []
    breakout_list = (
        scenario.breakout_lookback
        if scenario.breakout_lookback is not None
        else [DATA_SETTINGS.breakout_lookback]
    )
    volume_mult_list = (
        scenario.volume_spike_multiplier
        if scenario.volume_spike_multiplier is not None
        else [DATA_SETTINGS.volume_spike_multiplier]
    )
    exit_modes_list = scenario.exit_modes if scenario.exit_modes is not None else [None]
    atr_period_list = scenario.atr_period if scenario.atr_period is not None else [EXIT_SETTINGS.atr_period]
    atr_mult_list = scenario.atr_multiplier if scenario.atr_multiplier is not None else [EXIT_SETTINGS.atr_multiplier]
    exit_lookback_list = scenario.exit_lookback if scenario.exit_lookback is not None else [EXIT_SETTINGS.exit_lookback]
    take_profit_list = scenario.take_profit_pct if scenario.take_profit_pct is not None else [None]
    for ticker_file in scenario.ticker_files:
        for period in scenario.periods:
            for strategy_mode in scenario.strategy_modes:
                for holding_days in scenario.holding_days:
                    for stop_loss in scenario.stop_loss:
                        for breakout_lookback in breakout_list:
                            for volume_spike_multiplier in volume_mult_list:
                                for exit_mode in exit_modes_list:
                                    for atr_period in atr_period_list:
                                        for atr_multiplier in atr_mult_list:
                                            for exit_lookback in exit_lookback_list:
                                                for take_profit_pct in take_profit_list:
                                                    rows.append({
                                                        "scenario_name": scenario.name,
                                                        "ticker_file": ticker_file,
                                                        "period": period,
                                                        "strategy_mode": strategy_mode,
                                                        "holding_days": holding_days,
                                                        "stop_loss": stop_loss,
                                                        "walk_forward": scenario.walk_forward,
                                                        "breakout_lookback": breakout_lookback,
                                                        "volume_spike_multiplier": volume_spike_multiplier,
                                                        "ranking_mode": scenario.ranking_mode or "baseline",
                                                        "exit_mode": exit_mode,
                                                        "atr_period": atr_period,
                                                        "atr_multiplier": atr_multiplier,
                                                        "exit_lookback": exit_lookback,
                                                        "take_profit_pct": take_profit_pct,
                                                    })
    return rows
