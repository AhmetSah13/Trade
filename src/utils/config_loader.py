# -*- coding: utf-8 -*-
"""YAML araştırma konfigürasyonu yükleme."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    """
    YAML dosyasını okur; kök bir sözlük döner.
    Dosya yoksa FileNotFoundError.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Konfigürasyon bulunamadı: {p}")
    with p.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Konfigürasyon kökü dict olmalı: {p}")
    return raw
