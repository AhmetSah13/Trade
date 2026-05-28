# -*- coding: utf-8 -*-
"""Araştırma çalıştırmaları için odaklı log kurulumu."""

from __future__ import annotations

import logging
from pathlib import Path


def setup_research_logger(log_path: Path | None = None, level: int = logging.INFO) -> None:
    """
    Tek seferlik basit kurulum; dosya + konsol.
    log_path verilmezse sadece kök logger seviyesi ayarlanır (mevcut basicConfig ile uyumlu).
    """
    root = logging.getLogger()
    root.setLevel(level)
    if log_path is None:
        return
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root.addHandler(fh)
