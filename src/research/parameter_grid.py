# -*- coding: utf-8 -*-
"""Çok boyutlu parametre kombinasyonları üretir."""

from __future__ import annotations

import itertools
from typing import Any, Dict, Iterator, List


def generate_grid(param_dict: Dict[str, List[Any]]) -> Iterator[Dict[str, Any]]:
    """param_dict: {anahtar: [v1, v2, ...]} -> her kombinasyon bir dict."""
    keys = list(param_dict.keys())
    values = [param_dict[k] for k in keys]
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))
