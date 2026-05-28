# -*- coding: utf-8 -*-
"""
Pytest konfigürasyonu ve ortak fixture'lar.

- slow: Ağ veya ağır I/O kullanan testler; pytest -m "not slow" ile atlanabilir.
- serial: Paralel çalıştırmada (pytest-xdist) bazen bozulan testler; -n kullanılmadan çalıştırılmalı.
"""

from __future__ import annotations

import os

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "slow: ağ veya ağır I/O (pytest -m 'not slow' ile atla)",
    )
    config.addinivalue_line(
        "markers",
        "serial: paralel çalıştırmada güvenilir değil (-n kullanma)",
    )


@pytest.fixture(scope="session")
def _worker_id() -> str:
    """pytest-xdist worker id; paralel çalışmada benzersiz çıktı dizini için kullanılabilir."""
    return os.environ.get("PYTEST_XDIST_WORKER", "master")
