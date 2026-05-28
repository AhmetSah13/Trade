"""
VIX filtresi unit testleri — yfinance çağrısı yok.
"""

from src.vix_filter import _classify, VixRegime


def test_normal():
    r = _classify(18.0)
    assert r.regime == VixRegime.NORMAL
    assert r.allow_new_positions is True
    assert r.position_scale == 1.0


def test_caution():
    r = _classify(27.0)
    assert r.regime == VixRegime.CAUTION
    assert r.allow_new_positions is False
    assert r.position_scale == 1.0


def test_elevated():
    r = _classify(35.0)
    assert r.regime == VixRegime.ELEVATED
    assert r.allow_new_positions is False
    assert r.position_scale == 0.5


def test_crisis():
    r = _classify(45.0)
    assert r.regime == VixRegime.CRISIS
    assert r.allow_new_positions is False
    assert r.position_scale == 0.0


def test_boundary_caution():
    r = _classify(25.0)
    assert r.regime == VixRegime.CAUTION


def test_boundary_crisis():
    r = _classify(40.0)
    assert r.regime == VixRegime.CRISIS

