"""Measurement-only power regression; no gate changes or model execution."""
import runpy
from fractions import Fraction
from pathlib import Path

power = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "gate_power_tables.py"))


def test_heldout_profiles():
    assert sorted(power["family_profiles"]()) == [(7, 8, 8), (8, 7, 8), (8, 8, 7), (8, 8, 8)]


def test_conditional_power():
    p = power["p_pass"](24, 23, 0.95)
    assert abs(p - 0.6608172656) < 1e-7
    assert abs((1 - p) - 0.3391827344) < 1e-7


def test_rounded_operating_point():
    n, k, target, comparison = power["first_operating_point"](Fraction("0.9333"), 0.9167)
    assert (n, k) == (163, 153)
    assert abs(target - 0.8056722951) < 1e-8
    assert abs(comparison - 0.1938348779) < 1e-8


def test_exact_rate_operating_point():
    n, k, target, comparison = power["first_operating_point"](Fraction(14, 15), 11 / 12)
    assert (n, k) == (162, 152)
    assert abs(target - 0.8108600351) < 1e-8
    assert abs(comparison - 0.1996984296) < 1e-8
