"""
Tests for Binary2ndOrderPhase, the binary quadratic phase with parameters
linear in temperature.
"""

import numpy as np
import pytest

from ammber.BinarySystems import Binary2ndOrderPhase, BinaryIsothermal2ndOrderPhase


def test_from_isothermal_recovers_linear_parameters():
    """fmin, kwell and cmin are values at Tref; dfmin, dkwell and dcmin their slopes."""
    source = Binary2ndOrderPhase("FCC", Tref=700.0, fmin=-2e4, dfmin=-30.0,
                                 kwell=5e4, dkwell=-20.0, cmin=0.1, dcmin=2e-4)
    temperatures = [700.0, 750.0, 800.0]
    samples = []
    for T in temperatures:
        dT = T - source.Tref
        samples.append(BinaryIsothermal2ndOrderPhase(
            "FCC", fmin=source.fmin + source.dfmin * dT, kwell=source.kwell + source.dkwell * dT,
            cmin=source.cmin + source.dcmin * dT, T=T))

    fitted = Binary2ndOrderPhase("FCC", Tref=0.0)
    fitted.from_isothermal(samples)

    assert fitted.Tref == 700.0
    for name in ("fmin", "dfmin", "kwell", "dkwell", "cmin", "dcmin"):
        assert getattr(fitted, name) == pytest.approx(getattr(source, name), rel=1e-9, abs=1e-12)
    x = np.linspace(0.05, 0.15, 5)
    for T in temperatures + [725.0]:
        np.testing.assert_allclose(fitted.free_energy(x, T), source.free_energy(x, T), rtol=1e-9)
    for sample in samples:
        np.testing.assert_allclose(fitted.free_energy(x, sample.T), sample.free_energy(x), rtol=1e-9)


def test_from_isothermal_keeps_values_at_tref_after_change_tref():
    samples = [BinaryIsothermal2ndOrderPhase("P", fmin=-100.0 - 2.0 * (T - 500.0), kwell=1e3, cmin=0.5, T=T)
               for T in (500.0, 600.0)]
    phase = Binary2ndOrderPhase("P", Tref=0.0)
    phase.from_isothermal(samples)
    assert phase.fmin == pytest.approx(-100.0) and phase.dfmin == pytest.approx(-2.0)
    phase.change_Tref(600.0)
    assert phase.fmin == pytest.approx(-300.0) and phase.Tref == 600.0
