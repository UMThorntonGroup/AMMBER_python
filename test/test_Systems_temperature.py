"""
Tests for temperature-dependent quadratic phases and systems (parameters
linear in T).
"""

import json

import numpy as np
import pytest
from pycalphad import Database
from scipy.optimize import fsolve

from ammber.Systems import (
    IsothermalDiscreteSystem,
    IsothermalQuadraticPhase,
    IsothermalQuadraticSystem,
    TemperatureDependentQuadraticPhase,
    TemperatureDependentQuadraticSystem,
)

PARAMS = dict(
    A=[[4e4, 5e3], [5e3, 6e4]], A1=[[-10.0, 1.0], [1.0, -20.0]],
    B=[100.0, -200.0], B1=[0.5, 0.25],
    C=-1e4, C1=-8.0,
    c_ref=[0.1, 0.2], c_ref_1=[1e-4, -5e-5],
)


def make_phase(name="FCC"):
    return TemperatureDependentQuadraticPhase(name, **PARAMS)


def test_parameters_are_linear_in_T():
    phase = make_phase()
    T = 750.0
    np.testing.assert_allclose(phase.get_A(T), np.array(PARAMS["A"]) + np.array(PARAMS["A1"]) * T)
    np.testing.assert_allclose(phase.get_B(T), np.array(PARAMS["B"]) + np.array(PARAMS["B1"]) * T)
    assert phase.get_C(T) == pytest.approx(PARAMS["C"] + PARAMS["C1"] * T)
    np.testing.assert_allclose(phase.get_c_ref(T), np.array(PARAMS["c_ref"]) + np.array(PARAMS["c_ref_1"]) * T)

    iso = phase.at_temperature(T)
    assert isinstance(iso, IsothermalQuadraticPhase) and iso.T == T
    c = np.array([[0.15, 0.25], [0.3, 0.1]])
    np.testing.assert_allclose(phase.free_energy(c, T), iso.free_energy(c))
    np.testing.assert_allclose(phase.free_energy(c[0], T), iso.free_energy(c[0]))


def test_defaults_are_temperature_independent():
    phase = TemperatureDependentQuadraticPhase("P", A=np.eye(2), B=[1.0, 2.0], C=3.0, c_ref=[0.1, 0.2])
    for T in (300.0, 900.0):
        np.testing.assert_allclose(phase.get_A(T), np.eye(2))
        assert phase.get_C(T) == 3.0


@pytest.mark.parametrize("kwargs, message", [
    ({"A": [[1.0, 2.0], [0.0, 1.0]]}, "A must be symmetric"),
    ({"A1": [[0.0, 1.0], [0.0, 0.0]]}, "A1 must be symmetric"),
    ({"A1": np.zeros((3, 3))}, "A1 must have shape"),
    ({"B1": [1.0]}, "B1 must contain 2"),
    ({"c_ref_1": [1.0, 2.0, 3.0]}, "c_ref_1 must contain 2"),
])
def test_phase_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        TemperatureDependentQuadraticPhase("P", **{**PARAMS, **kwargs})


def test_from_isothermal_recovers_linear_parameters():
    source = make_phase()
    temperatures = [700.0, 750.0, 800.0, 850.0]
    fitted = TemperatureDependentQuadraticPhase.from_isothermal(
        [source.at_temperature(T) for T in temperatures]
    )
    assert fitted.name == "FCC"
    for key in ("A", "A1", "B", "B1", "c_ref", "c_ref_1"):
        np.testing.assert_allclose(getattr(fitted, key), np.array(PARAMS[key]), rtol=1e-7, atol=1e-9)
    assert fitted.C == pytest.approx(PARAMS["C"]) and fitted.C1 == pytest.approx(PARAMS["C1"])
    assert all(r < 1e-6 for r in fitted.fit_residuals.values())


def test_from_isothermal_reports_residuals_of_nonlinear_data():
    base = make_phase()
    phases = []
    for T in (700.0, 750.0, 800.0):
        iso = base.at_temperature(T)
        iso.C += 1e-3 * (T - 750.0) ** 2  # curvature in T that a line cannot follow
        phases.append(iso)
    fitted = TemperatureDependentQuadraticPhase.from_isothermal(phases)
    assert fitted.fit_residuals["C"] > 0.5
    assert fitted.fit_residuals["A"] < 1e-6


def test_from_isothermal_errors_and_warnings():
    iso = make_phase().at_temperature(700.0)
    with pytest.raises(ValueError, match="two distinct temperatures"):
        TemperatureDependentQuadraticPhase.from_isothermal([iso, iso])
    with pytest.raises(TypeError, match="IsothermalQuadraticPhase"):
        TemperatureDependentQuadraticPhase.from_isothermal([make_phase()])
    soft = IsothermalQuadraticPhase("S", A=[[1.0, 0.0], [0.0, 1.0]], B=[0, 0], C=0, c_ref=[0.1, 0.1], T=700.0)
    negative = IsothermalQuadraticPhase("S", A=[[-1.0, 0.0], [0.0, 1.0]], B=[0, 0], C=0, c_ref=[0.1, 0.1], T=800.0)
    with pytest.warns(UserWarning, match="not positive definite at T=800"):
        TemperatureDependentQuadraticPhase.from_isothermal([soft, negative])


def test_positive_definite_interval():
    phase = TemperatureDependentQuadraticPhase("P", A=[[2.0, 0], [0, 2.0]], A1=[[-0.01, 0], [0, 0.0]],
                                               B=[0, 0], C=0, c_ref=[0, 0])
    assert phase.is_positive_definite(100.0) and not phase.is_positive_definite(300.0)


def isothermal_systems(temperatures, names=("FCC", "BCC")):
    systems = []
    for T in temperatures:
        system = IsothermalQuadraticSystem(["B", "C"], "A", T=T)
        for name in names:
            system.phases[name] = make_phase(name).at_temperature(T)
        systems.append(system)
    return systems


def test_system_from_isothermal_and_at_temperature():
    system = TemperatureDependentQuadraticSystem.from_isothermal(isothermal_systems([700.0, 800.0]))
    assert system.components == ["B", "C"] and system.solution_component == "A"
    assert list(system.phases) == ["FCC", "BCC"]
    iso = system.at_temperature(725.0)
    assert isinstance(iso, IsothermalQuadraticSystem) and iso.T == 725.0
    np.testing.assert_allclose(iso.phases["BCC"].A, make_phase().get_A(725.0))


def test_system_from_isothermal_errors():
    a, b = isothermal_systems([700.0, 800.0])
    del b.phases["BCC"]
    with pytest.raises(ValueError, match="same phases"):
        TemperatureDependentQuadraticSystem.from_isothermal([a, b])
    a, b = isothermal_systems([700.0, 800.0])
    b.solution_component = "X"
    with pytest.raises(ValueError, match="share components"):
        TemperatureDependentQuadraticSystem.from_isothermal([a, b])
    a, b = isothermal_systems([700.0, 800.0])
    b.phases["FCC"].T = 750.0
    with pytest.raises(ValueError, match="T=750"):
        TemperatureDependentQuadraticSystem.from_isothermal([a, b])


def test_add_phase():
    system = TemperatureDependentQuadraticSystem(["B", "C"], "A")
    system.add_phase(make_phase("FCC"))
    assert list(system.phases) == ["FCC"]
    with pytest.raises(ValueError, match="independent components"):
        system.add_phase(TemperatureDependentQuadraticPhase("X", A=[[1.0]], B=[0.0], C=0.0, c_ref=[0.1]))
    with pytest.raises(TypeError):
        system.add_phase(make_phase().at_temperature(700.0))


def test_add_to_dict_writes_the_cpp_keys():
    system = TemperatureDependentQuadraticSystem.from_isothermal(isothermal_systems([700.0, 800.0]))
    out = {"phases": {"FCC": {"D": [[1e-9, 0], [0, 1e-9]]}}, "sigma": [[0.1, 0.2], [0.2, 0.1]]}
    result = system.add_to_dict(out, add_templates=True, c0={"BCC": [0.3, 0.1]}, Vm=1e-5)
    assert result is out
    # Every key TemperatureDependentQuadraticSystem::from_json reads
    assert {"Vm", "l_int", "convert_fractional_to_volumetric_energy", "solution_component", "components",
            "phases", "phase_order", "sigma", "mu_int", "mu_int_Q", "order_parameters"} <= set(out)
    for entry in out["phases"].values():
        assert {"C", "C1", "D", "Q", "A", "A1", "B", "B1", "c_ref", "c_ref_1", "c0"} <= set(entry)
    assert out["phases"]["FCC"]["D"] == [[1e-9, 0], [0, 1e-9]]  # kept
    assert out["phases"]["FCC"]["Q"] == [[-1.0, -1.0], [-1.0, -1.0]]
    assert out["phases"]["BCC"]["c0"] == [0.3, 0.1]
    assert out["mu_int_Q"] == [[-1.0, -1.0], [-1.0, -1.0]]
    assert out["sigma"] == [[0.1, 0.2], [0.2, 0.1]]
    assert out["Vm"] == 1e-5
    np.testing.assert_allclose(out["phases"]["FCC"]["A1"], PARAMS["A1"], rtol=1e-7)
    assert out["phases"]["FCC"]["C1"] == pytest.approx(PARAMS["C1"])
    json.dumps(out)


def test_add_to_dict_warns_on_mu_int_Q_size():
    system = TemperatureDependentQuadraticSystem.from_isothermal(isothermal_systems([700.0, 800.0]))
    with pytest.warns(UserWarning, match="mu_int_Q"):
        system.add_to_dict({"mu_int_Q": [[1.0]]})


def binary_common_tangent(a, b):
    """Common-tangent compositions of two 1-component quadratic phases."""
    def residual(z):
        c1, c2 = z
        slope1 = a.A[0, 0] * (c1 - a.c_ref[0]) + a.B[0]
        slope2 = b.A[0, 0] * (c2 - b.c_ref[0]) + b.B[0]
        G1, G2 = a.free_energy(np.array([c1]))[0], b.free_energy(np.array([c2]))[0]
        return [slope1 - slope2, (G1 - slope1 * c1) - (G2 - slope2 * c2)]
    return fsolve(residual, [a.c_ref[0], b.c_ref[0]], xtol=1e-12)


def test_alcu_fits_interpolate_between_temperatures():
    """
    Fit FCC_A1 + AL2CU at 700, 750 and 800 K, make the linear-in-T system, and
    compare it with a direct fit at 725 K.

    Each phase's absolute G is curved in T (d2G/dT2 = -Cp/T), so a line misses
    it by tens of J/mol, but that error is nearly the same for both phases: the
    equilibrium compositions and the energy difference between the phases,
    which drive the phase-field model, are reproduced closely.
    """
    db = Database("test/databases/AlCu.TDB")
    x = [0.15]

    def fit(T):
        system = IsothermalDiscreteSystem()
        system.fromTDB(db, ["CU"], "AL", T, phase_list=["FCC_A1", "AL2CU"], n=400)
        equilibrium = system.get_equilibrium(x)
        data = system.mask_near_equilibrium(x, xdist=0.02)
        return IsothermalQuadraticSystem().from_discrete(data, equilibrium=equilibrium)

    fits = [fit(T) for T in (700.0, 750.0, 800.0)]
    names = set(fits[0].phases)
    assert names == {"FCC_A1_0", "AL2CU"} and all(set(f.phases) == names for f in fits)
    system = TemperatureDependentQuadraticSystem.from_isothermal(fits)
    for name in names:
        assert system.phases[name].is_positive_definite(700.0)
        assert system.phases[name].is_positive_definite(800.0)

    direct = fit(725.0)
    interpolated = system.at_temperature(725.0)
    fcc, al2cu = "FCC_A1_0", "AL2CU"
    np.testing.assert_allclose(
        binary_common_tangent(interpolated.phases[fcc], interpolated.phases[al2cu]),
        binary_common_tangent(direct.phases[fcc], direct.phases[al2cu]),
        atol=2.5e-3,  # one grid step at n=400
    )

    def energy_difference(s):
        return (s.phases[al2cu].free_energy(np.array([0.33]))[0]
                - s.phases[fcc].free_energy(np.array([0.01]))[0])
    assert energy_difference(interpolated) == pytest.approx(energy_difference(direct), abs=5.0)  # J/mol


def two_isotherms(name="P"):
    """Two isothermal fits of one phase whose c_ref moves with T."""
    return [
        IsothermalQuadraticPhase(name, A=[[4e4, 5e3], [5e3, 6e4]], B=[100.0, -50.0], C=-1e4,
                                 c_ref=[0.10, 0.20], T=700.0),
        IsothermalQuadraticPhase(name, A=[[3e4, 2e3], [2e3, 5e4]], B=[80.0, -20.0], C=-1.1e4,
                                 c_ref=[0.14, 0.16], T=800.0),
    ]


@pytest.mark.parametrize("c_ref, expected", [
    ("mean", [0.12, 0.18]),
    ([0.3, 0.1], [0.3, 0.1]),
])
def test_common_c_ref_interpolates_the_energy_linearly(c_ref, expected):
    phases = two_isotherms()
    originals = [(p.c_ref.copy(), p.B.copy(), p.C) for p in phases]
    fitted = TemperatureDependentQuadraticPhase.from_isothermal(phases, c_ref=c_ref)

    np.testing.assert_allclose(fitted.c_ref, expected)
    np.testing.assert_allclose(fitted.c_ref_1, 0.0, atol=1e-15)
    c = np.array([[0.0, 0.0], [0.1, 0.2], [0.14, 0.16], [0.5, 0.3]])
    # Each isotherm is reproduced exactly, and in between G is their linear interpolation
    for p in phases:
        np.testing.assert_allclose(fitted.free_energy(c, p.T), p.free_energy(c), rtol=1e-12)
    for s in (0.25, 0.5, 0.8):
        T = 700.0 + 100.0 * s
        expected_G = (1 - s) * phases[0].free_energy(c) + s * phases[1].free_energy(c)
        np.testing.assert_allclose(fitted.free_energy(c, T), expected_G, rtol=1e-12)
    # The input phases are not modified
    for p, (c0, B0, C0) in zip(phases, originals):
        np.testing.assert_array_equal(p.c_ref, c0)
        np.testing.assert_array_equal(p.B, B0)
        assert p.C == C0


def test_default_fits_c_ref_and_is_not_linear_in_the_energy():
    phases = two_isotherms()
    fitted = TemperatureDependentQuadraticPhase.from_isothermal(phases)
    np.testing.assert_allclose(fitted.get_c_ref(700.0), [0.10, 0.20])
    np.testing.assert_allclose(fitted.get_c_ref(800.0), [0.14, 0.16])
    c = np.array([[0.0, 0.0], [0.5, 0.3]])
    interpolated = 0.5 * (phases[0].free_energy(c) + phases[1].free_energy(c))
    assert np.max(np.abs(fitted.free_energy(c, 750.0) - interpolated)) > 1.0


def test_common_c_ref_errors():
    with pytest.raises(ValueError, match='"mean"'):
        TemperatureDependentQuadraticPhase.from_isothermal(two_isotherms(), c_ref="median")
    with pytest.raises(ValueError, match="2 compositions"):
        TemperatureDependentQuadraticPhase.from_isothermal(two_isotherms(), c_ref=[0.1])


def test_system_common_c_ref_per_phase():
    systems = []
    for i, T in enumerate((700.0, 800.0)):
        system = IsothermalQuadraticSystem(["B", "C"], "A", T=T)
        system.phases["P"] = two_isotherms("P")[i]
        system.phases["Q"] = two_isotherms("Q")[i]
        systems.append(system)

    every = TemperatureDependentQuadraticSystem.from_isothermal(systems, c_ref="mean")
    assert all(np.allclose(p.c_ref_1, 0.0) for p in every.phases.values())

    mixed = TemperatureDependentQuadraticSystem.from_isothermal(systems, c_ref={"P": [0.2, 0.2]})
    np.testing.assert_allclose(mixed.phases["P"].c_ref, [0.2, 0.2])
    np.testing.assert_allclose(mixed.phases["P"].c_ref_1, 0.0, atol=1e-15)
    assert not np.allclose(mixed.phases["Q"].c_ref_1, 0.0)  # Q not listed: fitted

    with pytest.raises(ValueError, match="not in the systems"):
        TemperatureDependentQuadraticSystem.from_isothermal(systems, c_ref={"R": "mean"})
