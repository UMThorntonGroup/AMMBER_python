"""
Tests for ammber.mcp_server.analysis (no MCP SDK needed).
"""

import numpy as np
import pytest

from ammber.Systems import IsothermalDiscreteSystem, IsothermalQuadraticPhase
from ammber.mcp_server import analysis


def quad(name, A, B, C, c_ref):
    return IsothermalQuadraticPhase(name, np.atleast_2d(A), np.atleast_1d(B), C, np.atleast_1d(c_ref))


def test_symmetric_binary_common_tangent():
    phases = {"a": quad("a", 1e4, 0.0, 0.0, 0.2), "b": quad("b", 1e4, 0.0, 0.0, 0.8)}
    sol = analysis.quadratic_equilibrium(phases, ["a", "b"], [0.5], [100.0], [0.4, 0.6])
    assert sol["converged"]
    assert sol["slope"] == pytest.approx([0.0], abs=1e-6)
    assert sol["compositions"]["a"] == pytest.approx([0.2])
    assert sol["compositions"]["b"] == pytest.approx([0.8])
    assert sol["fractions"] == pytest.approx({"a": 0.5, "b": 0.5})


def check_common_tangent(phases, sol, x):
    """Every phase sits where its slope is mu, on one plane, and the lever rule holds."""
    mu, intercept = sol["slope"], sol["intercept"]
    total = np.zeros_like(np.asarray(x, dtype=float))
    for name, c in sol["compositions"].items():
        p = phases[name]
        assert p.A @ (c - p.c_ref) + p.B == pytest.approx(mu, rel=1e-8, abs=1e-6)
        assert p.free_energy(c) - mu @ c == pytest.approx(intercept, abs=1e-6)
        total += sol["fractions"][name] * c
    assert total == pytest.approx(x, abs=1e-9)
    assert sum(sol["fractions"].values()) == pytest.approx(1.0)


def test_asymmetric_binary_common_tangent():
    phases = {"a": quad("a", 2e4, -500.0, 100.0, 0.1), "b": quad("b", 5e4, 300.0, -50.0, 0.7)}
    sol = analysis.quadratic_equilibrium(phases, ["a", "b"], [0.4], [0.0], [0.5, 0.5])
    assert sol["converged"]
    check_common_tangent(phases, sol, [0.4])


def test_ternary_three_phase_equilibrium():
    phases = {
        "a": quad("a", [[3e4, 5e3], [5e3, 2e4]], [100.0, -200.0], 0.0, [0.1, 0.1]),
        "b": quad("b", [[5e4, 0.0], [0.0, 8e4]], [-300.0, 50.0], 20.0, [0.6, 0.1]),
        "c": quad("c", [[4e4, -1e4], [-1e4, 6e4]], [0.0, 0.0], -10.0, [0.1, 0.6]),
    }
    x = [0.27, 0.25]
    sol = analysis.quadratic_equilibrium(phases, list(phases), x, [0.0, 0.0], [1 / 3] * 3)
    assert sol["converged"]
    check_common_tangent(phases, sol, x)


def test_single_phase_equilibrium():
    phases = {"a": quad("a", [[3e4, 0], [0, 2e4]], [10.0, -20.0], 5.0, [0.2, 0.3])}
    sol = analysis.quadratic_equilibrium(phases, ["a"], [0.25, 0.3], None, None)
    assert sol["fractions"] == {"a": 1.0}
    assert sol["slope"] == pytest.approx([3e4 * 0.05 + 10.0, -20.0])
    check_common_tangent(phases, sol, [0.25, 0.3])


def test_grand_potential_is_minimum_of_G_minus_plane():
    p = quad("a", [[3e4, 5e3], [5e3, 2e4]], [100.0, -200.0], 7.0, [0.1, 0.2])
    mu = np.array([250.0, -40.0])
    omega, c = analysis.grand_potential(p, mu)
    assert omega == pytest.approx(p.free_energy(c) - mu @ c)
    for dc in ([1e-3, 0], [0, 1e-3], [-1e-3, 1e-3]):
        assert p.free_energy(c + dc) - mu @ (c + dc) > omega


def test_phases_from_vertices_merges_a_phase_with_two_vertices():
    vertices = [("A", np.array([0.1, 0.1]), 0.0), ("A", np.array([0.1, 0.3]), 0.0), ("B", np.array([0.7, 0.2]), 0.0)]
    grouped = analysis.phases_from_vertices(vertices, [0.4, 0.2])
    assert list(grouped) == ["A", "B"]
    f_a, c_a = grouped["A"]
    f_b, c_b = grouped["B"]
    assert f_a + f_b == pytest.approx(1.0)
    assert f_a * c_a + f_b * c_b == pytest.approx([0.4, 0.2])
    assert c_a[0] == pytest.approx(0.1)


def test_source_phase_maps_miscibility_branches():
    system = IsothermalDiscreteSystem(["CU"], "AL")
    system.add_phase("FCC_A1", [0.1, 0.2], [0.0, 0.0])
    system.add_phase("PHASE_2X", [0.1, 0.2], [0.0, 0.0])
    assert analysis.source_phase(system, "FCC_A1") == "FCC_A1"
    assert analysis.source_phase(system, "FCC_A1_0") == "FCC_A1"
    assert analysis.source_phase(system, "PHASE_2X") == "PHASE_2X"
    assert analysis.source_phase(system, "BCC_A2_1") is None


def test_chemical_potentials():
    assert analysis.chemical_potentials([5.0, -3.0], 10.0, ["AG", "CU"], "AL") == {"AL": 10.0, "AG": 15.0, "CU": 7.0}
