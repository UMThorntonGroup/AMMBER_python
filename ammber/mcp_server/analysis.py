"""
Numerical helpers behind the MCP tools: summarizing discrete equilibria and
solving the equilibrium of a quadratic system. Independent of MCP, so they can
be tested and reused on their own.

Energies are in the units of the data (J/mol of atoms for TDB-derived systems).
A tangent plane is ``G = c @ slope + intercept``, with c the independent
mole fractions; the chemical potentials are ``mu_solvent = intercept`` and
``mu_i = intercept + slope_i``.
"""

import numpy as np
from scipy.optimize import root


def source_phase(system, name):
    """
    The sampled phase an equilibrium label refers to: the label itself, or
    for a miscibility-gap branch such as "FCC_A1_0", the phase it was split from.
    """
    if name in system.phases:
        return name
    base, _, suffix = name.rpartition("_")
    if suffix.isdigit() and base in system.phases:
        return base
    return None


def barycentric_weights(vertices, x):
    """Weights w (summing to 1) with x = w @ vertices, by least squares."""
    vertices = np.asarray(vertices, dtype=float)
    design = np.vstack((vertices.T, np.ones(len(vertices))))
    target = np.append(np.asarray(x, dtype=float), 1.0)
    weights, *_ = np.linalg.lstsq(design, target, rcond=None)
    return weights


def phases_from_vertices(vertices, x):
    """
    Group the vertices (name, composition, G) of an equilibrium facet by phase:
    each phase's fraction is the sum of its vertices' barycentric weights and
    its composition is their weighted mean (the lever rule).
    Returns {name: (fraction, composition)} in order of first appearance.
    """
    weights = barycentric_weights([c for _, c, _ in vertices], x)
    grouped = {}
    for (name, comp, _), w in zip(vertices, weights):
        total, weighted = grouped.get(name, (0.0, np.zeros_like(comp, dtype=float)))
        grouped[name] = (total + w, weighted + w * np.asarray(comp, dtype=float))
    out = {}
    for name, (total, weighted) in grouped.items():
        if abs(total) > 1e-12:
            out[name] = (float(total), weighted / total)
        else:  # a vertex with no weight: report its first composition
            out[name] = (0.0, np.asarray(next(c for n, c, _ in vertices if n == name), dtype=float))
    return out


def chemical_potentials(slope, intercept, components, solution_component):
    """{element: mu} from a tangent plane."""
    mu = {solution_component: float(intercept)}
    for c, s in zip(components, slope):
        mu[c] = float(intercept + s)
    return mu


def margin_above_plane(phase, slope, intercept):
    """Lowest G - plane over a discrete phase's points (>= 0 means not below the plane)."""
    return float(np.min(phase.Gdata - (phase.xdata @ slope + intercept)))


# ---------------------------------------------------------------------------
# Quadratic systems
# ---------------------------------------------------------------------------


def is_positive_definite(A):
    return bool(np.all(np.linalg.eigvalsh(A) > 0))


def grand_potential(phase, mu):
    """
    min over c of G(c) - mu @ c for a quadratic phase with positive definite A,
    and the minimizing composition.
    """
    d = np.linalg.solve(phase.A, mu - phase.B)
    c = phase.c_ref + d
    omega = phase.C - mu @ phase.c_ref - 0.5 * (mu - phase.B) @ d
    return float(omega), c


def quadratic_equilibrium(phases, names, x, mu0, f0):
    """
    Common-tangent equilibrium at overall composition x among the quadratic
    phases `names` (each with positive definite A).

    Unknowns are the tangent slope mu and the phase fractions f. Each phase
    sits at the composition minimizing G - mu @ c; the equations are equal
    grand potentials, sum f_i c_i = x and sum f_i = 1.

    Returns a dict with "converged", "slope", "intercept", "fractions" and
    "compositions" (keyed by name), and "residual".
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    p = len(names)
    ph = [phases[name] for name in names]

    if p == 1:
        phase = ph[0]
        slope = phase.A @ (x - phase.c_ref) + phase.B
        omega, _ = grand_potential(phase, slope)
        return {"converged": True, "slope": slope, "intercept": omega,
                "fractions": {names[0]: 1.0}, "compositions": {names[0]: x.copy()},
                "residual": 0.0}

    def residual(z):
        mu, f = z[:n], z[n:]
        omegas, comps = zip(*(grand_potential(phase, mu) for phase in ph))
        r_omega = [omegas[i] - omegas[0] for i in range(1, p)]
        r_x = sum(fi * ci for fi, ci in zip(f, comps)) - x
        return np.concatenate((r_omega, r_x, [np.sum(f) - 1.0]))

    # Equal-grand-potential rows are energies (J/mol) and the rest fractions:
    # scale the energy rows so the solver weighs them comparably
    z0 = np.concatenate((np.asarray(mu0, dtype=float), np.asarray(f0, dtype=float)))
    scale = max(1.0, float(np.max(np.abs([np.max(np.abs(phase.A)) for phase in ph]))))
    weights = np.concatenate((np.full(p - 1, 1.0 / scale), np.ones(n + 1)))
    sol = root(lambda z: residual(z) * weights, z0, method="hybr")
    mu, f = sol.x[:n], sol.x[n:]
    omegas, comps = zip(*(grand_potential(phase, mu) for phase in ph))
    return {
        "converged": bool(sol.success),
        "slope": mu,
        "intercept": float(np.mean(omegas)),
        "fractions": {name: float(fi) for name, fi in zip(names, f)},
        "compositions": {name: c for name, c in zip(names, comps)},
        "residual": float(np.max(np.abs(residual(sol.x)))),
    }
