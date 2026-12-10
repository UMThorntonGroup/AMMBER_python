"""
Temperature-dependent fits for the MCP tools: combine isothermal fits made at
several temperatures into a TemperatureDependentQuadraticSystem (every
parameter linear in T) and check it. server.py registers the tools.
"""

import warnings
from dataclasses import dataclass, field

import numpy as np
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from ammber.Systems import TemperatureDependentQuadraticSystem

from . import analysis
from .pipeline import _named, _warning_messages

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class TemperaturePhase(BaseModel):
    c_ref_mode: str = Field(description='"fit" (c_ref fitted as a line) or "mean" (common reference)')
    c_ref: list[float] = Field(description="c_ref at T = 0; c_ref(T) = c_ref + c_ref_1 T")
    c_ref_1: list[float]
    A: list[list[float]] = Field(description="J/mol at T = 0; A(T) = A + A1 T")
    A1: list[list[float]]
    B: list[float]
    B1: list[float]
    C: float
    C1: float
    A_eigenvalues: dict[str, list[float]] = Field(description="eigenvalues of A at the lowest and highest fit temperature")
    positive_definite: bool = Field(description="A(T) is positive definite over the fit range")
    residuals: dict[str, float] = Field(
        description="largest deviation of the isothermal fits from each parameter's line "
                    "(J/mol for A, B, C; mole fraction for c_ref)"
    )


class TemperatureFitResult(BaseModel):
    tfit_id: str
    fit_ids: list[str] = Field(description="isothermal fits used, in order of temperature")
    temperatures: list[float]
    components: list[str]
    solution_component: str
    phases: dict[str, TemperaturePhase]
    warnings: list[str]


class TemperatureCheckPhase(BaseModel):
    fraction: float
    composition: dict[str, float]
    composition_tdb: dict[str, float] | None = Field(
        default=None, description="sampled equilibrium composition (fit temperatures only)")
    composition_error: float | None = None


class TemperatureCheckRow(BaseModel):
    temperature: float
    kind: str = Field(description='"fit" (a fit temperature), "interpolated" or "extrapolated"')
    x: dict[str, float] = Field(description="overall composition of the equilibrium solved")
    converged: bool
    equilibrium_phases: dict[str, TemperatureCheckPhase]
    slope: dict[str, float] = Field(description="tangent slope dG/dx_i (J/mol)")
    other_phases: dict[str, float | None] = Field(
        description="min of the fitted G - tangent plane for each other phase (J/mol); negative: below it"
    )
    other_phases_tdb: dict[str, float] | None = Field(
        default=None, description="the same from the sampled data (fit temperatures only)")


class TemperatureCheckResult(BaseModel):
    tfit_id: str
    rows: list[TemperatureCheckRow]
    problems: list[str] = Field(description="empty when the fitted system reproduces the sampled equilibria")


@dataclass
class TemperatureRecord:
    """What the registry keeps for a temperature-dependent fit."""

    system: TemperatureDependentQuadraticSystem
    fit_ids: list
    fits: list = field(default_factory=list)  # FitRecord, in order of temperature


# ---------------------------------------------------------------------------
# Combining
# ---------------------------------------------------------------------------


def _c_ref_option(c_ref, phase_names):
    """Translate the tool's c_ref argument into from_isothermal's."""
    def one(value, where):
        if value in (None, "fit"):
            return None
        if value == "mean":
            return "mean"
        raise ToolError(f'{where} must be "fit" or "mean", got {value!r}')

    if isinstance(c_ref, dict):
        names = {str(k).strip().upper(): v for k, v in c_ref.items()}
        unknown = sorted(set(names) - set(phase_names))
        if unknown:
            raise ToolError(f"c_ref names phases {unknown} that are not in the fits; they have {sorted(phase_names)}")
        return {name: one(v, f"c_ref[{name!r}]") for name, v in names.items()}
    return one(c_ref, "c_ref")


def _check_fits_combine(records):
    temperatures = [r.temperature for r in records]
    if len(records) < 2 or len(set(temperatures)) != len(temperatures):
        raise ToolError(f"give at least two fits at distinct temperatures; got temperatures {temperatures}")
    names = [sorted(r.quadratic.phases) for r in records]
    if any(n != names[0] for n in names[1:]):
        raise ToolError(f"the fits must contain the same phases; got {names}. Equilibrium labels such as "
                        "FCC_A1_0 must match too: fit every temperature the same way (e.g. with the same "
                        "tangent_phases)")
    notes = []
    tangents = {tuple(r.tangent_phases) if r.tangent_phases else None for r in records}
    if len(tangents) > 1:
        notes.append("the fits used different tangent planes (tangent_phases); a phase's coefficients can "
                     "then change abruptly between temperatures and fit poorly as lines")
    if any(not np.allclose(r.x, records[0].x) for r in records):
        notes.append("the fits were made at different compositions x")
    return notes


def combine_impl(records, fit_ids, c_ref):
    """Fit lines in T through isothermal fits; returns (TemperatureRecord, result without tfit_id)."""
    order = np.argsort([r.temperature for r in records])
    records = [records[i] for i in order]
    fit_ids = [fit_ids[i] for i in order]
    notes = _check_fits_combine(records)
    phase_names = list(records[0].quadratic.phases)
    option = _c_ref_option(c_ref, phase_names)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            system = TemperatureDependentQuadraticSystem.from_isothermal(
                [r.quadratic for r in records], c_ref=option)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"could not combine the fits: {exc}")

    temperatures = [r.temperature for r in records]
    lo, hi = temperatures[0], temperatures[-1]
    modes = option if isinstance(option, dict) else {}
    phases = {}
    for name, p in system.phases.items():
        mode = modes.get(name, option if not isinstance(option, dict) else None)
        phases[name] = TemperaturePhase(
            c_ref_mode="mean" if mode == "mean" else "fit",
            c_ref=p.c_ref.tolist(), c_ref_1=p.c_ref_1.tolist(),
            A=p.A.tolist(), A1=p.A1.tolist(), B=p.B.tolist(), B1=p.B1.tolist(), C=p.C, C1=p.C1,
            A_eigenvalues={f"{lo:g}": np.linalg.eigvalsh(p.get_A(lo)).tolist(),
                           f"{hi:g}": np.linalg.eigvalsh(p.get_A(hi)).tolist()},
            positive_definite=p.is_positive_definite(lo) and p.is_positive_definite(hi),
            residuals={k: float(f"{v:.6g}") for k, v in p.fit_residuals.items()},
        )
    record = TemperatureRecord(system=system, fit_ids=fit_ids, fits=records)
    result = TemperatureFitResult(
        tfit_id="", fit_ids=fit_ids, temperatures=temperatures, components=list(system.components),
        solution_component=system.solution_component, phases=phases,
        warnings=notes + _warning_messages(caught),
    )
    return record, result


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------


def _default_temperatures(fit_temperatures):
    mids = [(a + b) / 2 for a, b in zip(fit_temperatures[:-1], fit_temperatures[1:])]
    return sorted(set(fit_temperatures) | set(mids))


def _check_row(record, T, comps):
    """Fitted equilibrium at T among the phases of the nearest fit's sampled equilibrium."""
    fits = record.fits
    nearest = min(fits, key=lambda r: abs(r.temperature - T))
    exact = abs(nearest.temperature - T) < 1e-9
    tdb = analysis.phases_from_vertices(nearest.equilibrium.points, nearest.x)
    names = list(tdb)
    iso = record.system.at_temperature(T)
    problems = []
    not_pd = [n for n, p in iso.phases.items() if not analysis.is_positive_definite(p.A)]
    problems += [f"T={T:g} K: phase {n!r}: A is not positive definite" for n in not_pd]
    missing = [n for n in names if n not in iso.phases]
    if missing or any(n in not_pd for n in names):
        problems.append(f"T={T:g} K: cannot solve the fitted equilibrium among {names}")
        return None, problems

    slope0 = nearest.equilibrium.get_tangent_plane()[0]
    sol = analysis.quadratic_equilibrium(iso.phases, names, nearest.x, slope0, [tdb[n][0] for n in names])
    if not sol["converged"]:
        problems.append(f"T={T:g} K: the common-tangent solve did not converge (residual {sol['residual']:.3g})")
    eq_phases = {}
    for n in names:
        c = sol["compositions"][n]
        row = TemperatureCheckPhase(fraction=round(sol["fractions"][n], 6), composition=_named(comps, c))
        if exact:
            row.composition_tdb = _named(comps, tdb[n][1])
            row.composition_error = round(float(np.max(np.abs(c - tdb[n][1]))), 6)
        eq_phases[n] = row
    other = {}
    for n, p in iso.phases.items():
        if n in names:
            continue
        other[n] = None if n in not_pd else round(analysis.grand_potential(p, sol["slope"])[0] - sol["intercept"], 4)
    lo, hi = fits[0].temperature, fits[-1].temperature
    kind = "fit" if exact else ("interpolated" if lo <= T <= hi else "extrapolated")
    tdb_other = None
    if exact:
        tdb_other = {n: round(nearest.tdb_margins[n], 4) for n in other if n in nearest.tdb_margins}
        for n, m in other.items():
            t = nearest.tdb_margins.get(n)
            if m is not None and m < 0 and (t is None or t >= 0):
                problems.append(f"T={T:g} K: phase {n!r} lies {-m:.4g} J/mol below the fitted tangent plane, "
                                "but not below the sampled one")
    return TemperatureCheckRow(
        temperature=T, kind=kind, x=_named(comps, nearest.x), converged=sol["converged"],
        equilibrium_phases=eq_phases, slope=_named(comps, sol["slope"], 4),
        other_phases=other, other_phases_tdb=tdb_other,
    ), problems


def check_impl(record, tfit_id, temperatures):
    """Check a temperature-dependent fit at the given temperatures (default: fit temperatures and midpoints)."""
    fit_T = [r.temperature for r in record.fits]
    temperatures = _default_temperatures(fit_T) if not temperatures else sorted(float(T) for T in temperatures)
    if any(not (0 < T <= 20000) for T in temperatures):
        raise ToolError("temperatures must be in (0, 20000] K")
    comps = record.system.components
    rows, problems = [], []
    for T in temperatures:
        row, row_problems = _check_row(record, T, comps)
        problems += row_problems
        if row is not None:
            rows.append(row)
    return TemperatureCheckResult(tfit_id=tfit_id, rows=rows, problems=problems)
