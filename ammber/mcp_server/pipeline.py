"""
The pipeline tools after sampling: equilibrium, fit_quadratic, check_fit and
export_prisms_json. Each *_impl function does the work for one tool; server.py
registers thin wrappers that declare the tool's arguments.
"""

import copy
import json
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from ammber.Systems import IsothermalDiscreteSystem, IsothermalQuadraticSystem

from . import analysis

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class EquilibriumPhase(BaseModel):
    name: str = Field(description="phase label; miscibility-gap branches get a suffix, e.g. FCC_A1_0")
    fraction: float = Field(description="phase fraction from the lever rule")
    composition: dict[str, float] = Field(description="mole fractions of the independent components")


class Vertex(BaseModel):
    phase: str
    composition: dict[str, float]
    G: float = Field(description="J/mol")


class TangentPlane(BaseModel):
    slope: dict[str, float] = Field(description="dG/dx_i of the plane G = x @ slope + intercept (J/mol)")
    intercept: float = Field(description="J/mol")
    chemical_potentials: dict[str, float] = Field(description="mu of every element, including the solvent (J/mol)")


class EquilibriumResult(BaseModel):
    sys_id: str
    temperature: float
    x: dict[str, float]
    phases: list[EquilibriumPhase]
    vertices: list[Vertex] = Field(description="vertices of the lower-hull facet containing x")
    tangent_plane: TangentPlane


class FitPhase(BaseModel):
    role: str = Field(description='"equilibrium" (in equilibrium at x) or "metastable"')
    fit_center: dict[str, float] = Field(description="composition the fit points were taken around")
    xdist: float = Field(description="fit radius used")
    points: int = Field(description="points the quadratic was fitted to")
    c_ref: dict[str, float]
    A: list[list[float]] = Field(description="curvature matrix (J/mol)")
    A_eigenvalues: list[float]
    positive_definite: bool = Field(description="A is positive definite (needed by the phase-field model)")
    B: list[float] = Field(description="slope at c_ref (J/mol)")
    C: float = Field(description="G at c_ref (J/mol)")
    offset_from_plane: float = Field(
        description="G - tangent plane at c_ref (J/mol); 0 for equilibrium phases, "
                    "the driving force for a metastable phase"
    )
    max_error: float = Field(description="max |quadratic - data| over the fit points (J/mol)")
    rms_error: float = Field(description="rms quadratic - data over the fit points (J/mol)")


class FitResult(BaseModel):
    fit_id: str
    sys_id: str
    temperature: float = Field(description="K")
    x: dict[str, float]
    select: str
    tangent_phases: list[str] | None = Field(
        description="phases whose equilibrium at x set the tangent plane; null: all sampled phases"
    )
    tangent_plane: TangentPlane
    phases: dict[str, FitPhase]
    warnings: list[str]


class CheckPhase(BaseModel):
    fraction_fit: float
    fraction_tdb: float
    composition_fit: dict[str, float]
    composition_tdb: dict[str, float]
    composition_error: float = Field(description="max |fit - tdb| over the components")


class Margin(BaseModel):
    fit: float | None = Field(description="min of the fitted G - tangent plane (J/mol); null if A is not positive definite")
    tdb: float | None = Field(description="min of the sampled G - tangent plane (J/mol)")


class CheckResult(BaseModel):
    fit_id: str
    x: dict[str, float]
    converged: bool = Field(description="the common-tangent solve converged")
    equilibrium_phases: dict[str, CheckPhase]
    slope_fit: dict[str, float]
    slope_tdb: dict[str, float]
    max_composition_error: float
    other_phases: dict[str, Margin] = Field(
        description="phases not in equilibrium at x: how far each lies above the tangent "
                    "plane, for the fit and for the sampled data; negative means below it"
    )
    problems: list[str] = Field(description="empty when the fit reproduces the sampled equilibrium")


class ExportResult(BaseModel):
    path: str
    merged_into_existing: bool
    phase_order: list[str]
    updated_phases: list[str] = Field(description="phases already in the file whose fitted values were replaced")
    added_phases: list[str]
    warnings: list[str]


@dataclass
class FitRecord:
    """What the registry keeps for a fit."""

    quadratic: IsothermalQuadraticSystem
    sys_id: str
    x: np.ndarray
    equilibrium: object  # IsothermalEquilibrium (of the tangent phases) at x
    tdb_margins: dict = field(default_factory=dict)  # source phase -> min(G - plane)
    temperature: float = 0.0
    tangent_phases: list | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def composition(system, x):
    """Composition vector in the system's component order from {component: x}."""
    if not isinstance(x, dict):
        raise ToolError("x must be an object mapping each component to its mole fraction")
    given = {str(k).strip().upper(): v for k, v in x.items()}
    expected = list(system.components)
    if sorted(given) != sorted(expected):
        raise ToolError(
            f"x must give exactly the components {expected} (the solvent "
            f"{system.solution_component} is the remainder); got {sorted(given)}"
        )
    vec = np.array([float(given[c]) for c in expected])
    if not np.all(np.isfinite(vec)) or np.any(vec < 0) or vec.sum() > 1:
        raise ToolError(f"x must be non-negative mole fractions summing to at most 1; got {given}")
    return vec


def _named(components, values, digits=6):
    return {c: round(float(v), digits) for c, v in zip(components, values)}


def _plane(slope, intercept, components, solution_component):
    return TangentPlane(
        slope=_named(components, slope, 4),
        intercept=round(float(intercept), 4),
        chemical_potentials={k: round(v, 4) for k, v in analysis.chemical_potentials(
            slope, intercept, components, solution_component).items()},
    )


def _find_equilibrium(system, x):
    equilibrium = system.get_equilibrium(x)
    if not equilibrium.points:
        raise ToolError(
            f"no equilibrium found at x={_named(system.components, x)}: the composition is "
            "outside the sampled phases' compositions; sample more phases or check x"
        )
    return equilibrium


def _warning_messages(caught):
    out = []
    for w in caught:
        message = f"{w.category.__name__}: {w.message}"
        if message not in out:
            out.append(message)
    return out


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def equilibrium_impl(system, sys_id, x):
    """Equilibrium of the sampled system at composition x (from the lower convex hull)."""
    xv = composition(system, x)
    eq = _find_equilibrium(system, xv)
    slope, intercept = eq.get_tangent_plane()
    comps = system.components
    grouped = analysis.phases_from_vertices(eq.points, xv)
    temperature = next(iter(system.phases.values())).T
    return EquilibriumResult(
        sys_id=sys_id,
        temperature=temperature,
        x=_named(comps, xv),
        phases=[EquilibriumPhase(name=name, fraction=round(f, 6), composition=_named(comps, c))
                for name, (f, c) in grouped.items()],
        vertices=[Vertex(phase=name, composition=_named(comps, c), G=round(G, 4))
                  for name, c, G in eq.points],
        tangent_plane=_plane(slope, intercept, comps, system.solution_component),
    )


def _selector(select, xdist, xdist_per_phase, npts):
    def radius(name):
        return xdist_per_phase.get(name, xdist)
    if select == "mask":
        return lambda phase, center: phase.mask_near_xpoint(center, xdist=radius(phase.name))
    return lambda phase, center: phase.resample_near_xpoint(center, xdist=radius(phase.name), npts=npts)


def _tangent_system(system, tangent_phases):
    """
    The system whose equilibrium at x sets the tangent plane: all sampled phases,
    or only `tangent_phases` (whose equilibrium may then be metastable).
    """
    if not tangent_phases:
        return system, None
    names = [str(p).strip().upper() for p in tangent_phases]
    unknown = [p for p in names if p not in system.phases]
    if unknown:
        raise ToolError(f"tangent_phases names phases {unknown} that were not sampled; sampled: {sorted(system.phases)}")
    if len(set(names)) != len(names):
        raise ToolError(f"tangent_phases has duplicates: {names}")
    subset = IsothermalDiscreteSystem(system.components, system.solution_component)
    subset.phases = {p: system.phases[p] for p in names}
    return subset, names


def _check_fit_args(system, xv, select, xdist_per_phase, metastable_phases):
    if select not in ("mask", "resample"):
        raise ToolError('select must be "mask" or "resample"')
    if select == "resample" and len(system.components) < 2:
        raise ToolError('select="resample" needs at least two independent components; use "mask" for a binary')
    sampled = sorted(system.phases)
    unknown = [p for p in xdist_per_phase if p not in system.phases]
    if unknown:
        raise ToolError(f"xdist_per_phase names phases {unknown} that were not sampled; sampled: {sampled}")
    if any(not (0 < r <= 0.5) for r in xdist_per_phase.values()):
        raise ToolError("every xdist_per_phase radius must be in (0, 0.5]")
    centers = {}
    for name, center in metastable_phases.items():
        if name not in system.phases:
            raise ToolError(f"metastable phase {name!r} was not sampled; sampled: {sampled}")
        centers[name] = xv if center is None else composition(system, center)
    return centers


def fit_quadratic_impl(system, sys_id, x, xdist, select, xdist_per_phase, metastable_phases, npts,
                       tangent_phases=None):
    """
    Fit quadratics as in ammber's examples: the phases in equilibrium at x near
    their equilibrium compositions, the metastable phases near the given
    compositions, all against the equilibrium tangent plane at x. With
    tangent_phases, only those phases' equilibrium sets the plane.
    Returns (FitRecord, FitResult without fit_id).
    """
    xv = composition(system, x)
    xdist_per_phase = {str(k).strip().upper(): float(v) for k, v in (xdist_per_phase or {}).items()}
    metastable_phases = {str(k).strip().upper(): v for k, v in (metastable_phases or {}).items()}
    centers = _check_fit_args(system, xv, select, xdist_per_phase, metastable_phases)
    comps = system.components
    tangent_system, tangent_names = _tangent_system(system, tangent_phases)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        eq = _find_equilibrium(tangent_system, xv)
        sources = {analysis.source_phase(system, name) for name, _, _ in eq.points}
        clash = sorted(set(centers) & sources)
        if clash:
            raise ToolError(f"phases {clash} are in equilibrium at x and are fitted there; "
                            "do not also list them as metastable")
        select_points = _selector(select, xdist, xdist_per_phase, npts)
        data = tangent_system._near_equilibrium(xv, select_points)
        grouped = analysis.phases_from_vertices(eq.points, xv)
        fit_centers = {name: grouped[name][1] for name in data.phases}
        for name, center in centers.items():
            data.phases[name] = select_points(system.phases[name], center)
            fit_centers[name] = center
        quadratic = IsothermalQuadraticSystem().from_discrete(data, equilibrium=eq)

    slope, intercept = eq.get_tangent_plane()
    phases = {}
    for name, phase in quadratic.phases.items():
        pts = data.phases[name]
        err = phase.free_energy(pts.xdata) - pts.Gdata
        eig = np.linalg.eigvalsh(phase.A)
        source = name if name in system.phases else analysis.source_phase(system, name)
        phases[name] = FitPhase(
            role="metastable" if name in centers else "equilibrium",
            fit_center=_named(comps, fit_centers[name]),
            xdist=xdist_per_phase.get(source, xdist),
            points=len(pts.Gdata),
            c_ref=_named(comps, phase.c_ref),
            A=phase.A.tolist(),
            A_eigenvalues=[float(e) for e in eig],
            positive_definite=bool(np.all(eig > 0)),
            B=phase.B.tolist(),
            C=phase.C,
            offset_from_plane=round(float(phase.C - (phase.c_ref @ slope + intercept)), 4),
            max_error=round(float(np.abs(err).max()), 4),
            rms_error=round(float(np.sqrt(np.mean(err**2))), 4),
        )
    record = FitRecord(
        quadratic=quadratic,
        sys_id=sys_id,
        x=xv,
        equilibrium=eq,
        tdb_margins={name: analysis.margin_above_plane(p, slope, intercept)
                     for name, p in system.phases.items()},
        temperature=float(next(iter(system.phases.values())).T),
        tangent_phases=tangent_names,
    )
    messages = _warning_messages(caught)
    messages += [f"phase {n!r}: A is not positive definite (eigenvalues {p.A_eigenvalues})"
                 for n, p in phases.items() if not p.positive_definite]
    result = FitResult(
        fit_id="", sys_id=sys_id, temperature=record.temperature, x=_named(comps, xv), select=select,
        tangent_phases=tangent_names,
        tangent_plane=_plane(slope, intercept, comps, system.solution_component),
        phases=phases, warnings=messages,
    )
    return record, result


def check_fit_impl(record, fit_id):
    """Compare the fitted system's equilibrium at the fit composition with the sampled one."""
    quad = record.quadratic
    comps = quad.components
    eq = record.equilibrium
    xv = record.x
    tdb = analysis.phases_from_vertices(eq.points, xv)
    slope_tdb, intercept_tdb = eq.get_tangent_plane()
    problems = []

    not_pd = [n for n, p in quad.phases.items() if not analysis.is_positive_definite(p.A)]
    problems += [f"phase {n!r}: A is not positive definite" for n in not_pd]
    names = list(tdb)
    missing = [n for n in names if n not in quad.phases]
    if missing:
        problems.append(f"phases {missing} are in the sampled equilibrium but not in the fit")
    if missing or any(n in not_pd for n in names):
        raise ToolError("cannot solve the fitted equilibrium: " + "; ".join(problems))

    sol = analysis.quadratic_equilibrium(
        quad.phases, names, xv, slope_tdb, [tdb[n][0] for n in names]
    )
    if not sol["converged"]:
        problems.append(f"the common-tangent solve did not converge (residual {sol['residual']:.3g})")
    eq_phases = {}
    for n in names:
        c_fit, c_tdb = sol["compositions"][n], tdb[n][1]
        eq_phases[n] = CheckPhase(
            fraction_fit=round(sol["fractions"][n], 6), fraction_tdb=round(tdb[n][0], 6),
            composition_fit=_named(comps, c_fit), composition_tdb=_named(comps, c_tdb),
            composition_error=round(float(np.max(np.abs(c_fit - c_tdb))), 6),
        )
        if sol["fractions"][n] < -1e-6:
            problems.append(f"phase {n!r} has a negative fraction in the fitted equilibrium")

    other = {}
    for n, phase in quad.phases.items():
        if n in names:
            continue
        margin_fit = None
        if n not in not_pd:
            omega, _ = analysis.grand_potential(phase, sol["slope"])
            margin_fit = round(omega - sol["intercept"], 4)
        tdb_margin = record.tdb_margins.get(n)
        if margin_fit is not None and margin_fit < 0 and (tdb_margin is None or tdb_margin >= 0):
            problems.append(f"phase {n!r} lies {-margin_fit:.4g} J/mol below the fitted tangent plane, "
                            "but not below the sampled one")
        other[n] = Margin(fit=margin_fit, tdb=None if tdb_margin is None else round(tdb_margin, 4))

    return CheckResult(
        fit_id=fit_id, x=_named(comps, xv), converged=sol["converged"], equilibrium_phases=eq_phases,
        slope_fit=_named(comps, sol["slope"], 4), slope_tdb=_named(comps, slope_tdb, 4),
        max_composition_error=max(p.composition_error for p in eq_phases.values()),
        other_phases=other, problems=problems,
    )


def _renamed(quad, rename):
    """Copy of the quadratic system with phases renamed (keys only)."""
    if not rename:
        return quad
    unknown = [k for k in rename if k not in quad.phases]
    if unknown:
        raise ToolError(f"rename names phases {unknown} that are not in the fit; it has {sorted(quad.phases)}")
    new_names = [rename.get(n, n) for n in quad.phases]
    if len(set(new_names)) != len(new_names) or not all(str(n).strip() for n in new_names):
        raise ToolError(f"rename would give duplicate or empty phase names: {new_names}")
    out = copy.copy(quad)
    out.phases = {rename.get(n, n): p for n, p in quad.phases.items()}
    return out


def _load_existing(path, display, max_bytes):
    if path.stat().st_size > max_bytes:
        raise ToolError(f"{display!r} is larger than {max_bytes / 1e6:.0f} MB")
    try:
        with open(path) as f:
            existing = json.load(f)
    except (OSError, ValueError) as exc:
        raise ToolError(f"{display!r} is not readable JSON: {exc}")
    if not isinstance(existing, dict):
        raise ToolError(f"{display!r} does not hold a JSON object")
    return existing


def export_impl(system, workspace, path, phase_order, rename, merge, overwrite, add_templates,
                convert_to_volumetric_energy, max_bytes):
    """
    Write (or update) an AMMBER-PRISMS-PF system JSON from a fitted system, an
    IsothermalQuadraticSystem or a TemperatureDependentQuadraticSystem (both
    have add_to_dict).
    """
    out_path = workspace.output_file(path, {".json"})
    display = workspace.display(out_path)
    quad = _renamed(system, {str(k): str(v) for k, v in (rename or {}).items()})

    exists = out_path.exists()
    if exists and merge:
        system_dict = _load_existing(out_path, display, max_bytes)
    elif exists and not overwrite:
        raise ToolError(f"{display!r} exists; pass merge=true to update it or overwrite=true to replace it")
    else:
        system_dict = {}
    before = set(system_dict.get("phases", {})) if isinstance(system_dict.get("phases"), dict) else set()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            quad.add_to_dict(system_dict, add_templates=add_templates,
                             convert_to_volumetric_energy=convert_to_volumetric_energy)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"could not write the fit into {display!r}: {exc}")

    if phase_order is not None:
        names = list(system_dict["phases"])
        if len(set(phase_order)) != len(phase_order) or sorted(phase_order) != sorted(names):
            raise ToolError(f"phase_order must list each phase exactly once: {sorted(names)}")
        system_dict["phase_order"] = list(phase_order)

    tmp = out_path.with_name(out_path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(system_dict, f, indent=2)
        f.write("\n")
    os.replace(tmp, out_path)

    return ExportResult(
        path=display,
        merged_into_existing=bool(exists and merge),
        phase_order=system_dict["phase_order"],
        updated_phases=[n for n in quad.phases if n in before],
        added_phases=[n for n in quad.phases if n not in before],
        warnings=_warning_messages(caught),
    )
