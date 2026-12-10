"""
The ammber MCP server: tools, limits and the server object.

Use build_server() to make a server (tests connect to it in-process); the
ammber-mcp command (cli.py) builds one and runs it over stdio.
"""

import functools
import warnings
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import anyio
import anyio.to_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pycalphad import Database
from pycalphad import variables as v
from pycalphad.core.utils import filter_phases
from pydantic import BaseModel, Field

from ammber.Systems import IsothermalDiscreteSystem, _grid_divisions, _grid_points

from . import guides, pipeline, temperature
from .registry import Registry
from .workspace import Workspace

INSTRUCTIONS = """\
ammber fits parabolic (quadratic) free energies to CALPHAD databases for
phase-field models. Objects live in server memory and are passed between tools
by ID: databases are "db_N", sampled systems "sys_N", fits "fit_N",
temperature-dependent fits "tfit_N".
Compositions are objects of independent-component mole fractions, e.g.
{"AG": 0.18, "CU": 0.14}; the solvent is the remainder. Energies are J/mol.

Workflow:
1. load_database: a .tdb file inside the workspace.
2. sample_system: every phase on a grid of its site fractions at one
   temperature. Run it with dry_run=true first to see how many points it
   would compute; sampling is limited in size.
3. equilibrium: phases, fractions and chemical potentials at a composition.
4. fit_quadratic: quadratic free energies around the equilibrium at x. For a
   phase not in equilibrium there (e.g. an undercooled liquid), list it in
   metastable_phases. Use select="mask" and a small xdist (0.005 is a good
   start with n=400); use a smaller per-phase radius for phases whose G is
   steep near a site-fraction limit.
5. check_fit: confirm the fit reproduces the sampled equilibrium and driving
   forces; fix anything listed in "problems" before exporting.
6. export_prisms_json: write the AMMBER-PRISMS-PF system JSON. Merging into an
   existing file keeps its other parameters (D, sigma, ...).
Use list_objects to see what is held and drop to free memory.

Temperature-dependent systems (parameters linear in T): sample and fit at two
or more temperatures the same way (same x, metastable_phases and radii, and
the same tangent: pass tangent_phases, e.g. the solids, to keep one tangent
plane even where it is metastable), then fit_temperature_dependent with the
fit IDs, check_temperature_dependent, and export_prisms_json with the tfit ID.

Resources: ammber://guide/fitting (recommendations), ammber://format/prisms-json
(the output format and the parameters to add), ammber://api/systems (the
underlying Python API), ammber://guide/scripting (how to write Python that uses
ammber directly; read it before generating code). The fit_eutectic prompt runs the whole workflow for a
eutectic; fit_eutectic_temperature_range does it at several temperatures and
combines the fits.
"""

TDB_SUFFIXES = {".tdb"}


@dataclass(frozen=True)
class Limits:
    """Caps on what one server process will compute and hold."""

    max_tdb_bytes: int = 50_000_000
    max_n: int = 1000
    max_points_per_phase: int = 500_000
    max_points_per_system: int = 3_000_000
    max_points_held: int = 10_000_000


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class DatabaseInfo(BaseModel):
    db_id: str = Field(description="ID to pass to other tools")
    path: str = Field(description="path of the file, relative to the workspace root")
    elements: list[str] = Field(description="elements defined in the database (VA excluded)")
    phases: list[str] = Field(description="all phases defined in the database")


class PhaseInfo(BaseModel):
    sublattice_sizes: list[int] = Field(
        description="number of constituents on each sublattice for these elements"
    )
    grid_n: int = Field(description="site-fraction grid divisions used (below n if coarsened)")
    grid_points: int = Field(description="site-fraction points computed")
    points: int | None = Field(
        default=None,
        description="distinct compositions kept (lowest G per composition); absent for a dry run",
    )
    composition_range: dict[str, list[float]] | None = Field(
        default=None,
        description="[min, max] mole fraction of each independent component; absent for a dry run",
    )


class SampleResult(BaseModel):
    sys_id: str | None = Field(description="ID of the sampled system; null for a dry run")
    dry_run: bool
    db_id: str
    temperature: float = Field(description="K")
    components: list[str] = Field(description="independent components, the order of composition vectors")
    solution_component: str = Field(description="dependent (solvent) component")
    phases: dict[str, PhaseInfo]
    total_grid_points: int = Field(description="site-fraction points computed over all phases")
    warnings: list[str] = Field(description="warnings raised while sampling (e.g. grid coarsening)")


class ObjectInfo(BaseModel):
    id: str
    kind: str
    points: int = Field(description="sampled points held by this object")
    summary: dict[str, Any]


class ObjectList(BaseModel):
    objects: list[ObjectInfo]
    points_held: int
    max_points_held: int


class DropResult(BaseModel):
    dropped: str
    points_held: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _element(name):
    return str(name).strip().upper()


def _sublattice_sizes(db, elements, phase):
    """
    Constituents per sublattice of `phase` that can be built from `elements`,
    the same count pycalphad's Model uses, without building the model.
    """
    allowed = set(elements)
    return [
        sum(1 for species in sublattice if set(species.constituents) <= allowed)
        for sublattice in db.phases[phase].constituents
    ]


def _warning_messages(caught):
    out = []
    for w in caught:
        message = f"{w.category.__name__}: {w.message}"
        if message not in out:
            out.append(message)
    return out


def _composition_range(x, components):
    """[min, max] of each composition column, or {} for no points."""
    if not len(x):
        return {}
    return {c: [round(float(x[:, i].min()), 6), round(float(x[:, i].max()), 6)] for i, c in enumerate(components)}


def _check_elements(db, components, solution_component):
    """Normalized (components, solution_component), checked against the database."""
    components = [_element(c) for c in components]
    solution_component = _element(solution_component)
    if len(set(components)) != len(components):
        raise ToolError(f"components has duplicates: {components}")
    if solution_component in components:
        raise ToolError(f"{solution_component!r} is the solution component and cannot also be a component")
    unknown = [e for e in components + [solution_component] if e not in db.elements]
    if unknown:
        available = sorted(e for e in db.elements if e not in ("VA", "/-"))
        raise ToolError(f"elements {unknown} are not in the database; it has {available}")
    return components, solution_component


def _check_grid_args(n, max_points_per_phase, limits):
    if n > limits.max_n:
        raise ToolError(f"n={n} is above this server's limit of {limits.max_n}")
    if max_points_per_phase > limits.max_points_per_phase:
        raise ToolError(
            f"max_points_per_phase={max_points_per_phase:,} is above this server's "
            f"limit of {limits.max_points_per_phase:,}"
        )


def _check_phases(db, elements, phases):
    """
    The phases to sample: all that can form from `elements` if `phases` is None,
    otherwise `phases` (normalized) after checking each can form.
    """
    can_form = sorted(filter_phases(db, [v.Species(e) for e in elements]))
    if phases is None:
        phases = can_form
    else:
        phases = [str(p).strip().upper() for p in phases]
        if len(set(phases)) != len(phases):
            raise ToolError(f"phases has duplicates: {phases}")
        not_in_db = [p for p in phases if p not in db.phases]
        if not_in_db:
            raise ToolError(f"phases {not_in_db} are not in the database; it has {sorted(db.phases)}")
        cannot = [p for p in phases if p not in can_form]
        if cannot:
            raise ToolError(f"phases {cannot} cannot form from {elements[:-1]}; these can: {can_form}")
    if not phases:
        raise ToolError(f"no phase can form from {elements[:-1]}")
    return phases


def _plan_grid(db, elements, phases, n, max_points_per_phase):
    """Grid size of each phase, computed before anything is sampled."""
    plan = {}
    for phase in phases:
        sizes = _sublattice_sizes(db, elements, phase)
        m = _grid_divisions(sizes, n, max_points_per_phase)
        plan[phase] = PhaseInfo(sublattice_sizes=sizes, grid_n=m, grid_points=_grid_points(sizes, m))
    return plan


def _coarsening_notes(plan, n, max_points_per_phase):
    """The coarsening warnings fromTDB will raise, predicted from the grid plan."""
    return [
        f"UserWarning: phase {phase!r}: site-fraction grid coarsened from n={n} to n={info.grid_n} "
        f"to stay under max_points={max_points_per_phase}"
        for phase, info in plan.items()
        if info.grid_n < n
    ]


async def _sample_phases(db, plan_result, n, max_points_per_phase, ctx):
    """
    Sample each phase of `plan_result` in a worker thread, reporting progress
    between phases. Returns the IsothermalDiscreteSystem and the warnings caught.
    """
    components = plan_result.components
    solution_component = plan_result.solution_component
    phases = list(plan_result.phases)
    system = IsothermalDiscreteSystem(components, solution_component)
    caught_all = []

    def sample_phase(phase):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            system.fromTDB(db, components, solution_component, plan_result.temperature,
                           phase_list=[phase], n=n, max_points=max_points_per_phase)
        caught_all.extend(caught)

    for i, phase in enumerate(phases):
        await ctx.report_progress(i, len(phases), f"sampling {phase}")
        try:
            await anyio.to_thread.run_sync(functools.partial(sample_phase, phase))
        except Exception as exc:
            raise ToolError(f"sampling phase {phase!r} failed: {type(exc).__name__}: {exc}")
    await ctx.report_progress(len(phases), len(phases), "done")
    return system, caught_all


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


def build_server(root=".", limits=None):
    """
    Make the ammber MCP server.

    Parameters
    ----------
    root : path
        Workspace root. The server reads and writes files only inside it.
    limits : Limits
        Size caps (defaults to Limits()).
    """
    limits = limits or Limits()
    _check_limits(limits)
    workspace = Workspace(root)
    registry = Registry(limits.max_points_held)
    compute_lock = anyio.Lock()  # one sampling job at a time bounds peak memory

    from ammber import __version__

    server = MCPServer(
        name="ammber",
        title="ammber",
        description="Parabolic free-energy fits to CALPHAD databases for phase-field models",
        instructions=INSTRUCTIONS,
        version=__version__,
    )

    @server.tool()
    def load_database(
        path: Annotated[str, Field(description="path to a .tdb file, relative to the workspace root")],
    ) -> DatabaseInfo:
        """Load a thermodynamic database (TDB) from the workspace."""
        p = workspace.input_file(path, TDB_SUFFIXES, limits.max_tdb_bytes)
        try:
            db = Database(str(p))
        except Exception as exc:
            raise ToolError(f"could not parse {workspace.display(p)!r}: {type(exc).__name__}: {exc}")
        info = DatabaseInfo(
            db_id="",
            path=workspace.display(p),
            elements=sorted(e for e in db.elements if e not in ("VA", "/-")),
            phases=sorted(db.phases),
        )
        info.db_id = registry.add(
            "database", db, {"path": info.path, "elements": info.elements, "n_phases": len(info.phases)}
        )
        return info

    @server.tool()
    async def sample_system(
        db_id: Annotated[str, Field(description="ID from load_database")],
        components: Annotated[
            list[str],
            Field(min_length=1, description="independent components (element symbols), e.g. [\"AG\", \"CU\"]"),
        ],
        solution_component: Annotated[str, Field(description="dependent (solvent) element, e.g. \"AL\"")],
        temperature: Annotated[float, Field(gt=0, le=20000, description="temperature in K")],
        ctx: Context,
        phases: Annotated[
            list[str] | None,
            Field(description="phases to sample; default: every phase that can form from these elements"),
        ] = None,
        n: Annotated[
            int, Field(ge=1, description="site-fraction grid divisions per sublattice (default 400)")
        ] = 400,
        max_points_per_phase: Annotated[
            int,
            Field(ge=1, description="cap on site-fraction points per phase; larger grids are coarsened"),
        ] = 100_000,
        dry_run: Annotated[
            bool, Field(description="only report the grid sizes that would be computed")
        ] = False,
    ) -> SampleResult:
        """
        Sample the Gibbs energy of each phase at one temperature on a regular
        grid of its sublattice site fractions, keeping the lowest G for each
        composition (ammber IsothermalDiscreteSystem.fromTDB). Returns a system ID.
        """
        db = registry.get(db_id, "database")

        components, solution_component = _check_elements(db, components, solution_component)
        _check_grid_args(n, max_points_per_phase, limits)
        elements = components + [solution_component, "VA"]
        phases = _check_phases(db, elements, phases)
        plan = _plan_grid(db, elements, phases, n, max_points_per_phase)
        total = sum(p.grid_points for p in plan.values())
        result = SampleResult(
            sys_id=None,
            dry_run=dry_run,
            db_id=db_id,
            temperature=temperature,
            components=components,
            solution_component=solution_component,
            phases=plan,
            total_grid_points=total,
            warnings=_coarsening_notes(plan, n, max_points_per_phase),
        )
        if total > limits.max_points_per_system:
            raise ToolError(
                f"this would compute {total:,} site-fraction points, above this server's limit of "
                f"{limits.max_points_per_system:,} per system; lower n or max_points_per_phase, "
                "or sample fewer phases"
            )
        if dry_run:
            return result
        registry.check_room(total)

        async with compute_lock:
            system, caught = await _sample_phases(db, result, n, max_points_per_phase, ctx)

        for phase, info in plan.items():
            x = system.phases[phase].xdata
            info.points = int(len(x))
            info.composition_range = _composition_range(x, components)
        result.warnings = _warning_messages(caught)
        held = sum(info.points for info in plan.values())
        result.sys_id = registry.add(
            "discrete_system",
            system,
            {
                "db_id": db_id,
                "temperature": temperature,
                "components": components,
                "solution_component": solution_component,
                "phases": phases,
            },
            points=held,
        )
        return result

    _register_pipeline_tools(server, workspace, registry, limits, compute_lock)
    _register_guides(server)

    @server.tool()
    def list_objects() -> ObjectList:
        """List the databases, sampled systems and fits held in server memory."""
        entries = registry.entries()
        return ObjectList(
            objects=[ObjectInfo(id=e.id, kind=e.kind, points=e.points, summary=e.summary) for e in entries],
            points_held=sum(e.points for e in entries),
            max_points_held=registry.max_points_held,
        )

    @server.tool()
    def drop(
        object_id: Annotated[str, Field(description="ID of the object to remove from memory")],
    ) -> DropResult:
        """Remove an object from server memory. Objects made from it are kept."""
        registry.drop(object_id)
        return DropResult(dropped=object_id, points_held=registry.points_held())

    # For tests and debugging
    server.ammber_workspace = workspace
    server.ammber_registry = registry
    server.ammber_limits = limits
    return server


async def _run_locked(lock, fn, what):
    """Run fn in a worker thread, one job at a time, turning failures into ToolErrors."""
    async with lock:
        try:
            return await anyio.to_thread.run_sync(fn)
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"{what} failed: {type(exc).__name__}: {exc}")


Composition = Annotated[
    dict[str, float],
    Field(description='mole fraction of each independent component, e.g. {"AG": 0.18, "CU": 0.14}; '
                      "the solvent is the remainder"),
]


def _register_pipeline_tools(server, workspace, registry, limits, compute_lock):
    """Register equilibrium, fit_quadratic, check_fit and export_prisms_json."""

    @server.tool()
    async def equilibrium(
        sys_id: Annotated[str, Field(description="ID from sample_system")],
        x: Composition,
    ) -> pipeline.EquilibriumResult:
        """
        Equilibrium of a sampled system at overall composition x, from the lower
        convex hull: the phases present with their fractions and compositions,
        and the common tangent plane (chemical potentials).
        """
        system = registry.get(sys_id, "discrete_system")
        return await _run_locked(compute_lock, lambda: pipeline.equilibrium_impl(system, sys_id, x),
                                 "equilibrium")

    @server.tool()
    async def fit_quadratic(
        sys_id: Annotated[str, Field(description="ID from sample_system")],
        x: Annotated[dict[str, float], Field(
            description="overall composition whose equilibrium sets the tangent plane, "
                        'e.g. the eutectic liquid {"AG": 0.1823, "CU": 0.1276}')],
        xdist: Annotated[float, Field(
            gt=0, le=0.5, description="fit radius (mole fraction, solvent included) around each phase")] = 0.005,
        select: Annotated[Literal["mask", "resample"], Field(
            description='"mask" fits the sampled points themselves (recommended); '
                        '"resample" interpolates onto a regular grid first, which overestimates curvature')] = "mask",
        xdist_per_phase: Annotated[dict[str, float] | None, Field(
            description="fit radius for particular phases (by sampled phase name), "
                        'e.g. {"THETA": 0.003} for a phase whose G is steep near a site-fraction limit')] = None,
        metastable_phases: Annotated[dict[str, dict[str, float] | None] | None, Field(
            description="phases to fit that are not in equilibrium at x, each near the given composition "
                        '(null: near x), e.g. {"LIQUID": null} for a liquid below the eutectic temperature')] = None,
        npts: Annotated[int, Field(ge=2, le=201, description='grid points per axis for select="resample"')] = 21,
        tangent_phases: Annotated[list[str] | None, Field(
            description="only these sampled phases' equilibrium at x sets the tangent plane, even if it is "
                        'metastable, e.g. ["FCC_A1", "AL2CU"] for the two-solid tangent above the eutectic '
                        "temperature; default: all sampled phases (the stable equilibrium). For a "
                        "temperature-dependent fit, use the same tangent_phases at every temperature")] = None,
    ) -> pipeline.FitResult:
        """
        Fit a quadratic free energy G = 0.5 (c - c_ref) A (c - c_ref) + B (c - c_ref) + C
        to each phase in equilibrium at x (near its equilibrium composition) and to
        each metastable phase given, all sharing the equilibrium tangent plane.
        Returns a fit ID, the coefficients and the fit errors.
        """
        system = registry.get(sys_id, "discrete_system")
        record, result = await _run_locked(
            compute_lock,
            lambda: pipeline.fit_quadratic_impl(system, sys_id, x, xdist, select, xdist_per_phase,
                                                metastable_phases, npts, tangent_phases),
            "fit_quadratic",
        )
        result.fit_id = registry.add("quadratic_system", record, {
            "sys_id": sys_id, "temperature": result.temperature, "x": result.x, "select": select,
            "tangent_phases": result.tangent_phases, "phases": list(result.phases),
        })
        return result

    @server.tool()
    async def fit_temperature_dependent(
        fit_ids: Annotated[list[str], Field(
            min_length=2, description="IDs from fit_quadratic, made the same way at two or more temperatures")],
        c_ref: Annotated[Literal["fit", "mean"] | dict[str, Literal["fit", "mean"]], Field(
            description='"fit": fit each phase\'s c_ref as a line in T like the other parameters (follows '
                        "each isotherm's equilibrium compositions; G is then not linear in T at a fixed "
                        'composition). "mean": first recenter each phase\'s isotherms to their mean c_ref '
                        "(the energies are unchanged), so only A, B, C vary and G is linear in T at every "
                        "composition (exactly interpolates two isotherms; extrapolates better). Or a dict "
                        "per phase name")] = "fit",
    ) -> temperature.TemperatureFitResult:
        """
        Combine isothermal fits into a temperature-dependent quadratic system:
        every parameter linear in T (A + A1 T, B + B1 T, C + C1 T, c_ref + c_ref_1 T),
        the form read by AMMBER-PRISMS-PF's TemperatureDependentQuadraticSystem.
        Each parameter is a least-squares line through the fits; the residuals
        show how far the fits are from lines. Returns a "tfit_N" ID.
        """
        records = [registry.get(fid, "quadratic_system") for fid in fit_ids]
        record, result = await _run_locked(
            compute_lock, lambda: temperature.combine_impl(records, list(fit_ids), c_ref),
            "fit_temperature_dependent",
        )
        result.tfit_id = registry.add("temperature_dependent_system", record, {
            "fit_ids": result.fit_ids, "temperatures": result.temperatures, "phases": list(result.phases),
        })
        return result

    @server.tool()
    async def check_temperature_dependent(
        tfit_id: Annotated[str, Field(description="ID from fit_temperature_dependent")],
        temperatures: Annotated[list[float] | None, Field(
            description="temperatures (K) to check; default: the fit temperatures and the midpoints between them")] = None,
    ) -> temperature.TemperatureCheckResult:
        """
        Check a temperature-dependent fit: at each temperature, solve the fitted
        common tangent (at the composition and among the phases of the nearest
        fit) and report phase fractions and compositions, the tangent slope and
        every other phase's margin above the plane. At fit temperatures these are
        compared with the sampled equilibrium. "problems" is empty when consistent.
        """
        record = registry.get(tfit_id, "temperature_dependent_system")
        return await _run_locked(
            compute_lock, lambda: temperature.check_impl(record, tfit_id, temperatures),
            "check_temperature_dependent",
        )

    @server.tool()
    async def check_fit(
        fit_id: Annotated[str, Field(description="ID from fit_quadratic")],
    ) -> pipeline.CheckResult:
        """
        Check a fit against the sampled data at the fit composition: solve the
        fitted quadratics' common tangent and compare phase compositions,
        fractions and the tangent slope with the sampled equilibrium, and how far
        every other phase lies above the tangent plane (e.g. a metastable liquid's
        driving force). "problems" is empty when the fit is consistent.
        """
        record = registry.get(fit_id, "quadratic_system")
        return await _run_locked(compute_lock, lambda: pipeline.check_fit_impl(record, fit_id), "check_fit")

    @server.tool()
    async def export_prisms_json(
        fit_id: Annotated[str, Field(
            description="ID from fit_quadratic (fit_N) or from fit_temperature_dependent (tfit_N)")],
        path: Annotated[str, Field(description="output .json path, relative to the workspace root")],
        merge: Annotated[bool, Field(
            description="if the file exists, update its fitted values (c_ref, A, B, C) and keep everything "
                        "else, such as D, sigma and existing phases")] = True,
        overwrite: Annotated[bool, Field(description="if the file exists and merge is false, replace it")] = False,
        phase_order: Annotated[list[str] | None, Field(
            description="order of the phase-indexed matrices (sigma, mu_int); must list every phase once")] = None,
        rename: Annotated[dict[str, str] | None, Field(
            description='new names for fitted phases, e.g. {"FCC_A1": "FCC_A1_0"} to match an existing file')] = None,
        add_templates: Annotated[bool, Field(
            description="add placeholder (-1) entries for parameters the fit does not give "
                        "(D, c0, sigma, mu_int, l_int, Vm, dimensions; for a temperature-dependent fit "
                        "also the activation energies Q and mu_int_Q)")] = False,
        convert_to_volumetric_energy: Annotated[bool, Field(
            description="value of convert_fractional_to_volumetric_energy")] = True,
    ) -> pipeline.ExportResult:
        """
        Write a fit as AMMBER-PRISMS-PF system JSON: "phases" keyed by phase name
        and "phase_order" for the phase-indexed matrices. A temperature-dependent
        fit also writes each phase's A1, B1, C1 and c_ref_1 (parameter = value +
        value_1 T), for TemperatureDependentQuadraticSystem.
        """
        kind, record = registry.get_one_of(fit_id, ("quadratic_system", "temperature_dependent_system"))
        system = record.quadratic if kind == "quadratic_system" else record.system
        return await _run_locked(
            compute_lock,
            lambda: pipeline.export_impl(system, workspace, path, phase_order, rename, merge, overwrite,
                                         add_templates, convert_to_volumetric_energy, limits.max_tdb_bytes),
            "export_prisms_json",
        )


def _register_guides(server):
    """Register the documentation resources and the fit_eutectic prompt."""

    @server.resource("ammber://guide/fitting", name="fitting-guide", title="Fitting guide",
                     description="Workflow and recommendations for fitting quadratic free energies",
                     mime_type="text/markdown")
    def fitting_guide() -> str:
        return guides.read_text("fitting_guide.md")

    @server.resource("ammber://format/prisms-json", name="prisms-json-format", title="PRISMS-PF system JSON",
                     description="Layout of the AMMBER-PRISMS-PF system JSON: what the fit writes "
                                 "and what must be added",
                     mime_type="text/markdown")
    def prisms_json_format() -> str:
        return guides.read_text("prisms_json.md")

    @server.resource("ammber://guide/scripting", name="scripting-guide", title="Writing scripts with ammber",
                     description="How to write Python that uses ammber directly: the fitting recipe as runnable "
                                 "code, conventions, checks and pitfalls (for code generation)",
                     mime_type="text/markdown")
    def scripting_guide() -> str:
        return guides.scripting_guide()

    @server.resource("ammber://api/systems", name="systems-api", title="ammber.Systems API",
                     description="Classes and methods of ammber.Systems, from the installed docstrings",
                     mime_type="text/markdown")
    def systems_api() -> str:
        return guides.api_reference()

    @server.prompt(name="fit_eutectic", title="Fit a eutectic",
                   description="Fit parabolic free energies for a eutectic below its eutectic temperature, "
                               "check them and export the PRISMS-PF JSON")
    def fit_eutectic(
        database: Annotated[str, Field(description="TDB path in the workspace, e.g. Ag-Al-Cu.TDB")],
        components: Annotated[str, Field(description="independent components, e.g. AG, CU")],
        solution_component: Annotated[str, Field(description="solvent element, e.g. AL")],
        eutectic_composition: Annotated[str, Field(
            description='eutectic liquid composition, e.g. {"AG": 0.1823, "CU": 0.1276}')],
        temperature: Annotated[str, Field(description="fit temperature in K, a little below the eutectic")],
        liquid_phase: Annotated[str, Field(description="name of the liquid phase")] = "LIQUID",
        solid_phases: Annotated[str, Field(description="the solid phases, e.g. FCC_A1, HCP_A3, THETA")] = "",
        output: Annotated[str, Field(description="output JSON path in the workspace")] = "system.json",
    ) -> str:
        return guides.fit_eutectic_prompt(database, components, solution_component, eutectic_composition,
                                          temperature, liquid_phase, solid_phases, output)

    @server.prompt(name="fit_eutectic_temperature_range", title="Fit a eutectic over a temperature range",
                   description="Fit a eutectic at several temperatures on one tangent plane, combine the fits "
                               "into a temperature-dependent system, check it and export the PRISMS-PF JSON")
    def fit_eutectic_temperature_range(
        database: Annotated[str, Field(description="TDB path in the workspace, e.g. AlCu.TDB")],
        components: Annotated[str, Field(description="independent components, e.g. CU")],
        solution_component: Annotated[str, Field(description="solvent element, e.g. AL")],
        eutectic_composition: Annotated[str, Field(description='eutectic liquid composition, e.g. {"CU": 0.177}')],
        temperatures: Annotated[str, Field(description="fit temperatures in K, e.g. 769, 819, 859")],
        liquid_phase: Annotated[str, Field(description="name of the liquid phase")] = "LIQUID",
        solid_phases: Annotated[str, Field(description="the solid phases, e.g. FCC_A1, AL2CU")] = "",
        c_ref: Annotated[str, Field(description='"fit" or "mean" (see fit_temperature_dependent)')] = "fit",
        output: Annotated[str, Field(description="output JSON path in the workspace")] = "system.json",
    ) -> str:
        return guides.fit_eutectic_temperature_range_prompt(
            database, components, solution_component, eutectic_composition, temperatures, liquid_phase,
            solid_phases, c_ref, output)


def _check_limits(limits):
    for name in ("max_tdb_bytes", "max_n", "max_points_per_phase", "max_points_per_system", "max_points_held"):
        value = getattr(limits, name)
        if not (isinstance(value, int) and value > 0):
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
