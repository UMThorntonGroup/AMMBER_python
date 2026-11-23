"""
The ammber MCP server: tools, limits and the server object.

Use build_server() to make a server (tests connect to it in-process); the
ammber-mcp command (cli.py) builds one and runs it over stdio.
"""

import functools
import warnings
from dataclasses import dataclass
from typing import Annotated, Any

import anyio
import anyio.to_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pycalphad import Database
from pycalphad import variables as v
from pycalphad.core.utils import filter_phases
from pydantic import BaseModel, Field

from ammber.Systems import IsothermalDiscreteSystem, _grid_divisions, _grid_points

from .registry import Registry
from .workspace import Workspace

INSTRUCTIONS = """\
ammber fits parabolic (quadratic) free energies to CALPHAD databases for
phase-field models. Objects live in server memory and are passed between tools
by ID: databases are "db_N", sampled systems "sys_N".

Workflow: load_database (a .tdb file inside the workspace) -> sample_system
(samples every phase on a grid of its site fractions at one temperature).
Run sample_system with dry_run=true first to see the number of points it would
compute; sampling is limited in size. Use list_objects to see what is held and
drop to free memory.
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

    @server.tool()
    def list_objects() -> ObjectList:
        """List the databases and systems held in server memory."""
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


def _check_limits(limits):
    for name in ("max_tdb_bytes", "max_n", "max_points_per_phase", "max_points_per_system", "max_points_held"):
        value = getattr(limits, name)
        if not (isinstance(value, int) and value > 0):
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
