# Multicomponent isothermal systems

`ammber.Systems` provides discrete and quadratic representations of phases
whose Gibbs free energy depends on one or more independent composition
coordinates at a fixed temperature. The dependent (solvent) fraction is not
stored; for a ternary A-B-C system with independent components B and C,
`x = [x_B, x_C]` and `x_A = 1 - x_B - x_C`.

The primary classes are:

- `IsothermalDiscretePhase` and `IsothermalDiscreteSystem` for tabulated
  composition-energy data and lower-convex-hull equilibrium calculations.
- `IsothermalQuadraticPhase` and `IsothermalQuadraticSystem` for fitting and
  evaluating quadratic free-energy models.
- `IsothermalEquilibrium` for the vertices of a facet containing a queried
  overall composition, and for calculating that facet's affine tangent plane.

## Discrete phases and systems

Create a system with the independent component names and the dependent solvent
name, then add a phase with one energy for each composition:

```python
import numpy as np

from ammber.Systems import IsothermalDiscreteSystem

system = IsothermalDiscreteSystem(
    components=["B", "C"],
    solution_component="A",
)

xdata = np.array([
    [0.10, 0.10],
    [0.20, 0.10],
    [0.10, 0.20],
    [0.20, 0.20],
])
Gdata = np.array([-100.0, -98.0, -97.0, -94.0])
system.add_phase("FCC", xdata, Gdata, T=1000.0)
```

`xdata` has shape `(n_points, n_independent_components)` and `Gdata` has shape
`(n_points,)`. The constructor accepts a one-dimensional composition array as
multiple points for a one-component system, or as one multicomponent point
when there is only one energy value. Duplicate compositions are removed,
keeping the first corresponding energy.

Alternatively, `IsothermalDiscreteSystem.fromTDB(db, components,
solution_component, temperature, phase_list=None, sampling="grid", n=None,
max_points=100000, pdens=None)` samples phases from a pycalphad database. If
`phase_list` is omitted, every phase that can form from the components is
sampled.

- `sampling="grid"` (default) samples each phase on a regular grid of its
  sublattice site fractions, with `n` divisions per sublattice (default 400).
  The product over sublattices is coarsened, with a warning, until it has at
  most `max_points` points. Points with the same overall composition keep the
  lowest G, i.e. the free energy minimised over internal degrees of freedom.
  Composition coverage is even, which keeps the hull and fits near equilibrium
  accurate and reproducible.
- `sampling="pycalphad"` uses pycalphad's own sampling (`calculate` with
  `pdens` points per degree of freedom, default 1001), which is random away
  from the endmembers. Raise `pdens` to resolve the free energy near
  equilibrium compositions.

`n` and `max_points` apply only to the grid and `pdens` only to pycalphad
sampling; passing `n` or `pdens` with the other method raises `ValueError`.

### Lower hull and equilibrium

The system computes its lower convex hull lazily:

```python
hull_points = system.get_lc_hull()
equilibrium = system.get_equilibrium([0.15, 0.15])
```

`get_lc_hull()` returns an array whose final column is Gibbs free energy.
`get_equilibrium(x)` returns an `IsothermalEquilibrium`. Its `points` are
always the labeled vertices of the containing facet, each represented as
`(phase_name, composition, G)`. A phase name can occur more than once if that
phase supplies multiple facet vertices. If `x` is outside the lower-hull
composition domain, `points` is empty. The query composition is available as
`equilibrium.query`.

`IsothermalEquilibrium` is iterable and indexable:

```python
for phase_name, composition, energy in equilibrium:
    print(phase_name, composition, energy)
```

When the facet vertices span a unique affine plane,
`get_tangent_plane()` returns `(potential, intercept)` such that
`G = composition @ potential + intercept` on that facet. It raises
`ValueError` if the points do not uniquely define a plane (including an empty
result). In a two-independent-component system, a full facet has three
non-collinear vertices.

`get_equilibrium_system(miscibility_gap_threshold=0.1)` returns the phases
that contribute vertices to the lower hull, splitting disconnected
composition branches when they are farther apart than the threshold.
`resample_near_equilibrium(x, xdist=0.001, npts=21)` samples source phases in a
local neighborhood of equilibrium compositions. The distance is measured in
full composition space, including the dependent solvent fraction.
`mask_near_equilibrium(x, xdist=0.001)` selects the same neighborhoods but keeps
the original data points inside them instead of interpolating onto a grid, so
the energies are exact and the point density follows the original sampling.

The single-phase equivalents are
`IsothermalDiscretePhase.resample_near_xpoint(x, xdist=0.04, npts=21)` and
`IsothermalDiscretePhase.mask_near_xpoint(x, xdist=0.04)`; the latter raises
`ValueError` if no point lies within `xdist`.

### Adding or removing a linear potential

Both discrete phases and systems can add or remove a linear term:

```python
system.add_potential(potential=[2.0, -1.0], xref=[0.0, 0.0], Gref=5.0)
system.remove_potential(potential=[2.0, -1.0], xref=[0.0, 0.0], Gref=5.0)
```

The term added or removed is
`(x - xref) @ potential + Gref`. A scalar potential or reference composition
is broadcast to all independent components.

## Quadratic phases

`IsothermalQuadraticPhase` uses the centered multicomponent form

```text
G(x) = 0.5 * (x - c_ref).T @ A @ (x - c_ref)
       + B.T @ (x - c_ref) + C
```

`A` must be a symmetric `n x n` matrix, `B` and `c_ref` must each have `n`
entries, and `C` is the energy at `c_ref`. Positive definiteness is not
required.

```python
from ammber.Systems import IsothermalQuadraticPhase

phase = IsothermalQuadraticPhase(
    "FCC",
    A=[[8.0, 1.0], [1.0, 6.0]],
    B=[2.0, -3.0],
    C=-100.0,
    c_ref=[0.20, 0.15],
    T=1000.0,
)

energy_at_x = phase.free_energy([0.25, 0.20])
energies = phase.free_energy([[0.20, 0.15], [0.25, 0.20]])
```

For one independent component, a one-dimensional input to `free_energy` is
interpreted as a vector of compositions; for multiple independent components,
a one-dimensional input is one composition. To apply a linear potential to a
quadratic phase, use its `add_potential` or `remove_potential` method.

`phase.recenter_c_ref(c_ref)` moves the reference composition without changing the
free energy function: `A` is kept, `B` becomes the slope at the new reference
(`B + A @ (c_ref_new - c_ref_old)`) and `C` the energy there, so
`free_energy` returns the same values everywhere. This is useful, for example,
to put several phases' references at a common composition.

## Fitting quadratic phases

`IsothermalQuadraticPhase.fit_phase(discrete_phase, equilibrium=None)` fits a
discrete phase in place and returns the quadratic phase object.

- A **single-point phase** is treated as a point compound. Its reference and
  energy are the point's composition and energy. Its curvature is fixed to
  `5e8 * (I + ones)`, giving diagonal entries `1e9` and off-diagonal entries
  `5e8`. If an equilibrium is provided, its tangent potential is used as `B`.
- With **no equilibrium**, the fit uses `c_ref = mean(xdata)` and least squares
  to determine all symmetric quadratic coefficients, the linear vector `B`,
  and `C`.
- With an **equilibrium**, the facet's tangent plane is removed before fitting
  the quadratic curvature. If the discrete phase contains one or more facet
  vertices, `c_ref` is their mean and the residual at that reference is fixed
  to zero. Otherwise, `c_ref` is the composition with the minimum residual
  energy and the residual energy there is fixed to the minimum. The tangent
  plane is then restored.

Underdetermined fits emit `UserWarning`. A warning is also emitted when there
are enough samples in count but their composition geometry does not identify
all fitted coefficients. A fit can still be returned in those cases, but
coefficients may not be uniquely determined; use adequate composition
coverage for the model dimension.

The equilibrium object should come from the discrete system and query of
interest. The vertices provide both the tangent plane and the phase points
used to select the corresponding fit branch:

```python
from ammber.Systems import IsothermalQuadraticSystem

discrete_system = system
query = [0.15, 0.15]
equilibrium = discrete_system.get_equilibrium(query)

quadratic_system = IsothermalQuadraticSystem(
    components=discrete_system.components,
    solution_component=discrete_system.solution_component,
)
quadratic_system.from_discrete(discrete_system, equilibrium=equilibrium)
```

`IsothermalQuadraticSystem.from_discrete(discrete_system,
equilibrium=None)` fits every phase and replaces the system's phase mapping.
It copies the component metadata and temperature from the discrete phases.
Pass `None` to fit each solution phase without an equilibrium constraint, or
pass one `IsothermalEquilibrium` result to use its tangent plane for each
phase. This is most appropriate when all phases are being fitted relative to
the same equilibrium facet.

`IsothermalQuadraticSystem.add_phase(name, A, B, C, c_ref)` adds a manually
specified phase. `to_discrete(xdata=None, npts=21)` samples all quadratic
phases into an `IsothermalDiscreteSystem`. Provide `xdata` to choose exact
sample compositions, or omit it to generate a regular grid over the independent
composition simplex with `npts` points along each axis.

### Exporting to a PRISMS-PF system dictionary

`add_to_dict(system_dict, add_templates=False, c0=None, Vm=None,
convert_to_volumetric_energy=True)` writes the system's component metadata and
quadratic phase coefficients into a JSON-compatible dictionary, modifying and
returning the same dictionary. It uses the format of the AMMBER-PRISMS-PF
quadratic system files: `phases` maps each phase name to its parameters, and
`phase_order` lists the phase names in the order of the phase-indexed matrices
(`sigma`, `mu_int`):

```python
system_dict = {"dimensions": {"length_scale": 0.0}}
quadratic_system.add_to_dict(
    system_dict,
    add_templates=True,
    c0={"FCC": [0.20, 0.15]},
    Vm=1.0,
)
```

```json
{
  "phase_order": ["LIQUID", "FCC"],
  "phases": {
    "LIQUID": {"c_ref": [...], "A": [[...]], "B": [...], "C": -1.0, "D": [[...]], "c0": [...]},
    "FCC": {"...": "..."}
  },
  "sigma": [[...], [...]]
}
```

Each phase entry receives `c_ref`, `A`, `B`, and `C`. Existing entries are
matched by name, and unrelated keys such as a configured `D` matrix are
preserved. An existing `phase_order` is kept; phases new to the dictionary are
appended to it, and without one it starts from the phases already present. It
raises `ValueError` if `phase_order` names a phase with no entry, and warns if
an existing `sigma` or `mu_int` does not match its length. With
`add_templates=True`, missing per-phase `D` and `c0` entries are initialized to
`-1` placeholders (shaped for the independent components); missing top-level
`sigma`, `mu_int` (sized by `phase_order`), `l_int`, `Vm`, `order_parameters`
(defaulting to `phase_order`), and `dimensions` fields are also added. Existing
template values are not overwritten. The `c0` argument maps phase names to
initial composition vectors.

## Temperature-dependent quadratic systems

`TemperatureDependentQuadraticPhase` and `TemperatureDependentQuadraticSystem`
describe quadratic phases whose parameters are linear in the absolute
temperature T:

```text
G(c, T) = 0.5 (c - c_ref(T))^T A(T) (c - c_ref(T)) + B(T)^T (c - c_ref(T)) + C(T)

A(T) = A + A1 T      B(T) = B + B1 T      C(T) = C + C1 T      c_ref(T) = c_ref + c_ref_1 T
```

This is the form read by AMMBER-PRISMS-PF's
`TemperatureDependentQuadraticSystem`, for example for directional
solidification in a temperature gradient.

The usual way to build one is to fit isothermal systems at several
temperatures, the same way at each, and fit every parameter as a line in T:

```python
from pycalphad import Database
from ammber.Systems import (
    IsothermalDiscreteSystem,
    IsothermalQuadraticSystem,
    TemperatureDependentQuadraticSystem,
)

db = Database("test/databases/AlCu.TDB")
x = [0.15]

fits = []
for T in (700.0, 750.0, 800.0):
    discrete = IsothermalDiscreteSystem()
    discrete.fromTDB(db, ["CU"], "AL", T, phase_list=["FCC_A1", "AL2CU"])
    equilibrium = discrete.get_equilibrium(x)
    data = discrete.mask_near_equilibrium(x, xdist=0.02)
    fits.append(IsothermalQuadraticSystem().from_discrete(data, equilibrium=equilibrium))

system = TemperatureDependentQuadraticSystem.from_isothermal(fits)
system.phases["AL2CU"].fit_residuals   # largest deviation from each line
system.at_temperature(725.0)           # an IsothermalQuadraticSystem
system.phases["AL2CU"].free_energy([0.33], 725.0)
```

`from_isothermal` matches phases by name, so every isothermal fit must contain
the same phases (including miscibility-gap labels such as `FCC_A1_0`); it
raises `ValueError` otherwise. It needs at least two temperatures, fits by
least squares when given more, and stores each parameter's largest deviation
from its line in `fit_residuals`. It warns if `A(T)` is not positive definite
at the lowest or highest temperature; since `A(T)` is linear in T, being
positive definite at both ends means it is positive definite in between
(`is_positive_definite(T)` checks one temperature).

By default each parameter, `c_ref` included, is fitted as its own line. Since
`c_ref` enters G quadratically, G(c, T) is then not linear in T at a fixed
composition, but `c_ref(T)` follows each isotherm's reference (for fits made
against an equilibrium, its equilibrium composition), and with two isotherms
fitted the same way, the interpolated system keeps their common-tangent
structure. Pass `c_ref="mean"` (or a composition) to `from_isothermal` to
first move every isotherm's reference to one common composition with
`IsothermalQuadraticPhase.recenter_c_ref`, which does not change its energy:
then `c_ref_1 = 0`, only `A`, `B` and `C` vary, and G(c, T) is linear in T
at every composition (with two isotherms, exactly the linear interpolation of
their energies). For a system, `c_ref` may also be a dict mapping phase names
to `None`, `"mean"` or a composition:

```python
system = TemperatureDependentQuadraticSystem.from_isothermal(fits, c_ref="mean")
system = TemperatureDependentQuadraticSystem.from_isothermal(fits, c_ref={"LIQUID": "mean"})
```

How good is a line? A phase's Gibbs energy is curved in T
(d²G/dT² = -Cp/T), so `C(T)` can miss the absolute energy by tens of J/mol
over a 100 K range, and compositions that follow a solvus (which moves roughly
exponentially with T) are only approximately linear. Most of the energy
error is common to all phases, though, and cancels in equilibria and driving
forces. For FCC_A1 + AL2CU fitted at 700, 750 and 800 K, the system at 725 K
reproduces a direct fit's equilibrium compositions to one grid step and the
energy difference between the phases to about 1.5 J/mol, while each phase's
absolute G is off by about 20-30 J/mol. Use more temperatures to see the
curvature in `fit_residuals`, and a narrower range if it matters.

`add_to_dict` writes each phase's `A`, `A1`, `B`, `B1`, `C`, `C1`, `c_ref` and
`c_ref_1`, and otherwise behaves like `IsothermalQuadraticSystem.add_to_dict`
(phases keyed by name, `phase_order` kept, other entries preserved). With
`add_templates=True` it also adds the placeholders AMMBER-PRISMS-PF's
temperature-dependent system reads: each phase's activation-energy matrix `Q`
(diffusivity `D exp(-Q / RT)`) and the system's `mu_int_Q` (interface mobility
`mu_int exp(-mu_int_Q / RT)`), alongside `D`, `c0`, `sigma`, `mu_int`,
`l_int`, `Vm`, `order_parameters` and `dimensions`.

## Ternary example

The repository includes a complete discrete ternary equilibrium and
near-equilibrium plotting example:

```bash
python examples/ternary_discrete_equilibrium.py
```

See [`examples/ternary_discrete_equilibrium.py`](../examples/ternary_discrete_equilibrium.py).
