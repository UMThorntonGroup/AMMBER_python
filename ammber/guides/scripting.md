# Writing scripts with ammber

How to write Python that fits parabolic (quadratic) free energies to a CALPHAD
database with ammber and writes them for AMMBER-PRISMS-PF. It is meant for
people and coding agents alike: follow the recipe, keep the checks, and copy
the code blocks, which run as written (from top to bottom) on the Al-Cu
database in ammber's `test/databases/AlCu.TDB`.

For the full API see `docs/Systems.md` or the docstrings in `ammber.Systems`;
for complete scripts see `examples/` in the repository.

## The objects

| class | holds |
|---|---|
| `IsothermalDiscreteSystem` | sampled Gibbs energies of each phase at one temperature (points `xdata`, `Gdata`), its lower convex hull and equilibria |
| `IsothermalEquilibrium` | the hull facet containing a composition: `(phase, composition, G)` vertices and `get_tangent_plane()` |
| `IsothermalQuadraticSystem` | one quadratic per phase, `G = 0.5 (c - c_ref) A (c - c_ref) + B (c - c_ref) + C`, at one temperature |
| `TemperatureDependentQuadraticSystem` | quadratics whose parameters are linear in T: `A + A1 T`, `B + B1 T`, `C + C1 T`, `c_ref + c_ref_1 T` |

## Conventions

- **Compositions** are mole fractions of the *independent* components, in the
  order given as `components`; the solvent (`solution_component`) is the
  remainder. For Ag-Al-Cu with solvent Al, `x = [x_Ag, x_Cu]`; for Al-Cu,
  `x = [x_Cu]`. Pass compositions as sequences, even with one component.
- **Names** are the TDB's, upper case: elements `"AL"`, `"CU"`; phases
  `"FCC_A1"`, `"LIQUID"`.
- **Equilibrium labels.** When a phase appears on the hull in separate
  composition ranges (a miscibility gap, e.g. FCC_A1 on the Al side and the Cu
  side), equilibria call the branches `FCC_A1_0`, `FCC_A1_1`, .... Fits made
  from an equilibrium use these labels as phase names.
- **Energies** are J/mol of atoms, in the TDB's reference state.
- **Temperatures** are in K.

## Recipe: one temperature

### 1. Sample the phases

```python
from pycalphad import Database
from ammber.Systems import IsothermalDiscreteSystem

TDB_PATH = "AlCu.TDB"   # path to your database
db = Database(TDB_PATH)
T = 800.0               # K

system = IsothermalDiscreteSystem()
system.fromTDB(db, ["CU"], "AL", T, phase_list=["FCC_A1", "LIQUID", "AL2CU"], n=1000)
print({name: len(phase.xdata) for name, phase in system.phases.items()})
```

`fromTDB` samples every phase on a regular grid of its sublattice site
fractions (`n` divisions per sublattice) and keeps the lowest G for each
composition.

- **List only the phases you need** in `phase_list`. Without it, every phase
  that can form is sampled, which costs time and memory.
- **Size the grid before raising `n`.** A sublattice with k constituents has
  `math.comb(n + k - 1, k - 1)` grid points, and the sublattices multiply.
  Grids above `max_points` (default 100,000 per phase) are coarsened with a
  warning, but many-sublattice phases in ternaries and beyond can still be
  expensive. Start small (n = 100) when exploring.
- Good defaults: `n = 400` for ternaries, up to 1000-2000 for binaries.

### 2. Find the equilibrium

```python
x = [0.15]
equilibrium = system.get_equilibrium(x)
for name, composition, G in equilibrium:
    print(name, composition, G)
slope, intercept = equilibrium.get_tangent_plane()   # G = c @ slope + intercept
```

Check that the phases are the ones you expect before fitting (here FCC_A1_0
and AL2CU). An empty equilibrium means `x` lies outside the sampled
compositions.

### 3. Select fit points and fit

```python
from ammber.Systems import IsothermalQuadraticSystem

# Points of each phase within xdist of its equilibrium composition
data = system.mask_near_equilibrium(x, xdist=0.02)
# A phase that is not in equilibrium at x (here the liquid below the
# eutectic temperature) is fitted near a composition of your choice
data.phases["LIQUID"] = system.phases["LIQUID"].mask_near_xpoint([0.177], xdist=0.03)

quadratic = IsothermalQuadraticSystem().from_discrete(data, equilibrium=equilibrium)
for name, phase in quadratic.phases.items():
    error = phase.free_energy(data.phases[name].xdata) - data.phases[name].Gdata
    print(name, phase.c_ref, phase.A, f"max fit error {abs(error).max():.2f} J/mol")
```

With `equilibrium=` every phase is fitted against its common tangent plane:
the phases in equilibrium get `c_ref` at their equilibrium composition and
`B` equal to the plane's slope, so the fitted system reproduces the sampled
equilibrium exactly; other phases share the same `B`, and `C` minus the plane
at their `c_ref` is their driving force.

- **Use `mask_near_*`, not `resample_near_*`.** Masking fits the sampled
  points themselves; resampling interpolates linearly first, which
  overestimates curvature (and needs at least two independent components).
- **Keep the radius small** (0.005-0.02): the quadratic should match the
  database where the simulation will be, near `c_ref`. Use a smaller radius
  for a phase whose energy is steep near a site-fraction limit.
- **A must be positive definite** for the phase-field model; check
  `numpy.linalg.eigvalsh(phase.A)`.

### 4. Check the fit

```python
import numpy as np
from ammber.mcp_server import analysis   # plain NumPy helpers, no MCP needed

tdb = analysis.phases_from_vertices(equilibrium.points, np.array(x))
names = list(tdb)
solution = analysis.quadratic_equilibrium(quadratic.phases, names, np.array(x), slope, [tdb[n][0] for n in names])
for name in names:
    print(name, "fitted", solution["compositions"][name], "sampled", tdb[name][1])
liquid_margin, _ = analysis.grand_potential(quadratic.phases["LIQUID"], solution["slope"])
print("liquid above the tangent by", liquid_margin - solution["intercept"], "J/mol")
```

`quadratic_equilibrium` solves the fitted parabolas' common tangent among the
given phases; their compositions and fractions should match the sampled
equilibrium, and every other phase should lie above the tangent (a positive
margin) if the database puts it above.

### 5. Write the AMMBER-PRISMS-PF JSON

```python
import json

system_dict = {}
quadratic.add_to_dict(system_dict, add_templates=True)
with open("system.json", "w") as f:
    json.dump(system_dict, f, indent=2)
print(system_dict["phase_order"], sorted(system_dict["phases"]["LIQUID"]))
```

`add_to_dict` writes `"phases"` keyed by phase name (`c_ref`, `A`, `B`, `C`)
and `"phase_order"`, the order of the phase-indexed matrices `sigma` and
`mu_int`. To refit into an existing file, load it into `system_dict` first:
fitted values are replaced and everything else (`D`, `sigma`, ...) is kept.
`add_templates=True` adds -1 placeholders for what the fit does not give.

## Recipe: several temperatures

For a simulation over a range of temperatures, fit each temperature the same
way and fit every parameter as a line in T.

```python
from ammber.Systems import TemperatureDependentQuadraticSystem

def fit_at(T):
    """Fit at T against the FCC_A1/AL2CU tangent, the liquid near the eutectic."""
    sampled = IsothermalDiscreteSystem()
    sampled.fromTDB(db, ["CU"], "AL", T, phase_list=["FCC_A1", "LIQUID", "AL2CU"], n=1000)
    solids = IsothermalDiscreteSystem(["CU"], "AL")
    solids.phases = {name: sampled.phases[name] for name in ("FCC_A1", "AL2CU")}
    tangent = solids.get_equilibrium([0.177])          # metastable above T_e
    data = solids.mask_near_equilibrium([0.177], xdist=0.02)
    data.phases["LIQUID"] = sampled.phases["LIQUID"].mask_near_xpoint([0.177], xdist=0.03)
    return IsothermalQuadraticSystem().from_discrete(data, equilibrium=tangent)

fits = [fit_at(T) for T in (769.0, 819.0)]
tdep = TemperatureDependentQuadraticSystem.from_isothermal(fits)
print({name: phase.fit_residuals for name, phase in tdep.phases.items()})
at_794 = tdep.at_temperature(794.0)   # an IsothermalQuadraticSystem
```

- **One tangent at every temperature.** Fit every isotherm against the same
  tangent plane, here that of the two solids, built from a system holding
  only them (it is metastable above the eutectic temperature, 819 K). Fits
  made against different tangents at different temperatures give
  coefficients that jump and fit poorly as lines.
- **Same everything else:** composition, radii, phases. `from_isothermal`
  matches phases by name, so the equilibrium labels must agree.
- **`c_ref`.** By default each parameter, `c_ref` included, is its own line,
  following the isotherms' equilibrium compositions. With `c_ref="mean"`
  each phase's isotherms are first moved to a common reference with
  `recenter_c_ref` (their energies are unchanged), so only A, B and C vary
  and G is linear in T at every composition; this interpolates and often
  extrapolates the energy better, but follows moving equilibrium
  compositions less well. Try both.
- **Range.** A phase's G is curved in T (d2G/dT2 = -Cp/T), so lines are good
  over tens of K; check `fit_residuals` and keep the range to what the
  simulation needs.

`add_to_dict` on the temperature-dependent system writes `A1`, `B1`, `C1`
and `c_ref_1` as well, for AMMBER-PRISMS-PF's
`TemperatureDependentQuadraticSystem`; with templates it also adds the
activation energies `Q` and `mu_int_Q`:

```python
tdep_dict = tdep.add_to_dict({}, add_templates=True)
print(sorted(tdep_dict["phases"]["LIQUID"]), "mu_int_Q" in tdep_dict)
```

## Other tools

```python
phase = quadratic.phases["LIQUID"]
energy_before = phase.free_energy(np.array([0.1, 0.2]))
phase.recenter_c_ref([0.2])          # same function, new reference composition
assert np.allclose(phase.free_energy(np.array([0.1, 0.2])), energy_before)
```

- `recenter_c_ref` moves a phase's reference composition without changing
  its energy (A kept, B the slope there, C the energy there).
- `add_potential` / `remove_potential` add or remove a linear term from a
  phase or a whole system.
- `to_discrete` samples a quadratic system back onto a composition grid, for
  plotting against the database.

## Checklist

1. Only the phases you need in `phase_list`; grid sized before sampling.
2. The equilibrium at `x` has the phases you expect.
3. `mask_near_*` with a small radius; `equilibrium=` passed to `from_discrete`.
4. Every A positive definite; fit errors small.
5. The fitted common tangent reproduces the sampled equilibrium, and the
   other phases' margins agree in sign with the database.
6. For several temperatures: one tangent, same composition and radii, small
   `fit_residuals`.
7. `add_to_dict` into the existing file, then add the kinetic parameters.
