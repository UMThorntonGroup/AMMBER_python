# AMMBER-PRISMS-PF system JSON

The file read by AMMBER-PRISMS-PF's `QuadraticSystem::from_json`.
`export_prisms_json` writes the fitted part; the rest has to be added from the
physics of the problem.

## Layout

```json
{
  "solution_component": "AL",
  "components": ["AG", "CU"],
  "convert_fractional_to_volumetric_energy": true,
  "phase_order": ["LIQUID", "FCC_A1_0", "HCP_A3", "THETA"],
  "phases": {
    "LIQUID": {
      "c_ref": [0.1825, 0.1275],
      "A": [[22577.0, 0.0], [0.0, 114209.0]],
      "B": [-31200.8, -44637.0],
      "C": -40123.4,
      "c0": [0.1825, 0.1275],
      "D": [[2e-9, 0.0], [0.0, 2e-9]]
    }
  },
  "order_parameters": ["LIQUID", "FCC_A1_0", "HCP_A3", "THETA"],
  "sigma": [[0.0, 0.2], [0.2, 0.3]],
  "mu_int": [[1e-9, 1e-9], [1e-9, 1e-9]],
  "l_int": 2e-8,
  "Vm": 9.7e-6,
  "dimensions": {"length_scale": 1e-8, "time_scale": 1e-6, "energy_density_scale": 1e9}
}
```

(Values are illustrative, and the matrices are truncated.)

- `phases` maps each phase name to its parameters.
- `phase_order` lists the phase names in the row and column order of the
  phase-indexed matrices `sigma` and `mu_int`. If it is missing, the reader
  uses the phase names in alphabetical order.
- Composition vectors and matrices follow `components`; the solvent
  (`solution_component`) is the remainder.

## Fields from the fit

| field | meaning |
|---|---|
| `solution_component`, `components` | solvent and independent components |
| `convert_fractional_to_volumetric_energy` | divide molar energies by `Vm` |
| `phases.<name>.c_ref`, `A`, `B`, `C` | quadratic coefficients, J/mol |

## Fields to add

| field | meaning | units |
|---|---|---|
| `phases.<name>.c0` | initial composition of the phase | mole fractions |
| `phases.<name>.D` | diffusivity matrix | m^2/s |
| `order_parameters` | phases that get an order parameter, in order | |
| `sigma` | interface energies, indexed by `phase_order` | J/m^2 |
| `mu_int` | interface mobilities, indexed by `phase_order` | m^4/(J s) |
| `l_int` | interface width | m |
| `Vm` | molar volume | m^3/mol |
| `dimensions` | length, time and energy-density scales for nondimensionalizing | m, s, J/m^3 |

`export_prisms_json(add_templates=true)` adds these with placeholder values of
-1 so the file shows what is missing. Merging into an existing file
(`merge=true`, the default) replaces only `c_ref`, `A`, `B`, `C` and the
system-level fit fields, so these parameters can live in the file and survive
refits. Use `rename` when the fit's phase names differ from the file's (for
example a miscibility-gap branch `FCC_A1_0`).

## Temperature-dependent systems

A fit from `fit_temperature_dependent` is written for AMMBER-PRISMS-PF's
`TemperatureDependentQuadraticSystem`: every fitted parameter is linear in the
absolute temperature, parameter(T) = value + value_1 T, so each phase also
gets `A1`, `B1`, `C1` and `c_ref_1`. That class also reads, per phase, the
activation-energy matrix `Q` (diffusivity `D exp(-Q / RT)`, J/mol) and, for
the system, `mu_int_Q` (interface mobility `mu_int exp(-mu_int_Q / RT)`,
indexed by `phase_order`). `add_templates=true` adds both as -1
placeholders; 0 means no temperature dependence.
