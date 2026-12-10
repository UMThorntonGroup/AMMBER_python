# Fitting quadratic free energies with ammber

How to get parabolic free energies from a CALPHAD database that reproduce its
equilibrium, using the ammber MCP tools. The recommendations come from fitting
the Al-Ag-Cu ternary eutectic and comparing simple fits against a full
reference pipeline.

## The model

Each phase gets

    G(c) = 0.5 (c - c_ref) . A . (c - c_ref) + B . (c - c_ref) + C

with c the mole fractions of the independent components (the solvent is the
remainder) and G in J/mol of atoms. A must be positive definite for the
phase-field model.

All phases are fitted against one common tangent plane, the equilibrium plane
at a chosen overall composition x. For a phase in equilibrium at x, c_ref is
its equilibrium composition and B is the plane's slope, so the fitted system
reproduces the database's equilibrium exactly there. For a metastable phase
(for example an undercooled liquid), B is the same slope and C - plane(c_ref)
is its driving force.

## Workflow

1. `load_database` the TDB.
2. `sample_system` at the fit temperature, listing only the phases you need.
   Run it with `dry_run=true` first: phases with many sublattices are
   coarsened to stay under `max_points_per_phase`, and the dry run shows it.
3. `equilibrium` at x to confirm the expected phases are present.
4. `fit_quadratic` at x. List phases that are not in equilibrium at x (such
   as the liquid below the eutectic temperature) in `metastable_phases`.
5. `check_fit`, then fix anything under `problems`.
6. `export_prisms_json`, then add the kinetic and interface parameters (see
   the PRISMS-PF JSON resource).

## Recommendations

- **Grid n = 400** (the default). The site-fraction grid gives even
  composition coverage, so fits are reproducible. A single-sublattice ternary
  phase then has (n+1)(n+2)/2 = 80,601 points, under the default
  `max_points_per_phase` of 100,000; phases with several sublattices are
  coarsened, which the dry run reports.
- **select = "mask"** (the default). It fits the sampled points themselves.
  "resample" interpolates linearly onto a regular grid first, and linear
  interpolation of a convex function overestimates curvature, so resampled
  fits come out too stiff. "resample" also needs at least two independent
  components.
- **xdist = 0.005** (the default). A small radius keeps the quadratic close to
  the database near c_ref, where the phase-field model spends its time. With
  n = 400 this still leaves several points per phase. On Al-Ag-Cu, mask with
  radius 0.005 matched the full reference pipeline's curvatures to about 2%
  for the liquid, FCC_A1 and HCP_A3 and 14% for THETA, and reproduced the
  liquid driving force (29.2 J/mol at 2 K undercooling).
- **Smaller radius for steep phases.** A phase whose equilibrium composition
  sits next to a site-fraction limit (for example THETA, Al2Cu, near y_Ag = 0)
  has a logarithmic G there that no quadratic follows over a wide radius. Use
  `xdist_per_phase` to give it a smaller radius, and expect larger curvature.
- **Read the fit report.** `max_error` and `rms_error` are against the fit
  points; `A_eigenvalues` show stiffness (very stiff phases need small time
  steps in the phase-field model); `positive_definite` must be true.
- **Trust check_fit, not the fit errors alone.** It solves the fitted
  system's common tangent independently and compares compositions, phase
  fractions and the margin of every other phase above the plane with the
  sampled data. A negative margin means a phase that should be metastable
  would appear.

## Temperature-dependent fits

For a simulation over a range of temperatures (e.g. directional
solidification in a gradient), fit at several temperatures and combine the
fits into a system whose parameters are linear in T (A + A1 T, B + B1 T,
C + C1 T, c_ref + c_ref_1 T; AMMBER-PRISMS-PF's
TemperatureDependentQuadraticSystem):

1. `sample_system` at each temperature (two or more, spanning the
   temperatures the simulation will reach).
2. `fit_quadratic` at each, **the same way**: same x, same
   `metastable_phases`, same radii, and the same tangent plane. Fits made
   against different tangents (for example the stable three-solid plane below
   a eutectic and a solid-liquid plane above it) give coefficients that jump
   between temperatures and fit poorly as lines. Use `tangent_phases` to keep
   one tangent everywhere, e.g. the solids' plane (metastable above the
   eutectic temperature) with the liquid in `metastable_phases`.
3. `fit_temperature_dependent` with the fit IDs. Read `residuals`: how far
   the isothermal fits are from straight lines. With two fits they are zero.
4. `check_temperature_dependent`: the fitted equilibrium and margins at the
   fit temperatures (compared with the sampled data), between them and beyond.
5. `export_prisms_json` with the `tfit_N` ID.

`c_ref`: with "fit" (default) each phase's c_ref is its own line, following
the isotherms' equilibrium compositions; G is then not linear in T at a fixed
composition. With "mean" each phase's isotherms are first recentered to their
mean c_ref (their energies are unchanged), so only A, B and C vary and G is
linear in T at every composition (exactly the interpolation of two
isotherms). On Al-Cu (solids' tangent at every temperature):

- three isotherms (769, 819, 859 K): the fitted eutectic is 819.1 K with
  "mean" and 819.2 K with "fit" (TDB 819.0 K); extrapolated to 880 K, "fit"
  keeps FCC_A1's equilibrium composition plausible (x_Cu 0.045) while "mean"
  sends it to 0.19, because FCC_A1's equilibrium composition moves a lot
  (0.016 to 0.040) along a steep A;
- two isotherms (769, 819 K): "mean" extrapolates the FCC solvus 50 K below
  the range better (0.0125 against "fit" 0.006; TDB 0.010), while "fit"
  reproduces it slightly better between the fit temperatures.

Check both with `check_temperature_dependent` when it matters.

A phase's Gibbs energy is curved in T (d2G/dT2 = -Cp/T), so a line misses the
absolute energy by tens of J/mol over 100 K; most of that is common to all
phases and cancels in equilibria and driving forces. Keep the range close to
what the simulation needs.

## Memory and time

Sampling cost grows with the number of site-fraction points, which grows
quickly with the number of sublattices and constituents. The server sizes
every request before computing it and refuses requests over its limits; use
`list_objects` and `drop` to free sampled systems you no longer need.
