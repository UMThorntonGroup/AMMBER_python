# ammber MCP server

ammber includes a [Model Context Protocol](https://modelcontextprotocol.io)
(MCP) server. It lets an AI assistant such as Claude run ammber's pipeline
for you: load a thermodynamic database, sample its phases, find equilibria,
fit quadratic free energies, check the fit and write the AMMBER-PRISMS-PF
system JSON. You describe the system in plain language; the assistant calls
the tools and reports the results.

## Install

The server needs the optional `mcp` extra (Python 3.11 or newer):

```bash
pip install 'ammber[mcp]'
```

This installs the `ammber-mcp` command. Check it with:

```bash
ammber-mcp --help
```

## The workspace

The server reads and writes files only inside one folder, the workspace root,
set with `--root`. Put your `.tdb` files there; exported JSON is written
there too. Paths given to the tools are relative to the root, and paths that
leave it (with `..` or through a symlink) are refused.

Give `--root` as an absolute path: MCP clients start the server themselves,
and the folder they start it in is not always the one you expect.

## Connect a client

The server talks MCP over stdin and stdout, so the client starts it as a
command. If ammber is installed in a virtual environment, use the full path
to that environment's `ammber-mcp` (for example `/path/to/venv/bin/ammber-mcp`)
so the client finds the right Python.

### Claude Code

```bash
claude mcp add ammber -- ammber-mcp --root /path/to/workspace
```

To share the setup with everyone working in a repository, add it with
`--scope project` (before the server name):

```bash
claude mcp add --scope project ammber -- ammber-mcp --root /path/to/workspace
```

This writes it to `.mcp.json` at the repository's root:

```json
{
  "mcpServers": {
    "ammber": {
      "command": "ammber-mcp",
      "args": ["--root", "/path/to/workspace"]
    }
  }
}
```

### Claude Desktop and other clients

Add the same `mcpServers` entry to the client's configuration file. For
Claude Desktop this is `claude_desktop_config.json` (on macOS in
`~/Library/Application Support/Claude/`, on Windows in `%APPDATA%\Claude\`,
on Linux in `~/.config/Claude/`). Quit the client completely and restart it
after editing. Desktop clients may not see your shell's `PATH`, so use the
full path to `ammber-mcp` (from `which ammber-mcp`) as the `command`.

## Tools

Objects live in the server's memory and are passed between tools by short
IDs: databases are `db_1`, `db_2`, ...; sampled systems `sys_1`, ...; fits
`fit_1`, ...; temperature-dependent fits `tfit_1`, .... Compositions are given by component name, for example
`{"AG": 0.18, "CU": 0.14}`; the solvent is the remainder. Energies are J/mol
of atoms.

| tool | what it does |
|---|---|
| `load_database(path)` | Load a `.tdb` file from the workspace; returns its elements and phases. |
| `sample_system(db_id, components, solution_component, temperature, phases?, n=400, max_points_per_phase=100000, dry_run=false)` | Sample each phase at one temperature on a grid of its sublattice site fractions (`IsothermalDiscreteSystem.fromTDB`). `dry_run=true` reports the grid sizes without computing anything. |
| `equilibrium(sys_id, x)` | Phases present at composition `x`, with fractions, compositions and the common tangent plane (chemical potentials of every element). |
| `fit_quadratic(sys_id, x, xdist=0.005, select="mask", xdist_per_phase?, metastable_phases?, npts=21, tangent_phases?)` | Fit `G = 0.5 (c - c_ref) A (c - c_ref) + B (c - c_ref) + C` to each phase in equilibrium at `x`, and to each phase listed in `metastable_phases`, all against the equilibrium tangent plane. With `tangent_phases`, only those phases' equilibrium at `x` sets the plane, even where it is metastable (e.g. the solids above a eutectic temperature). Reports coefficients, eigenvalues of A and fit errors. |
| `check_fit(fit_id)` | Solve the fitted quadratics' common tangent and compare it with the sampled equilibrium; reports every other phase's margin above the tangent plane. `problems` is empty when the fit is consistent. |
| `fit_temperature_dependent(fit_ids, c_ref="fit")` | Combine isothermal fits at two or more temperatures into a system with every parameter linear in T (`A + A1 T`, `B + B1 T`, `C + C1 T`, `c_ref + c_ref_1 T`), by least squares; reports the line-fit residuals. `c_ref="mean"` first recenters each phase's isotherms to a common reference so G is linear in T at every composition. |
| `check_temperature_dependent(tfit_id, temperatures?)` | At each temperature (default: the fit temperatures and midpoints), solve the fitted common tangent and report phase compositions, fractions and the other phases' margins; at fit temperatures, compared with the sampled data. |
| `export_prisms_json(fit_id, path, merge=true, overwrite=false, phase_order?, rename?, add_templates=false, convert_to_volumetric_energy=true)` | Write the AMMBER-PRISMS-PF system JSON from a `fit_N` or a `tfit_N` (which adds `A1`, `B1`, `C1`, `c_ref_1`, and with templates `Q` and `mu_int_Q`). With `merge`, an existing file keeps everything except the fitted values (`D`, `sigma`, ... survive refits). |
| `list_objects()`, `drop(object_id)` | See what is held in memory, and free it. |

## Resources and prompts

The server also offers reading material, which an assistant can load when it
needs it:

| resource | content |
|---|---|
| `ammber://guide/fitting` | The workflow and fitting recommendations: grid size, `mask` vs `resample`, fit radii, what `check_fit` tells you, and temperature-dependent fits (one tangent at every temperature, `c_ref` "fit" vs "mean"). |
| `ammber://format/prisms-json` | The system JSON layout, which fields the fit writes and which you must add (`D`, `c0`, `sigma`, `mu_int`, `l_int`, `Vm`, `dimensions`; for temperature-dependent systems also `Q` and `mu_int_Q`). |
| `ammber://api/systems` | The `ammber.Systems` Python API, generated from the installed package's docstrings. |
| `ammber://guide/scripting` | How to write Python that uses ammber directly, for code generation: the recipe as runnable code, conventions (component order, phase labels), checks and pitfalls. The same file ships with ammber as `ammber/guides/scripting.md`. |

The `fit_eutectic` prompt runs the whole workflow for a eutectic below its
eutectic temperature. Its arguments are, in order: database, components,
solvent, eutectic composition and temperature, then optionally the liquid
phase name, the solid phases and the output file. In Claude Code, type `/`
and pick `/ammber:fit_eutectic (MCP)` from the list, or type
`/mcp__ammber__fit_eutectic` followed by the arguments. Claude Code splits
the arguments on spaces, so write each one without spaces:

```text
/mcp__ammber__fit_eutectic Ag-Al-Cu.TDB AG,CU AL {"AG":0.1823,"CU":0.1276} 771.4 LIQUID FCC_A1,HCP_A3,THETA system.json
```

The `fit_eutectic_temperature_range` prompt does the same at several
temperatures and combines the fits (see below). Its arguments are database,
components, solvent, eutectic composition and the fit temperatures, then
optionally the liquid phase, the solid phases, `c_ref` ("fit" or "mean") and
the output file:

```text
/mcp__ammber__fit_eutectic_temperature_range AlCu.TDB CU AL {"CU":0.177} 769,819,859 LIQUID FCC_A1,AL2CU fit system.json
```

## Example: the Al-Ag-Cu ternary eutectic

With `Ag-Al-Cu.TDB` in the workspace, ask:

> Fit parabolic free energies for the Al-Ag-Cu ternary eutectic from
> Ag-Al-Cu.TDB at 771.4 K, 2 K below the eutectic. The eutectic liquid is
> x_Ag = 0.1823, x_Cu = 0.1276 and the solids are FCC_A1, HCP_A3 and THETA.
> Write system.json.

The assistant then calls the tools in order (results shortened):

1. `load_database("Ag-Al-Cu.TDB")` returns `db_1` with elements
   `["AG", "AL", "CU"]` and the database's phases.
2. `sample_system` with `components=["AG", "CU"]`,
   `solution_component="AL"`, `temperature=771.4`,
   `phases=["LIQUID", "FCC_A1", "HCP_A3", "THETA"]`, first with
   `dry_run=true`, then for real. It returns `sys_1`.
3. `equilibrium(sys_1, {"AG": 0.1823, "CU": 0.1276})` gives the three solids,
   FCC_A1_0 (fraction 0.533), HCP_A3 (0.156) and THETA (0.311). The liquid is
   absent, as it should be below the eutectic.
4. `fit_quadratic` at the same composition with
   `metastable_phases={"LIQUID": null}` returns `fit_1`:

   | phase | role | points | eigenvalues of A (J/mol) | G - plane at c_ref (J/mol) | max error (J/mol) |
   |---|---|---|---|---|---|
   | FCC_A1_0 | equilibrium | 7 | 2.4e3, 8.2e4 | 0 | 0.10 |
   | HCP_A3 | equilibrium | 7 | 2.0e5, 1.4e6 | 0 | 2.1 |
   | THETA | equilibrium | 43 | 9.4e5, 7.8e6 | 0 | 4.3 |
   | LIQUID | metastable | 7 | 2.3e4, 1.1e5 | 29.2 | 0.16 |

5. `check_fit(fit_1)` shows no problems: the fitted equilibrium has the same
   phase compositions and fractions as the sampled one, and the liquid lies
   29.2 J/mol above the tangent plane in both, its driving force for
   solidification.
6. `export_prisms_json(fit_1, "system.json")` writes the file with
   `phase_order` `["FCC_A1_0", "THETA", "HCP_A3", "LIQUID"]`.

The JSON then needs the kinetic and interface parameters (see
`ammber://format/prisms-json`). Keep them in the file: later exports with
`merge=true` replace only the fitted values. To match a hand-written
parameter file's phase names or order, use `rename` and `phase_order`.

## Example: a temperature-dependent Al-Cu fit

For a simulation spanning a range of temperatures, such as directional
solidification in a gradient, the parameters can be linear in T (the form
read by AMMBER-PRISMS-PF's `TemperatureDependentQuadraticSystem`). With
`AlCu.TDB` (from ammber's `test/databases`) in the workspace, the assistant:

1. Samples LIQUID, FCC_A1 and AL2CU at 769, 819 and 859 K (`sys_1` to
   `sys_3`); the eutectic temperature is 819.0 K.
2. Fits each the same way: `fit_quadratic` at `{"CU": 0.177}` with
   `tangent_phases=["FCC_A1", "AL2CU"]` and `metastable_phases={"LIQUID": null}`.
   The solids' tangent is stable at 769 K and metastable at 859 K; the liquid
   lies 789 J/mol above it at 769 K and 623 J/mol below it at 859 K, in the
   fit and in the TDB, and `check_fit` reports no problems.
3. `fit_temperature_dependent(["fit_1", "fit_2", "fit_3"])` gives `tfit_1`;
   the residuals show how far each parameter is from a line (for example C of
   FCC_A1: 131 J/mol, much of it common to all phases).
4. `check_temperature_dependent("tfit_1")` reports, at each temperature, the
   solid compositions and the liquid's margin: it crosses zero near 819 K.
5. `export_prisms_json("tfit_1", "system.json", add_templates=true)` writes
   `A1`, `B1`, `C1`, `c_ref_1` and placeholders for `Q` and `mu_int_Q`.

See "Temperature-dependent fits" in `ammber://guide/fitting` for the choice
of `c_ref` and the accuracy of linear coefficients.

## Limits

To keep one request from exhausting memory, every sampling request is sized
before anything is computed, and only one sampling or fitting job runs at a
time.

| limit | default | set with |
|---|---|---|
| TDB file size | 50 MB | |
| grid divisions `n` | 1000 | |
| `max_points_per_phase` a request may ask for | 500,000 | |
| site-fraction points per `sample_system` call | 3,000,000 | `--max-points-per-system` |
| sampled points held in memory at once | 10,000,000 | `--max-points-held` |

Requests over a limit are refused with a message saying what to change.
For scale, the whole Al-Ag-Cu session above (four phases at `n=400`) took
about 6 s and 0.5 GB of memory.

## Troubleshooting

- **`ammber-mcp needs the MCP SDK`**: install the extra,
  `pip install 'ammber[mcp]'`, in the environment the client runs.
- **The client cannot start the server**: give the full path to
  `ammber-mcp`, and check that `--root` is an existing folder.
- **A path is "outside the workspace root"**: copy the file into the
  workspace; symlinks that point outside it are refused too.
- **`no equilibrium found`**: the composition lies outside the compositions
  of the sampled phases; sample more phases or check the composition.
- **A phase is coarsened**: phases with several sublattices exceed
  `max_points_per_phase` at `n=400`; the dry run shows the grid used.
  Coarser grids give fewer points near each composition.
- **`select="resample"` needs at least two independent components**: use
  `mask` for binary systems.

## Using the server from Python

`ammber.mcp_server.server.build_server(root, limits)` returns the server
object, which the MCP Python SDK's `Client` can connect to in-process; this
is how the tests in `test/test_mcp_server.py` drive it.
