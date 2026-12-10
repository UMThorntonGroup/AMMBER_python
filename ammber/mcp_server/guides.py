"""
Text served as MCP resources and prompts: the fitting guide and JSON format
(Markdown files shipped in resources/), the scripting guide (shipped with
ammber itself, in ammber/guides/), an API reference built from ammber's
docstrings, and the prompts.
"""

import inspect
from importlib import resources

from ammber import Systems

API_CLASSES = [
    Systems.IsothermalDiscreteSystem,
    Systems.IsothermalDiscretePhase,
    Systems.IsothermalEquilibrium,
    Systems.IsothermalQuadraticSystem,
    Systems.IsothermalQuadraticPhase,
    Systems.TemperatureDependentQuadraticSystem,
    Systems.TemperatureDependentQuadraticPhase,
]


def read_text(name):
    """A Markdown file from the resources folder."""
    return resources.files(__package__).joinpath("resources", name).read_text(encoding="utf-8")


def scripting_guide():
    """The scripting guide shipped with ammber (ammber/guides/scripting.md)."""
    return resources.files("ammber").joinpath("guides", "scripting.md").read_text(encoding="utf-8")


def _signature(obj):
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return "(...)"


def api_reference():
    """
    Markdown reference of ammber.Systems' public classes and methods, from the
    installed code's own docstrings.
    """
    from ammber import __version__

    lines = [
        f"# ammber.Systems API (ammber {__version__})",
        "",
        "Generated from the installed package's docstrings. The MCP tools wrap these classes.",
    ]
    for cls in API_CLASSES:
        lines += ["", f"## {cls.__name__}", "", inspect.getdoc(cls) or ""]
        for name, member in inspect.getmembers(cls):
            if name.startswith("_") and name != "__init__":
                continue
            if isinstance(member, property):
                lines += ["", f"### {cls.__name__}.{name} (property)", "", inspect.getdoc(member) or ""]
            elif inspect.isfunction(member):
                doc = inspect.getdoc(member) or ""
                lines += ["", f"### {cls.__name__}.{name}{_signature(member)}", "", doc]
    return "\n".join(lines).rstrip() + "\n"


def fit_eutectic_prompt(database, components, solution_component, eutectic_composition,
                        temperature, liquid_phase, solid_phases, output):
    """Instructions for fitting a eutectic below its eutectic temperature."""
    solids = f"the solid phases {solid_phases}" if solid_phases.strip() else "the solid phases"
    return f"""\
Fit parabolic free energies for a eutectic phase-field model with the ammber tools, \
following the guide in ammber://guide/fitting.

System: database {database}; independent components {components}; solvent \
{solution_component}; eutectic liquid composition {eutectic_composition}; \
fit temperature {temperature} K, which should be a little below the eutectic \
temperature so the liquid is undercooled; liquid phase {liquid_phase}; {solids}.

1. load_database("{database}").
2. sample_system at {temperature} K with components {components} and solvent \
{solution_component}, sampling the liquid and the solids{" " + solid_phases if solid_phases.strip() else ""}. \
Run it with dry_run=true first and tell me if any phase would be coarsened.
3. equilibrium at {eutectic_composition}. Below the eutectic temperature this should be \
the solids only, with the liquid absent. If the liquid is present, the temperature is \
above the eutectic: stop and tell me.
4. fit_quadratic at {eutectic_composition} with metastable_phases {{"{liquid_phase}": null}}, \
select "mask" and xdist 0.005. If a phase's fit error is large or its equilibrium \
composition is next to a site-fraction limit, refit with a smaller radius for it in \
xdist_per_phase.
5. check_fit. Report the equilibrium phase fractions, the largest composition error \
and the liquid's margin above the tangent plane (its driving force), fitted and sampled. \
Do not export while "problems" is not empty.
6. export_prisms_json to "{output}". Report the phase order and the parameters that \
still have to be added (see ammber://format/prisms-json).

Summarize each phase's c_ref, the eigenvalues of A and the fit errors in a table.
"""


def fit_eutectic_temperature_range_prompt(database, components, solution_component, eutectic_composition,
                                          temperatures, liquid_phase, solid_phases, c_ref, output):
    """Instructions for a temperature-dependent eutectic fit over several temperatures."""
    solids = solid_phases.strip()
    tangent = f"tangent_phases [{solids}]" if solids else "tangent_phases set to the solid phases"
    return f"""\
Fit temperature-dependent parabolic free energies for a eutectic phase-field model with the \
ammber tools, following "Temperature-dependent fits" in ammber://guide/fitting.

System: database {database}; independent components {components}; solvent \
{solution_component}; eutectic liquid composition {eutectic_composition}; fit temperatures \
{temperatures} K; liquid phase {liquid_phase}; solid phases {solids or "(all solids that form)"}.

1. load_database("{database}").
2. At each temperature, sample_system with components {components} and solvent \
{solution_component}, sampling the liquid and the solids (dry_run=true first for the first one; \
tell me if any phase would be coarsened).
3. At each temperature, fit_quadratic at {eutectic_composition} with {tangent} (so the solids' \
tangent plane is used at every temperature, metastable above the eutectic temperature), \
metastable_phases {{"{liquid_phase}": null}}, select "mask" and the same radii everywhere. \
Run check_fit on each and report the liquid's margin above the plane (fitted and sampled): \
positive below the eutectic temperature, negative above it.
4. fit_temperature_dependent with all the fit IDs and c_ref "{c_ref}". Report each phase's \
residuals and whether A(T) stays positive definite.
5. check_temperature_dependent. Summarize, per temperature, the solid compositions and the \
liquid's margin, and estimate the fitted eutectic temperature (where the liquid margin \
crosses zero) against the sampled one. Do not export while "problems" is not empty.
6. export_prisms_json to "{output}" and list the parameters that still have to be added, \
including the activation energies Q and mu_int_Q (see ammber://format/prisms-json).
"""
