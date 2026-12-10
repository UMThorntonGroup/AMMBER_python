"""
Tests for the ammber MCP server (ammber.mcp_server), through an MCP client
connected in-process, plus one run of the ammber-mcp entry point over stdio.
"""

import asyncio
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402

from ammber.Systems import IsothermalDiscreteSystem  # noqa: E402
from ammber.mcp_server.server import Limits, build_server  # noqa: E402

TDB = Path(__file__).parent / "databases" / "AlCu.TDB"
SMALL = {"components": ["CU"], "solution_component": "AL", "temperature": 800.0,
         "phases": ["FCC_A1", "LIQUID"], "n": 50}


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    shutil.copy(TDB, root / "AlCu.TDB")
    return root


def run(server, calls):
    """Call tools in order; return each CallToolResult."""
    async def go():
        async with Client(server) as client:
            return [await client.call_tool(name, args) for name, args in calls]
    return asyncio.run(go())


def error_text(result):
    assert result.is_error
    return result.content[0].text


def test_tools_listed(workspace):
    async def go():
        async with Client(build_server(workspace)) as client:
            return {t.name: t for t in (await client.list_tools()).tools}
    tools = asyncio.run(go())
    assert set(tools) == {"load_database", "sample_system", "equilibrium", "fit_quadratic",
                          "check_fit", "fit_temperature_dependent", "check_temperature_dependent",
                          "export_prisms_json", "list_objects", "drop"}
    assert tools["sample_system"].input_schema["required"] == [
        "db_id", "components", "solution_component", "temperature"
    ]


def test_load_and_sample(workspace):
    server = build_server(workspace)
    loaded, sampled, listed = run(server, [
        ("load_database", {"path": "AlCu.TDB"}),
        ("sample_system", {"db_id": "db_1", **SMALL}),
        ("list_objects", {}),
    ])
    assert not loaded.is_error
    assert loaded.structured_content["db_id"] == "db_1"
    assert loaded.structured_content["elements"] == ["AL", "CU"]
    assert "FCC_A1" in loaded.structured_content["phases"]

    out = sampled.structured_content
    assert not sampled.is_error and out["sys_id"] == "sys_1" and not out["dry_run"]
    fcc = out["phases"]["FCC_A1"]
    assert fcc["grid_n"] == 50 and fcc["grid_points"] == 51 and fcc["points"] == 51
    assert fcc["composition_range"] == {"CU": [0.0, 1.0]}
    assert out["total_grid_points"] == 102

    system = server.ammber_registry.get("sys_1", "discrete_system")
    assert set(system.phases) == {"FCC_A1", "LIQUID"}
    assert listed.structured_content["points_held"] == 102


def test_lowercase_names_are_normalized(workspace):
    _, sampled = run(build_server(workspace), [
        ("load_database", {"path": "AlCu.TDB"}),
        ("sample_system", {"db_id": "db_1", **SMALL, "components": ["cu"],
                           "solution_component": "al", "phases": ["fcc_a1"]}),
    ])
    assert not sampled.is_error
    assert sampled.structured_content["components"] == ["CU"]
    assert list(sampled.structured_content["phases"]) == ["FCC_A1"]


def test_dry_run_reports_coarsening_and_stores_nothing(workspace):
    server = build_server(workspace)
    _, dry = run(server, [
        ("load_database", {"path": "AlCu.TDB"}),
        ("sample_system", {"db_id": "db_1", "components": ["CU"], "solution_component": "AL",
                           "temperature": 800.0, "dry_run": True}),
    ])
    out = dry.structured_content
    assert out["dry_run"] and out["sys_id"] is None
    # AL4CU9_GAMMA_BRASS has five sublattices, so n=400 is coarsened
    gamma = out["phases"]["AL4CU9_GAMMA_BRASS"]
    assert gamma["sublattice_sizes"] == [2, 1, 1, 1, 2]
    assert gamma["grid_n"] < 400 and gamma["grid_points"] <= 100_000
    assert gamma["points"] is None
    assert any("AL4CU9_GAMMA_BRASS" in w for w in out["warnings"])
    assert [e.kind for e in server.ammber_registry.entries()] == ["database"]


@pytest.mark.parametrize("path, message", [
    ("../outside.tdb", "outside the workspace root"),
    ("missing.tdb", "does not exist"),
    ("notes.txt", "expected one of"),
])
def test_load_database_rejects_bad_paths(workspace, path, message):
    (workspace.parent / "outside.tdb").write_text("")
    (workspace / "notes.txt").write_text("")
    (result,) = run(build_server(workspace), [("load_database", {"path": path})])
    assert message in error_text(result)


def test_load_database_rejects_symlink_out_of_workspace(workspace):
    outside = workspace.parent / "real.TDB"
    shutil.copy(TDB, outside)
    (workspace / "link.TDB").symlink_to(outside)
    (result,) = run(build_server(workspace), [("load_database", {"path": "link.TDB"})])
    assert "outside the workspace root" in error_text(result)


def test_load_database_rejects_large_files(workspace):
    server = build_server(workspace, Limits(max_tdb_bytes=100))
    (result,) = run(server, [("load_database", {"path": "AlCu.TDB"})])
    assert "the limit is" in error_text(result)


@pytest.mark.parametrize("change, message", [
    ({"components": ["AG"]}, "not in the database"),
    ({"components": ["CU", "CU"]}, "duplicates"),
    ({"components": ["AL"]}, "solution component"),
    ({"phases": ["NOT_A_PHASE"]}, "not in the database"),
    ({"n": 5000}, "limit of 1000"),
    ({"max_points_per_phase": 10**7}, "limit of"),
    ({"db_id": "db_7"}, "no database with ID 'db_7'"),
])
def test_sample_system_rejects_bad_arguments(workspace, change, message):
    _, result = run(build_server(workspace), [
        ("load_database", {"path": "AlCu.TDB"}),
        ("sample_system", {"db_id": "db_1", **SMALL, **change}),
    ])
    assert message in error_text(result)


def test_sample_system_rejects_bad_temperature(workspace):
    _, result = run(build_server(workspace), [
        ("load_database", {"path": "AlCu.TDB"}),
        ("sample_system", {"db_id": "db_1", **SMALL, "temperature": -5}),
    ])
    assert result.is_error


def test_points_per_system_limit(workspace):
    server = build_server(workspace, Limits(max_points_per_system=100))
    _, result = run(server, [
        ("load_database", {"path": "AlCu.TDB"}),
        ("sample_system", {"db_id": "db_1", **SMALL}),
    ])
    assert "per system" in error_text(result)


def test_points_held_limit_and_drop(workspace):
    server = build_server(workspace, Limits(max_points_held=150))
    _, first, second, dropped, third = run(server, [
        ("load_database", {"path": "AlCu.TDB"}),
        ("sample_system", {"db_id": "db_1", **SMALL}),
        ("sample_system", {"db_id": "db_1", **SMALL}),
        ("drop", {"object_id": "sys_1"}),
        ("sample_system", {"db_id": "db_1", **SMALL}),
    ])
    assert not first.is_error
    assert "already held" in error_text(second)
    assert dropped.structured_content == {"dropped": "sys_1", "points_held": 0}
    assert third.structured_content["sys_id"] == "sys_2"


def test_drop_unknown_id(workspace):
    (result,) = run(build_server(workspace), [("drop", {"object_id": "sys_3"})])
    assert "no object with ID 'sys_3'" in error_text(result)


def test_build_server_rejects_bad_root_and_limits(tmp_path):
    with pytest.raises(ValueError, match="not a directory"):
        build_server(tmp_path / "missing")
    with pytest.raises(ValueError, match="max_n"):
        build_server(tmp_path, Limits(max_n=0))


# ---------------------------------------------------------------------------
# equilibrium, fit_quadratic, check_fit, export_prisms_json
# ---------------------------------------------------------------------------

ALCU = {"components": ["CU"], "solution_component": "AL", "temperature": 800.0,
        "phases": ["FCC_A1", "AL2CU", "LIQUID"], "n": 200}
SAMPLED = [("load_database", {"path": "AlCu.TDB"}), ("sample_system", {"db_id": "db_1", **ALCU})]
FIT = ("fit_quadratic", {"sys_id": "sys_1", "x": {"CU": 0.15}, "xdist": 0.02,
                         "metastable_phases": {"LIQUID": None}})


def test_equilibrium_two_phase(workspace):
    *_, result = run(build_server(workspace), SAMPLED + [("equilibrium", {"sys_id": "sys_1", "x": {"cu": 0.15}})])
    out = result.structured_content
    phases = {p["name"]: p for p in out["phases"]}
    assert set(phases) == {"FCC_A1_0", "AL2CU"}
    assert sum(p["fraction"] for p in phases.values()) == pytest.approx(1.0)
    # lever rule
    assert sum(p["fraction"] * p["composition"]["CU"] for p in phases.values()) == pytest.approx(0.15, abs=1e-6)
    assert phases["FCC_A1_0"]["composition"]["CU"] < 0.05 < 0.3 < phases["AL2CU"]["composition"]["CU"]
    plane = out["tangent_plane"]
    mu = plane["chemical_potentials"]
    assert mu["AL"] == pytest.approx(plane["intercept"])
    assert mu["CU"] - mu["AL"] == pytest.approx(plane["slope"]["CU"], abs=1e-3)
    assert len(out["vertices"]) == 2


def test_equilibrium_single_phase(workspace):
    *_, result = run(build_server(workspace), SAMPLED + [("equilibrium", {"sys_id": "sys_1", "x": {"CU": 0.01}})])
    (phase,) = result.structured_content["phases"]
    assert phase["name"].startswith("FCC_A1") and phase["fraction"] == pytest.approx(1.0)
    assert phase["composition"] == {"CU": 0.01}


@pytest.mark.parametrize("x, message", [
    ({"AG": 0.1}, "exactly the components"),
    ({"CU": 0.1, "AL": 0.9}, "exactly the components"),
    ({"CU": -0.1}, "non-negative"),
    ({"CU": 1.5}, "summing to at most 1"),
])
def test_equilibrium_rejects_bad_compositions(workspace, x, message):
    *_, result = run(build_server(workspace), SAMPLED + [("equilibrium", {"sys_id": "sys_1", "x": x})])
    assert message in error_text(result)


def test_fit_check_and_export(workspace):
    server = build_server(workspace)
    *_, fit, check, export = run(server, SAMPLED + [
        FIT,
        ("check_fit", {"fit_id": "fit_1"}),
        ("export_prisms_json", {"fit_id": "fit_1", "path": "system.json"}),
    ])
    out = fit.structured_content
    assert out["fit_id"] == "fit_1" and out["warnings"] == []
    roles = {name: p["role"] for name, p in out["phases"].items()}
    assert roles == {"FCC_A1_0": "equilibrium", "AL2CU": "equilibrium", "LIQUID": "metastable"}
    for name, p in out["phases"].items():
        assert p["positive_definite"] and p["points"] >= 3
        assert p["A_eigenvalues"][0] > 0
    assert out["phases"]["FCC_A1_0"]["offset_from_plane"] == pytest.approx(0, abs=1e-6)
    assert out["phases"]["LIQUID"]["offset_from_plane"] > 0  # liquid is metastable at 800 K

    result = check.structured_content
    assert result["problems"] == [] and result["converged"]
    assert result["max_composition_error"] < 1e-6
    assert set(result["equilibrium_phases"]) == {"FCC_A1_0", "AL2CU"}
    liquid = result["other_phases"]["LIQUID"]
    assert liquid["fit"] > 0 and liquid["fit"] == pytest.approx(liquid["tdb"], abs=10)

    written = json.loads((workspace / "system.json").read_text())
    assert export.structured_content["path"] == "system.json"
    assert set(written["phases"]) == {"FCC_A1_0", "AL2CU", "LIQUID"}
    assert written["phase_order"] == export.structured_content["phase_order"]
    assert written["components"] == ["CU"] and written["solution_component"] == "AL"
    assert set(written["phases"]["LIQUID"]) == {"c_ref", "A", "B", "C"}


def test_export_merges_renames_and_orders(workspace):
    existing = {"phases": {"LIQUID": {"D": [[2e-9]]}, "FCC": {"D": [[1e-15]]}},
                "phase_order": ["LIQUID", "FCC"], "sigma": [[0, 0.2], [0.2, 0]]}
    (workspace / "system.json").write_text(json.dumps(existing))
    *_, export = run(build_server(workspace), SAMPLED + [
        FIT,
        ("export_prisms_json", {"fit_id": "fit_1", "path": "system.json",
                                "rename": {"FCC_A1_0": "FCC"}, "phase_order": ["AL2CU", "LIQUID", "FCC"]}),
    ])
    out = export.structured_content
    assert out["merged_into_existing"]
    assert sorted(out["updated_phases"]) == ["FCC", "LIQUID"] and out["added_phases"] == ["AL2CU"]
    assert any("sigma" in w for w in out["warnings"])  # 2x2 sigma, now 3 phases
    written = json.loads((workspace / "system.json").read_text())
    assert written["phase_order"] == ["AL2CU", "LIQUID", "FCC"]
    assert written["phases"]["LIQUID"]["D"] == [[2e-9]]  # kept
    assert "A" in written["phases"]["FCC"] and "FCC_A1_0" not in written["phases"]
    assert written["sigma"] == existing["sigma"]


@pytest.mark.parametrize("args, message", [
    ({"path": "system.json", "merge": False}, "exists"),
    ({"path": "out.txt"}, "expected one of"),
    ({"path": "../out.json"}, "outside the workspace root"),
    ({"path": "nodir/out.json"}, "does not exist"),
    ({"path": "new.json", "phase_order": ["LIQUID"]}, "exactly once"),
    ({"path": "new.json", "rename": {"NOPE": "X"}}, "not in the fit"),
    ({"path": "new.json", "rename": {"LIQUID": "AL2CU"}}, "duplicate"),
    ({"path": "list.json"}, "does not hold a JSON object"),
])
def test_export_rejects(workspace, args, message):
    (workspace / "system.json").write_text("{}")
    (workspace / "list.json").write_text("[]")
    *_, export = run(build_server(workspace), SAMPLED + [FIT, ("export_prisms_json", {"fit_id": "fit_1", **args})])
    assert message in error_text(export)


def test_export_overwrite(workspace):
    (workspace / "system.json").write_text(json.dumps({"keep": "me"}))
    *_, export = run(build_server(workspace), SAMPLED + [
        FIT, ("export_prisms_json", {"fit_id": "fit_1", "path": "system.json", "merge": False, "overwrite": True}),
    ])
    assert not export.is_error and not export.structured_content["merged_into_existing"]
    assert "keep" not in json.loads((workspace / "system.json").read_text())


@pytest.mark.parametrize("change, message", [
    ({"metastable_phases": {"FCC_A1": None}}, "in equilibrium at x"),
    ({"metastable_phases": {"BCC_A2": None}}, "was not sampled"),
    ({"xdist_per_phase": {"BCC_A2": 0.01}}, "were not sampled"),
    ({"xdist_per_phase": {"LIQUID": 0.9}}, "(0, 0.5]"),
    ({"x": {"CU": 0.15, "AG": 0.1}}, "exactly the components"),
    ({"sys_id": "db_1"}, "no discrete system with ID 'db_1'"),
])
def test_fit_quadratic_rejects(workspace, change, message):
    args = {**FIT[1], **change}
    *_, fit = run(build_server(workspace), SAMPLED + [("fit_quadratic", args)])
    assert message in error_text(fit)


def test_fit_resample_needs_two_components(workspace):
    *_, fit = run(build_server(workspace), SAMPLED + [("fit_quadratic", {**FIT[1], "select": "resample"})])
    assert "use \"mask\" for a binary" in error_text(fit)


def ternary_system():
    """Two parabolic phases sampled on a composition grid: a two-phase ternary."""
    xs = np.array([(a, b) for a in np.linspace(0, 1, 101) for b in np.linspace(0, 1, 101) if a + b <= 1])
    system = IsothermalDiscreteSystem(["B", "C"], "A")
    for name, center in (("P", [0.2, 0.2]), ("Q", [0.6, 0.3])):
        d = xs - center
        system.add_phase(name, xs, 2e4 * np.sum(d**2, axis=1) + 1e4 * d[:, 0] * d[:, 1], T=700.0)
    return system


def test_fit_resample_and_per_phase_radius(workspace):
    server = build_server(workspace)
    system = ternary_system()
    server.ammber_registry.add("discrete_system", system, points=sum(len(p.xdata) for p in system.phases.values()))
    fit, check = run(server, [
        ("fit_quadratic", {"sys_id": "sys_1", "x": {"B": 0.4, "C": 0.25}, "select": "resample", "npts": 11,
                           "xdist": 0.05, "xdist_per_phase": {"Q": 0.03}}),
        ("check_fit", {"fit_id": "fit_1"}),
    ])
    out = fit.structured_content
    assert out["select"] == "resample" and set(out["phases"]) == {"P", "Q"}
    assert out["phases"]["P"]["xdist"] == 0.05 and out["phases"]["Q"]["xdist"] == 0.03
    # the data are exactly quadratic, so the fit recovers them
    assert out["phases"]["P"]["A_eigenvalues"] == pytest.approx(np.linalg.eigvalsh([[4e4, 1e4], [1e4, 4e4]]), rel=0.05)
    assert check.structured_content["problems"] == []


# ---------------------------------------------------------------------------
# Tangent phases and temperature-dependent fits
# ---------------------------------------------------------------------------


def sample_at(T, sys_id):
    return ("sample_system", {"db_id": "db_1", **ALCU, "temperature": T, "n": 200})


def fit_solids_tangent(sys_id):
    return ("fit_quadratic", {"sys_id": sys_id, "x": {"CU": 0.177}, "xdist": 0.02,
                              "metastable_phases": {"LIQUID": None}, "tangent_phases": ["FCC_A1", "AL2CU"]})


def test_tangent_phases_metastable_plane(workspace):
    # 840 K is above the eutectic (819 K): the liquid is stable at x, and the
    # FCC_A1/AL2CU tangent is metastable, with the liquid below it
    _, _, fit, check = run(build_server(workspace), [
        ("load_database", {"path": "AlCu.TDB"}), sample_at(840.0, "sys_1"),
        fit_solids_tangent("sys_1"), ("check_fit", {"fit_id": "fit_1"}),
    ])
    out = fit.structured_content
    assert out["tangent_phases"] == ["FCC_A1", "AL2CU"] and out["temperature"] == 840.0
    assert out["phases"]["LIQUID"]["role"] == "metastable"
    assert out["phases"]["LIQUID"]["offset_from_plane"] < 0
    result = check.structured_content
    assert result["problems"] == []
    liquid = result["other_phases"]["LIQUID"]
    assert liquid["fit"] < 0 and liquid["tdb"] < 0


def test_tangent_phases_rejects_unknown_phase(workspace):
    *_, fit = run(build_server(workspace), SAMPLED + [("fit_quadratic", {**FIT[1], "tangent_phases": ["BCC_A2"]})])
    assert "were not sampled" in error_text(fit)


TWO_FITS = [("load_database", {"path": "AlCu.TDB"}),
            sample_at(769.0, "sys_1"), fit_solids_tangent("sys_1"),
            sample_at(819.0, "sys_2"), fit_solids_tangent("sys_2")]


def test_fit_and_check_temperature_dependent(workspace):
    *_, tfit, check, mean, export = run(build_server(workspace), TWO_FITS + [
        ("fit_temperature_dependent", {"fit_ids": ["fit_2", "fit_1"]}),
        ("check_temperature_dependent", {"tfit_id": "tfit_1"}),
        ("fit_temperature_dependent", {"fit_ids": ["fit_1", "fit_2"], "c_ref": "mean"}),
        ("export_prisms_json", {"fit_id": "tfit_1", "path": "td.json", "add_templates": True}),
    ])
    out = tfit.structured_content
    assert out["tfit_id"] == "tfit_1" and out["warnings"] == []
    assert out["temperatures"] == [769.0, 819.0] and out["fit_ids"] == ["fit_1", "fit_2"]
    assert set(out["phases"]) == {"FCC_A1_0", "AL2CU", "LIQUID"}
    for p in out["phases"].values():
        assert p["c_ref_mode"] == "fit" and p["positive_definite"]
        assert max(p["residuals"].values()) < 1e-6  # two points: the lines pass through both

    rows = check.structured_content["rows"]
    assert [r["temperature"] for r in rows] == [769.0, 794.0, 819.0]
    assert [r["kind"] for r in rows] == ["fit", "interpolated", "fit"]
    assert check.structured_content["problems"] == []
    for r in (rows[0], rows[2]):  # two isotherms are reproduced exactly
        assert all(p["composition_error"] < 1e-6 for p in r["equilibrium_phases"].values())
        assert r["other_phases"]["LIQUID"] == pytest.approx(r["other_phases_tdb"]["LIQUID"], abs=1e-3)
    assert rows[1]["equilibrium_phases"]["FCC_A1_0"]["composition_tdb"] is None

    m = mean.structured_content
    assert all(p["c_ref_mode"] == "mean" and max(map(abs, p["c_ref_1"])) < 1e-12 for p in m["phases"].values())

    written = json.loads((workspace / "td.json").read_text())
    assert {"A", "A1", "B", "B1", "C", "C1", "c_ref", "c_ref_1", "D", "Q", "c0"} <= set(written["phases"]["LIQUID"])
    assert "mu_int_Q" in written


@pytest.mark.parametrize("args, message", [
    ({"fit_ids": ["fit_1", "fit_1"]}, "distinct temperatures"),
    ({"fit_ids": ["fit_1", "fit_2"], "c_ref": {"BCC_A2": "mean"}}, "not in the fits"),
    ({"fit_ids": ["fit_1", "fit_9"]}, "no quadratic system with ID 'fit_9'"),
])
def test_fit_temperature_dependent_rejects(workspace, args, message):
    *_, result = run(build_server(workspace), TWO_FITS + [("fit_temperature_dependent", args)])
    assert message in error_text(result)


def test_fit_temperature_dependent_needs_matching_phases(workspace):
    # The second fit uses the stable tangent at x = 0.15 (FCC + AL2CU, no liquid fitted)
    *_, result = run(build_server(workspace), TWO_FITS[:3] + [
        sample_at(800.0, "sys_2"),
        ("fit_quadratic", {"sys_id": "sys_2", "x": {"CU": 0.15}, "xdist": 0.02}),
        ("fit_temperature_dependent", {"fit_ids": ["fit_1", "fit_2"]}),
    ])
    assert "same phases" in error_text(result)


# ---------------------------------------------------------------------------
# Resources and prompts
# ---------------------------------------------------------------------------


def test_resources(workspace):
    async def go():
        async with Client(build_server(workspace)) as client:
            listed = {str(r.uri): r for r in (await client.list_resources()).resources}
            texts = {uri: (await client.read_resource(uri)).contents[0].text for uri in listed}
            return listed, texts
    listed, texts = asyncio.run(go())
    assert set(listed) == {"ammber://guide/fitting", "ammber://format/prisms-json", "ammber://api/systems",
                           "ammber://guide/scripting"}
    assert all(r.mime_type == "text/markdown" for r in listed.values())
    assert "## Recommendations" in texts["ammber://guide/fitting"]
    assert "## Fields to add" in texts["ammber://format/prisms-json"]
    assert "### IsothermalQuadraticSystem.add_to_dict(" in texts["ammber://api/systems"]
    assert texts["ammber://guide/scripting"].startswith("# Writing scripts with ammber")


def test_fit_eutectic_prompt(workspace):
    args = {"database": "AlCu.TDB", "components": "CU", "solution_component": "AL",
            "eutectic_composition": '{"CU": 0.17}', "temperature": "815"}

    async def go():
        async with Client(build_server(workspace)) as client:
            prompts = {p.name: p for p in (await client.list_prompts()).prompts}
            message = (await client.get_prompt("fit_eutectic", args)).messages[0]
            try:
                await client.get_prompt("fit_eutectic", {"database": "AlCu.TDB"})
                missing_arg_error = None
            except Exception as exc:
                missing_arg_error = exc
            return prompts, message, missing_arg_error
    prompts, message, missing_arg_error = asyncio.run(go())
    required = {a.name for a in prompts["fit_eutectic"].arguments if a.required}
    assert required == {"database", "components", "solution_component", "eutectic_composition", "temperature"}
    assert message.role == "user"
    assert 'load_database("AlCu.TDB")' in message.content.text
    assert '{"LIQUID": null}' in message.content.text and '"system.json"' in message.content.text
    assert missing_arg_error is not None


def test_fit_eutectic_temperature_range_prompt(workspace):
    args = {"database": "AlCu.TDB", "components": "CU", "solution_component": "AL",
            "eutectic_composition": '{"CU": 0.177}', "temperatures": "769, 819, 859",
            "solid_phases": "FCC_A1, AL2CU", "c_ref": "mean"}

    async def go():
        async with Client(build_server(workspace)) as client:
            return (await client.get_prompt("fit_eutectic_temperature_range", args)).messages[0].content.text
    text = asyncio.run(go())
    for part in ("769, 819, 859 K", "tangent_phases [FCC_A1, AL2CU]", '{"LIQUID": null}',
                 'c_ref "mean"', "fit_temperature_dependent", "check_temperature_dependent", '"system.json"'):
        assert part in text


def test_stdio_entry_point(workspace):
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "ammber.mcp_server", "--root", str(workspace)]
    )

    async def go():
        async with Client(params) as client:
            tools = await client.list_tools()
            loaded = await client.call_tool("load_database", {"path": "AlCu.TDB"})
            return {t.name for t in tools.tools}, loaded
    names, loaded = asyncio.run(go())
    assert "sample_system" in names
    assert loaded.structured_content["elements"] == ["AL", "CU"]
