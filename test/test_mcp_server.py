"""
Tests for the ammber MCP server (ammber.mcp_server), through an MCP client
connected in-process, plus one run of the ammber-mcp entry point over stdio.
"""

import asyncio
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402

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
    assert set(tools) == {"load_database", "sample_system", "list_objects", "drop"}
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
