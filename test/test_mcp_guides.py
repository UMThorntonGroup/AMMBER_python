"""
Tests for ammber.mcp_server.guides: shipped Markdown, the API reference and
the fit_eutectic prompt text (no MCP SDK needed).
"""

import inspect

from ammber.mcp_server import guides


def test_shipped_markdown_is_readable():
    assert guides.read_text("fitting_guide.md").startswith("# Fitting quadratic free energies")
    assert "phase_order" in guides.read_text("prisms_json.md")
    assert "## Recipe: one temperature" in guides.scripting_guide()


def test_api_reference_lists_every_public_method():
    text = guides.api_reference()
    for cls in guides.API_CLASSES:
        assert f"## {cls.__name__}" in text
        for name, member in inspect.getmembers(cls, inspect.isfunction):
            if not name.startswith("_"):
                assert f"### {cls.__name__}.{name}(" in text
    assert "### IsothermalDiscreteSystem.fromTDB(self, db, components" in text
    assert "### IsothermalDiscretePhase.n_indep (property)" in text


def test_fit_eutectic_prompt_mentions_every_argument():
    text = guides.fit_eutectic_prompt("Ag-Al-Cu.TDB", "AG, CU", "AL", '{"AG": 0.18, "CU": 0.13}',
                                      "771.4", "LIQUID", "FCC_A1, HCP_A3, THETA", "out/system.json")
    for part in ('load_database("Ag-Al-Cu.TDB")', "AG, CU", "solvent AL", '{"AG": 0.18, "CU": 0.13}',
                 "771.4 K", '{"LIQUID": null}', "FCC_A1, HCP_A3, THETA", '"out/system.json"', "check_fit"):
        assert part in text
    assert "the solid phases;" not in guides.fit_eutectic_prompt("a.tdb", "B", "A", "{}", "500", "LIQUID", "", "s.json")
