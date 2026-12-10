"""
The scripting guide's code blocks run as written: every ```python block of
ammber/guides/scripting.md is executed in order, in one namespace, in a folder
holding AlCu.TDB.
"""

import re
import shutil
from importlib import resources
from pathlib import Path

import numpy as np

TDB = Path(__file__).parent / "databases" / "AlCu.TDB"


def guide_text():
    return resources.files("ammber").joinpath("guides", "scripting.md").read_text(encoding="utf-8")


def code_blocks(text):
    return re.findall(r"```python\n(.*?)```", text, re.S)


def test_guide_has_code_blocks():
    blocks = code_blocks(guide_text())
    assert len(blocks) >= 7
    assert all(block.strip() for block in blocks)


def test_guide_code_runs(tmp_path, monkeypatch, capsys):
    shutil.copy(TDB, tmp_path / "AlCu.TDB")
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "scripting_guide"}
    for i, block in enumerate(code_blocks(guide_text())):
        try:
            exec(compile(block, f"scripting.md block {i + 1}", "exec"), namespace)
        except Exception as exc:  # pragma: no cover - report which block failed
            raise AssertionError(f"block {i + 1} failed: {type(exc).__name__}: {exc}\n{block}") from exc

    # What the guide says about the results
    assert sorted(name for name, _, _ in namespace["equilibrium"]) == ["AL2CU", "FCC_A1_0"]
    quadratic = namespace["quadratic"]
    assert set(quadratic.phases) == {"FCC_A1_0", "AL2CU", "LIQUID"}
    assert all(np.all(np.linalg.eigvalsh(p.A) > 0) for p in quadratic.phases.values())
    solution, tdb = namespace["solution"], namespace["tdb"]
    for name in namespace["names"]:
        np.testing.assert_allclose(solution["compositions"][name], tdb[name][1], atol=1e-8)
    assert namespace["liquid_margin"] - solution["intercept"] > 0  # liquid metastable at 800 K
    assert (tmp_path / "system.json").exists()
    assert set(namespace["tdep"].phases) == {"FCC_A1_0", "AL2CU", "LIQUID"}
    assert namespace["at_794"].T == 794.0
    assert {"A1", "B1", "C1", "c_ref_1", "Q"} <= set(namespace["tdep_dict"]["phases"]["LIQUID"])
