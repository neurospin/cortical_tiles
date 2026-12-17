"""cortical_tiles stands alone as a conda package (TASK-CONDA-BDRABCZUK-8A5DCE156677).

User decisions 2026-12-17 (D2, and 16:17: TASK-CONDA-BDRABCZUK-3B9CD881C22C folded into this Task): the pipeline
depends on cortical_tiles, never the reverse. cortical_tiles imports nothing of champollion_pipeline and reads the
sulcal-regions JSON only from the path its caller gives (``--brain_regions_json``); no default path points above the
package, which an installed package does not have. The crop script runs as a module of the installed package.
"""

import ast
import inspect
import os
import re
import subprocess
import sys

from cortical_tiles.brainvisa import generate_one_sulcal_region as gosr

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE_DIR = os.path.join(REPO_DIR, "cortical_tiles")
FORBIDDEN = "champollion_pipeline"
IMPORT_LINE = re.compile(r"^\s*(?:import|from)\s+([\w.]+)", re.MULTILINE)


def _imported_names(tree):
    """Module names of the import statements and of literal importlib.import_module / __import__ calls."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in ("import_module", "__import__") and isinstance(node.args[0].value, str):
                yield node.args[0].value


def _package_sources():
    for folder, dirs, files in os.walk(PACKAGE_DIR):
        dirs.sort()
        for name in sorted(files):
            if name.endswith(".py"):
                yield os.path.join(folder, name)


def test_cortical_tiles_does_not_import_champollion_pipeline():
    """REQ-CONDA-BDRABCZUK-A19CC590D8D0: no import of champollion_pipeline in the cortical_tiles source package."""
    found = []
    for path in _package_sources():
        with open(path, encoding="utf-8") as source:
            text = source.read()
        try:
            names = list(_imported_names(ast.parse(text, filename=path)))
        except SyntaxError:  # a module Python cannot parse: read its import lines instead
            names = [match.group(1) for match in IMPORT_LINE.finditer(text)]
        found += [
            f"{os.path.relpath(path, REPO_DIR)}: {name}"
            for name in names
            if name == FORBIDDEN or name.startswith(FORBIDDEN + ".")
        ]
    assert found == []


def test_get_sulci_list_json_path_has_no_default():
    """REQ-CONDA-BDRABCZUK-ED4D9113938A: get_sulci_list takes json_path as a required parameter, no default value."""
    parameter = inspect.signature(gosr.get_sulci_list).parameters["json_path"]
    assert parameter.default is inspect.Parameter.empty


def test_generate_sulcal_regions_runs_as_package_module(tmp_path):
    """REQ-CONDA-BDRABCZUK-0C97F781BAB3: ``python -m cortical_tiles.brainvisa.generate_sulcal_regions`` runs with
    only the repository root on the module search path (the brainvisa directory left out)."""
    brainvisa_dir = os.path.join(PACKAGE_DIR, "brainvisa")
    kept = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and os.path.abspath(p) != brainvisa_dir]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([REPO_DIR, *kept]))
    result = subprocess.run(
        [sys.executable, "-m", "cortical_tiles.brainvisa.generate_sulcal_regions", "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--path_dataset" in result.stdout
