"""Stray print() calls on the pipeline path go through the module logger.

Static (AST) checks only: no BrainVISA, no data.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent / "cortical_tiles" / "brainvisa"

IN_SCOPE = [
    "generate_crops.py",
    "generate_sulcal_regions.py",
    "mask_resampled_foldlabels.py",
    "resample_files.py",
    "utils/mask.py",
    "utils/resample.py",
]


def _is_main_guard(node):
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
    )


def _tree(rel):
    return ast.parse((ROOT / rel).read_text())


def _print_lines(tree):
    lines = []

    def walk(node):
        if _is_main_guard(node):
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            lines.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(tree)
    return lines


def _log_calls(tree):
    """Return {level: count} for log.<level>(...) calls."""
    counts = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "log"
        ):
            counts[node.func.attr] = counts.get(node.func.attr, 0) + 1
    return counts


@pytest.mark.parametrize("rel", IN_SCOPE)
def test_no_print_outside_main(rel):
    assert _print_lines(_tree(rel)) == []


def test_resample_levels():
    tree = _tree("utils/resample.py")
    consts = {
        (n.func.attr, n.args[0].value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "log"
        and n.args
        and isinstance(n.args[0], ast.Constant)
    }
    assert ("debug", "restoring values") in consts
    assert _log_calls(tree).get("warning", 0) >= 1


def test_replay_script_writer_keeps_print():
    logs = ROOT / "utils" / "logs.py"
    assert _print_lines(ast.parse(logs.read_text())), "logs.py prints are the replay file content"
