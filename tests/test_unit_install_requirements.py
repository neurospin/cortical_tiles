"""The install requirements of the sibling packages carry no URL.

A ``name @ git+https://...`` requirement forces pip and pixi to fetch the
package from GitHub, so a conda copy already in the environment does not
satisfy it. The three sibling packages are named by package name only.
"""

import re

import pytest

from cortical_tiles import info

SIBLINGS = ("dico_toolbox", "colorado", "point-cloud-pattern-mining")


def _requirement(name):
    pattern = re.compile(r"^\s*" + re.escape(name) + r"(?![\w-])")
    matches = [r for r in info.REQUIRES if pattern.match(r)]
    assert len(matches) == 1, f"{name}: expected one requirement, got {matches}"
    return matches[0]


@pytest.mark.parametrize("name", SIBLINGS)
def test_sibling_requirement_has_no_url_or_revision(name):
    requirement = _requirement(name)
    assert requirement.strip() == name
    for marker in ("@", "git+", "://", "#egg"):
        assert marker not in requirement
