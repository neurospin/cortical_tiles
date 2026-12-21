"""Shared test fixtures of cortical_tiles.

A stage-2 entry point main() installs the champollion_utils console handlers on the root logger when champollion_utils
is importable (TASK-CTLOG-BDRABCZUK-156C89DCB86F, user decision of 2026-12-21 13:07). Those handlers write to the
sys.stdout and sys.stderr of the test that ran main(), so a later test in the same process would see them. The
autouse fixture below gives each test the root logger handlers and level it started with.
"""

import logging

import pytest


@pytest.fixture(autouse=True)  # noqa: V103 - autouse fixture, pytest calls it (vulture reports the decorator line)
def _restore_root_logger():
    """Restores the root logger handlers and level after each test."""
    root = logging.getLogger()
    handlers = root.handlers[:]
    level = root.level
    yield
    for handler in root.handlers[:]:
        if handler not in handlers:
            root.removeHandler(handler)
    for handler in handlers:
        if handler not in root.handlers:
            root.addHandler(handler)
    root.setLevel(level)
