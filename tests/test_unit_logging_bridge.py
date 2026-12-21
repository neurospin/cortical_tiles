"""Logging bridge of the cortical_tiles stage-2 entry points (TASK-CTLOG-BDRABCZUK-156C89DCB86F).

champollion_pipeline stage 2 runs the cortical_tiles entry points as subprocesses and captures
their stdout and stderr into the stage-2 run log. With champollion_utils importable, main()
of each entry point writes champollion_utils lines (``HH:MM:SS LEVEL module::qualname | msg``,
below WARNING on stdout, WARNING and above on stderr) and keeps the root logger level that
``set_root_logger_level`` set from ``-v``. Without it, today's stdlib lines
(``LEVEL:name: message`` on stderr) stay, and the ``output`` and ``trace`` logger methods of
the level-mapping rule still work, as INFO lines.

Each test rebuilds the logging state of a fresh process: the root handlers are emptied and
cortical_tiles.config.logs is reloaded, with champollion_utils importable or blocked through
``sys.modules`` (and its Logger helpers and level names removed). ``parse_args`` is replaced
by a stub that sets the root level as ``setup_log`` does (``set_root_logger_level(verbose + 1)``)
and the entry point's work function by a stub that logs fixed messages, so no data is read.
Everything is restored when the test ends.

The tests of the real ``setup_log`` path (USER DECISION 2026-12-21 11:25) run main() of
remove_ventricle with its real ``parse_args``, which calls ``setup_log`` (file handler, then the
"Log written to:" and "Bash command:" critical blocks), then a second ``setup_log`` call as each
step of ``run_with_params`` makes, and stub only the work function.

REQ-CTLOG-BDRABCZUK-DC33BB04E3B9 87C9BF7DBBBD 344CAD3CD16F FE99698FA144 FB1FB0281DD1
E41A038FB6EF EC3E7ED654EE 462BF8CE0254 4387342593BF 9FB3612D96CF 40C799CCB0A7.
"""

import ast
import contextlib
import importlib
import logging
import re
import sys
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import pytest

import cortical_tiles.config.logs as ct_logs
from cortical_tiles.brainvisa.utils.logs import setup_log

PACKAGE = Path(__file__).resolve().parent.parent / "cortical_tiles"

# (module under cortical_tiles.brainvisa, work function called by its main())
ENTRY_POINTS = [
    ("add_left_and_right_volumes", "add_left_and_right_volumes"),
    ("generate_ICBM2009c_transforms", "generate_ICBM2009c_transforms"),
    ("generate_foldlabels", "generate_foldlabels"),
    ("generate_skeletons", "generate_skeletons"),
    ("generate_sulcal_regions", "generate_sulcal_regions"),
    ("mask_resampled_foldlabels", "mask_foldlabel_files"),
    ("remove_ventricle", "remove_ventricle"),
]
ENTRY_IDS = [name for name, _ in ENTRY_POINTS]

HELPERS = ("trace", "output", "fail", "crash")
HELPER_MARKER = "_champollion_logger_helpers"
UTILS_LEVELS = {22: "LOG", 25: "OUTPUT", 45: "FAIL", 55: "CRASH"}

UTILS_LINE = r"^\d{{2}}:\d{{2}}:\d{{2}} {level} +\S+::\S+ \| {message}$"


def _require_utils():
    pytest.importorskip("champollion_utils.logger")


@contextlib.contextmanager
def _without_utils_helpers():
    """Removes the Logger helpers and level names champollion_utils installs, restores them after."""
    saved_attrs = []
    for cls in (logging.Logger, logging.LoggerAdapter):
        for attr in HELPERS + (HELPER_MARKER,):
            if attr in vars(cls):
                saved_attrs.append((cls, attr, vars(cls)[attr]))
                delattr(cls, attr)
    saved_names = {level: logging._levelToName.pop(level) for level in UTILS_LEVELS if level in logging._levelToName}
    for name in UTILS_LEVELS.values():
        logging._nameToLevel.pop(name, None)
    try:
        yield
    finally:
        for cls in (logging.Logger, logging.LoggerAdapter):
            for attr in HELPERS + (HELPER_MARKER,):
                if attr in vars(cls):
                    delattr(cls, attr)
        for cls, attr, value in saved_attrs:
            setattr(cls, attr, value)
        for level in UTILS_LEVELS:
            logging._levelToName.pop(level, None)
        for name in UTILS_LEVELS.values():
            logging._nameToLevel.pop(name, None)
        for level, name in saved_names.items():
            logging.addLevelName(level, name)


@contextlib.contextmanager
def _fresh_logging(utils_importable):
    """Logging state of a fresh process, with champollion_utils importable or not."""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    saved_modules = {name: mod for name, mod in sys.modules.items() if name.split(".")[0] == "champollion_utils"}
    with contextlib.ExitStack() as stack:
        if not utils_importable:
            stack.enter_context(_without_utils_helpers())
            for name in saved_modules:
                sys.modules[name] = None
            sys.modules["champollion_utils"] = None
        try:
            root.handlers.clear()
            importlib.reload(ct_logs)
            yield
        finally:
            for name in [n for n in sys.modules if n.split(".")[0] == "champollion_utils"]:
                del sys.modules[name]
            sys.modules.update(saved_modules)
            root.handlers.clear()
            importlib.reload(ct_logs)
            root.handlers[:] = saved_handlers
            root.setLevel(saved_level)


def _run_main(monkeypatch, entry, work_name, argv, messages):
    """Runs main() of an entry point with stub parse_args and work function.

    messages: list of (logger method name, text) logged by the work stub.
    """
    module = importlib.import_module(f"cortical_tiles.brainvisa.{entry}")

    def parse_args(args):
        ct_logs.set_root_logger_level(args.count("-v") + 1)
        return defaultdict(lambda: None)

    def work(*_args, **_kwargs):
        for method, text in messages:
            getattr(module.log, method)(text)

    monkeypatch.setattr(module, "parse_args", parse_args)
    monkeypatch.setattr(module, work_name, work)
    module.main(argv)
    return module.log.name


def _lines(text):
    return text.splitlines()


@pytest.mark.parametrize("entry, work_name", ENTRY_POINTS, ids=ENTRY_IDS)
def test_utils_line_format(monkeypatch, capsys, entry, work_name):
    """REQ-CTLOG-BDRABCZUK-DC33BB04E3B9: champollion_utils line format."""
    _require_utils()
    with _fresh_logging(utils_importable=True):
        _run_main(monkeypatch, entry, work_name, [], [("info", "bridge-info"), ("warning", "bridge-warning")])
        captured = capsys.readouterr()
    text = captured.out + captured.err
    assert re.search(UTILS_LINE.format(level="INFO", message="bridge-info"), text, re.MULTILINE), text
    assert re.search(UTILS_LINE.format(level="WARNING", message="bridge-warning"), text, re.MULTILINE), text


@pytest.mark.parametrize("entry, work_name", ENTRY_POINTS, ids=ENTRY_IDS)
def test_utils_below_warning_on_stdout(monkeypatch, capsys, entry, work_name):
    """REQ-CTLOG-BDRABCZUK-87C9BF7DBBBD: records below WARNING go to stdout."""
    _require_utils()
    with _fresh_logging(utils_importable=True):
        _run_main(
            monkeypatch,
            entry,
            work_name,
            [],
            [("info", "bridge-info"), ("trace", "bridge-trace"), ("output", "bridge-output")],
        )
        captured = capsys.readouterr()
    for message in ("bridge-info", "bridge-trace", "bridge-output"):
        assert message in captured.out, captured
        assert message not in captured.err, captured


@pytest.mark.parametrize("entry, work_name", ENTRY_POINTS, ids=ENTRY_IDS)
def test_utils_warning_on_stderr(monkeypatch, capsys, entry, work_name):
    """REQ-CTLOG-BDRABCZUK-344CAD3CD16F: records at or above WARNING go to stderr."""
    _require_utils()
    with _fresh_logging(utils_importable=True):
        _run_main(monkeypatch, entry, work_name, [], [("warning", "bridge-warning"), ("error", "bridge-error")])
        captured = capsys.readouterr()
    for message in ("bridge-warning", "bridge-error"):
        assert message in captured.err, captured
        assert message not in captured.out, captured


@pytest.mark.parametrize("argv, debug_shown", [([], False), (["-v"], True)], ids=["no-v", "one-v"])
@pytest.mark.parametrize("entry, work_name", ENTRY_POINTS, ids=ENTRY_IDS)
def test_utils_root_level_threshold(monkeypatch, capsys, entry, work_name, argv, debug_shown):
    """REQ-CTLOG-BDRABCZUK-FE99698FA144: the level set_root_logger_level set filters the records."""
    _require_utils()
    with _fresh_logging(utils_importable=True):
        _run_main(monkeypatch, entry, work_name, argv, [("debug", "bridge-debug"), ("info", "bridge-info")])
        captured = capsys.readouterr()
    assert "bridge-info" in captured.out, captured
    if debug_shown:
        assert "bridge-debug" in captured.out, captured
    else:
        assert "bridge-debug" not in captured.out + captured.err, captured


@pytest.mark.parametrize("entry, work_name", ENTRY_POINTS, ids=ENTRY_IDS)
def test_fallback_stdlib_format_on_stderr(monkeypatch, capsys, entry, work_name):
    """REQ-CTLOG-BDRABCZUK-FB1FB0281DD1: without champollion_utils, today's stdlib lines below CRITICAL on stderr."""
    with _fresh_logging(utils_importable=False):
        name = _run_main(monkeypatch, entry, work_name, [], [("info", "bridge-info"), ("warning", "bridge-warning")])
        captured = capsys.readouterr()
    assert f"INFO:{name}: bridge-info" in _lines(captured.err), captured
    assert f"WARNING:{name}: bridge-warning" in _lines(captured.err), captured
    assert "bridge-" not in captured.out, captured


@pytest.mark.parametrize("entry, work_name", ENTRY_POINTS, ids=ENTRY_IDS)
def test_fallback_output_method_reads_info(monkeypatch, capsys, entry, work_name):
    """REQ-CTLOG-BDRABCZUK-E41A038FB6EF: without champollion_utils, output() logs an INFO line."""
    with _fresh_logging(utils_importable=False):
        name = _run_main(monkeypatch, entry, work_name, [], [("output", "bridge-output")])
        captured = capsys.readouterr()
    assert f"INFO:{name}: bridge-output" in _lines(captured.err), captured


@pytest.mark.parametrize("entry, work_name", ENTRY_POINTS, ids=ENTRY_IDS)
def test_fallback_trace_method_reads_info(monkeypatch, capsys, entry, work_name):
    """REQ-CTLOG-BDRABCZUK-EC3E7ED654EE: without champollion_utils, trace() logs an INFO line."""
    with _fresh_logging(utils_importable=False):
        name = _run_main(monkeypatch, entry, work_name, [], [("trace", "bridge-trace")])
        captured = capsys.readouterr()
    assert f"INFO:{name}: bridge-trace" in _lines(captured.err), captured


_UTILS_IMPORT_LINE = re.compile(r"^\s*(?:import|from)\s+champollion_utils\b", re.MULTILINE)


def _imports_utils(path):
    """True when the module at path imports champollion_utils.

    A module that ast.parse refuses (visualize_volume_as_bucket.py has a pre-existing
    IndentationError, as tests/test_listing_order_rule.py notes) is not skipped silently:
    its import lines are matched on the text instead.
    """
    source = path.read_text()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return bool(_UTILS_IMPORT_LINE.search(source))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "champollion_utils" for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "champollion_utils":
            return True
    return False


def test_single_champollion_utils_import_site():
    """REQ-CTLOG-BDRABCZUK-462BF8CE0254: config/logs.py is the only module importing champollion_utils."""
    sites = sorted(str(path.relative_to(PACKAGE)) for path in PACKAGE.rglob("*.py") if _imports_utils(path))
    assert sites == ["config/logs.py"]


def test_docstring_names_minimum_utils_version():
    """REQ-CTLOG-BDRABCZUK-4387342593BF: the module docstring names champollion_utils 0.4.3 as the minimum."""
    docstring = ast.get_docstring(ast.parse((PACKAGE / "config" / "logs.py").read_text())) or ""
    assert re.search(r"champollion_utils\b[^\n]*0\.4\.3", docstring), docstring


def _run_real_setup_log_path(monkeypatch, tmp_path, messages):
    """Runs main() of remove_ventricle with its real parse_args, then a second setup_log step.

    messages: list of (logger method name, text) logged by the work stub, then logged again,
    with the suffix "-second", after the second step. Returns the logger name and the first
    and second step log directories.
    """
    module = importlib.import_module("cortical_tiles.brainvisa.remove_ventricle")

    def work(*_args, **_kwargs):
        for method, text in messages:
            getattr(module.log, method)(text)

    monkeypatch.setattr(module, "remove_ventricle", work)
    first_dir = tmp_path / "first_step"
    second_dir = tmp_path / "second_step"
    root = logging.getLogger()
    try:
        module.main(["-s", str(tmp_path / "src"), "-o", str(first_dir), "-m", str(tmp_path / "morpho"), "-i", "L"])
        setup_log(
            Namespace(verbose=0, output_dir=str(second_dir)),
            log_dir=str(second_dir),
            prog_name="second_step",
            suffix="second",
        )
        for method, text in messages:
            getattr(module.log, method)(f"{text}-second")
    finally:
        for hdlr in [h for h in root.handlers if isinstance(h, logging.FileHandler)]:
            root.removeHandler(hdlr)
            hdlr.close()
    return module.log.name, first_dir, second_dir


def test_utils_format_kept_after_second_step(monkeypatch, capsys, tmp_path):
    """REQ-CTLOG-BDRABCZUK-DC33BB04E3B9: the utils line format survives the real setup_log calls."""
    _require_utils()
    with _fresh_logging(utils_importable=True):
        _run_real_setup_log_path(monkeypatch, tmp_path, [("info", "bridge-info"), ("warning", "bridge-warning")])
        captured = capsys.readouterr()
    for message in ("bridge-info", "bridge-info-second"):
        assert re.search(UTILS_LINE.format(level="INFO", message=message), captured.out, re.MULTILINE), captured
    for message in ("bridge-warning", "bridge-warning-second"):
        assert re.search(UTILS_LINE.format(level="WARNING", message=message), captured.err, re.MULTILINE), captured


def test_file_log_keeps_stdlib_format(monkeypatch, capsys, tmp_path):
    """REQ-CTLOG-BDRABCZUK-9FB3612D96CF: with champollion_utils, the log files keep LEVEL:name: message."""
    _require_utils()
    with _fresh_logging(utils_importable=True):
        name, first_dir, second_dir = _run_real_setup_log_path(
            monkeypatch, tmp_path, [("info", "bridge-info"), ("warning", "bridge-warning")]
        )
        capsys.readouterr()
    first_lines = _lines((first_dir / "log_left.log").read_text())
    second_lines = _lines((second_dir / "log_second.log").read_text())
    assert f"INFO:{name}: bridge-info" in first_lines, first_lines
    assert f"WARNING:{name}: bridge-warning" in first_lines, first_lines
    assert f"INFO:{name}: bridge-info-second" in second_lines, second_lines
    assert f"WARNING:{name}: bridge-warning-second" in second_lines, second_lines


@pytest.mark.parametrize("block", ["Log written to:", "Bash command:"])
def test_critical_blocks_utils_format_on_stderr(monkeypatch, capsys, tmp_path, block):
    """REQ-CTLOG-BDRABCZUK-40C799CCB0A7: simple_critical_log blocks are CRITICAL utils records on stderr."""
    _require_utils()
    with _fresh_logging(utils_importable=True):
        _run_real_setup_log_path(monkeypatch, tmp_path, [])
        captured = capsys.readouterr()
    header = r"^\d{2}:\d{2}:\d{2} CRITICAL +\S+::\S+ \| \n?" + re.escape(block) + "$"
    headed = re.findall(header, captured.err, re.MULTILINE)
    assert block not in captured.out, captured
    assert captured.err.count(block) == 2, captured
    assert len(headed) == 2, captured
