# -*- coding: utf-8 -*-

"""It provides log configuration and utilities

Logging bridge: champollion_utils >= 0.4.3 (optional, documented minimum only).
When champollion_utils is importable, setup_entry_point_logging() routes the console
logs of a stage-2 entry point through champollion_utils.logger.setup_logging
(records below WARNING on stdout, WARNING and above on stderr, champollion_utils
line format); the log files keep LOG_FORMAT. Otherwise the stdlib stderr handler
set at import stays, and the trace and output logger methods log at INFO.

Level-mapping rule of the stage-2 entry points: log.info stays INFO, progress
lines use log.trace, summaries and results use log.output.

This module is the only cortical_tiles module that imports champollion_utils.
"""

import functools
import logging
import sys
from os import makedirs
from os.path import basename

try:
    from champollion_utils import logger as _UTILS_LOGGER
except ImportError:
    _UTILS_LOGGER = None

# Default logging level of cortical_tiles
LOGGING_LEVEL = logging.INFO
LOG_FORMAT = "%(levelname)s:%(name)s: %(message)s"

# Attribute champollion_utils.logger.setup_logging sets on the handlers it adds
UTILS_HANDLER_MARKER = "_champollion_logger_handler"

# Sets up the default logger
_DEFAULT_STDERR_HANDLER = logging.StreamHandler(sys.stderr)
logging.basicConfig(
    level=LOGGING_LEVEL,
    handlers=[
        _DEFAULT_STDERR_HANDLER
    ])
formatter = logging.Formatter(LOG_FORMAT)
log_cortical_tiles = logging.getLogger('')
for hdlr in log_cortical_tiles.handlers[:]:
    hdlr.setFormatter(formatter)

# Without champollion_utils, the trace and output helpers log at INFO
if _UTILS_LOGGER is None:
    for _cls in (logging.Logger, logging.LoggerAdapter):
        for _method in ("trace", "output"):
            if not hasattr(_cls, _method):
                setattr(_cls, _method, functools.partialmethod(_cls.log, logging.INFO))


def _is_utils_handler(handler):
    """Returns True when champollion_utils.logger.setup_logging added the handler."""
    return bool(getattr(handler, UTILS_HANDLER_MARKER, False))


def setup_entry_point_logging():  # noqa: V103 - used by the stage-2 entry point main() functions
    """Routes the console logs of a stage-2 entry point through champollion_utils.

    Without champollion_utils, nothing changes. With it, the import-time stderr
    handler is replaced by the champollion_utils stdout and stderr handlers; the
    root logger level and the file handlers are kept.

    Returns: True when champollion_utils handles the console logs, else False
    """
    if _UTILS_LOGGER is None:
        return False
    root = logging.getLogger()
    root.removeHandler(_DEFAULT_STDERR_HANDLER)
    _UTILS_LOGGER.setup_logging(level=root.level)
    return True


def set_root_logger_level(verbose_level):
    """Sets root logger level

    if verbose_level is:
        - 0: logging.WARNING is selected
        - 1: logging.INFO is selected
        - >1: logging.DEBUG is selected

    Args:
        verbose_level: int giving verbose level"""
    levels = [logging.WARNING, logging.INFO, logging.DEBUG]
    level = levels[min(verbose_level, len(levels) - 1)] # cap to last level
    root = logging.getLogger()
    root.setLevel(level)


def set_file_logger(path_file):
    """Returns specific file logger

    Args:
        path_file: string giving file name with path (__file__)

    Returns: file-specific logger
    """
    global log_cortical_tiles
    return log_cortical_tiles.getChild(basename(path_file))


def set_file_log_handler(file_dir, suffix):
    """Sets file handler for all logs.

    The champollion_utils console handlers keep their own formatter.

    Args:
        file_dir: string with folder for file log
        suffix: string -> name of log file = log_{suffix}.log
    """
    global log_cortical_tiles
    global formatter

    # Creates filename
    if suffix:
        suffix = suffix.rstrip('.')
        file_name = f"{file_dir}/log_{suffix}.log"
    else:
        file_name = f"{file_dir}/log.log"

    # Creates handler
    makedirs(file_dir, exist_ok=True)
    filehandler = logging.FileHandler(file_name, mode='w')

    # Substitutes file handler in main logger
    for hdlr in log_cortical_tiles.handlers[:]:
        if isinstance(hdlr, logging.FileHandler):
            log_cortical_tiles.removeHandler(hdlr)
    log_cortical_tiles.addHandler(filehandler)
    for hdlr in log_cortical_tiles.handlers[:]:
        if not _is_utils_handler(hdlr):
            hdlr.setFormatter(formatter)

    # Logs name of log file
    simple_critical_log(log=log_cortical_tiles,
                        log_message=f"\nLog written to:\n{file_name}\n")


def simple_critical_log(log, log_message):
    """Prints simple log with only message printed out

    The champollion_utils console handlers keep their own formatter, so the
    message is a critical record in the champollion_utils line format there.

    Args:
        log: logger
        log_message: string being log message to be printed
    """
    global log_cortical_tiles

    handlers = [hdlr for hdlr in log_cortical_tiles.handlers[:]
                if not _is_utils_handler(hdlr)]
    old_format = []
    for hdlr in handlers:
        old_format.append(hdlr.formatter)
        new_formatter = logging.Formatter('%(message)s')
        hdlr.setFormatter(new_formatter)
    log.critical(log_message)
    for hdlr, form in zip(handlers, old_format):
        hdlr.setFormatter(form)
