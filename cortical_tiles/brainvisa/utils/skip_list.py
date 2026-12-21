"""Durable per-side skip list of subjects that failed a cortical_tiles step.

``record_skip`` logs a per-subject failure at ERROR (exception type and full
traceback, ``__cause__`` chain included) and appends it to the skip list of
its side; ``load_skipped`` and ``load_skip_entries`` read that list back and
``clear_skip_list`` empties the list of one side.

An entry holds a key: ``session_key`` gives the key of one graph file (in BIDS
mode the subject and its session parts; outside BIDS mode the subject, then
the last ses- folder above the last t1mri folder and the acquisition folder
right below it, each when there is one, joined by ``_``), ``subject_form`` the
key without its BIDS session parts, ``subject_candidates`` the names that may
own a key, and ``covered_by`` is the one rule matching a key against a set of
entries or of names.
``check_subject_prefixes`` refuses subject folders that share an underscore
prefix (``subj01`` and ``subj01_x``), which a classic key cannot tell apart.

Storage: one JSON Lines file per side, ``<skip_dir>/skip_list_<side>.jsonl``,
one ASCII-escaped JSON object per line. Writers append one line under an
exclusive ``fcntl.flock``; readers read under a shared lock, so concurrent
workers on one node never tear or lose an entry.
"""

import fcntl
import json
import os
import re
from collections.abc import Container, Iterable
from dataclasses import dataclass

from cortical_tiles.config.logs import set_file_logger

log = set_file_logger(__file__)

# Named set "cortical_tiles step set": the steps whose per-subject failures are skip-listed.
SKIP_STEPS = (
    "generate_skeletons",
    "generate_foldlabels",
    "generate_ICBM2009c_transforms",
    "resample_files",
    "mask_resampled_foldlabels",
    "generate_crops",
)
SKIP_SIDES = ("L", "R")
SKIP_LIST_FILENAME = "skip_list_{side}.jsonl"
# Named set "session parts": the suffix of a BIDS key, in key order
SESSION_PARTS = ("ses", "acq", "run", "ana")
# Named set "no-acquisition folders": right below the last t1mri folder, they add nothing to a classic key
NO_ACQUISITION_FOLDERS = frozenset({"default_acquisition", "default_analysis", "folds", "registration", "segmentation"})
CLASSIC_ACQUISITION_PARENT = "t1mri"
# Named set "ses- folders": above the last t1mri folder, a folder whose name starts with this prefix (case-sensitive)
CLASSIC_SESSION_PREFIX = "ses-"
KEY_SEPARATOR = "_"

# ana matches only as an entity: at the start of the path, or right after / or _.
# ses, acq and run keep their unanchored pattern, so a key without ana is unchanged.
_ENTITY_BOUNDARY = {"ana": r"(?<![^/_])"}
_ENTITY_PATTERNS = tuple(re.compile(_ENTITY_BOUNDARY.get(part, "") + rf"{part}-[^_/]+") for part in SESSION_PARTS)
_TRAILING_SESSION_PARTS = re.compile(rf"(_({'|'.join(SESSION_PARTS)})-[^_/]+)+$")
_ENTRY_KEYS = frozenset(("subject", "step", "exc_type", "message"))


class SubjectPrefixCollisionError(ValueError):
    """Subject folders share an underscore prefix (``A`` and ``A_x``): a classic key cannot tell them apart.

    names: the clashing subject folder names, sorted and distinct.
    """

    def __init__(self, names: Iterable[str]):
        self.names = tuple(sorted(set(names)))
        super().__init__(
            "subject folders sharing an underscore prefix: "
            + ", ".join(self.names)
            + "; outside BIDS mode a key <subject>_<acquisition> cannot tell them apart: rename one"
        )


@dataclass(frozen=True)
class SkipEntry:
    """One recorded failure of one subject in one step, for one side."""

    subject: str
    step: str
    exc_type: str
    message: str


def _split_at_last_t1mri(graph_file):
    """Returns the folders of ``graph_file`` and the index of its last t1mri folder; None as index when there is none.

    Complexity: O(len(graph_file)).
    """
    folders = graph_file.split(os.sep)[:-1]
    if CLASSIC_ACQUISITION_PARENT not in folders:
        return folders, None
    return folders, len(folders) - 1 - folders[::-1].index(CLASSIC_ACQUISITION_PARENT)


def _find_classic_acquisition(graph_file):
    """Returns the folder right below the last t1mri folder of ``graph_file``; None when there is none.

    Complexity: O(len(graph_file)).
    """
    folders, index = _split_at_last_t1mri(graph_file)
    if index is None:
        return None
    return folders[index + 1] if index + 1 < len(folders) else None


def _find_classic_session(graph_file):
    """Returns the last ses- folder before the last t1mri folder of ``graph_file``; None when there is none.

    A ses- folder is a folder whose name starts with CLASSIC_SESSION_PREFIX; a path without a t1mri folder has none.
    Complexity: O(len(graph_file)).
    """
    folders, index = _split_at_last_t1mri(graph_file)
    if index is None:
        return None
    sessions = [folder for folder in folders[:index] if folder.startswith(CLASSIC_SESSION_PREFIX)]
    return sessions[-1] if sessions else None


def session_key(subject, graph_file, bids):
    """Returns the key of one graph file of ``subject``.

    In BIDS mode, ``subject`` followed by the first match of each of SESSION_PARTS
    in the whole path of ``graph_file``. Outside BIDS mode, ``subject``, then the
    last ses- folder before the last t1mri folder of the path when there is one,
    then the folder right below that t1mri folder unless it is missing or one of
    NO_ACQUISITION_FOLDERS, joined by ``_`` (``subj01_3TV0``, ``S_ses-1_3TV0``,
    ``S_ses-1``); a path without a ses- folder keeps the key it had before ses- folders counted.
    Complexity: O(len(graph_file)).
    """
    if bids:
        matches = (pattern.search(graph_file) for pattern in _ENTITY_PATTERNS)
        result = KEY_SEPARATOR.join([subject, *(match[0] for match in matches if match)])
    else:
        session = _find_classic_session(graph_file)
        acquisition = _find_classic_acquisition(graph_file)
        parts = [subject]
        if session is not None:
            parts.append(session)
        if acquisition is not None and acquisition not in NO_ACQUISITION_FOLDERS:
            parts.append(acquisition)
        result = KEY_SEPARATOR.join(parts)
    assert len(result) >= len(subject), "ScanKey.session_key post: len(result) >= len(subject)"
    return result


def subject_form(key):
    """Returns a subject key without its trailing session parts."""
    result = _TRAILING_SESSION_PARTS.sub("", key)
    assert len(result) <= len(key), "ScanKey.subject_form post: len(result) <= len(key)"
    return result


def _underscore_prefixes(name):
    """Returns every non-empty proper prefix of ``name`` followed by ``_`` in ``name``, longest first.

    Complexity: O(len(name)).
    """
    return tuple(name[:index] for index in range(len(name) - 1, 0, -1) if name[index] == KEY_SEPARATOR)


def subject_candidates(key: str) -> tuple[str, ...]:
    """Returns the names that may own ``key``: ``key`` first.

    Then the subject form of a key with BIDS parts alone, else every underscore
    prefix of ``key``. The order carries no choice between several candidates.
    Complexity: O(len(key)).
    """
    form = subject_form(key)
    result = (key, form) if form != key else (key, *_underscore_prefixes(key))
    assert len(result) >= 1, "ScanKey.subject_candidates post: len(result) >= 1"
    assert result[0] == key, "ScanKey.subject_candidates post: result[0] == key"
    return result


def find_subject_of(key: str, names: Container[str]) -> str | None:  # noqa: V103 - used by ScanQc
    """Returns ``key`` when in ``names``, else the one proper candidate of ``key`` in ``names``, else None.

    Raises:
        SubjectPrefixCollisionError: two or more proper candidates of ``key`` are in ``names``
    Complexity: O(len(key)) membership tests.
    """
    if key in names:
        result = key
    else:
        found = [candidate for candidate in subject_candidates(key)[1:] if candidate in names]
        if len(found) >= 2:
            raise SubjectPrefixCollisionError(found)
        result = found[0] if found else None
    assert result is None or len(result) <= len(key), (
        "ScanKey.find_subject_of post: result is None or len(result) <= len(key)"
    )
    return result


def covered_by(key: str, names: Container[str]) -> bool:
    """Tells if ``names`` holds ``key`` or a name that may own it (subject_candidates).

    Complexity: O(len(key)) membership tests.
    """
    result = any(candidate in names for candidate in subject_candidates(key))
    assert result == True or result == False, "ScanKey.covered_by post: result == True or result == False"
    return result


def check_subject_prefixes(names: Iterable[str]) -> None:  # noqa: V103 - used by the command lines listing subjects
    """Raises SubjectPrefixCollisionError naming every name that starts with another name followed by ``_``.

    Complexity: O(total length of names).
    """
    seen = set(names)
    clashing = set()
    for name in seen:
        owners = [prefix for prefix in _underscore_prefixes(name) if prefix in seen]
        if owners:
            clashing.update(owners)
            clashing.add(name)
    if clashing:
        raise SubjectPrefixCollisionError(clashing)


def _check_side(side):
    """Raises ValueError when ``side`` is not one of SKIP_SIDES."""
    if not isinstance(side, str) or side not in SKIP_SIDES:
        raise ValueError(f"side must be one of {SKIP_SIDES}, got {side!r}")


def _check_record_args(step, subject, exc):
    """Checks the step, subject and exc arguments of record_skip before any filesystem access."""
    if not isinstance(step, str) or step not in SKIP_STEPS:
        raise ValueError(f"step must be one of {SKIP_STEPS}, got {step!r}")
    if not isinstance(subject, str):
        raise TypeError(f"subject must be a str, got {type(subject).__name__}")
    if subject == "":
        raise ValueError("subject must be a non-empty str")
    if not isinstance(exc, BaseException):
        raise TypeError(f"exc must be a BaseException instance, got {type(exc).__name__}")


def _skip_list_path(skip_dir, side):
    """Returns the path of the skip-list file of ``side`` under ``skip_dir``."""
    return os.path.join(os.fspath(skip_dir), SKIP_LIST_FILENAME.format(side=side))


def _write_all(fd, data):
    """Writes every byte of ``data`` to ``fd``, looping over partial writes."""
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def _append_line(path, line):
    """Appends ``line`` to ``path`` under an exclusive lock held for this write only."""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            _write_all(fd, line.encode("ascii"))
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def record_skip(skip_dir, side, step, subject, exc):
    """Logs the failure of ``subject`` in ``step`` and appends it to the skip list of ``side``.

    Args:
        skip_dir: str or os.PathLike, directory holding the skip-list files
        side: "L" or "R"
        step: one of SKIP_STEPS
        subject: non-empty subject name
        exc: the exception the step raised for that subject

    Raises:
        ValueError: side or step outside its set, or empty subject
        TypeError: subject not a str, or exc not a BaseException instance
    """
    _check_side(side)
    _check_record_args(step, subject, exc)
    exc_type = type(exc).__name__
    message = str(exc)
    log.error(
        "Skipping subject %s on side %s: step %s failed with %s: %s",
        subject,
        side,
        step,
        exc_type,
        message,
        exc_info=exc,
    )
    entry = {"subject": subject, "step": step, "exc_type": exc_type, "message": message}
    os.makedirs(skip_dir, exist_ok=True)
    _append_line(_skip_list_path(skip_dir, side), json.dumps(entry, ensure_ascii=True) + "\n")


def _parse_line(path, line_number, line):
    """Returns the SkipEntry of one line; ValueError naming ``path`` and ``line_number`` otherwise."""
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: line {line_number}: not valid JSON ({error.msg})") from error
    if not isinstance(obj, dict) or set(obj) != _ENTRY_KEYS:
        raise ValueError(f"{path}: line {line_number}: expected an object with keys {sorted(_ENTRY_KEYS)}")
    if not all(isinstance(value, str) for value in obj.values()):
        raise ValueError(f"{path}: line {line_number}: every field must be a string")
    return SkipEntry(subject=obj["subject"], step=obj["step"], exc_type=obj["exc_type"], message=obj["message"])


def _read_locked(path):
    """Returns the text of ``path`` read under a shared lock; None when the file does not exist.

    Only ``open`` can raise FileNotFoundError here; reading an open file never does.
    """
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
            try:
                return handle.read()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except FileNotFoundError:
        return None


def load_skip_entries(skip_dir, side):
    """Returns the list of SkipEntry recorded in the skip list of ``side``, in file order.

    A missing directory or file gives an empty list and creates nothing.

    Raises:
        ValueError: side outside SKIP_SIDES, or a malformed line (file path and 1-based line number named)
    """
    _check_side(side)
    path = _skip_list_path(skip_dir, side)
    text = _read_locked(path)
    if not text:
        return []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [_parse_line(path, number, line) for number, line in enumerate(lines, start=1)]


def load_skipped(skip_dir, side):
    """Returns the set of subjects recorded in the skip list of ``side``."""
    _check_side(side)
    return {entry.subject for entry in load_skip_entries(skip_dir, side)}


def clear_skip_list(skip_dir, side):
    """Empties the skip list of ``side``, leaving the other side's list untouched.

    A missing directory or file is left as it is: nothing is created.

    Raises:
        ValueError: side outside SKIP_SIDES (checked before any filesystem access)
    """
    _check_side(side)
    try:
        fd = os.open(_skip_list_path(skip_dir, side), os.O_WRONLY)
    except FileNotFoundError:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            os.ftruncate(fd, 0)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
