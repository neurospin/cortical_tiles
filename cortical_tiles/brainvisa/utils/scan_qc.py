"""Scan rule of the quality check file.

The QC file holds rows whose participant_id is a subject folder name
(``sub-1``) or a scan key (``sub-1_ses-1``). ``fetch_qc_rows`` reads it into
the ids it keeps and the ids it removes; ``is_scan_kept`` tells if one scan key
is kept: its own row decides both ways, else the row of its ``subject_form``,
else it is removed; ``compute_kept_folders`` keeps the subject folders that
hold a scan the rule may keep.

A scan the rule removes is not a failure: callers write no skip-list entry
for it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from cortical_tiles.brainvisa.utils.skip_list import subject_form
from cortical_tiles.config.logs import set_file_logger

log = set_file_logger(__file__)


@dataclass(frozen=True)
class QcRows:
    """The participant_ids a QC file keeps (passing) and removes (failing)."""

    passing: frozenset[str]
    failing: frozenset[str]


def fetch_qc_rows(qc_path: str) -> QcRows | None:  # noqa: V103 - used by the QC steps
    """Reads the QC file at qc_path into QcRows; an empty qc_path gives None (no QC).

    A scan key fails when any of its rows has qc 0; a subject folder id passes
    when any of its rows has qc != 0. Read errors propagate.
    Complexity: O(number of rows).
    """
    if qc_path == "":
        return None
    log.info(f"Treat scan quality checks from {qc_path}")
    sep = "\t" if ".tsv" in qc_path else ","
    # Ids are read as text: 012 must keep its zeros to match its folder
    qc_file = pd.read_csv(qc_path, sep=sep, dtype={"participant_id": str})
    zero_ids = set(qc_file.participant_id[qc_file.qc == 0])
    nonzero_ids = set(qc_file.participant_id[qc_file.qc != 0])
    passing, failing = set(), set()
    for participant_id in zero_ids | nonzero_ids:
        if subject_form(participant_id) != participant_id:
            kept = participant_id not in zero_ids
        else:
            kept = participant_id in nonzero_ids
        (passing if kept else failing).add(participant_id)
    result = QcRows(passing=frozenset(passing), failing=frozenset(failing))
    assert not (result.passing & result.failing), "ScanQc.fetch_qc_rows post: not (result.passing & result.failing)"
    return result


def is_scan_kept(key: str, rows: QcRows | None) -> bool:  # noqa: V103 - used by the QC steps
    """Tells if the QC rows keep the scan key.

    No rows keeps every key; the own row of key decides both ways; with no
    own row, the row of subject_form(key) decides; no row for either removes it.
    Complexity: O(1) per key.
    """
    if rows is None:
        result = True
    elif key in rows.failing:
        result = False
    elif key in rows.passing:
        result = True
    else:
        form = subject_form(key)
        result = form != key and form in rows.passing
    assert result == True or result == False, "ScanQc.is_scan_kept post: result == True or result == False"
    return result


def compute_kept_folders(folders: list[str], rows: QcRows | None) -> list[str]:  # noqa: V103 - used by the QC steps
    """Returns, sorted, the folders kept by their own row or named by the subject form of a passing scan key.

    No rows keeps every folder.
    Complexity: O(len(folders) + number of ids).
    """
    if rows is None:
        result = sorted(folders)
    else:
        named = {subject_form(i) for i in rows.passing if subject_form(i) != i}
        result = sorted(f for f in folders if f in rows.passing or f in named)
    assert result == sorted(result), "ScanQc.compute_kept_folders post: result == sorted(result)"
    assert len(result) <= len(folders), "ScanQc.compute_kept_folders post: len(result) <= len(folders)"
    return result
