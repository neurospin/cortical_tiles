"""Scan rule of the quality check file.

The QC file holds rows whose participant_id is a subject folder name
(``sub-1``) or a scan key (``sub-1_ses-1``). ``fetch_qc_rows`` reads it into
the ids it keeps, the ids it removes and the ids holding both a qc 0 and a
qc != 0 row; ``is_scan_kept`` tells if one scan key is kept: its own row
decides both ways (a classic acquisition key with both rows is removed), else
the row of its subject folder, else it is removed unless held (a scan the
crops folder already holds); ``compute_kept_folders``
keeps the subject folders that hold a scan the rule may keep.

A scan the rule removes is not a failure: callers write no skip-list entry
for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from cortical_tiles.brainvisa.utils.skip_list import find_subject_of, subject_candidates, subject_form
from cortical_tiles.config.logs import set_file_logger

log = set_file_logger(__file__)


@dataclass(frozen=True)
class QcRows:
    """The participant_ids a QC file keeps (passing), removes (failing), and holding a qc 0 and a qc != 0 row (mixed)."""

    passing: frozenset[str]
    failing: frozenset[str]
    mixed: frozenset[str] = field(default_factory=frozenset)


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
    result = QcRows(passing=frozenset(passing), failing=frozenset(failing), mixed=frozenset(zero_ids & nonzero_ids))
    assert not (result.passing & result.failing), "ScanQc.fetch_qc_rows post: not (result.passing & result.failing)"
    assert result.mixed <= (result.passing | result.failing), "ScanQc.fetch_qc_rows post: mixed within the ids"
    return result


def _owner_verdict(key: str, rows: QcRows, subject: str | None, held: bool) -> bool:
    """Returns the verdict of the row that owns a key without a row of its own.

    A classic key goes to its subject folder (a subject-alone key: no owner);
    any other key to its one proper candidate with a row (find_subject_of).
    With no owner, held decides.
    """
    if subject is not None and subject_form(key) == key:
        owner = subject if subject != key else None
    else:
        owner = find_subject_of(key, rows.passing | rows.failing)
    if owner is None:
        return held
    return owner in rows.passing


def is_scan_kept(key: str, rows: QcRows | None, subject: str | None = None, held: bool = False) -> bool:  # noqa: V103 - used by the QC steps
    """Tells if the QC rows keep the scan key; ``subject`` is the subject folder of the scan, when known.

    No rows keeps every key; the own row of key decides both ways, and a classic
    acquisition key with a qc 0 and a qc != 0 row is removed; with no own row,
    the row of the subject folder (else of the one name owning key) decides; no
    row for either removes it, unless held.
    Raises SubjectPrefixCollisionError when, without ``subject``, two names with a row may own key.
    Complexity: O(len(key)) per key.
    """
    classic = subject is not None and subject_form(key) == key
    if rows is None:
        result = True
    elif key in rows.failing or (classic and key != subject and key in rows.mixed):
        result = False
    elif key in rows.passing:
        result = True
    else:
        result = _owner_verdict(key, rows, subject, held)
    assert result == True or result == False, "ScanQc.is_scan_kept post: result == True or result == False"
    return result


def compute_kept_folders(folders: list[str], rows: QcRows | None) -> list[str]:  # noqa: V103 - used by the QC steps
    """Returns, sorted, the folders that may own a passing id (subject_candidates of that id).

    No rows keeps every folder; with rows, one INFO record counts and names
    the folders left out.
    Complexity: O(len(folders) + total length of ids).
    """
    if rows is None:
        result = sorted(folders)
    else:
        named = {candidate for i in rows.passing for candidate in subject_candidates(i)}
        result = sorted(f for f in folders if f in named)
        removed = set(folders) - set(result)
        log.info(f"{len(removed)} subjects have been removed because of the qc. They are the following: {removed}")
    assert result == sorted(result), "ScanQc.compute_kept_folders post: result == sorted(result)"
    assert len(result) <= len(folders), "ScanQc.compute_kept_folders post: len(result) <= len(folders)"
    return result
