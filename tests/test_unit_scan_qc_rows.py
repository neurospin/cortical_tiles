"""Unit tests for scan rows in the QC file of cortical_tiles (TASK-ARGDISC-BDRABCZUK-D508CE713221).

The QC file (``--qc_path`` of a step, ``--sk_qc_path`` of generate_sulcal_regions, the pipeline's crop_qc.tsv) holds
rows whose participant_id is a subject folder name (sub-1) or a scan key (sub-1_ses-1). User answers of 2026-12-02:
participant_id equals the scan key exactly; a qc 0 row of a scan key removes that scan from every step (skeletons,
foldlabels, transforms, crops), whatever the row of its subject folder says; a scan key with no row follows the row
of its subject folder; a qc 1 row of a scan key keeps that scan when its subject folder has no row. Answers of
2026-12-02 15:50: a qc 1 row of a scan key keeps that scan even when its subject folder has a qc 0 row; a subject
folder whose scan keys each have a qc 0 row is no valid subject of generate_sulcal_regions.

Graph steps run on empty placeholder graphs through the harness of test_unit_skip_key_bids; crop passes use the
synthetic volumes of test_unit_generate_crops.
"""

from pathlib import Path

import pytest

from tests.graph_trees import import_generate_sulcal_regions, touch
from tests.test_unit_generate_crops import SEEDS, _stacked_subjects, _subject_set_layout
from tests.test_unit_qc_exclusion_crops import (
    EARLIER_PASSES,
    INPUT_TYPES,
    SKELETON_FOLDLABEL,
    _crop_with_qc,
    _cropped,
    _kinds_of,
)
from tests.test_unit_skip_key_bids import GRAPH_STEPS, KEYS, SUBJECT, GraphStep

FAILED_KEY, *SIBLING_KEYS = KEYS
# A key that only starts like the second scan key: its row is not the row of that scan key
SHORTER_KEY = "sub-1_ses-2"
CROP_SUBJECT = "sub-7"
CROP_FAILED, CROP_SIBLING = f"{CROP_SUBJECT}_ses-1", f"{CROP_SUBJECT}_ses-2"
CROP_LONGER = f"{CROP_SUBJECT}_ses-1_acq-a"


def _qc_file(tmp_path, rows):
    """Writes <tmp>/scan_qc.tsv from {participant_id: qc}; returns its path."""
    path = Path(tmp_path) / "scan_qc.tsv"
    path.write_text("\n".join(["participant_id\tqc", *(f"{key}\t{qc}" for key, qc in rows.items())]) + "\n")
    return str(path)


class QcGraphStep(GraphStep):
    """The graph step harness of test_unit_skip_key_bids, run with a QC file."""

    def __init__(self, name, tmp_path, monkeypatch):
        super().__init__(name, tmp_path, monkeypatch)
        self.tmp_path = tmp_path

    def with_rows(self, rows):
        self.qc_path = _qc_file(self.tmp_path, rows)
        return self

    def run(self):
        """Runs the step in BIDS mode with the QC file; returns the keys of its output files."""
        super().run()
        return self.written_keys()


@pytest.fixture(params=GRAPH_STEPS)
def qc_step(request, tmp_path, monkeypatch):
    return QcGraphStep(request.param, tmp_path, monkeypatch)


def test_graph_step_writes_no_output_for_scan_key_with_qc_0_row(qc_step):
    """REQ-ARGDISC-BDRABCZUK-5ECE53CAAF33: the qc 0 row of sub-1_ses-1 wins over the qc 1 row of its folder sub-1."""
    written = qc_step.with_rows({SUBJECT: 1, FAILED_KEY: 0}).run()

    assert FAILED_KEY not in written


def test_graph_step_writes_siblings_of_scan_key_with_qc_0_row(qc_step):
    """REQ-ARGDISC-BDRABCZUK-E7532BAEA522: keys of sub-1 with no row of their own follow the qc 1 row of sub-1."""
    written = qc_step.with_rows({SUBJECT: 1, FAILED_KEY: 0}).run()

    assert set(SIBLING_KEYS) <= written


def test_graph_step_ignores_qc_0_row_of_a_shorter_key(qc_step):
    """REQ-ARGDISC-BDRABCZUK-E7532BAEA522: sub-1_ses-2 is not the key sub-1_ses-2_acq-a: no scan removed."""
    written = qc_step.with_rows({SUBJECT: 1, SHORTER_KEY: 0}).run()

    assert written == set(KEYS)


def test_graph_step_writes_output_for_scan_key_with_qc_1_row_only(qc_step):
    """REQ-ARGDISC-BDRABCZUK-9B5CBC958F4B: scan rows only, none for sub-1: the qc 1 row keeps its scan key."""
    written = qc_step.with_rows({FAILED_KEY: 1}).run()

    assert FAILED_KEY in written


def test_graph_step_writes_no_output_for_scan_key_without_rows(qc_step):
    """REQ-ARGDISC-BDRABCZUK-1A9CA42D6C88: other keys of sub-1 and sub-1 itself have no row: no output."""
    written = qc_step.with_rows({FAILED_KEY: 1}).run()

    assert not set(SIBLING_KEYS) & written


def _crop_passes(tmp_path, monkeypatch, keys, input_type, rows):
    """Writes the volumes of keys, then runs the crop passes up to input_type with the QC file of rows.

    Each crop key gets a seed of its own in the synthetic volumes.
    """
    for seed, key in enumerate((CROP_FAILED, CROP_SIBLING, CROP_LONGER)):
        monkeypatch.setitem(SEEDS, key, seed)
    out = _subject_set_layout(tmp_path, **{kind: keys for kind in _kinds_of(input_type)})
    qc_path = _qc_file(tmp_path, rows)
    for earlier in EARLIER_PASSES.get(input_type, ()):
        _crop_with_qc(tmp_path, out, earlier, qc_path=qc_path)
    _crop_with_qc(tmp_path, out, input_type, qc_path=qc_path)


@pytest.mark.parametrize("input_type", SKELETON_FOLDLABEL)
def test_crops_write_no_cropped_file_for_scan_key_with_qc_0_row(tmp_path, monkeypatch, input_type):
    """REQ-ARGDISC-BDRABCZUK-2F146D9259F1: the qc 0 row of sub-7_ses-1 wins over the qc 1 row of its folder sub-7."""
    _crop_passes(tmp_path, monkeypatch, (CROP_FAILED, CROP_SIBLING), input_type, {CROP_SUBJECT: 1, CROP_FAILED: 0})

    assert not _cropped(tmp_path, input_type, CROP_FAILED).exists()


@pytest.mark.parametrize("input_type", INPUT_TYPES)
def test_crops_leave_scan_key_with_qc_0_row_out_of_the_stack(tmp_path, monkeypatch, input_type):
    """REQ-ARGDISC-BDRABCZUK-A9696CE026A0: the stacked subject CSV lists the sibling scan key only."""
    _crop_passes(tmp_path, monkeypatch, (CROP_FAILED, CROP_SIBLING), input_type, {CROP_SUBJECT: 1, CROP_FAILED: 0})

    assert _stacked_subjects(tmp_path, input_type) == [CROP_SIBLING]


@pytest.mark.parametrize("input_type", SKELETON_FOLDLABEL)
def test_crops_write_siblings_of_scan_key_with_qc_0_row(tmp_path, monkeypatch, input_type):
    """REQ-ARGDISC-BDRABCZUK-98D4BBF93368: sub-7_ses-2 has no row of its own and follows the qc 1 row of sub-7."""
    _crop_passes(tmp_path, monkeypatch, (CROP_FAILED, CROP_SIBLING), input_type, {CROP_SUBJECT: 1, CROP_FAILED: 0})

    assert _cropped(tmp_path, input_type, CROP_SIBLING).exists()


@pytest.mark.parametrize("input_type", SKELETON_FOLDLABEL)
def test_crops_ignore_qc_0_row_of_a_shorter_key(tmp_path, monkeypatch, input_type):
    """REQ-ARGDISC-BDRABCZUK-98D4BBF93368: sub-7_ses-1 is not the key sub-7_ses-1_acq-a: no scan removed."""
    _crop_passes(tmp_path, monkeypatch, (CROP_LONGER, CROP_SIBLING), input_type, {CROP_SUBJECT: 1, CROP_FAILED: 0})

    assert _cropped(tmp_path, input_type, CROP_LONGER).exists()


@pytest.mark.parametrize("input_type", SKELETON_FOLDLABEL)
def test_crops_write_scan_key_with_qc_1_row_only(tmp_path, monkeypatch, input_type):
    """REQ-ARGDISC-BDRABCZUK-729A6371C025: scan rows only, none for sub-7: the qc 1 row keeps its scan key."""
    _crop_passes(tmp_path, monkeypatch, (CROP_FAILED,), input_type, {CROP_FAILED: 1})

    assert _cropped(tmp_path, input_type, CROP_FAILED).exists()


def test_valid_subjects_keep_folder_of_scan_key_with_qc_1_row_only(tmp_path, monkeypatch):
    """REQ-ARGDISC-BDRABCZUK-B14988161B3A: scan rows only: the folder of a qc 1 scan key stays valid."""
    gsr = import_generate_sulcal_regions(monkeypatch)
    touch(tmp_path, f"graphs/{CROP_SUBJECT}/ses-1/morphologist/folds/3.1/{CROP_FAILED}_hemi-L.arg")
    config = {
        "graphs_dir": str(tmp_path / "graphs"),
        "output_dir": str(tmp_path / "out"),
        "path_to_graph": None,
        "skel_qc_path": _qc_file(tmp_path, {CROP_FAILED: 1}),
        "bids": True,
    }

    assert gsr.valid_subjects(config, "L") == {CROP_SUBJECT}


def test_graph_step_writes_output_for_scan_key_with_qc_1_row_beside_folder_qc_0_row(qc_step):
    """REQ-ARGDISC-BDRABCZUK-39BB7E1DD7C9: the qc 1 row of sub-1_ses-1 wins over the qc 0 row of its folder sub-1."""
    written = qc_step.with_rows({SUBJECT: 0, FAILED_KEY: 1}).run()

    assert FAILED_KEY in written


@pytest.mark.parametrize("input_type", SKELETON_FOLDLABEL)
def test_crops_write_scan_key_with_qc_1_row_beside_folder_qc_0_row(tmp_path, monkeypatch, input_type):
    """REQ-ARGDISC-BDRABCZUK-FF98B3B630B1: the qc 1 row of sub-7_ses-1 wins over the qc 0 row of its folder sub-7."""
    _crop_passes(tmp_path, monkeypatch, (CROP_FAILED, CROP_SIBLING), input_type, {CROP_SUBJECT: 0, CROP_FAILED: 1})

    assert _cropped(tmp_path, input_type, CROP_FAILED).exists()


def _sulcal_config(tmp_path, keys, rows):
    """Writes one left graph per scan key of sub-7 and the QC file of rows; returns a valid_subjects config."""
    for key in keys:
        session = key.split("_")[1]
        touch(tmp_path, f"graphs/{CROP_SUBJECT}/{session}/morphologist/folds/3.1/{key}_hemi-L.arg")
    return {
        "graphs_dir": str(tmp_path / "graphs"),
        "output_dir": str(tmp_path / "out"),
        "path_to_graph": None,
        "skel_qc_path": _qc_file(tmp_path, rows),
        "bids": True,
    }


def test_valid_subjects_keep_folder_of_scan_key_with_qc_1_row_beside_folder_qc_0_row(tmp_path, monkeypatch):
    """REQ-ARGDISC-BDRABCZUK-B4F919D9782A: sub-7 has a qc 0 row, its scan sub-7_ses-1 a qc 1 row: sub-7 stays valid."""
    gsr = import_generate_sulcal_regions(monkeypatch)
    config = _sulcal_config(tmp_path, (CROP_FAILED,), {CROP_SUBJECT: 0, CROP_FAILED: 1})

    assert gsr.valid_subjects(config, "L") == {CROP_SUBJECT}


def test_valid_subjects_leave_out_folder_whose_scan_keys_each_have_qc_0_row(tmp_path, monkeypatch):
    """REQ-ARGDISC-BDRABCZUK-52CA22B84F8C: sub-7 has a qc 1 row, both of its scans a qc 0 row: sub-7 is not valid."""
    gsr = import_generate_sulcal_regions(monkeypatch)
    rows = {CROP_SUBJECT: 1, CROP_FAILED: 0, CROP_SIBLING: 0}
    config = _sulcal_config(tmp_path, (CROP_FAILED, CROP_SIBLING), rows)

    assert gsr.valid_subjects(config, "L") == set()


def test_run_exit_code_is_1_when_only_folder_has_qc_0_row_for_each_scan_key(tmp_path, monkeypatch):
    """REQ-ARGDISC-BDRABCZUK-F7F50D6438A0: the only folder loses every scan to qc 0 rows: exit 1, not 3.

    The crop stack of the side raises NoValidSubjectError and writes no skip entry, as in the run main() reports.
    """
    gsr = import_generate_sulcal_regions(monkeypatch)
    rows = {CROP_SUBJECT: 1, CROP_FAILED: 0, CROP_SIBLING: 0}
    config = _sulcal_config(tmp_path, (CROP_FAILED, CROP_SIBLING), rows)
    valid = {"L": gsr.valid_subjects(config, "L")}

    assert gsr.run_exit_code({"L": []}, valid, {"L"}) == 1
