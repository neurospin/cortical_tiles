"""Unit tests for the classic acquisition key of cortical_tiles (TASK-ARGDISC-BDRABCZUK-603F3B14D076).

User decision of 2026-11-30 14:08: outside BIDS mode, the graph of a classic subject folder
<subject>/t1mri/<acquisition>/... is keyed by the subject plus its t1mri acquisition folder, so several acquisitions
of one subject (3TV0, 3TV5) each get their own outputs instead of the first one alone. The key is the subject, '_' and
the acquisition folder name verbatim (subj01_3TV0); a default_acquisition folder, or no folder below t1mri, keeps
the subject alone. User rules of 2026-12-02: participant_id equals the cortical_tiles scan key exactly, and a scan's
own QC row decides, both ways.

User answers of 2026-12-02 19:26: a graph directly in a Morphologist folder below t1mri (default_analysis, folds,
registration, segmentation) has no acquisition folder and keys to the subject alone; an acquisition key with both a
qc 0 and a qc 1 row fails, as a BIDS scan key does; subject folders A and A_x stop the command line with exit status 2
naming both folders (no silent longest match).

Synthetic tmp_path trees only: subject subj01, acquisition folders 3TV0 and 3TV5. Graph steps run on empty
placeholder graphs through the harness of test_unit_skip_key_bids, in non-BIDS mode; remove_ventricle reads an
in-memory ventricle graph in place of each .arg file.
"""

import json
import logging
import re
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cortical_tiles.brainvisa import generate_foldlabels as gf
from cortical_tiles.brainvisa import generate_ICBM2009c_transforms as gt
from cortical_tiles.brainvisa import generate_skeletons as gs
from cortical_tiles.brainvisa import remove_ventricle as rv
from cortical_tiles.brainvisa.subject_graphs import GraphSpec, resolve_subject_graphs
from cortical_tiles.brainvisa.utils import skip_list
from cortical_tiles.brainvisa.utils.skip_list import covered_by, session_key
from tests.graph_trees import LABEL, classic_subject, error_text, import_generate_sulcal_regions, touch
from tests.test_unit_remove_ventricle_graphs import (  # noqa: F401 - graph_reads is a fixture
    OUTPUT_FILENAME,
    SRC_FILENAME,
    _outputs,
    _remover,
    _write_source,
    graph_reads,
)
from tests.test_unit_scan_qc_rows import QcGraphStep, _qc_file
from tests.test_unit_skip_key_bids import GRAPH_SIDE, GRAPH_STEPS

SUBJECT = "subj01"
ACQUISITIONS = ("3TV0", "3TV5")
KEY_3TV0, KEY_3TV5 = (f"{SUBJECT}_{acquisition}" for acquisition in ACQUISITIONS)
# The labelled left graph of a Morphologist acquisition folder, at its real place and name, and the path_to_graph glob
# that lists it in every acquisition folder of a subject (as the pipeline's default_acquisition path_to_graph does).
CLASSIC_GRAPH = "t1mri/{acquisition}/default_analysis/folds/3.1/" + f"{LABEL}/L{SUBJECT}_{LABEL}.arg"
CLASSIC_PATH_TO_GRAPH = f"t1mri/*/default_analysis/folds/3.1/{LABEL}"


class ClassicGraphStep(QcGraphStep):
    """The QC graph step harness of test_unit_scan_qc_rows, run outside BIDS mode on one classic subject folder.

    The subject folder subj01 holds one left graph in each of the t1mri acquisition folders 3TV0 and 3TV5;
    ``run`` returns the keys of the output files.
    """

    def __init__(self, name, tmp_path, monkeypatch):
        super().__init__(name, tmp_path, monkeypatch)
        self.bids = False  # noqa: V101 - read by GraphStep.run
        self.src = tmp_path / "classic_graphs"
        for acquisition in ACQUISITIONS:
            folder = self.src / SUBJECT / "t1mri" / acquisition / "folds"
            folder.mkdir(parents=True)
            (folder / f"{GRAPH_SIDE}{SUBJECT}.arg").write_text("")


@pytest.fixture(params=GRAPH_STEPS)
def classic_step(request, tmp_path, monkeypatch):
    return ClassicGraphStep(request.param, tmp_path, monkeypatch)


@pytest.mark.parametrize(
    ("graph_file", "acquisition"),
    [
        (f"/data/{SUBJECT}/" + CLASSIC_GRAPH.format(acquisition="3TV0"), "3TV0"),
        (CLASSIC_GRAPH.format(acquisition="3TV5"), "3TV5"),
        (f"/data/t1mri/{SUBJECT}/" + CLASSIC_GRAPH.format(acquisition="3TV0"), "3TV0"),
    ],
    ids=["absolute", "relative-to-subject", "root-holding-t1mri"],
)
def test_classic_key_is_subject_and_acquisition_folder(graph_file, acquisition):
    """REQ-ARGDISC-BDRABCZUK-26AE169D335F: subject, '_' and the folder below the last t1mri folder of the path."""
    assert session_key(SUBJECT, graph_file, False) == f"{SUBJECT}_{acquisition}"


def test_classic_key_of_default_acquisition_is_the_subject():
    """REQ-ARGDISC-BDRABCZUK-60B3DCD17BF2: a default_acquisition graph keeps the subject-only key (guard)."""
    graph_file = f"/data/{SUBJECT}/" + CLASSIC_GRAPH.format(acquisition="default_acquisition")

    assert session_key(SUBJECT, graph_file, False) == SUBJECT


@pytest.mark.parametrize(
    "graph_file",
    [f"/data/{SUBJECT}/t1mri/L{SUBJECT}.arg", f"/data/{SUBJECT}/folds/3.1/L{SUBJECT}.arg"],
    ids=["graph-directly-in-t1mri", "no-t1mri-folder"],
)
def test_classic_key_without_acquisition_folder_is_the_subject(graph_file):
    """REQ-ARGDISC-BDRABCZUK-6E1CD3D0CAC5: no folder directly below a t1mri folder: the subject alone (guard)."""
    assert session_key(SUBJECT, graph_file, False) == SUBJECT


def test_graph_steps_write_one_output_per_acquisition(classic_step):
    """REQ-ARGDISC-BDRABCZUK-F01427A9A74B: each of the two acquisition graphs gets its own output file."""
    assert classic_step.run() == {KEY_3TV0, KEY_3TV5}


def test_graph_steps_write_no_output_for_acquisition_key_with_qc_0_row(classic_step):
    """REQ-ARGDISC-BDRABCZUK-37DFF1786151: the qc 0 row of subj01_3TV0 wins over the qc 1 row of its folder."""
    written = classic_step.with_rows({SUBJECT: 1, KEY_3TV0: 0}).run()

    assert written == {KEY_3TV5}


def test_graph_steps_write_acquisition_key_with_qc_1_row_beside_folder_qc_0_row(classic_step):
    """REQ-ARGDISC-BDRABCZUK-D0DB4ACA11DB: the qc 1 row of subj01_3TV0 wins over the qc 0 row of its folder."""
    written = classic_step.with_rows({SUBJECT: 0, KEY_3TV0: 1}).run()

    assert written == {KEY_3TV0}


def test_graph_steps_write_acquisition_key_with_qc_1_row_only(classic_step):
    """REQ-ARGDISC-BDRABCZUK-ADB81BB2A01C: scan rows only, none for subj01: the qc 1 row keeps subj01_3TV5."""
    written = classic_step.with_rows({KEY_3TV0: 0, KEY_3TV5: 1}).run()

    assert written == {KEY_3TV5}


def test_graph_steps_write_acquisition_keys_of_folder_with_qc_1_row(classic_step):
    """REQ-ARGDISC-BDRABCZUK-0F225022653B: a subject-level QC file keeps both acquisitions of a kept subject."""
    written = classic_step.with_rows({SUBJECT: 1}).run()

    assert written == {KEY_3TV0, KEY_3TV5}


def test_subject_name_covers_acquisition_key():
    """REQ-ARGDISC-BDRABCZUK-0A142FC0571C: a name set holding subj01 covers the key subj01_3TV0."""
    assert covered_by(KEY_3TV0, {SUBJECT})


def test_resolver_returns_graphs_of_acquisition_key_entry(tmp_path):
    """REQ-ARGDISC-BDRABCZUK-02C37F9C43ED: the graphs map entry subj01_3TV5 gives its files for folder subj01."""
    left = touch(tmp_path, f"graphs/{SUBJECT}/" + CLASSIC_GRAPH.format(acquisition="3TV5"))
    right = left.replace(f"/L{SUBJECT}_{LABEL}.arg", f"/R{SUBJECT}_{LABEL}.arg")
    spec = GraphSpec(graphs={KEY_3TV5: {"L": [left], "R": [right]}})

    assert resolve_subject_graphs(tmp_path / "graphs" / SUBJECT, spec) == {"L": [left], "R": [right]}


def _classic_sulcal_config(tmp_path, rows):
    """Writes one left graph per acquisition of subj01 and the QC file of rows; returns a valid_subjects config."""
    for acquisition in ACQUISITIONS:
        touch(tmp_path, f"graphs/{SUBJECT}/" + CLASSIC_GRAPH.format(acquisition=acquisition))
    return {
        "graphs_dir": str(tmp_path / "graphs"),
        "output_dir": str(tmp_path / "out"),
        "path_to_graph": CLASSIC_PATH_TO_GRAPH,
        "skel_qc_path": _qc_file(tmp_path, rows),
        "bids": False,
    }


def test_valid_subjects_keep_folder_of_acquisition_key_with_qc_1_row_only(tmp_path, monkeypatch):
    """REQ-ARGDISC-BDRABCZUK-597098130A30: scan rows only: the folder of the qc 1 key subj01_3TV5 stays valid."""
    gsr = import_generate_sulcal_regions(monkeypatch)
    config = _classic_sulcal_config(tmp_path, {KEY_3TV0: 0, KEY_3TV5: 1})

    assert gsr.valid_subjects(config, "L") == {SUBJECT}


def test_valid_subjects_leave_out_folder_whose_acquisition_keys_each_have_qc_0_row(tmp_path, monkeypatch):
    """REQ-ARGDISC-BDRABCZUK-86D6CB439FBA: subj01 has a qc 1 row, both of its acquisitions a qc 0 row: not valid."""
    gsr = import_generate_sulcal_regions(monkeypatch)
    config = _classic_sulcal_config(tmp_path, {SUBJECT: 1, KEY_3TV0: 0, KEY_3TV5: 0})

    assert gsr.valid_subjects(config, "L") == set()


# --- user answers of 2026-12-02 19:26 ------------------------------------------------------------------------------

STEP_MODULES = {"generate_skeletons": gs, "generate_foldlabels": gf, "generate_ICBM2009c_transforms": gt}
PREFIXED_SUBJECT = f"{SUBJECT}_x"  # shares the underscore prefix subj01_ with every acquisition key of subj01


@pytest.mark.parametrize("folder", ["default_analysis", "folds", "registration", "segmentation"])
def test_classic_key_of_morphologist_folder_below_t1mri_is_the_subject(folder):
    """REQ-ARGDISC-BDRABCZUK-CF25490ECA18: a Morphologist folder right below t1mri is no acquisition (guard)."""
    graph_file = f"/data/{SUBJECT}/t1mri/{folder}/3.1/default_session_auto/L{SUBJECT}.arg"

    assert session_key(SUBJECT, graph_file, False) == SUBJECT


def _qc_rows_file(tmp_path, rows):
    """Writes <tmp>/scan_qc_rows.tsv from [(participant_id, qc), ...], one row per pair; returns its path."""
    path = Path(tmp_path) / "scan_qc_rows.tsv"
    path.write_text("\n".join(["participant_id\tqc", *(f"{key}\t{qc}" for key, qc in rows)]) + "\n")
    return str(path)


def test_graph_steps_write_no_output_for_acquisition_key_with_qc_0_and_qc_1_rows(classic_step):
    """REQ-ARGDISC-BDRABCZUK-2BEE3A5A4FBD: subj01_3TV0 has a qc 0 and a qc 1 row: removed, as a BIDS scan key."""
    rows = [(SUBJECT, 1), (KEY_3TV0, 0), (KEY_3TV0, 1)]
    classic_step.qc_path = _qc_rows_file(classic_step.tmp_path, rows)  # noqa: V101 - read by GraphStep.run

    assert classic_step.run() == {KEY_3TV5}


REMOVED_BY_QC = "2 subjects have been removed because of the qc"


def test_graph_steps_log_subject_folders_removed_by_qc(classic_step, caplog):
    """REQ-ARGDISC-BDRABCZUK-77BF3EECC60E: QC keeps subj01: one scan_qc INFO record counts, names subj02 and subj03."""
    removed = ("subj02", "subj03")
    for subject in removed:
        folder = classic_step.src / subject / "t1mri" / ACQUISITIONS[0] / "folds"
        folder.mkdir(parents=True)
        (folder / f"{GRAPH_SIDE}{subject}.arg").write_text("")

    with caplog.at_level(logging.INFO):
        classic_step.with_rows({SUBJECT: 1}).run()

    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "scan_qc.py" and record.levelno == logging.INFO and REMOVED_BY_QC in record.getMessage()
    ]
    assert len(messages) == 1
    assert messages[0].startswith(REMOVED_BY_QC)
    assert all(re.search(rf"\b{subject}\b", messages[0]) for subject in removed)
    assert re.search(rf"\b{SUBJECT}\b", messages[0]) is None


def _named_both_folders(errors):
    """True when the error text names subj01 as a word of its own and subj01_x."""
    return re.search(rf"\b{SUBJECT}\b", errors) is not None and PREFIXED_SUBJECT in errors


def test_graph_step_command_lines_exit_2_on_subject_folders_sharing_a_prefix(classic_step, caplog, capsys):
    """REQ-ARGDISC-BDRABCZUK-359068350F6D: subj01 and subj01_x: exit 2 naming both folders, no graph converted."""
    other = classic_step.src / PREFIXED_SUBJECT / "t1mri" / "default_acquisition" / "folds"
    other.mkdir(parents=True)
    (other / f"{GRAPH_SIDE}{PREFIXED_SUBJECT}.arg").write_text("")
    argv = ["-s", str(classic_step.src), "-o", str(classic_step.out), "-i", GRAPH_SIDE, "-p", "t1mri/*/folds"]

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as stopped:
        STEP_MODULES[classic_step.name].main(argv)

    assert stopped.value.code == 2
    assert classic_step.convert_calls == 0
    assert _named_both_folders(error_text(caplog, capsys))


def test_generate_sulcal_regions_exits_2_on_subject_folders_sharing_a_prefix(tmp_path, monkeypatch, caplog, capsys):
    """REQ-ARGDISC-BDRABCZUK-C64504A554AC: graphs_dir holds subj01 and subj01_x: exit 2 naming both, no region run."""
    gsr = import_generate_sulcal_regions(monkeypatch)
    region_runs = []
    monkeypatch.setattr(gsr, "run_with_params", lambda cfg: region_runs.append(cfg["region_name"]))
    for subject in (SUBJECT, PREFIXED_SUBJECT):
        classic_subject(tmp_path / "graphs", subject=subject)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    config = {
        "graphs_dir": str(tmp_path / "graphs"),
        "output_dir": str(tmp_path / "out"),
        "path_to_graph": None,
        "path_to_skeleton_with_hull": "hull",
        "skel_qc_path": "",
        "bids": False,
    }
    (dataset / "pipeline_loop_2mm.json").write_text(json.dumps(config))
    argv = ["-d", str(dataset), "--path_sk_with_hull", "H", "-i", "L", "-r", "S.Or.", "-y", "skeleton"]

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as stopped:
        gsr.main(argv)

    assert stopped.value.code == 2
    assert region_runs == []
    assert _named_both_folders(error_text(caplog, capsys))


def _acquisition_graphs(morpho):
    """Writes the unlabelled and the LABEL graph of each side in 3TV0 and 3TV5 of morpho/subj01.

    Returns {(acquisition, side): labelled graph path}.
    """
    graphs = {}
    for acquisition in ACQUISITIONS:
        folds = f"{SUBJECT}/t1mri/{acquisition}/default_analysis/folds/3.1"
        for side in "LR":
            touch(morpho, f"{folds}/{side}{SUBJECT}.arg")
            graphs[acquisition, side] = touch(morpho, f"{folds}/{LABEL}/{side}{SUBJECT}_{LABEL}.arg")
    return graphs


def test_remove_ventricle_exits_2_on_subject_folders_sharing_a_prefix(tmp_path, graph_reads, caplog, capsys):  # noqa: F811
    """REQ-ARGDISC-BDRABCZUK-B7B88ADEDF3C: morpho_dir holds subj01 and subj01_x: exit 2 naming both, no volume."""
    morpho = tmp_path / "morpho"
    for subject in (SUBJECT, PREFIXED_SUBJECT):
        for side in "LR":
            classic_subject(morpho, subject=subject, side=side)
        _write_source(tmp_path, "F", subject)
    argv = ["-s", str(tmp_path / "src"), "-o", str(tmp_path / "out"), "-m", str(morpho), "-l", LABEL, "-i", "F"]
    argv += ["-f", SRC_FILENAME, "-e", OUTPUT_FILENAME]

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as stopped:
        rv.main(argv)

    assert stopped.value.code == 2
    assert graph_reads == []
    assert not (tmp_path / "out" / "F").exists() or _outputs(tmp_path, "F") == []
    assert _named_both_folders(error_text(caplog, capsys))


def test_remove_ventricle_reads_labelled_graphs_of_the_acquisition_key(tmp_path):
    """REQ-ARGDISC-BDRABCZUK-8EAE5159DCF7: key subj01_3TV5: the LABEL graphs of acquisition folder 3TV5, per side."""
    graphs = _acquisition_graphs(tmp_path / "morpho")

    remover = _remover(tmp_path, tmp_path / "morpho")

    assert remover.get_labelled_graph(KEY_3TV5) == [graphs["3TV5", "L"], graphs["3TV5", "R"]]


def test_remove_ventricle_writes_one_volume_per_acquisition_key(tmp_path, graph_reads):  # noqa: F811
    """REQ-ARGDISC-BDRABCZUK-8B1A4DDDA7A3: source volumes subj01_3TV0 and subj01_3TV5: one output volume each."""
    graphs = _acquisition_graphs(tmp_path / "morpho")
    for key in (KEY_3TV0, KEY_3TV5):
        _write_source(tmp_path, "F", key)

    _remover(tmp_path, tmp_path / "morpho").compute(number_subjects=-1)

    assert _outputs(tmp_path, "F") == [f"F{OUTPUT_FILENAME}{key}.nii.gz" for key in (KEY_3TV0, KEY_3TV5)]
    assert sorted(graph_reads) == sorted(graphs.values())


# --- accepted invariants (ScanKey operations) -----------------------------------------------------------------------

NAME = st.text(alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters="-_"), min_size=1)


@settings(max_examples=100, deadline=None)
@given(key=NAME)
def test_subject_candidates_start_with_the_key(key):
    """REQ-INV-BDRABCZUK-0458488F1D85 (property): subject_candidates(key) is never empty and starts with key."""
    result = skip_list.subject_candidates(key)

    assert len(result) >= 1
    assert result[0] == key


@settings(max_examples=100, deadline=None)
@given(subject=NAME, acquisition=NAME, bids=st.booleans())
def test_session_key_is_at_least_as_long_as_the_subject(subject, acquisition, bids):
    """REQ-INV-BDRABCZUK-0B665CF0F207 (property): the session key of a t1mri graph keeps the whole subject length."""
    graph_file = f"/data/{subject}/t1mri/{acquisition}/default_analysis/folds/3.1/L{subject}.arg"

    assert len(session_key(subject, graph_file, bids)) >= len(subject)
