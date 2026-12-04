"""Several labelling sets without a graph label (TASK-ARGDISC-BDRABCZUK-817BCB001B96).

User answer 2026-11-25: when graph discovery meets a subject folder holding labelled .arg files of two or
more labelling sets and no graph label is given, the command line stops with exit status 2 and lists the
sets, after a pre-scan of every subject folder and before any region run, mask increment or box read, before
compute_mask creates the side folder of its output directory (REQ-ARGDISC-BDRABCZUK-A7FDADCC7F0E) and before
compute_bounding_box writes its general information to the bounding box JSON file (REQ-ARGDISC-BDRABCZUK-E0A131863927).
The resolver raises a distinct error type, SeveralLabellingSetsError (a ValueError), so that the command
lines tell this case from the graphs-map-beside-path_to_graph ValueError.

Synthetic tmp_path trees of empty .arg files (tests/graph_trees.py). The readers are replaced, on the
imported modules, by recorders, so no .arg file is opened. The subject folder with one labelling set
sorts first: a run without a pre-scan would read it before meeting the other one.

Label suffix shared by two folder names (TASK-ARGDISC-BDRABCZUK-29E6AF60F467, user decision 2026-12-03 12:10):
LABEL and OTHER_LABEL both end with the label suffix auto. Without a graph label, or with the graph label auto, every
command line offering --graph_label exits with status 2 naming both folders before processing any .arg file
(REQ-ARGDISC-BDRABCZUK-68DE7194D516); its error message tells the user to pass the full folder name with --graph_label
or a graphs map with the pipeline --graphs option (REQ-ARGDISC-BDRABCZUK-06A770C574FC). No silent pick.
"""

import json
import logging
import types
from pathlib import Path

import numpy as np
import pytest

from cortical_tiles.brainvisa import compute_bounding_box as cbb
from cortical_tiles.brainvisa import compute_mask as cm
from cortical_tiles.brainvisa import generate_foldlabels as gf
from cortical_tiles.brainvisa import generate_ICBM2009c_transforms as gt
from cortical_tiles.brainvisa import generate_skeletons as gs
from cortical_tiles.brainvisa import subject_graphs
from tests.graph_trees import (
    LABEL,
    OTHER_LABEL,
    SIDE,
    classic_subject,
    import_generate_sulcal_regions,
    record_graph_files,
)

ONE_SET = "subj01"
TWO_SETS = "subj02"
SULCUS = "S.C."


def _tree(src):
    """Subject folder ONE_SET holds one labelling set, TWO_SETS holds LABEL and OTHER_LABEL."""
    classic_subject(src, subject=ONE_SET)
    classic_subject(src, subject=TWO_SETS, labels=(LABEL, OTHER_LABEL))


def _error_text(caplog, capsys):
    """The ERROR (and higher) log messages and the standard error output of the run, joined."""
    records = [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]
    return " ".join(records) + capsys.readouterr().err


def test_resolver_raises_several_labelling_sets_error(tmp_path):
    """REQ-ARGDISC-BDRABCZUK-03ABA004D9B9: two labelling sets, no label -> SeveralLabellingSetsError (a ValueError).

    The error type is read from the module at run time, so the file imports before the type exists.
    """
    _tree(tmp_path)

    with pytest.raises(ValueError) as raised:
        subject_graphs.resolve_subject_graphs(tmp_path / TWO_SETS, subject_graphs.GraphSpec())

    assert isinstance(raised.value, subject_graphs.SeveralLabellingSetsError)
    assert LABEL in str(raised.value) and OTHER_LABEL in str(raised.value)


@pytest.fixture
def gsr(monkeypatch):
    return import_generate_sulcal_regions(monkeypatch)


@pytest.fixture
def increments(monkeypatch):
    """Graph files given to increment_one_mask (replaced by a recorder returning the mask unchanged)."""
    return record_graph_files(monkeypatch, cm, "increment_one_mask", lambda _graph, mask, *_rest: mask)


@pytest.fixture
def box_reads(monkeypatch):
    """Graph files given to get_one_bounding_box (replaced by a recorder returning a unit box)."""
    unit_box = (np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]))
    return record_graph_files(monkeypatch, cbb, "get_one_bounding_box", lambda *_arguments: unit_box)


def _stop_code(main, argv, caplog):
    """Runs a command line main expected to stop; returns its exit status."""
    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as stopped:
        main(argv)
    return stopped.value.code


def test_generate_sulcal_regions_exits_2_before_any_region_run(gsr, monkeypatch, tmp_path, caplog, capsys):
    """REQ-ARGDISC-BDRABCZUK-66C2B47AC856: no label, a subject folder with two sets -> exit 2 listing them, no region run."""
    region_runs = []
    monkeypatch.setattr(gsr, "run_with_params", lambda cfg: region_runs.append(cfg["region_name"]))
    _tree(tmp_path / "graphs")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    config = {
        "graphs_dir": str(tmp_path / "graphs"),
        "output_dir": str(tmp_path / "out"),
        "path_to_graph": None,
        "path_to_skeleton_with_hull": "hull",
        "skel_qc_path": "",
    }
    (dataset / "pipeline_loop_2mm.json").write_text(json.dumps(config))

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as stopped:
        gsr.main(["-d", str(dataset), "--path_sk_with_hull", "H", "-i", SIDE, "-r", "S.Or.", "-y", "skeleton"])

    assert stopped.value.code == 2
    assert region_runs == []
    assert not (tmp_path / "out").exists()  # region runs are the only writers of the output folder
    errors = _error_text(caplog, capsys)
    assert LABEL in errors and OTHER_LABEL in errors


def test_compute_mask_exits_2_before_any_mask_increment(increments, tmp_path, caplog, capsys):
    """REQ-ARGDISC-BDRABCZUK-5ACE42CB7BF4: compute_mask command line, no label, a subject folder with two sets -> exit 2 listing them, no increment."""
    _tree(tmp_path / "src")

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as stopped:
        cm.main(["-s", str(tmp_path / "src"), "-o", str(tmp_path / "masks"), "-u", SULCUS, "-i", SIDE])

    assert stopped.value.code == 2
    assert increments == []
    errors = _error_text(caplog, capsys)
    assert LABEL in errors and OTHER_LABEL in errors


def test_compute_bounding_box_exits_2_before_any_box_read(box_reads, tmp_path, caplog, capsys):
    """REQ-ARGDISC-BDRABCZUK-DEEE898F7317: compute_bounding_box command line, no label, a subject folder with two sets -> exit 2 listing them."""
    # "-n 2": the default "-n all" fails today in compute (number_subjects converted twice), a separate defect.
    _tree(tmp_path / "src")

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit) as stopped:
        cbb.main(["-s", str(tmp_path / "src"), "-o", str(tmp_path / "bbox"), "-u", SULCUS, "-i", SIDE, "-n", "2"])

    assert stopped.value.code == 2
    assert box_reads == []
    errors = _error_text(caplog, capsys)
    assert LABEL in errors and OTHER_LABEL in errors


def test_compute_mask_exits_2_before_creating_the_side_folder(increments, tmp_path, caplog):
    """REQ-ARGDISC-BDRABCZUK-A7FDADCC7F0E: exit 2 and no <output>/<side> folder (the output folder holds the logs)."""
    _tree(tmp_path / "src")
    argv = ["-s", str(tmp_path / "src"), "-o", str(tmp_path / "masks"), "-u", SULCUS, "-i", SIDE]

    assert _stop_code(cm.main, argv, caplog) == 2
    assert not (tmp_path / "masks" / SIDE).exists()


def test_compute_bounding_box_exits_2_before_writing_general_info(box_reads, tmp_path, caplog):
    """REQ-ARGDISC-BDRABCZUK-E0A131863927: exit 2 and the bounding box JSON file, created empty with the box object, stays empty."""
    _tree(tmp_path / "src")
    argv = ["-s", str(tmp_path / "src"), "-o", str(tmp_path / "bbox"), "-u", SULCUS, "-i", SIDE, "-n", "2"]

    assert _stop_code(cbb.main, argv, caplog) == 2
    json_files = sorted((tmp_path / "bbox").rglob("*.json"))
    assert [json.loads(path.read_text()) for path in json_files] in ([], [{}])


# --- Label suffix shared by two folder names (TASK-ARGDISC-BDRABCZUK-29E6AF60F467) ------------------------------

SHARED_SUFFIX = "auto"  # the label suffix of both LABEL and OTHER_LABEL


def _converting(module, writer):
    """Harness of a graph step whose writer converts one .arg file: the writer becomes a recorder."""

    def harness(monkeypatch, tmp_path):
        processed = []

        def convert(graph_file, output_file, *_rest):
            processed.append(graph_file)
            Path(output_file).write_text("")

        monkeypatch.setattr(module, writer, convert)
        return module.main, ["-s", str(tmp_path / "src"), "-o", str(tmp_path / "out"), "-i", SIDE], processed

    return harness


def _transforms(monkeypatch, tmp_path):
    """generate_ICBM2009c_transforms harness: its aims becomes a recorder of the graph files read."""
    processed = []

    def read(path):
        processed.append(path)
        return path

    graph_manip = types.SimpleNamespace(getICBM2009cTemplateTransform=lambda graph: graph)
    fake = types.SimpleNamespace(read=read, write=lambda _t, path: Path(path).write_text(""), GraphManip=graph_manip)
    monkeypatch.setattr(gt, "aims", fake)
    return gt.main, ["-s", str(tmp_path / "src"), "-o", str(tmp_path / "out"), "-i", SIDE], processed


def _masks(monkeypatch, tmp_path):
    """compute_mask harness: increment_one_mask becomes a recorder."""
    processed = record_graph_files(monkeypatch, cm, "increment_one_mask", lambda _graph, mask, *_rest: mask)
    return cm.main, ["-s", str(tmp_path / "src"), "-o", str(tmp_path / "out"), "-u", SULCUS, "-i", SIDE], processed


def _boxes(monkeypatch, tmp_path):
    """compute_bounding_box harness: get_one_bounding_box becomes a recorder returning a unit box."""
    unit_box = (np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]))
    processed = record_graph_files(monkeypatch, cbb, "get_one_bounding_box", lambda *_arguments: unit_box)
    argv = ["-s", str(tmp_path / "src"), "-o", str(tmp_path / "out"), "-u", SULCUS, "-i", SIDE, "-n", "2"]
    return cbb.main, argv, processed


def _regions(monkeypatch, tmp_path):
    """generate_sulcal_regions harness: run_with_params becomes a recorder of the region names."""
    module = import_generate_sulcal_regions(monkeypatch)
    processed = []
    monkeypatch.setattr(module, "run_with_params", lambda cfg: processed.append(cfg["region_name"]))
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    config = {
        "graphs_dir": str(tmp_path / "src"),
        "output_dir": str(tmp_path / "out"),
        "path_to_graph": None,
        "path_to_skeleton_with_hull": "hull",
        "skel_qc_path": "",
    }
    (dataset / "pipeline_loop_2mm.json").write_text(json.dumps(config))
    argv = ["-d", str(dataset), "--path_sk_with_hull", "H", "-i", SIDE, "-r", "S.Or.", "-y", "skeleton"]
    return module.main, argv, processed


# Every command line offering a --graph_label option: (monkeypatch, tmp_path) -> (main, argv, processed graph list)
COMMAND_LINES = {
    "generate_sulcal_regions": _regions,
    "compute_mask": _masks,
    "compute_bounding_box": _boxes,
    "generate_skeletons": _converting(gs, "generate_skeleton_from_graph_file"),
    "generate_foldlabels": _converting(gf, "generate_foldlabel_from_graph_file"),
    "generate_ICBM2009c_transforms": _transforms,
}


def _label_argv(label):
    return [] if label is None else ["--graph_label", label]


@pytest.mark.parametrize("label", [None, SHARED_SUFFIX], ids=["no_label", "label_suffix"])
@pytest.mark.parametrize("name", sorted(COMMAND_LINES))
def test_command_lines_exit_2_on_label_suffix_shared_by_two_folder_names(
    name, label, monkeypatch, tmp_path, caplog, capsys
):
    """REQ-ARGDISC-BDRABCZUK-68DE7194D516: subj02 holds LABEL and OTHER_LABEL (suffix auto): exit 2 naming both
    folders, no .arg file processed."""
    main, argv, processed = COMMAND_LINES[name](monkeypatch, tmp_path)
    _tree(tmp_path / "src")

    assert _stop_code(main, [*argv, *_label_argv(label)], caplog) == 2
    assert processed == []
    errors = _error_text(caplog, capsys)
    assert LABEL in errors and OTHER_LABEL in errors


@pytest.mark.parametrize("label", [None, SHARED_SUFFIX], ids=["no_label", "label_suffix"])
@pytest.mark.parametrize("name", sorted(COMMAND_LINES))
def test_label_suffix_clash_message_names_full_folder_name_and_graphs_map(
    name, label, monkeypatch, tmp_path, caplog, capsys
):
    """REQ-ARGDISC-BDRABCZUK-06A770C574FC: the stop message tells the user to pass the full folder name with
    --graph_label or a graphs map with the pipeline --graphs option."""
    main, argv, _processed = COMMAND_LINES[name](monkeypatch, tmp_path)
    _tree(tmp_path / "src")

    with caplog.at_level(logging.INFO), pytest.raises(SystemExit):
        main([*argv, *_label_argv(label)])

    errors = _error_text(caplog, capsys)
    assert "full folder name" in errors
    assert "--graph_label" in errors
    assert "--graphs" in errors  # "--graph_label" does not contain it
