"""generate_sulcal_regions without the skeleton-with-hull input (TASK-HULLDROP-BDRABCZUK-ECB11FC6711B).

The skeletons come from the graphs, so the --path_sk_with_hull option and the path_to_skeleton_with_hull key of
pipeline_loop_2mm.json are dropped (user decision 2026-12-17; pipeline Task TASK-HULLDROP-BDRABCZUK-B017A142A143).
An old command line holding the option still runs, with one WARNING, and the option value is ignored; an old
pipeline_loop_2mm.json holding the key still runs, and the key reaches no region run. ``run_with_params`` is replaced,
on the imported module, by a recorder (tests/graph_trees.py): no image is processed.
"""

import json
import logging
import os

import pytest

from tests.graph_trees import import_generate_sulcal_regions, record_region_runs

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = os.path.join(REPO_DIR, "cortical_tiles", "brainvisa", "README.rst")

SUBJECT = "sub-SUBJ_9631decb"
REGIONS = ["S.Or.", "S.C.-sylv."]
SIDE = "R"
OPTION = "--path_sk_with_hull"
HULL_KEY = "path_to_skeleton_with_hull"
OPTION_VALUE = "option/value/of/the/removed/hull/input"
HULL_KEY_VALUES = ["$local", "ses-1/anat/t1mri/default_acquisition/default_analysis/segmentation"]


@pytest.fixture
def gsr(monkeypatch):
    return import_generate_sulcal_regions(monkeypatch)


@pytest.fixture
def calls(gsr, monkeypatch):
    """Copies of the configuration of each region run (run_with_params replaced by a recorder)."""
    return record_region_runs(gsr, monkeypatch)


def _dataset(tmp_path, **extra):
    """A dataset folder holding pipeline_loop_2mm.json (the extra keys added), one subject folder under graphs_dir."""
    graphs_dir = tmp_path / "graphs"
    (graphs_dir / SUBJECT).mkdir(parents=True)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    config = {
        "graphs_dir": str(graphs_dir),
        "output_dir": str(tmp_path / "out"),
        "path_to_graph": None,
        "skel_qc_path": "",
        **extra,
    }
    (dataset / "pipeline_loop_2mm.json").write_text(json.dumps(config))
    return dataset


def _argv(dataset, *extra):
    return ["-d", str(dataset), "-i", SIDE, "-r", *REGIONS, "-y", "skeleton", *extra]


def _region_runs(calls):
    return [(cfg["region_name"], cfg["side"]) for cfg in calls]


def test_parse_args_without_path_sk_with_hull(gsr):
    """REQ-HULLDROP-BDRABCZUK-2F8E9DC88BEA: -d and no --path_sk_with_hull parse without exiting."""
    params = gsr.parse_args(["-d", "D"])

    assert params["path_dataset"] == "D"


def test_path_sk_with_hull_option_logs_one_warning(gsr, calls, tmp_path, caplog):
    """REQ-HULLDROP-BDRABCZUK-446005884D38: --path_sk_with_hull given -> one WARNING naming it removed and ignored."""
    with caplog.at_level(logging.WARNING):
        gsr.main(_argv(_dataset(tmp_path), OPTION, OPTION_VALUE))

    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and OPTION in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "removed" in warnings[0].lower()
    assert "ignored" in warnings[0].lower()


def test_path_sk_with_hull_option_value_reaches_no_region_run(gsr, calls, tmp_path):
    """REQ-HULLDROP-BDRABCZUK-B159A8E6D6B9: --path_sk_with_hull given -> no region run configuration holds its value."""
    gsr.main(_argv(_dataset(tmp_path), OPTION, OPTION_VALUE))

    assert _region_runs(calls) == [(region, SIDE) for region in REGIONS]
    assert all(OPTION_VALUE not in cfg.values() for cfg in calls)


@pytest.mark.parametrize("hull_value", HULL_KEY_VALUES)
def test_config_with_hull_key_runs_each_region(gsr, calls, tmp_path, hull_value):
    """REQ-HULLDROP-BDRABCZUK-85D477A574C5: a config holding path_to_skeleton_with_hull, no --path_sk_with_hull
    -> each region of the command line runs."""
    gsr.main(_argv(_dataset(tmp_path, **{HULL_KEY: hull_value})))

    assert _region_runs(calls) == [(region, SIDE) for region in REGIONS]


@pytest.mark.parametrize("hull_value", HULL_KEY_VALUES)
def test_config_hull_key_reaches_no_region_run(gsr, calls, tmp_path, hull_value):
    """REQ-HULLDROP-BDRABCZUK-04E5CA04315D: a config holding path_to_skeleton_with_hull -> no region run
    configuration holds that key."""
    gsr.main(_argv(_dataset(tmp_path, **{HULL_KEY: hull_value})))

    assert calls
    assert all(HULL_KEY not in cfg for cfg in calls)


def test_config_hull_key_logs_one_warning(gsr, calls, tmp_path, caplog):
    """REQ-HULLDROP-BDRABCZUK-DDB6CC2F3031: a config holding path_to_skeleton_with_hull -> one WARNING naming that key
    removed and ignored."""
    with caplog.at_level(logging.WARNING):
        gsr.main(_argv(_dataset(tmp_path, **{HULL_KEY: HULL_KEY_VALUES[1]})))

    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and HULL_KEY in record.getMessage()
    ]
    assert len(warnings) == 1
    assert "removed" in warnings[0].lower()
    assert "ignored" in warnings[0].lower()


def _qc_tsv(folder):
    """A QC file in folder keeping SUBJECT (main's run summary reads the QC file of the run); returns its path."""
    folder.mkdir(parents=True, exist_ok=True)
    qc_file = folder / "qc.tsv"
    qc_file.write_text(f"participant_id\tqc\n{SUBJECT}\t1\n")
    return str(qc_file)


@pytest.mark.parametrize(
    "option, key, name",
    [
        ("--path_to_graph", "path_to_graph", "graph"),
        ("--sk_qc_path", "skel_qc_path", "qc.tsv"),
    ],
)
def test_given_graph_and_qc_paths_win_beside_local_values(gsr, calls, tmp_path, option, key, name):
    """REQ-FMEA-BDRABCZUK-26F0ECC3FBCC (head 4C31569BEFCC): a '$local' output_dir beside literal graph and QC paths
    -> a given --path_to_graph or --sk_qc_path value reaches each region run."""
    config_qc = _qc_tsv(tmp_path / "cfg")
    given_qc = _qc_tsv(tmp_path / "arg")
    value = given_qc if name == "qc.tsv" else str(tmp_path / "arg" / name)
    dataset = _dataset(
        tmp_path, output_dir="$local", path_to_graph=str(tmp_path / "cfg" / "graph"), skel_qc_path=config_qc
    )

    gsr.main(_argv(dataset, option, value))

    assert calls
    assert all(cfg[key] == value for cfg in calls)


def test_config_without_hull_key_runs_each_region(gsr, calls, tmp_path):
    """REQ-HULLDROP-BDRABCZUK-B379BBB83E8F: a config without path_to_skeleton_with_hull, no --path_sk_with_hull
    -> each region of the command line runs."""
    gsr.main(_argv(_dataset(tmp_path)))

    assert _region_runs(calls) == [(region, SIDE) for region in REGIONS]


def test_brainvisa_readme_holds_no_skeleton_with_hull():
    """REQ-HULLDROP-BDRABCZUK-09E3DD5DE53D: cortical_tiles/brainvisa/README.rst holds no skeleton_with_hull string."""
    with open(README, encoding="utf-8") as readme:
        text = readme.read()

    assert "skeleton_with_hull" not in text
