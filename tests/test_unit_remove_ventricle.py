"""Unit tests for cortical_tiles.brainvisa.remove_ventricle (REQ-CTILESTEST-140..147).

champollion_pipeline's whole-brain path (run_cortical_tiles.py) calls
``remove_ventricle(side="F", ...)`` after fusing L and R skeletons. The end-to-end path
on the tracked subject is covered by test_full_brain.py; these tests pin the remaining
branches with a tiny in-memory ``CorticalFoldArg`` graph and volumes written to a pytest
tmp dir (nothing read from or written to the checkout, cwd-independent).
"""

import os

import numpy as np
import pytest
from cortical_tiles.brainvisa import remove_ventricle as rv
from soma import aims

LABELLING_SESSION = "deepcnn_session_auto"


def _bucket(voxels):
    bucket = aims.BucketMap_VOID()
    bucket.setSizeXYZT(1.0, 1.0, 1.0, 1.0)
    for voxel in voxels:
        bucket[0][aims.Point3d(*voxel)] = 0
    return aims.rc_ptr_BucketMap_VOID(bucket)


def _graph(ventricle=True, ventricle_ss=((1, 1, 1), (2, 3, 4))):
    """Graph with one sulcus vertex and (optionally) one ventricle vertex.

    The ventricle vertex has a non-empty simple-surface bucket, a non-empty bottom
    bucket, an EMPTY other bucket, and a junction edge to the sulcus vertex.
    """
    g = aims.Graph("CorticalFoldArg")
    g["voxel_size"] = [1.0, 1.0, 1.0, 1.0]
    sulcus = g.addVertex("fold")
    sulcus["label"] = "S.C._left"
    sulcus["aims_ss"] = _bucket([(0, 0, 0), (5, 5, 5)])
    if ventricle:
        vent = g.addVertex("fold")
        vent["label"] = "ventricle_left"
        vent["aims_ss"] = _bucket(list(ventricle_ss))
        vent["aims_bottom"] = _bucket([(4, 4, 4)])
        vent["aims_other"] = _bucket([])
        g.addEdge(vent, sulcus, "junction")["aims_junction"] = _bucket([(3, 3, 3)])
        g.addEdge(vent, sulcus, "plidepassage")["aims_plidepassage"] = _bucket([(0, 5, 0)])
    return g


def _volume(shape=(6, 6, 6), value=30):
    vol = aims.Volume(list(shape), dtype="S16")
    vol.header()["voxel_size"] = [1.0, 1.0, 1.0, 1.0]
    vol.fill(value)
    return vol


# --- REQ-CTILESTEST-140: native-grid removal -----------------------------------------------------


def test_native_removal_zeroes_exactly_ventricle_vertex_and_edge_buckets():
    """REQ-CTILESTEST-140: transform=None zeroes every non-empty ventricle bucket voxel, nothing else."""
    vol = _volume()
    out = rv.remove_ventricle_from_graph(vol, _graph(), background=0)

    expected = np.full((6, 6, 6), 30, dtype=np.int16)
    for voxel in [(1, 1, 1), (2, 3, 4), (4, 4, 4), (3, 3, 3), (0, 5, 0)]:
        expected[voxel] = 0
    np.testing.assert_array_equal(np.asarray(out)[..., 0], expected)


def test_native_removal_uses_given_background_value():
    """REQ-CTILESTEST-140: removed voxels take the ``background`` value."""
    out = rv.remove_ventricle_from_graph(_volume(), _graph(), background=7)
    arr = np.asarray(out)[..., 0]
    assert arr[1, 1, 1] == 7 and arr[0, 0, 0] == 30


# --- REQ-CTILESTEST-141: no ventricle with a transform -------------------------------------------


def test_transform_without_ventricle_returns_volume_unchanged():
    """REQ-CTILESTEST-141: a graph with no ventricle vertex returns the same, unmodified volume."""
    vol = _volume()
    out = rv.remove_ventricle_from_graph(vol, _graph(ventricle=False), transform=aims.AffineTransformation3d())
    assert out is vol
    assert (np.asarray(out) == 30).all()


# --- REQ-CTILESTEST-142: resampled grid mismatch ------------------------------------------------


def test_transform_grid_mismatch_raises_out_of_bounds_error():
    """REQ-CTILESTEST-142: resampled mask grid (ICBM template) != volume grid -> VentricleVoxelOutOfBoundsError."""
    vol = _volume()
    with pytest.raises(rv.VentricleVoxelOutOfBoundsError, match="does not match target volume grid"):
        rv.remove_ventricle_from_graph(vol, _graph(), transform=aims.AffineTransformation3d())
    assert (np.asarray(vol) == 30).all()


# --- REQ-CTILESTEST-143: negative index with a transform -----------------------------------------


def test_transform_negative_ventricle_index_raises_out_of_bounds_error():
    """REQ-CTILESTEST-143: a negative ventricle voxel index with a transform -> VentricleVoxelOutOfBoundsError."""
    graph = _graph(ventricle_ss=((1, 1, 1), (-1, 2, 2)))
    with pytest.raises(rv.VentricleVoxelOutOfBoundsError, match="negative index"):
        rv.remove_ventricle_from_graph(_volume(), graph, transform=aims.AffineTransformation3d())


# --- REQ-CTILESTEST-144, superseded by REQ-INPUTKIND-BDRABCZUK-E5EAC57DD8B1: BIDS labelled-graph path ----------


_BIDS_PATH_TO_GRAPH = "t1mri/*/default_analysis/folds/3.1"


def _remover(
    tmp_path, side="L", bids=True, path_to_graph=_BIDS_PATH_TO_GRAPH, morpho_dir="/morpho", transform_dir=None
):
    return rv.RemoveVentricleFromVolume(
        src_dir=str(tmp_path / "src"),
        output_dir=str(tmp_path / "out"),
        morpho_dir=str(morpho_dir),
        path_to_graph=path_to_graph,
        labelling_session=LABELLING_SESSION,
        src_filename="skeleton_generated_",
        output_filename="skeleton_generated_without_ventricle_",
        side=side,
        bids=bids,
        parallel=False,
        transform_dir=transform_dir,
    )


def _graph_folders(morpho_dir, sub_id, folders):
    """Lay out <morpho_dir>/<sub_id>/t1mri/<folder>/default_analysis/folds/3.1 per folder; return them by name."""
    paths = {}
    for folder in folders:
        path = morpho_dir / sub_id / _BIDS_PATH_TO_GRAPH.replace("*", folder)
        path.mkdir(parents=True)
        paths[folder] = path
    return paths


@pytest.mark.parametrize(
    "subject, sub_id, folder",
    [
        ("sub-01_ses-1_run-2", "sub-01", "ses-1_run-2"),
        ("_sub-01_ses-1", "sub-01", "ses-1"),  # leading '_' stripped first
        ("sub-02", "sub-02", "default_acquisition"),  # no session/acquisition/run
        ("sub-03_run-1", "sub-03", "rec-x_run-1"),  # entity outside the key
        ("sub-04_ses-2_run-1", "sub-04", "run-1_ses-2"),  # non-canonical order
    ],
)
def test_bids_labelled_graph_is_in_the_folder_of_the_subject_key(tmp_path, subject, sub_id, folder):
    """REQ-INPUTKIND-BDRABCZUK-E5EAC57DD8B1: the one folder whose session_key is the subject, not '*' -> keys.

    A sibling folder of another key lies beside it, so a path built from any folder but the right one fails.
    """
    morpho_dir = tmp_path / "morpho"
    found = _graph_folders(morpho_dir, sub_id, [folder, "ses-9"])[folder]
    remover = _remover(tmp_path, side="F", morpho_dir=morpho_dir)
    expected = [str(found / LABELLING_SESSION / f"{side}{sub_id}_{LABELLING_SESSION}.arg") for side in ("L", "R")]
    assert remover.get_labelled_graph(subject) == expected


@pytest.mark.parametrize(
    "folders",
    [["ses-2"], ["ses-1_rec-a", "ses-1_rec-b"], ["ses-1", "ses-1_rec-a"]],
    ids=["no_folder_of_the_key", "two_folders_of_the_key", "key_text_folder_and_another_folder_of_the_key"],
)
def test_bids_subject_without_single_key_folder_logs_error(tmp_path, caplog, monkeypatch, folders):
    """REQ-INPUTKIND-BDRABCZUK-EE754EE8422C: none or several folders of the key -> one error, no output, no raise.

    Every folder holds both labelled graphs (empty files read back as a graph), so only the choice of folder can make
    the graphs count as missing.
    """
    morpho_dir = tmp_path / "morpho"
    for path in _graph_folders(morpho_dir, "sub-01", folders).values():
        (path / LABELLING_SESSION).mkdir()
        for side in ("L", "R"):
            (path / LABELLING_SESSION / f"{side}sub-01_{LABELLING_SESSION}.arg").touch()
    read = rv.aims.read
    monkeypatch.setattr(
        rv.aims, "read", lambda path, *a, **k: _graph() if path.endswith(".arg") else read(path, *a, **k)
    )
    _write_source(tmp_path, "F", "sub-01_ses-1")
    remover = _remover(tmp_path, side="F", morpho_dir=morpho_dir)

    with caplog.at_level("ERROR"):
        remover.remove_ventricle_from_one_subject("sub-01_ses-1")

    assert os.listdir(tmp_path / "out" / "F") == []
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1 and errors[0].startswith("sub-01_ses-1: FileNotFoundError")


# --- REQ-INPUTKIND-BDRABCZUK-41EDB49F2DFE: transform file named after the session key once --------


def _graph_file(sub_id, folder, side):
    """The labelled graph path of one side below <morpho>/<sub_id>/t1mri/<folder>, as get_labelled_graph builds it."""
    folds = _BIDS_PATH_TO_GRAPH.replace("*", folder)
    return f"/morpho/{sub_id}/{folds}/{LABELLING_SESSION}/{side}{sub_id}_{LABELLING_SESSION}.arg"


@pytest.mark.parametrize("side", ["L", "R"])
@pytest.mark.parametrize(
    "subject, sub_id, folder",
    [
        ("sub-002_ses-V1", "sub-002", "ses-V1"),  # the rosette run of DEF-INPUTKIND-BDRABCZUK-6EEBFEA85344
        ("sub-01_ses-1_run-2", "sub-01", "ses-1_run-2"),
        ("_sub-01_ses-1", "sub-01", "ses-1"),  # leading '_' stripped first
        ("sub-04_ses-2_run-1", "sub-04", "run-1_ses-2"),  # non-canonical order
    ],
)
def test_bids_transform_file_is_named_after_the_session_key_once(tmp_path, side, subject, sub_id, folder):
    """REQ-INPUTKIND-BDRABCZUK-41EDB49F2DFE: <side>transform_to_ICBM2009c_<session key>.trm, no part appended again."""
    remover = _remover(tmp_path, side="F", transform_dir=str(tmp_path / "transforms"))
    key = subject.lstrip("_")
    expected = f"{tmp_path / 'transforms' / side}/{side}transform_to_ICBM2009c_{key}.trm"
    assert remover.get_transform_file(subject, side, _graph_file(sub_id, folder, side)) == expected


@pytest.mark.parametrize("subject", ["sub-01", "_sub-01"])
def test_non_bids_transform_file_is_named_after_the_subject(tmp_path, subject):
    """Outside BIDS mode the transform file keeps the subject name (leading '_' stripped)."""
    path_to_graph = "t1mri/default_acquisition/default_analysis/folds/3.1"
    transform_dir = str(tmp_path / "transforms")
    remover = _remover(tmp_path, side="F", bids=False, path_to_graph=path_to_graph, transform_dir=transform_dir)
    expected = f"{tmp_path / 'transforms' / 'L'}/Ltransform_to_ICBM2009c_sub-01.trm"
    assert remover.get_transform_file(subject, "L", _graph_file("sub-01", "default_acquisition", "L")) == expected


# --- REQ-CTILESTEST-145: missing inputs are logged, not raised -----------------------------------


def _write_source(tmp_path, side, subject):
    src = tmp_path / "src" / side
    src.mkdir(parents=True, exist_ok=True)
    path = src / f"{side}skeleton_generated_{subject}.nii.gz"
    aims.write(_volume(), str(path))
    return path


@pytest.mark.parametrize("missing", ["source", "graph"])
def test_missing_source_or_graph_logs_error_and_writes_nothing(tmp_path, caplog, missing):
    """REQ-CTILESTEST-145: missing source volume or labelled graph -> error logged, no output, no exception."""
    if missing == "graph":
        _write_source(tmp_path, "L", "s01")
    remover = _remover(tmp_path, bids=False, path_to_graph="folds")

    with caplog.at_level("ERROR"):
        remover.remove_ventricle_from_one_subject("s01")

    assert os.listdir(tmp_path / "out" / "L") == []
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1 and errors[0].startswith("s01: FileNotFoundError")
    assert ("Labelled graph not found" if missing == "graph" else "Source file not found") in errors[0]


# --- REQ-CTILESTEST-146: missing source directory ------------------------------------------------


def test_compute_raises_not_a_directory_for_missing_side_dir(tmp_path):
    """REQ-CTILESTEST-146: compute raises NotADirectoryError when <src_dir>/<side> is not a directory."""
    remover = _remover(tmp_path, bids=False)
    with pytest.raises(NotADirectoryError):
        remover.compute(number_subjects=-1)


# --- REQ-CTILESTEST-147: main / parse_args -------------------------------------------------------


def test_main_calls_remove_ventricle_with_parsed_arguments(tmp_path, monkeypatch):
    """REQ-CTILESTEST-147: main(argv) calls remove_ventricle once; dirs absolute, nb_subjects int, rest as parsed."""
    received = []
    monkeypatch.setattr(rv, "remove_ventricle", lambda **kwargs: received.append(kwargs))
    monkeypatch.chdir(tmp_path)

    rv.main(
        [
            "-s",
            "skel",
            "-o",
            "out",
            "-m",
            "morpho",
            "-p",
            "PG",
            "-l",
            "SESS",
            "-f",
            "src_",
            "-e",
            "dst_",
            "-i",
            "F",
            "-b",
            "-a",
            "-n",
            "3",
            "--njobs",
            "5",
        ]
    )

    assert received == [
        dict(
            src_dir=str(tmp_path / "skel"),
            output_dir=str(tmp_path / "out"),
            morpho_dir=str(tmp_path / "morpho"),
            path_to_graph="PG",
            labelling_session="SESS",
            src_filename="src_",
            output_filename="dst_",
            side="F",
            bids=True,
            parallel=True,
            number_subjects=3,
            njobs=5,  # REQ-NJOBS-BDRABCZUK-1722A9CEA783 (user decision 2026-12-10)
        )
    ]


def test_main_all_subjects_maps_to_minus_one(tmp_path, monkeypatch):
    """REQ-CTILESTEST-147: '-n all' (the default) reaches remove_ventricle as -1."""
    received = []
    monkeypatch.setattr(rv, "remove_ventricle", lambda **kwargs: received.append(kwargs))
    rv.main(["-o", str(tmp_path / "out"), "-i", "R"])
    assert received[0]["number_subjects"] == -1
    assert received[0]["side"] == "R"
