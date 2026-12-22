"""Red tests of the FMEA mitigations (TASK-FMEA-BDRABCZUK-10DDD29D6050, REQ-FMEA-BDRABCZUK-*).

The FMEA of cortical_tiles recorded the failure modes of the region chain as Hazards; each Hazard above
RPN 100 is mitigated by a Requirement (user decision 2026-12-17). This file holds the unit tests of the
Requirements that can be tested without a new mechanism (no run-parameter record, lock or completion
record yet). Every volume is synthetic and written to pytest tmp dirs; no cohort data is read.

The file comes in through TASK-HULLDROP-BDRABCZUK-ECB11FC6711B (user decision 2026-12-22 15:17, "Whole file, xfail
others"): the --path_sk_with_hull precedence row is gone (the option is removed), the path_to_graph and sk_qc_path
precedence rows (REQ-FMEA-BDRABCZUK-519EC7503DF6) are this Task's, and each test of a Requirement another open Task
implements is a strict xfail naming that Task's root id.
"""

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from soma import aims

from cortical_tiles.brainvisa import compute_mask as cm
from cortical_tiles.brainvisa import generate_crops as gc
from cortical_tiles.brainvisa import generate_sulcal_regions as gsr
from cortical_tiles.brainvisa import mask_resampled_foldlabels as mrf
from cortical_tiles.brainvisa import remove_ventricle as rv
from cortical_tiles.brainvisa import resample_files as rf
from cortical_tiles.brainvisa.generate_one_sulcal_region import crop_region_dir
from cortical_tiles.brainvisa.generate_skeletons import GraphConvert2Skeleton
from cortical_tiles.brainvisa.utils import distmap
from cortical_tiles.brainvisa.utils import save_data as sd
from cortical_tiles.brainvisa.utils import write_distance_map as wdm
from cortical_tiles.brainvisa.utils.crop_subjects import EmptyCropError
from cortical_tiles.brainvisa.utils.scan_qc import fetch_qc_rows
from cortical_tiles.brainvisa.utils.skip_list import load_skipped, record_skip
from tests import test_unit_compute_mask as cmt

REPO_DIR = Path(__file__).resolve().parent.parent


def _owned_by(task_root):
    """Strict xfail: the Requirement this test verifies is implemented by the open Task task_root."""
    return pytest.mark.xfail(strict=True, reason=task_root)


QC_VALUE_TASK = _owned_by("TASK-FMEA-BDRABCZUK-B69BAE7A446E")
CROPS_FLAGS_TASK = _owned_by("TASK-FMEA-BDRABCZUK-D5F238EB5006")
SKEL_SEED_TASK = _owned_by("TASK-FMEA-BDRABCZUK-669AF46767D9")
DISTMAP_TASK = _owned_by("TASK-FMEA-BDRABCZUK-03D96C15BA28")
CTSILENT_TASK = _owned_by("TASK-CTSILENT-BDRABCZUK-664129D47D34")
STACKS_TASK = _owned_by("TASK-FMEA-BDRABCZUK-8E653400B260")
SKIP_RETRY_TASK = _owned_by("TASK-FMEA-BDRABCZUK-68CC1C5774A3")
RELABEL_TASK = _owned_by("TASK-FMEA-BDRABCZUK-16686BF8F192")
CTSTALE_TASK = _owned_by("TASK-CTSTALE-BDRABCZUK-D8E5AC8C9A04")
CTOPTS_TASK = _owned_by("TASK-CTOPTS-BDRABCZUK-9608A9B564B1")


def _write_volume(path, arr, voxel_size=2.0):
    vol = aims.Volume(np.ascontiguousarray(arr))
    vol.header()["voxel_size"] = [voxel_size, voxel_size, voxel_size, 1.0]
    aims.write(vol, str(path))


def _skeleton_array(seed=0):
    arr = np.zeros((6, 7, 8, 1), dtype=np.int16)
    arr[2, 3, 4, 0] = 60
    arr[2, 3, 5, 0] = 60
    arr[1 + seed % 3, 1, 1, 0] = 30
    return arr


# --- REQ-FMEA-BDRABCZUK-E5AF25EAD5A0: resumed compute_mask (HAZ 82AEDFD534C9, Defect) ------------------


@pytest.fixture
def labelled_database(tmp_path, monkeypatch):
    """Two labelled subjects as empty .arg placeholders backed by in-memory graphs (as test_unit_compute_mask)."""
    graphs = {}
    src = tmp_path / "src"
    for subject, voxels in cmt.SUBJECT_VOXELS.items():
        graph_dir = src / subject / cmt.PATH_TO_GRAPH
        graph_dir.mkdir(parents=True)
        graph_file = graph_dir / f"{cmt.SIDE}{subject}_auto.arg"
        graph_file.write_text("")
        graphs[str(graph_file)] = cmt._graph(voxels)
    monkeypatch.setattr(cm, "aims", cmt._AimsProxy(graphs))
    return src, graphs


def test_resumed_compute_mask_equals_uninterrupted_mask(tmp_path, labelled_database):
    """A run interrupted after the sample of subA (no final mask yet) is resumed: the mask counts subA and subB."""
    src, graphs = labelled_database
    mask_dir = tmp_path / "mask"
    cmt._compute(src, mask_dir)
    mask_file = mask_dir / cmt.SIDE / "S.C._right.nii.gz"
    mask_file.unlink()
    (mask_dir / cmt.SIDE / "S.C._right" / "subB.nii.gz").unlink()

    cmt._compute(src, mask_dir)

    resumed = np.asarray(aims.read(str(mask_file)))
    assert cmt._nonzero(resumed) == cmt._expected_counts(graphs)


# --- REQ-FMEA-BDRABCZUK-3A47A7CF266D: non-integer qc value (HAZ 22E5BB32C4A0) ---------------------------


@QC_VALUE_TASK
@pytest.mark.parametrize("bad_value", ["", "failed"])
def test_qc_value_not_integer_raises_value_error(tmp_path, bad_value):
    """A blank or text qc cell raises ValueError naming its participant_id instead of counting as passing."""
    qc_file = tmp_path / "qc.tsv"
    qc_file.write_text(f"participant_id\tqc\nsub-1\t1\nsub-2\t{bad_value}\nsub-3\t0\n")

    with pytest.raises(ValueError, match="sub-2"):
        fetch_qc_rows(str(qc_file))


# --- REQ-FMEA-BDRABCZUK-C23B55B96701 / 1995EBAE6496: generate_crops -p / -m False (HAZ A5CDC21179A2) ---


@CROPS_FLAGS_TASK
def test_generate_crops_p_false_applies_the_mask(tmp_path):
    """-p False reads as False: no_mask stays off, so the mask is applied."""
    params = gc.parse_args(["-o", str(tmp_path), "-p", "False"])
    assert params["no_mask"] is False


@CROPS_FLAGS_TASK
def test_generate_crops_m_false_does_not_combine(tmp_path):
    """-m False reads as False: the masks are not combined."""
    params = gc.parse_args(["-o", str(tmp_path), "-m", "False"])
    assert params["combine_type"] is False


# --- REQ-FMEA-BDRABCZUK-DD9EF1CA7323: stack checks under python -O (HAZ 73CF0F03F827) -------------------


_STACK_CHECK_SCRIPT = """
import sys
import numpy as np
import pandas as pd
from cortical_tiles.brainvisa.utils.crop_subjects import quality_checks
crop_dir = sys.argv[1]
np.save(f"{crop_dir}/Lskeleton.npy", np.zeros((2, 3, 3, 3, 1)))
np.save(f"{crop_dir}/Llabel.npy", np.zeros((1, 3, 3, 3, 1)))
pd.DataFrame({"Subject": ["a", "b"]}).to_csv(f"{crop_dir}/Lskeleton_subject.csv", index=False)
pd.DataFrame({"Subject": ["a"]}).to_csv(f"{crop_dir}/Llabel_subject.csv", index=False)
quality_checks(crop_dir, "L")
"""


@CROPS_FLAGS_TASK
def test_stack_check_raises_value_error_under_python_O(tmp_path):
    """Skeleton and foldlabel stacks of different shapes stop the step with ValueError, also under -O."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_DIR), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-O", "-c", _STACK_CHECK_SCRIPT, str(tmp_path)],
        cwd=str(REPO_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode != 0, result.stdout
    assert "ValueError" in result.stderr, result.stderr[-2000:]


# --- REQ-FMEA-BDRABCZUK-B4E66273E163: default skel_seed 42 (HAZ 41C974DE9CD1) ----------------------------


@SKEL_SEED_TASK
def test_resample_files_api_seeds_skeleton_with_42(tmp_path, monkeypatch):
    """resample_files without skel_seed hands seed 42 to the skeleton resampler."""
    seen = {}

    class _Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def compute(self, nb_subjects):  # noqa: V105 - called by resample_files
            seen["nb_subjects"] = nb_subjects

    monkeypatch.setattr(rf, "SkeletonResampler", _Recorder)
    rf.resample_files(
        src_dir=str(tmp_path / "src"),
        input_type="skeleton",
        resampled_dir=str(tmp_path / "out"),
        transform_dir=str(tmp_path / "trm"),
        side="L",
    )
    assert seen["srand"] == 42


@SKEL_SEED_TASK
def test_resample_files_cli_seeds_skeleton_with_42(tmp_path):
    """The resample_files command line without --skel_seed gives skel_seed 42."""
    params = rf.parse_args(["-o", str(tmp_path)])
    assert params["skel_seed"] == 42


# --- REQ-FMEA-BDRABCZUK-162800A36FF0 / BC0744E9912C / 333C0CC7F499: distance maps (HAZ F0C7, E90B) ------


@DISTMAP_TASK
def test_write_distance_map_two_scans_of_one_subject_get_two_maps(tmp_path):
    """Two skeleton files sharing their first 6-digit run (two sessions) give two distance maps."""
    src = tmp_path / "skeletons"
    tgt = tmp_path / "distmaps"
    src.mkdir()
    tgt.mkdir()
    for seed, name in enumerate(("Rskeleton_100206_ses-1.nii.gz", "Rskeleton_100206_ses-2.nii.gz")):
        _write_volume(src / name, _skeleton_array(seed))

    wdm.loop_over_directory(str(src), str(tgt), njobs=1)

    maps = sorted(p.name for p in tgt.glob("*.nii.gz"))
    assert len(maps) == 2, maps


@DISTMAP_TASK
def test_vip_distance_map_failure_raises_naming_the_skeleton(tmp_path):
    """VipDistanceMap fails on a missing skeleton file: write_distance_map raises, naming that file."""
    skeleton = tmp_path / "Rskeleton_123456.nii.gz"
    (tmp_path / "tgt").mkdir()

    with pytest.raises(Exception, match="Rskeleton_123456"):
        wdm.skel_2_distMap(str(skeleton), str(tmp_path / "tgt"))


@DISTMAP_TASK
def test_chamfer_distance_map_failure_raises_naming_the_skeleton(tmp_path):
    """AimsChamferDistanceMap fails on a missing resampled skeleton: the function raises, naming that file."""
    skeleton = tmp_path / "Rresampled_skeleton_s1.nii.gz"

    with pytest.raises(Exception, match="Rresampled_skeleton_s1"):
        distmap.generate_distmap_from_resampled_skeleton(str(skeleton), str(tmp_path / "Rdistmap_s1.nii.gz"))


# --- REQ-FMEA-BDRABCZUK-D7266DCD883A: remove_ventricle exit status (HAZ 97042BB2A4BA) --------------------


@CTSILENT_TASK
def test_remove_ventricle_exit_status_3_when_a_subject_has_no_output(tmp_path):
    """A subject whose labelled graph is missing gets no output volume: the command ends with exit status 3."""
    side_dir = tmp_path / "src" / "L"
    side_dir.mkdir(parents=True)
    _write_volume(side_dir / "Lskeleton_generated_s01.nii.gz", _skeleton_array())
    (tmp_path / "morpho").mkdir()

    with pytest.raises(SystemExit) as exit_info:
        rv.main(
            [
                "-s",
                str(tmp_path / "src"),
                "-o",
                str(tmp_path / "out"),
                "-m",
                str(tmp_path / "morpho"),
                "-p",
                "folds",
                "-f",
                "skeleton_generated_",
                "-e",
                "skeleton_generated_without_ventricle_",
                "-i",
                "L",
            ]
        )
    assert exit_info.value.code == 3


# --- REQ-FMEA-BDRABCZUK-BA9F49CD739C / 4A354C0D6753: stack files (HAZ DD0DAD267C81, B357F3457145) --------


@pytest.fixture
def crop_folder(tmp_path):
    """<tmp>/crops/<s>_cropped_skeleton.nii.gz for s1, s2; returns (crop dir, target dir)."""
    crop_dir = tmp_path / "crops"
    crop_dir.mkdir()
    for seed, subject in enumerate(("s1", "s2")):
        _write_volume(crop_dir / f"{subject}_cropped_skeleton.nii.gz", _skeleton_array(seed))
    tgt = tmp_path / "stacks"
    tgt.mkdir()
    return crop_dir, tgt


@STACKS_TASK
def test_save_to_numpy_writes_sub_id_per_stack(crop_folder):
    """The subject ids of the Lskeleton stack go to Lskeleton_sub_id.npy, in row order."""
    crop_dir, tgt = crop_folder

    sd.save_to_numpy(str(crop_dir), str(tgt), "Lskeleton")

    sub_id_file = tgt / "Lskeleton_sub_id.npy"
    assert sub_id_file.is_file()
    assert np.load(sub_id_file).tolist() == ["s1", "s2"]


@STACKS_TASK
def test_failed_stack_write_keeps_the_subject_csv(crop_folder, monkeypatch):
    """The .npy write of a stack fails: the subject CSV of that stack keeps its earlier content."""
    crop_dir, tgt = crop_folder
    csv_file = tgt / "Lskeleton_subject.csv"
    csv_file.write_text("Subject\nold\n")
    real_save = np.save

    def failing_save(file, arr, *args, **kwargs):
        if np.asarray(arr).ndim >= 4:
            raise OSError("disk full")
        return real_save(file, arr, *args, **kwargs)

    monkeypatch.setattr(sd.np, "save", failing_save)
    with pytest.raises(OSError, match="disk full"):
        sd.save_to_numpy(str(crop_dir), str(tgt), "Lskeleton")

    assert csv_file.read_text() == "Subject\nold\n"


# --- REQ-FMEA-BDRABCZUK-6870DEADC98F: empty crop and earlier region runs (HAZ F3C313C6B77A) --------------


@STACKS_TASK
def test_empty_crop_leaves_regions_of_earlier_runs(tmp_path, monkeypatch):
    """A subject skip-listed for an empty crop in a run of region S.Or. leaves the stack of region S.C., cropped earlier."""
    out = tmp_path / "out"
    config = {"output_dir": str(out), "masks_version": "v1", "out_voxel_size": 2.0, "no_mask": False}
    earlier = Path(crop_region_dir(config, "S.C."))
    earlier.mkdir(parents=True)
    np.save(earlier / "Lskeleton.npy", np.ones((2, 2, 2, 2, 1)))
    pd.DataFrame({"Subject": ["a", "b"]}).to_csv(earlier / "Lskeleton_subject.csv", index=False)

    class _Runner:
        def __init__(self, *_args):
            pass

        def run(self, *_args):
            record_skip(str(out), "L", "generate_crops", "b", EmptyCropError("empty crop"))
            return set()

    monkeypatch.setattr(gsr, "RegionPipelineRunner", _Runner)
    gsr._run_regions(config, ["S.Or."], ["L"], ["skeleton"], 1)

    assert pd.read_csv(earlier / "Lskeleton_subject.csv", dtype=str)["Subject"].tolist() == ["a"]


# --- REQ-FMEA-BDRABCZUK-327C3E0F6127 / 413C806EED2B: transient skip entries (HAZ 1525CE7F14A0) -----------


@SKIP_RETRY_TASK
def test_oserror_skip_entry_is_retried(tmp_path):
    """A subject skip-listed for an OSError (NFS stale handle) is processed again on the next run."""
    record_skip(str(tmp_path), "L", "resample_files", "s1", OSError(116, "Stale file handle"))
    assert "s1" not in load_skipped(str(tmp_path), "L")


@SKIP_RETRY_TASK
def test_memoryerror_skip_entry_is_retried(tmp_path):
    """A subject skip-listed for a MemoryError is processed again on the next run."""
    record_skip(str(tmp_path), "L", "resample_files", "s1", MemoryError("worker out of memory"))
    assert "s1" not in load_skipped(str(tmp_path), "L")


# --- REQ-FMEA-BDRABCZUK-86895C0FF602: relabelled foldlabel voxels (HAZ B1A4E4058F69) ---------------------


@RELABEL_TASK
def test_foldlabel_relabelling_written_to_tsv(tmp_path):
    """Two skeleton voxels without a foldlabel are relabelled: a TSV row names s1 and 2 voxels."""
    side = "R"
    skeleton = np.zeros((10, 11, 12, 1), dtype=np.int16)
    foldlabel = np.zeros_like(skeleton)
    for value, voxel in enumerate([(2, 2, 2), (2, 2, 3), (5, 6, 7), (8, 8, 8)], start=1001):
        skeleton[voxel + (0,)] = 60
        foldlabel[voxel + (0,)] = value
    foldlabel[2, 2, 3, 0] = 0
    foldlabel[8, 8, 8, 0] = 0
    src = tmp_path / "src" / f"{side}_before_masking"
    skel = tmp_path / "skel" / side
    masked = tmp_path / "masked"
    src.mkdir(parents=True)
    skel.mkdir(parents=True)
    (masked / side).mkdir(parents=True)
    _write_volume(src / f"{side}resampled_foldlabel_s1.nii.gz", foldlabel)
    _write_volume(skel / f"{side}resampled_skeleton_s1.nii.gz", skeleton)
    masker = mrf.FoldLabelMasker(
        src_dir=str(tmp_path / "src"),
        skeleton_dir=str(tmp_path / "skel"),
        masked_dir=str(masked),
        side=side,
        parallel=False,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        masker.mask_one_file("s1")

    rows = [line.split("\t") for tsv in masked.rglob("*.tsv") for line in tsv.read_text().splitlines()]
    assert any("s1" in row and "2" in row for row in rows), rows


# --- REQ-FMEA-BDRABCZUK-332DDA7A83C9 / DCD301715829: graph-step outputs (HAZ 9BF8738F60CA) ---------------


@pytest.fixture
def skeleton_step(tmp_path):
    graph = tmp_path / "src" / "sub01" / "Lsub01.arg"
    graph.parent.mkdir(parents=True)
    graph.write_text("")
    step = GraphConvert2Skeleton(
        src_dir=str(tmp_path / "src"),
        skeleton_dir=str(tmp_path / "skeletons"),
        side="L",
        junction="thin",
        parallel=False,
        path_to_graph=None,
        bids=False,
        qc_path="",
        njobs=1,
        skip_dir=str(tmp_path / "skip"),
    )
    return step, str(graph), step.get_output_filename("sub01", str(graph))


@CTSTALE_TASK
def test_graph_newer_than_output_is_converted_again(skeleton_step, monkeypatch):
    """The graph changed after its skeleton was written: the graph step converts it again."""
    step, graph, output = skeleton_step
    Path(output).write_bytes(b"old skeleton")
    os.utime(output, (1_000_000_000, 1_000_000_000))
    os.utime(graph, (2_000_000_000, 2_000_000_000))
    converted = []
    monkeypatch.setattr(step, "convert", lambda graph_file, output_file: converted.append(graph_file))

    step.convert_graphs("sub01", [graph])

    assert converted == [graph]


@CTSTALE_TASK
def test_failed_conversion_leaves_no_output(skeleton_step, monkeypatch):
    """A conversion killed after a partial write leaves no skeleton file behind."""
    step, graph, output = skeleton_step

    def failing_convert(graph_file, output_file):
        Path(output_file).write_bytes(b"partial")
        raise RuntimeError("conversion killed")

    monkeypatch.setattr(step, "convert", failing_convert)

    step.convert_graphs("sub01", [graph])

    assert not os.path.exists(output)


# --- REQ-FMEA-BDRABCZUK-C384D634ABB1 / 519EC7503DF6: QC and graph path precedence (HAZ AF8FC4DD348D) -----


_CONFIG = {
    "masks_version": "canonical_25",
    "path_to_graph": "cfg/graph",
    "skel_qc_path": "cfg/qc.tsv",
    "output_dir": "/cfg/out",
}


def _run_sulcal_regions(tmp_path, monkeypatch, config, **overrides):
    """Runs generate_sulcal_regions on a dataset holding config; returns the configs run_with_params received."""
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "pipeline_loop_2mm.json").write_text(json.dumps(config))
    calls = []
    monkeypatch.setattr(gsr, "run_with_params", lambda cfg: calls.append(dict(cfg)))
    kwargs = {
        "regions": ["S.Or."],
        "sides": ["R"],
        "input_types": ["skeleton"],
        "path_dataset": str(dataset),
        "verbose": "",
        "output_dir": str(tmp_path / "out"),
        "path_to_graph": "",
        "sk_qc_path": "",
        "njobs": 1,
    }
    kwargs.update(overrides)
    gsr.generate_sulcal_regions(**kwargs)
    return calls


@CTOPTS_TASK
def test_missing_sk_qc_path_keeps_config_value(tmp_path, monkeypatch):
    """No --sk_qc_path: the run keeps the skel_qc_path of the JSON configuration (QC stays on)."""
    calls = _run_sulcal_regions(tmp_path, monkeypatch, _CONFIG)
    assert calls[0]["skel_qc_path"] == "cfg/qc.tsv"


@pytest.mark.parametrize(
    "argument, key, value",
    [
        ("path_to_graph", "path_to_graph", "arg/graph"),
        ("sk_qc_path", "skel_qc_path", "arg/qc.tsv"),
    ],
)
def test_given_graph_and_qc_paths_win_beside_local_values(tmp_path, monkeypatch, argument, key, value):
    """REQ-FMEA-BDRABCZUK-519EC7503DF6: a '$local' output_dir in the configuration -> a given graph or QC path still
    replaces the literal value."""
    config = dict(_CONFIG, output_dir="$local")
    calls = _run_sulcal_regions(tmp_path, monkeypatch, config, **{argument: value})
    assert calls[0][key] == value
