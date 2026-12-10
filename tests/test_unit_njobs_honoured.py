"""A requested job count reaches the worker pool of each parallel step (TASK-NJOBS-BDRABCZUK-A33B68936CE7).

DEF-NJOBS-BDRABCZUK-7C1F692650B2: most cortical_tiles parallel steps called define_njobs() with no argument, so a
requested job count was ignored and min(cpu - 2, 22) workers were spawned; the region run forwarded the count to
two steps only; remove_hull had its own uncapped define_njobs; generate_distmaps hard-coded 20 workers; the
standalone command lines had no --njobs option.

No pool is started: the ``pool`` fixture replaces ``p_map`` and ``pqdm`` in each step module (and in
utils/parallel.py) by a recorder of the worker count, which then raises _MapReached so that the step stops there.
The CPU count is fixed at 40 through utils/parallel.py's ``cpu_count`` (and remove_hull's own import), so the
default worker count is max(1, min(40 - 2, 22)) = 22. Inputs are empty or tiny synthetic files in pytest tmp dirs.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from cortical_tiles.brainvisa import add_left_and_right_volumes as alr
from cortical_tiles.brainvisa import generate_crops as gc
from cortical_tiles.brainvisa import generate_distmaps as gd
from cortical_tiles.brainvisa import generate_foldlabels as gf
from cortical_tiles.brainvisa import generate_ICBM2009c_transforms as gt
from cortical_tiles.brainvisa import generate_one_sulcal_region as gosr
from cortical_tiles.brainvisa import generate_skeletons as gs
from cortical_tiles.brainvisa import mask_resampled_foldlabels as mrf
from cortical_tiles.brainvisa import remove_ventricle as rv
from cortical_tiles.brainvisa import resample_files as rf
from cortical_tiles.brainvisa.utils import parallel
from cortical_tiles.brainvisa.utils import remove_hull as rh
from cortical_tiles.brainvisa.utils import write_distance_map as wdm
from tests import test_unit_generate_crops as crops_tests
from tests import test_unit_generate_one_sulcal_region as region_tests
from tests import test_unit_generate_one_sulcal_region_graphs as region_graph_tests

SIDE = "R"
SUBJECT = "s01"
REQUESTED = 3
CPUS = 40
DEFAULT_WORKERS = 22  # max(1, min(CPUS - 2, 22))

MAP_MODULES = (gs, gf, gt, rf, mrf, gc, gd, alr, rv, rh, wdm, parallel)

# The real step functions, kept before the `calls` fixture replaces them, for their signatures.
REAL_STEPS = {name: getattr(gosr, name) for name in region_tests.STEP_FUNCTIONS}

# Fixtures of the region run tests: every step function replaced by a recorder, and the regions json.
calls = region_tests.calls
regions_json = region_graph_tests.regions_json


class _MapReached(Exception):
    """Raised by the recorded parallel map: the step reached its worker pool."""


@pytest.fixture
def pool(monkeypatch):
    """Records the worker count each p_map or pqdm call asks for, then stops the step; CPU count fixed at 40."""
    counts = []

    def p_map(*_, **kwargs):
        counts.append(kwargs.get("num_cpus"))
        raise _MapReached

    def pqdm(*args, **kwargs):
        # pqdm(array, function, n_jobs, ...): n_jobs is the third positional argument or a keyword.
        counts.append(kwargs.get("n_jobs", args[2] if len(args) > 2 else None))
        raise _MapReached

    for module in MAP_MODULES:
        monkeypatch.setattr(module, "p_map", p_map, raising=False)
        monkeypatch.setattr(module, "pqdm", pqdm, raising=False)
    monkeypatch.setattr(parallel, "cpu_count", lambda: CPUS)
    monkeypatch.setattr(rh, "cpu_count", lambda: CPUS, raising=False)
    return counts


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


# --- Synthetic inputs: each layout returns the paths its step reads and writes --------------------------------------


def _graph_layout(tmp_path):
    """One subject folder of a Morphologist root; the recorded map stops the step before any graph is read."""
    (tmp_path / "graphs" / "sub01").mkdir(parents=True)
    return {"src": str(tmp_path / "graphs"), "out": str(tmp_path / "out")}


def _skeleton_layout(tmp_path):
    _touch(tmp_path / "skel" / SIDE / f"{SIDE}skeleton_generated_{SUBJECT}.nii.gz")
    (tmp_path / "morpho").mkdir()
    return {
        "src": str(tmp_path / "skel"),
        "out": str(tmp_path / "out"),
        "transforms": str(tmp_path / "transforms"),
        "morpho": str(tmp_path / "morpho"),
    }


def _foldlabel_layout(tmp_path):
    _touch(tmp_path / "labels" / f"{SIDE}_before_masking" / f"{SIDE}resampled_foldlabel_{SUBJECT}.nii.gz")
    return {"src": str(tmp_path / "labels"), "skeletons": str(tmp_path / "skel")}


def _crop_layout(tmp_path):
    """S.C. mask and one resampled skeleton, tiny real volumes (crops compute their mask before the map)."""
    mask = np.zeros(crops_tests.SHAPE, dtype=np.int16)
    mask[2:5, 3:7, 4:9, 0] = 1
    (tmp_path / "mask" / SIDE).mkdir(parents=True)
    crops_tests._write_volume(tmp_path / "mask" / SIDE / "S.C._right.nii.gz", mask)
    (tmp_path / "skel" / SIDE).mkdir(parents=True)
    crops_tests._write_volume(
        tmp_path / "skel" / SIDE / f"{SIDE}resampled_skeleton_{SUBJECT}.nii.gz", crops_tests._source(0)
    )
    return {"src": str(tmp_path / "skel"), "out": str(tmp_path / "crops"), "mask": str(tmp_path / "mask")}


def _left_right_layout(tmp_path):
    for side in ("L", "R"):
        _touch(tmp_path / "skel" / side / f"{side}resampled_skeleton_{SUBJECT}.nii.gz")
    return {"src": str(tmp_path / "skel")}


def _crops_dir_layout(tmp_path):
    _touch(tmp_path / "crops" / f"{SIDE}crops" / "123456_cropped_skeleton.nii.gz")
    return {"src": str(tmp_path / "crops"), "out": str(tmp_path / "meshes")}


def _distance_map_layout(tmp_path):
    _touch(tmp_path / "skel" / "Rskeleton_generated_123456.nii.gz")
    return {"src": str(tmp_path / "skel"), "out": str(tmp_path / "distmaps")}


# --- Steps: the function call (keyword arguments added to it) and the command line of each step -------------------


@dataclass(frozen=True)
class Step:
    name: str
    layout: Callable
    call: Callable  # (paths, **job_count) -> runs the step function or method
    module: object = None  # module whose main(argv) runs the step's command line
    argv: Callable = None  # paths -> command line arguments, without --njobs


REGION_STEPS = [
    Step(
        "generate_skeletons",
        _graph_layout,
        lambda p, **kw: gs.generate_skeletons(src_dir=p["src"], skeleton_dir=p["out"], side=SIDE, parallel=True, **kw),
        gs,
        lambda p: ["-s", p["src"], "-o", p["out"], "-i", SIDE, "-a"],
    ),
    Step(
        "generate_foldlabels",
        _graph_layout,
        lambda p, **kw: gf.generate_foldlabels(
            src_dir=p["src"], foldlabel_dir=p["out"], side=SIDE, parallel=True, **kw
        ),
        gf,
        lambda p: ["-s", p["src"], "-o", p["out"], "-i", SIDE, "-a"],
    ),
    Step(
        "generate_ICBM2009c_transforms",
        _graph_layout,
        lambda p, **kw: gt.generate_ICBM2009c_transforms(
            src_dir=p["src"], transform_dir=p["out"], side=SIDE, parallel=True, **kw
        ),
        gt,
        lambda p: ["-s", p["src"], "-o", p["out"], "-i", SIDE, "-a"],
    ),
    Step(
        "resample_files",
        _skeleton_layout,
        lambda p, **kw: rf.resample_files(
            src_dir=p["src"],
            input_type="skeleton",
            resampled_dir=p["out"],
            transform_dir=p["transforms"],
            side=SIDE,
            out_voxel_size=2.0,
            parallel=True,
            **kw,
        ),
        rf,
        lambda p: [
            "-s",
            p["src"],
            "-y",
            "skeleton",
            "-o",
            p["out"],
            "-t",
            p["transforms"],
            "-i",
            SIDE,
            "-x",
            "2",
            "-a",
        ],
    ),
    Step(
        "mask_foldlabel_files",
        _foldlabel_layout,
        lambda p, **kw: mrf.mask_foldlabel_files(
            src_dir=p["src"], skeleton_dir=p["skeletons"], masked_dir=p["src"], side=SIDE, parallel=True, **kw
        ),
        mrf,
        lambda p: ["-s", p["src"], "-k", p["skeletons"], "-o", p["src"], "-i", SIDE, "-a"],
    ),
    Step(
        "generate_crops",
        _crop_layout,
        lambda p, **kw: gc.generate_crops(
            src_dir=p["src"],
            input_type="skeleton",
            crop_dir=p["out"],
            mask_dir=p["mask"],
            side=SIDE,
            list_sulci=["S.C."],
            threshold=0,
            dilation=2,
            parallel=True,
            **kw,
        ),
        gc,
        lambda p: [
            "-s",
            p["src"],
            "-y",
            "skeleton",
            "-o",
            p["out"],
            "-k",
            p["mask"],
            "-u",
            "S.C.",
            "-i",
            SIDE,
            "-t",
            "0",
            "-d",
            "2",
            "-a",
        ],
    ),
    Step(
        "generate_distmaps",
        _skeleton_layout,
        lambda p, **kw: gd.generate_distmaps(
            src_dir=p["src"],
            distmaps_dir=p["out"],
            side=SIDE,
            parallel=True,
            resampled_skel=False,
            number_subjects="all",
            **kw,
        ),
        gd,
        lambda p: ["-s", p["src"], "-o", p["out"], "-i", SIDE, "-a"],
    ),
]

STANDALONE_STEPS = [
    Step(
        "add_left_and_right_volumes",
        _left_right_layout,
        lambda p, **kw: alr.add_left_and_right_volumes(src_dir=p["src"], parallel=True, **kw),
        alr,
        lambda p: ["-s", p["src"], "-a"],
    ),
    Step(
        "remove_ventricle",
        _skeleton_layout,
        lambda p, **kw: rv.remove_ventricle(
            src_dir=p["src"], output_dir=p["out"], morpho_dir=p["morpho"], side=SIDE, parallel=True, **kw
        ),
        rv,
        lambda p: ["-s", p["src"], "-o", p["out"], "-m", p["morpho"], "-i", SIDE, "-a"],
    ),
    Step(
        "remove_hull",
        _crops_dir_layout,
        lambda p, **kw: rh.DatasetHullRemoved(src_dir=p["src"], tgt_dir=p["out"], side=SIDE, **kw).create_meshes(),
        rh,
        lambda p: ["-s", p["src"], "-t", p["out"], "-i", SIDE],
    ),
]

WRITE_DISTANCE_MAP = Step(
    "write_distance_map",
    _distance_map_layout,
    lambda p, **kw: wdm.loop_over_directory(p["src"], p["out"], **kw),
)

COMMAND_LINES = REGION_STEPS + STANDALONE_STEPS


def _ids(steps):
    return [step.name for step in steps]


def _workers_of_call(tmp_path, step, **job_count):
    """Runs the step function up to its parallel map, which the `pool` fixture records and stops."""
    paths = step.layout(tmp_path)
    with pytest.raises(_MapReached):
        step.call(paths, **job_count)


def _workers_of_command_line(tmp_path, step, *extra):
    """Runs the step's command line up to its parallel map, which the `pool` fixture records and stops."""
    paths = step.layout(tmp_path)
    with pytest.raises(_MapReached):
        step.module.main([*step.argv(paths), *extra])


# --- REQ: region step functions use a requested job count ------------------------------------------------------------


@pytest.mark.parametrize("step", REGION_STEPS, ids=_ids(REGION_STEPS))
def test_region_step_function_uses_requested_job_count(tmp_path, pool, step):
    """Called in parallel mode with njobs=3, the region step function maps its subjects with 3 workers."""
    _workers_of_call(tmp_path, step, njobs=REQUESTED)

    assert pool == [REQUESTED]


# --- REQ: standalone step functions use a requested job count --------------------------------------------------------

FUNCTION_STEPS = STANDALONE_STEPS + [WRITE_DISTANCE_MAP]


@pytest.mark.parametrize("step", FUNCTION_STEPS, ids=_ids(FUNCTION_STEPS))
def test_standalone_step_uses_requested_job_count(tmp_path, pool, step):
    """Given njobs=3, the standalone step function (remove_hull: DatasetHullRemoved) maps its subjects with 3 workers."""
    _workers_of_call(tmp_path, step, njobs=REQUESTED)

    assert pool == [REQUESTED]


# --- REQ: region step command lines accept --njobs --------------------------------------------------------------------


@pytest.mark.parametrize("step", REGION_STEPS, ids=_ids(REGION_STEPS))
def test_region_step_command_line_uses_njobs(tmp_path, pool, step):
    """main([..., '-a', '--njobs', '3']) of the region step maps its subjects with 3 workers."""
    _workers_of_command_line(tmp_path, step, "--njobs", str(REQUESTED))

    assert pool == [REQUESTED]


# --- REQ: standalone command lines accept --njobs ---------------------------------------------------------------------


@pytest.mark.parametrize("step", STANDALONE_STEPS, ids=_ids(STANDALONE_STEPS))
def test_standalone_command_line_uses_njobs(tmp_path, pool, step):
    """main([..., '--njobs', '3']) of the standalone step (with -a where it has one) maps with 3 workers."""
    _workers_of_command_line(tmp_path, step, "--njobs", str(REQUESTED))

    assert pool == [REQUESTED]


# --- REQ: the region run forwards the job count to its steps ---------------------------------------------------------

# (input_type, step) pairs of a 2 mm region run: each step runs for at least one of the three input types.
REGION_RUNS = [
    ("skeleton", "generate_skeletons"),
    ("foldlabel", "generate_foldlabels"),
    ("skeleton", "generate_ICBM2009c_transforms"),
    ("skeleton", "resample_files"),
    ("foldlabel", "mask_foldlabel_files"),
    ("skeleton", "generate_crops"),
    ("distmap", "generate_distmaps"),
]


@pytest.mark.parametrize(("input_type", "step"), REGION_RUNS)
def test_region_run_passes_job_count_to_step(tmp_path, regions_json, calls, input_type, step):
    """run_with_params with params['njobs'] == 7 calls the step with njobs=7, a keyword the real step accepts.

    Only the njobs keyword is checked against the real signature: the region run hands generate_distmaps an
    nb_subjects keyword its signature (number_subjects) does not have, which is outside this Task.
    """
    params = region_graph_tests._params(tmp_path, regions_json, input_type)
    params["njobs"] = 7

    gosr.run_with_params(params)

    (kwargs,) = [kwargs for called, kwargs in calls if called == step]
    assert kwargs.get("njobs") == 7
    assert "njobs" in inspect.signature(REAL_STEPS[step]).parameters


# --- REQ: default worker count of the command lines without --njobs --------------------------------------------------


@pytest.mark.parametrize("step", COMMAND_LINES, ids=_ids(COMMAND_LINES))
def test_command_line_without_njobs_uses_default_worker_count(tmp_path, pool, step):
    """Without --njobs, on 40 CPUs, the step's command line (with -a where it has one) maps with 22 workers."""
    _workers_of_command_line(tmp_path, step)

    assert pool == [DEFAULT_WORKERS]


# --- REQ: default worker count of write_distance_map without a job count ---------------------------------------------


def test_write_distance_map_without_job_count_uses_default_worker_count(tmp_path, pool):
    """loop_over_directory(src, tgt), on 40 CPUs, maps its subjects with 22 workers."""
    _workers_of_call(tmp_path, WRITE_DISTANCE_MAP)

    assert pool == [DEFAULT_WORKERS]
