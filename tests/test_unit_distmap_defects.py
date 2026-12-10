"""The distmap path runs (TASK-DISTMAP-BDRABCZUK-F76788C2FE64).

Three Defects found by the NJOBS red pass:

- DEF-DISTMAP-BDRABCZUK-C701B487DEC9: generate_distmaps defaults number_subjects to _ALL_SUBJECTS (-1), and the
  command line turns its default "-n all" into -1 too, but SkelConvert2DistMap.compute hands that value to
  select_subjects, which refuses -1 (ValueError). The two command-line tests pin the behaviour of the NJOBS
  generate_distmaps argv rows (argv without -n).
- DEF-DISTMAP-BDRABCZUK-233616FFD26D: the region run calls generate_distmaps with nb_subjects, a keyword its
  signature (number_subjects) does not have.
- DEF-DISTMAP-BDRABCZUK-FB32EF23193D: write_distance_map.parse_args uses args before assigning it.
- DEF-DISTMAP-BDRABCZUK-C77570792FF5: write_distance_map.skel_2_distMap hard-codes the HCP skeleton and distance map
  paths, so the source and target directories reach the loop and never the conversion.

Recorders replace the distmap functions (they write an empty output file) and the step functions of the region run,
so no volume is processed; everything lives in a pytest tmp dir.
"""

import inspect
import os

import pytest

from cortical_tiles.brainvisa import generate_distmaps as gd
from cortical_tiles.brainvisa import generate_one_sulcal_region as gosr
from cortical_tiles.brainvisa.utils import write_distance_map as wdm
from tests import test_unit_generate_one_sulcal_region as region_tests
from tests import test_unit_generate_one_sulcal_region_graphs as region_graph_tests

SIDE = "R"
SUBJECTS = ("s01", "s02")

# The real loop of write_distance_map, kept before a test replaces it, for its signature.
REAL_LOOP = wdm.loop_over_directory

# Fixtures of the region run tests: every step function replaced by a recorder, and the regions json.
calls = region_tests.calls
regions_json = region_graph_tests.regions_json


@pytest.fixture
def converted(monkeypatch):
    """Replaces the two distmap functions by recorders writing an empty file; returns the distmap files written."""
    written = []

    def _fake(skeleton_file, distmap_file):  # noqa: V107 - skeleton_file keeps the replaced signature
        written.append(distmap_file)
        open(distmap_file, "w").close()

    monkeypatch.setattr(gd, "generate_distmap_from_skeleton_file", _fake)
    monkeypatch.setattr(gd, "generate_distmap_from_resampled_skeleton", _fake)
    return written


def _skeleton_tree(root):
    """Writes <root>/src/R/Rskeleton_generated_<subject>.nii.gz for each subject; returns (src, out)."""
    src = root / "src"
    os.makedirs(src / SIDE)
    for subject in SUBJECTS:
        (src / SIDE / f"{SIDE}skeleton_generated_{subject}.nii.gz").write_bytes(b"")
    return str(src), str(root / "dm")


def _expected_distmaps(out):
    return [f"{out}/{SIDE}/{SIDE}distmap_generated_{subject}.nii.gz" for subject in SUBJECTS]


# --- REQ: generate_distmaps API default subject count -----------------------------------------------------------------


def test_api_default_subject_count_writes_one_distmap_per_skeleton(tmp_path, converted):
    """generate_distmaps(...) without number_subjects writes one distmap for each of the 2 skeleton files."""
    src, out = _skeleton_tree(tmp_path)

    gd.generate_distmaps(src_dir=src, distmaps_dir=out, side=SIDE, parallel=False, resampled_skel=False)

    assert sorted(converted) == _expected_distmaps(out)


# --- REQ: generate_distmaps command line without -n -------------------------------------------------------------------


def test_command_line_without_n_writes_one_distmap_per_skeleton(tmp_path, monkeypatch, converted):
    """main(['-s', src, '-o', out, '-i', 'R']) writes one distmap for each of the 2 skeleton files."""
    src, out = _skeleton_tree(tmp_path)
    monkeypatch.chdir(tmp_path)

    gd.main(["-s", src, "-o", out, "-i", SIDE])

    assert sorted(converted) == _expected_distmaps(out)


# --- REQ: the region run passes the subject count as number_subjects --------------------------------------------------


def test_region_run_passes_subject_count_as_number_subjects(tmp_path, regions_json, calls):
    """run_with_params (input type distmap, nb_subjects 1) calls generate_distmaps with number_subjects=1.

    Every keyword the region run passes must be a parameter of the real generate_distmaps.
    """
    params = region_graph_tests._params(tmp_path, regions_json, "distmap")
    params["nb_subjects"] = 1

    gosr.run_with_params(params)

    (kwargs,) = [kwargs for called, kwargs in calls if called == "generate_distmaps"]
    accepted = set(inspect.signature(gd.generate_distmaps).parameters)
    assert sorted(set(kwargs) - accepted) == []
    assert kwargs.get("number_subjects") == 1


# --- REQ: write_distance_map command line --------------------------------------------------------------------------


def test_write_distance_map_command_line_loops_over_given_dirs(tmp_path, monkeypatch):
    """main(['--src_dir', S, '--tgt_dir', T]) calls loop_over_directory once, with S and T."""
    src = tmp_path / "skeletons"
    tgt = tmp_path / "distance_maps"
    os.makedirs(src)
    os.makedirs(tgt)
    loops = []
    monkeypatch.setattr(wdm, "loop_over_directory", lambda *args, **kwargs: loops.append((args, kwargs)))
    monkeypatch.chdir(tmp_path)

    wdm.main(["--src_dir", str(src), "--tgt_dir", str(tgt)])

    assert len(loops) == 1
    args, kwargs = loops[0]
    received = inspect.signature(REAL_LOOP).bind(*args, **kwargs).arguments
    assert received["src_dir"] == str(src)
    assert received["tgt_dir"] == str(tgt)


# --- REQ: the write_distance_map loop converts the skeletons of S into T ----------------------------------------------

# A fake VipDistanceMap put first on PATH: it only appends "<-i value> <-o value>" to the file named by
# $DISTMAP_CALLS, so no volume is read and nothing is written outside the pytest tmp dir (not even to the
# hard-coded HCP paths of the defect).
FAKE_VIP_DISTANCE_MAP = """#!/bin/sh
while [ $# -gt 0 ]; do
    case "$1" in
        -i) input="$2"; shift ;;
        -o) output="$2"; shift ;;
    esac
    shift
done
printf '%s %s\\n' "$input" "$output" >> "$DISTMAP_CALLS"
"""


def test_distance_map_loop_reads_skeleton_from_src_and_writes_into_tgt(tmp_path, monkeypatch):
    """loop_over_directory(S, T) runs VipDistanceMap once, on the skeleton file in S, with its output file in T."""
    src = tmp_path / "skeletons"
    tgt = tmp_path / "distance_maps"
    os.makedirs(src)
    os.makedirs(tgt)
    skeleton = src / f"{SIDE}skeleton_generated_100206.nii.gz"
    skeleton.write_bytes(b"")
    bin_dir = tmp_path / "bin"
    os.makedirs(bin_dir)
    fake = bin_dir / "VipDistanceMap"
    fake.write_text(FAKE_VIP_DISTANCE_MAP)
    fake.chmod(0o755)
    calls_file = tmp_path / "vip_calls.txt"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("DISTMAP_CALLS", str(calls_file))

    REAL_LOOP(str(src), str(tgt))

    lines = calls_file.read_text().splitlines()
    assert len(lines) == 1
    input_file, output_file = lines[0].split(" ")
    assert input_file == str(skeleton)
    assert os.path.dirname(output_file) == str(tgt)
