"""Unit test for get_not_processed_cropped_files with a target directory named with "_cropped" (REQ-CTFAIL-BDRABCZUK-4687BC1E053E).

The subject name of a target file is the file name up to "_cropped". A parent directory whose name
contains "_cropped" must not change it. Inputs are empty placeholder files in a pytest tmp dir.
"""

from cortical_tiles.brainvisa.utils.quality_checks import get_not_processed_cropped_files

SUBJECTS = ("s1", "s2", "s3")


def _dirs(root, tgt_name):
    src = root / "src"
    src.mkdir()
    for subject in SUBJECTS:
        (src / f"resampled_R_{subject}.nii.gz").write_text("")
    tgt = root / tgt_name
    tgt.mkdir()
    for subject in SUBJECTS[:2]:
        (tgt / f"{subject}_cropped.nii.gz").write_text("")
    return src, tgt


def test_unprocessed_subject_found_for_neutral_target_dir(tmp_path):
    """REQ-CTFAIL-BDRABCZUK-4687BC1E053E (control): a plain target dir gives the one missing subject."""
    src, tgt = _dirs(tmp_path, "target")
    result = get_not_processed_cropped_files(str(src), str(tgt))
    assert result == [str(src / "resampled_R_s3.nii.gz")]


def test_unprocessed_subject_found_when_target_dir_name_contains_cropped(tmp_path):
    """REQ-CTFAIL-BDRABCZUK-4687BC1E053E: a target dir named with _cropped gives the same result."""
    src, tgt = _dirs(tmp_path, "run_cropped_2mm")
    result = get_not_processed_cropped_files(str(src), str(tgt))
    assert result == [str(src / "resampled_R_s3.nii.gz")]
