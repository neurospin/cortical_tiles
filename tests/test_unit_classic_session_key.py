"""Unit tests for the classic session key of a graph below a ses- folder (TASK-CTKEY-BDRABCZUK-045E222F2A36).

Pipeline Defect DEF-ARGDISC-BDRABCZUK-76462E059A14: outside BIDS mode, sub-X/ses-1/anat/t1mri/default_acquisition/...
and sub-X/ses-2/anat/t1mri/default_acquisition/... both got the key sub-X, so the pipeline dropped the second session
with no message.

User decision of 2026-12-21 15:37: with a session folder above t1mri the key is <sub>_<ses>_<acq> (the session folder
name before the acquisition folder name, BIDS entity order); a tree without a session folder keeps today's key. A
ses- folder is a folder whose name starts with ``ses-``; the session part is the last such folder above the last t1mri
folder. An acquisition folder is a folder right below the last t1mri folder whose name is none of
NO_ACQUISITION_FOLDERS.

Synthetic path strings only: no file is read, no DEMO01 or UK Biobank data.
"""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cortical_tiles.brainvisa.utils.skip_list import find_subject_of, session_key

SUBJECT = "sub-ctkey_01"
CLASSIC_SUBJECT = "subj01"
TAIL = "default_analysis/folds/3.1/default_session_auto/L{subject}_default_session_auto.arg"
MORPHOLOGIST_FOLDERS = ("default_acquisition", "default_analysis", "folds", "registration", "segmentation")


def _graph(prefix, subject=SUBJECT):
    """Returns the left graph path of ``subject`` below the folder path ``prefix``."""
    return f"{prefix}/" + TAIL.format(subject=subject)


# --- REQ-CTKEY-BDRABCZUK-E212EC87EC2C: ses- folder and acquisition folder --------------------------------------------


@pytest.mark.parametrize(
    ("graph_file", "expected"),
    [
        (_graph(f"/data/{SUBJECT}/ses-1/anat/t1mri/3TV0"), f"{SUBJECT}_ses-1_3TV0"),
        (_graph(f"/data/{SUBJECT}/ses-2/t1mri/3TV5"), f"{SUBJECT}_ses-2_3TV5"),
        (_graph("ses-1/anat/t1mri/3TV0"), f"{SUBJECT}_ses-1_3TV0"),
        (_graph(f"/data/ses-study/{SUBJECT}/ses-2/anat/t1mri/3TV0"), f"{SUBJECT}_ses-2_3TV0"),
        (_graph(f"/data/{SUBJECT}/ses-1/t1mri/ses-9"), f"{SUBJECT}_ses-1_ses-9"),
    ],
    ids=[
        "ses-anat-t1mri",
        "ses-directly-above-t1mri",
        "relative-to-subject",
        "last-ses-folder-wins",
        "ses-acquisition",
    ],
)
def test_classic_key_of_session_folder_and_acquisition_folder(graph_file, expected):
    """REQ-CTKEY-BDRABCZUK-E212EC87EC2C: the subject, '_', the last ses- folder above t1mri, '_' and the acquisition."""
    assert session_key(SUBJECT, graph_file, False) == expected


# --- REQ-CTKEY-BDRABCZUK-FE6A6BD43D6F: ses- folder and no acquisition folder -----------------------------------------


@pytest.mark.parametrize(
    "graph_file",
    [
        *(_graph(f"/data/{SUBJECT}/ses-1/anat/t1mri/{folder}") for folder in MORPHOLOGIST_FOLDERS),
        f"/data/{SUBJECT}/ses-1/anat/t1mri/L{SUBJECT}.arg",
        f"/data/ses-study/{SUBJECT}/ses-1/anat/t1mri/default_acquisition/L{SUBJECT}.arg",
    ],
    ids=[*MORPHOLOGIST_FOLDERS, "graph-directly-in-t1mri", "last-ses-folder-wins"],
)
def test_classic_key_of_session_folder_without_acquisition_folder(graph_file):
    """REQ-CTKEY-BDRABCZUK-FE6A6BD43D6F: no acquisition folder below t1mri: the subject, '_' and the ses- folder."""
    assert session_key(SUBJECT, graph_file, False) == f"{SUBJECT}_ses-1"


# --- REQ-CTKEY-BDRABCZUK-66E37BED47F0: trees without a ses- folder keep the key of commit b5125dc ---------------------

# Golden table, written by hand from the live classic key Requirements (49C866A89A6A, 60B3DCD17BF2, 6E1CD3D0CAC5,
# 63707D8BF978) and checked against cortical_tiles commit b5125dc: (subject, graph file, key).
UNCHANGED_KEYS = [
    (CLASSIC_SUBJECT, _graph(f"/data/{CLASSIC_SUBJECT}/t1mri/3TV0", CLASSIC_SUBJECT), "subj01_3TV0"),
    (CLASSIC_SUBJECT, _graph("t1mri/3TV5", CLASSIC_SUBJECT), "subj01_3TV5"),
    (CLASSIC_SUBJECT, _graph(f"/data/t1mri/{CLASSIC_SUBJECT}/t1mri/3TV0", CLASSIC_SUBJECT), "subj01_3TV0"),
    *(
        (CLASSIC_SUBJECT, _graph(f"/data/{CLASSIC_SUBJECT}/t1mri/{folder}", CLASSIC_SUBJECT), "subj01")
        for folder in MORPHOLOGIST_FOLDERS
    ),
    (CLASSIC_SUBJECT, f"/data/{CLASSIC_SUBJECT}/t1mri/L{CLASSIC_SUBJECT}.arg", "subj01"),
    (CLASSIC_SUBJECT, f"/data/{CLASSIC_SUBJECT}/folds/3.1/L{CLASSIC_SUBJECT}.arg", "subj01"),
    (CLASSIC_SUBJECT, _graph(f"/data/{CLASSIC_SUBJECT}/t1mri/ses-2", CLASSIC_SUBJECT), "subj01_ses-2"),
    (CLASSIC_SUBJECT, _graph(f"/data/{CLASSIC_SUBJECT}/t1mri/3TV0/ses-1", CLASSIC_SUBJECT), "subj01_3TV0"),
    (CLASSIC_SUBJECT, _graph(f"/data/houses-1/{CLASSIC_SUBJECT}/t1mri/3TV0", CLASSIC_SUBJECT), "subj01_3TV0"),
    (CLASSIC_SUBJECT, _graph(f"/data/{CLASSIC_SUBJECT}/myses-1/t1mri/default_acquisition", CLASSIC_SUBJECT), "subj01"),
    (CLASSIC_SUBJECT, _graph(f"/data/{CLASSIC_SUBJECT}/ses1/t1mri/3TV0", CLASSIC_SUBJECT), "subj01_3TV0"),
    (CLASSIC_SUBJECT, _graph(f"/data/{CLASSIC_SUBJECT}/Ses-1/t1mri/3TV0", CLASSIC_SUBJECT), "subj01_3TV0"),
    (SUBJECT, _graph(f"/data/{SUBJECT}/anat/t1mri/default_acquisition"), SUBJECT),
    (SUBJECT, _graph(f"/data/{SUBJECT}/anat/t1mri/3TV0"), f"{SUBJECT}_3TV0"),
]


@pytest.mark.parametrize(("subject", "graph_file", "expected"), UNCHANGED_KEYS)
def test_classic_key_without_session_folder_is_unchanged(subject, graph_file, expected):
    """REQ-CTKEY-BDRABCZUK-66E37BED47F0: no ses- folder above the last t1mri folder: the key of commit b5125dc (guard)."""
    assert session_key(subject, graph_file, False) == expected


# --- REQ-CTKEY-BDRABCZUK-C11FF2415EE7: two ses- folders, two keys (property) -----------------------------------------

LABEL = st.text(alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")), min_size=1, max_size=8)
BELOW_T1MRI = st.one_of(st.sampled_from(MORPHOLOGIST_FOLDERS), st.just(None), LABEL.map(lambda name: f"3TV{name}"))


def _session_graph(session, below):
    """Returns a graph path of SUBJECT in the ses- folder ``session``, with ``below`` right below t1mri (or none)."""
    t1mri = f"/data/{SUBJECT}/{session}/anat/t1mri"
    return f"{t1mri}/L{SUBJECT}.arg" if below is None else _graph(f"{t1mri}/{below}")


@settings(max_examples=100, deadline=None)
@given(labels=st.lists(LABEL, min_size=2, max_size=2, unique=True), first=BELOW_T1MRI, second=BELOW_T1MRI)
def test_classic_keys_of_two_session_folders_differ(labels, first, second):
    """REQ-CTKEY-BDRABCZUK-C11FF2415EE7 (property): two ses- folder names without '_' give two different keys."""
    first_key = session_key(SUBJECT, _session_graph(f"ses-{labels[0]}", first), False)
    second_key = session_key(SUBJECT, _session_graph(f"ses-{labels[1]}", second), False)

    assert first_key != second_key


# --- REQ-CTKEY-BDRABCZUK-AE427C06BB97: the subject folder owns the new key ------------------------------------------


@pytest.mark.parametrize(
    "graph_file",
    [_graph(f"/data/{SUBJECT}/ses-1/anat/t1mri/3TV0"), _graph(f"/data/{SUBJECT}/ses-2/anat/t1mri/default_acquisition")],
    ids=["acquisition-folder", "default-acquisition"],
)
def test_subject_folder_owns_session_folder_key(graph_file):
    """REQ-CTKEY-BDRABCZUK-AE427C06BB97: find_subject_of maps the key of a ses- folder graph to its subject (guard)."""
    key = session_key(SUBJECT, graph_file, False)

    assert find_subject_of(key, {SUBJECT}) == SUBJECT
