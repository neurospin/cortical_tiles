"""
Uses the pipeline on multiple regions and datasets,
for both sides and input type."""

import argparse
import glob
import os
from os.path import basename, join
import json
import sys

from cortical_tiles.brainvisa.utils.crop_subjects import \
    NoValidSubjectError, exclude_empty_crops, mirror_empty_crops
from cortical_tiles.brainvisa.utils import scan_qc
from cortical_tiles.brainvisa.utils.folder import get_nth_parent_dir
from cortical_tiles.brainvisa.utils.skip_list import \
    check_subject_prefixes, clear_skip_list, load_skip_entries, \
    load_skipped, session_key
from cortical_tiles.brainvisa.utils.subjects import is_it_a_subject

from cortical_tiles.brainvisa import exception_handler, subject_cli
from cortical_tiles.brainvisa.subject_graphs import \
    GraphSpec, check_spec_modes, load_graphs_map, prescan_labelling_sets, \
    resolve_subject_graphs, stop_on_several_labelling_sets, \
    stop_on_subject_prefix_collision
from cortical_tiles.config.logs import set_file_logger
from cortical_tiles.config.logs import setup_entry_point_logging
from cortical_tiles.brainvisa.generate_one_sulcal_region import crop_region_dir, run_with_params

# Defines logger
log = set_file_logger(__file__)

# The relative path leads to right outside of cortical_tiles directory and /data/ which is the prefered file architecture for accessing the data
#_PATH_DATASET_ROOT_DEFAULT = os.path.join(get_nth_parent_dir(os.getcwd(), 3), 'data/') #"/neurospin/dico/data/cortical_tiles/current/datasets"
# _DATASETS_DEFAULT = ["UkBioBank40"]
_CORTICAL_TILES_VERSION = "2026"
# Exit codes of the script; 2 is argparse's
_EXIT_NO_VALID_SUBJECT = 1
_EXIT_PARTIAL = 3
_SIDES_DEFAULT = ["L", "R"]
_INPUT_TYPES_DEFAULT = ["skeleton", "foldlabel"]
# Input type whose crop generation was removed; an explicit request is refused
_REMOVED_INPUT_TYPE = "extremities"
_REGIONS_DEFAULT = ["S.C.-sylv.", "S.C.-S.Pe.C.", "S.C.-S.Po.C.",\
            "S.Pe.C.", "S.Po.C.", "S.F.int.-F.C.M.ant.",\
            "S.F.inf.-BROCA-S.Pe.C.inf.", "S.T.s.", "Sc.Cal.-S.Li.",\
            "F.C.M.post.-S.p.C.", "S.T.i.-S.O.T.lat.",\
            "OCCIPITAL", "F.I.P.-F.I.P.Po.C.inf.", "S.F.inter.-S.F.sup.",\
            "S.F.median-S.F.pol.tr.-S.F.sup.", "S.Or.",\
            "S.Or.-S.Olf.", "F.P.O.-S.Cu.-Sc.Cal.",\
            "S.s.P.-S.Pa.int.", "S.T.s.br.",\
            "Lobule_parietal_sup.", "S.F.marginal-S.F.inf.ant.",\
            "F.Coll.-S.Rh.", "S.T.i.-S.T.s.-S.T.pol.",\
            "F.C.L.p.-subsc.-F.C.L.a.-INSULA.", "S.F.int.-S.R.",\
            "S.Call.", "S.Call.-S.s.P.-S.intraCing."\
            ]


def _parse_input_type(value):
    """Return one -y value unchanged, refusing the removed extremities input type.

    Raises argparse.ArgumentTypeError (argparse exits with status 2) for extremities only;
    other values pass through as before.
    """
    if value == _REMOVED_INPUT_TYPE:
        raise argparse.ArgumentTypeError(
            f"input type '{_REMOVED_INPUT_TYPE}' is no longer supported: "
            "its crop generation was removed from cortical_tiles")
    return value


def parse_args(argv):
    """Function parsing command-line arguments
    Args:
        argv: a list containing command line arguments
    Returns:
        params: dictionary with keys: src_dir, tgt_dir, nb_subjects, list_sulci
    """

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        prog=os.path.basename(__file__),
        description='Generates all specified sulcal regions')
    parser.add_argument(
        "-d", "--path_dataset", type=str,
        help='Path where cortical_tiles dataset lie.',
        required=True)
    parser.add_argument(
        "-o", "--output_dir", type=str,
        help="Path where cortical_tiles derivatives will lie." \
        "Default is $DATASET_PATH/derivatives/."
    )
    parser.add_argument(
        "--path_to_graph", type=str, default=None,
        help="Relative path of the graph folder below each subject folder "
             "(legacy glob <subject>/<path_to_graph>/<side>*.arg). "
             "Default: the JSON config's value, else graph discovery "
             "below each subject folder."
    )
    parser.add_argument(
        "--graphs", dest="graphs_file", type=str, default=None,
        help="JSON graphs map file {subject folder name: "
             "{\"L\": [.arg paths], \"R\": [.arg paths]}}; "
             "exclusive with a path_to_graph."
    )
    subject_cli.add_graph_label_option(parser)
    parser.add_argument(
        "--path_sk_with_hull", type=str, default=None,
        help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--sk_qc_path", type=str, default=""
    )
    # parser.add_argument(
    #     "-d", "--datasets", type=str, default=_DATASETS_DEFAULT, nargs='+',
    #     help='Datasets to process. '
    #          'Give all desired datasets one after the other. '
    #          'Example: -d dataset1 dataset2'
    #          'Default is : ' + ' '.join(_DATASETS_DEFAULT))
    parser.add_argument(
        "-i", "--sides", type=str, default=_SIDES_DEFAULT, nargs='+',
        help='Hemisphere side (either L or R). '
             'Gives the desired sides one after the other. '
             'Example: -i L R'
             'Default is : ' + ' '.join(_SIDES_DEFAULT))
    parser.add_argument(
        "-y", "--input_types", type=_parse_input_type, default=_INPUT_TYPES_DEFAULT, nargs='+',
        help='Input types: \'skeleton\', \'foldlabel\'. '
        'Give the desired types one after the other. '
        'Example: -y skeleton foldlabel'
        'Default is : ' + ' '.join(_INPUT_TYPES_DEFAULT))
    parser.add_argument(
        "-r", "--regions", type=str, default=_REGIONS_DEFAULT, nargs='+',
        help='Give desired sulcal regions. '
             'Gives the desired sulcal regions one after the other. '
             'Example: -r S.C.-sylv. S.F.inf.-BROCA-S.Pe.C.inf.'
             'Default is : ' + ' '.join(_REGIONS_DEFAULT))
    parser.add_argument(
        '-v', '--verbose', action='count', default=0,
        help='Verbose mode: '
             'If no option is provided then logging.INFO is selected. '
             'If one option -v (or -vv) or more is provided '
             'then logging.DEBUG is selected.')
    parser.add_argument(
        "--njobs", help="Number of CPU cores allowed to use. Default is your maximum number of cores - 2 or up to 22 if you have enough cores.",
        type=int
    )
    parser.add_argument(
        "--brain_regions_json", type=str, default=None,
        help="Sulcal-regions JSON file (e.g. sulci_regions_champollion_V1.json). "
             "Used when brain_regions_json is '$local' in "
             "pipeline_loop_2mm.json; required then."
    )
    parser.add_argument(
        "--masks", type=str, default=None,
        help="Mask version tag (e.g. 'canonical_25'). "
             "Overrides masks_version in the pipeline JSON config."
    )
    parser.add_argument(
        "--skel_seed", type=int, default=None,
        help="VipSkeleton seed for the 2mm re-skeletonization. "
             "Overrides skel_seed in the pipeline JSON config."
    )

    params = {}

    args = parser.parse_args(argv)

    params = vars(args)

    verbose = '-' + ('v' * args.verbose) if args.verbose > 0 else ''
    

    # params['crop_dir'] = args.output_dir
    # params['list_sulci'] = args.sulcus  # a list of sulci

    # # Checks if nb_subjects is either the string "all" or a positive integer
    # params['nb_subjects'] = get_number_subjects(args.nb_subjects)

    # # Removes renamed params
    # # So that we can use params dictionary directly as function arguments
    # params.pop('output_dir')
    # params.pop('sulcus')
    params.pop('verbose')
    params['verbose'] = verbose
    _pop_removed_hull_option(params)

    return params


def _pop_removed_hull_option(params: dict) -> None:
    """Pops the removed --path_sk_with_hull value, warning once if given

    The skeletons come from the graphs: the option is still parsed, so an
    old command line runs, but its value reaches no region run.
    """
    if params.pop("path_sk_with_hull", None) is not None:
        log.warning("--path_sk_with_hull is removed and ignored: "
                    "skeletons come from the graphs")
    result = None
    assert "path_sk_with_hull" not in params, \
        'RunConfigPrecedence._pop_removed_hull_option post: ' \
        '"path_sk_with_hull" not in params'
    assert result is None, \
        "RunConfigPrecedence._pop_removed_hull_option post: result is None"
    return result


class RegionPipelineRunner:
    """Runs the full pipeline for one region, entirely in-memory.

    Instantiate with the already-resolved config dict and the region name.
    Call run() to iterate over all sides and input_types.
    No files are written — run_with_params() is called directly in-process.
    """

    def __init__(self, resolved_config: dict, region: str):
        self.config = dict(resolved_config)
        self.config["region_name"] = region
        self.config["combine_type"] = (region == "CINGULATE.")
        self.config["threshold"] = (
            1 if region in (
                "OCCIPITAL", "F.C.L.p.-subsc.-F.C.L.a.-INSULA.")
            else 0
        )

    def run(self, sides, input_types, njobs):
        """Runs each side and input type; returns the sides that raised NoValidSubjectError"""
        raised_sides = set()
        for side in sides:
            for input_type in input_types:
                cfg = dict(self.config)
                cfg["side"] = side
                cfg["input_type"] = input_type
                cfg["njobs"] = njobs
                # Side-specific threshold override
                if (cfg["region_name"] ==
                        "F.C.L.p.-subsc.-F.C.L.a.-INSULA."
                        and side == "L"):
                    cfg["threshold"] = 1
                try:
                    run_with_params(cfg)
                except NoValidSubjectError as exc:
                    log.warning("Region %s side %s input %s: %s",
                                cfg["region_name"], side, input_type, exc)
                    raised_sides.add(side)
                    continue
                log.debug(
                    f"\nEND\n"
                    f"{cfg['region_name']} {side} {input_type} ok\n"
                )
        return raised_sides


# ($local config key, argument that must replace it, reason it has no default)
_LOCAL_ARGUMENTS = (
    ("path_to_graph", "path_to_graph", "Morphologist graph layouts differ"),
    ("brain_regions_json", "brain_regions_json",
     "the caller gives the sulcal-regions JSON"))


def _check_local_arguments(config: dict, arguments: dict) -> None:
    """Raises ValueError if a $local value has no argument to replace it

    The rows of _LOCAL_ARGUMENTS are checked in order: path_to_graph
    first, then brain_regions_json.
    """
    for key, argument, reason in _LOCAL_ARGUMENTS:
        if config.get(key) == "$local" and not arguments[argument]:
            raise ValueError(
                f"{key} is '$local' in pipeline_loop_2mm.json but argument "
                f"{argument} is empty; pass --{argument} (no default: "
                f"{reason})")
    result = None
    assert result is None, \
        "InstalledPackagePaths._check_local_arguments post: result is None"
    return result


# $local config keys that _resolve_local_values replaces; any other $local
# key stays '$local'
_RESOLVED_LOCAL_KEYS = ("brain_regions_json", "supervised_output_dir",
                        "graphs_dir", "output_dir", "path_to_graph",
                        "skel_qc_path")


def _local_value(key: str, path_dataset: str, output_dir, arguments: dict):
    """Returns the value that replaces a $local value of key"""
    if key in arguments:
        return arguments[key]
    if key == "supervised_output_dir":
        return join(get_share_path(), "cortical_tiles")
    if key == "graphs_dir":
        return join(path_dataset, "derivatives/morphologist-6.0")
    return join(path_dataset,
                output_dir if output_dir not in ("", None)
                else f"derivatives/cortical_tiles-{_CORTICAL_TILES_VERSION}")


def _resolve_local_values(config: dict, path_dataset: str, output_dir,
                          arguments: dict) -> None:
    """Replaces in place the $local values of config that have a resolution

    Each value is computed only for a key whose value is '$local'
    (get_share_path() is called only for a $local supervised_output_dir).
    arguments maps brain_regions_json, path_to_graph and skel_qc_path to
    their verbatim values.

    Raises:
        FileNotFoundError: a $local supervised_output_dir and no
            share/cortical_tiles directory
    """
    for key in _RESOLVED_LOCAL_KEYS:
        if config.get(key) == "$local":
            config[key] = _local_value(key, path_dataset, output_dir,
                                       arguments)
    result = None
    assert result is None, \
        "InstalledPackagePaths._resolve_local_values post: result is None"
    return result


def apply_given_paths(config: dict, path_to_graph, sk_qc_path) -> None:
    """Drops path_to_skeleton_with_hull; given graph and QC paths win

    The removed path_to_skeleton_with_hull key (any value, '$local'
    included) is popped with one WARNING, before the '$local' test of the
    caller. A non-empty path_to_graph or sk_qc_path replaces a literal
    config value; a '$local' value is left to _resolve_local_values.
    """
    if "path_to_skeleton_with_hull" in config:
        config.pop("path_to_skeleton_with_hull")
        log.warning("pipeline_loop_2mm.json key path_to_skeleton_with_hull "
                    "is removed and ignored: skeletons come from the graphs")
    for argument, key in ((path_to_graph, "path_to_graph"),
                          (sk_qc_path, "skel_qc_path")):
        if argument and config.get(key) != "$local":
            config[key] = argument
    result = None
    assert "path_to_skeleton_with_hull" not in config, \
        'RunConfigPrecedence.apply_given_paths post: ' \
        '"path_to_skeleton_with_hull" not in config'
    assert result is None, \
        "RunConfigPrecedence.apply_given_paths post: result is None"
    return result


def _set_graph_inputs(config: dict, graphs_file, graph_label) -> None:
    """Sets the graphs and graph_label keys of config from the options

    The options override the JSON config's values; both keys are always
    present, so every region run's configuration carries them.
    """
    if graphs_file is not None:
        config["graphs"] = load_graphs_map(graphs_file)
    else:
        config.setdefault("graphs", None)
    if graph_label is not None:
        config["graph_label"] = graph_label
    else:
        config.setdefault("graph_label", None)


def _graph_spec(config: dict) -> GraphSpec:
    """Returns the graph specification of a run configuration"""
    return GraphSpec(graphs=config.get("graphs"),
                     path_to_graph=config.get("path_to_graph"),
                     label=config.get("graph_label"))


def _graph_subject_folders(graphs_dir: str) -> list:
    """Returns the subject folders of graphs_dir, sorted"""
    result = [path for path in sorted(glob.glob(f"{graphs_dir}/*"))
              if is_it_a_subject(path)]
    assert result == sorted(result), \
        "_graph_subject_folders post: result == sorted(result)"
    return result


def _iter_graph_subject_folders(config: dict):
    """Yields the subject folders of graphs_dir, listed on first use only

    The pre-scan walks them in graph discovery without a label only, so a
    run in another mode never lists graphs_dir.
    """
    yield from _graph_subject_folders(config["graphs_dir"])


def _check_graph_inputs(config: dict) -> None:
    """Checks the graph modes and pre-scans graphs_dir before any region run

    Raises ValueError for a graphs map beside a path_to_graph, and
    SeveralLabellingSetsError naming every subject folder of graphs_dir with
    several labelling sets in graph discovery without a label. Outside BIDS
    mode, raises SubjectPrefixCollisionError naming the subject folders of
    graphs_dir that share an underscore prefix.
    """
    check_spec_modes(config["graphs"], config.get("path_to_graph"))
    if not config.get("bids") and config.get("graphs_dir"):
        check_subject_prefixes(
            basename(path)
            for path in _graph_subject_folders(config["graphs_dir"]))
    prescan_labelling_sets(_iter_graph_subject_folders(config),
                           _graph_spec(config))


def _run_regions(resolved_config, regions, sides, input_types, njobs):
    """Runs every region; returns the sides that raised NoValidSubjectError

    Under save_behavior clear_and_compute, the skip list of each side is
    emptied once, before the first region. A subject with an empty skeleton
    crop reaches the skip list of each side after each region, and leaves the
    stacks and cropped files of each region and side after the last region.
    """
    output_dir = resolved_config["output_dir"]
    if resolved_config.get("save_behavior") == "clear_and_compute":
        for side in sides:
            clear_skip_list(output_dir, side)

    raised_sides = set()
    dropped = set()
    for region in regions:
        raised_sides |= RegionPipelineRunner(resolved_config, region).run(
            sides, input_types, njobs
        )
        dropped = mirror_empty_crops(output_dir, sides)
    if dropped:
        exclude_empty_crops(
            [crop_region_dir(resolved_config, region) for region in regions],
            dropped, sides)
    return raised_sides


def get_share_path():
    """Returns the share directory that holds cortical_tiles' data

    Candidates, in order: <repository root>/share in a source tree, and
    <prefix>/share for a package in <prefix>/lib/<python>/site-packages.
    The module path is read at call time; the working directory is never
    used.

    Raises:
        FileNotFoundError: neither candidate has a cortical_tiles directory
    """
    module_file = os.path.abspath(__file__)
    root = get_nth_parent_dir(module_file, 3)
    candidates = (join(root, "share"),
                  join(get_nth_parent_dir(root, 3), "share"))
    for candidate in candidates:
        if os.path.isdir(join(candidate, "cortical_tiles")):
            result = candidate
            assert len(result) > 0, \
                "InstalledPackagePaths.get_share_path post: len(result) > 0"
            return result
    raise FileNotFoundError(
        "no cortical_tiles data directory: neither "
        + " nor ".join(join(c, "cortical_tiles") for c in candidates)
        + " exists")


def generate_sulcal_regions(regions, sides, input_types,
                            path_dataset, verbose, output_dir, path_to_graph,
                            sk_qc_path, njobs, masks=None,
                            skel_seed=None, graphs_file=None,
                            graph_label=None, brain_regions_json=None):
    """Global loops to generate all regions for all dataset

    graphs_file names a JSON graphs map and graph_label a labelling set; both
    reach each region run's configuration (keys graphs and graph_label).
    brain_regions_json replaces a '$local' brain_regions_json of the JSON
    config; it is not read otherwise.

    Raises:
        ValueError: a graphs map beside a path_to_graph, a malformed map, or
            a '$local' path_to_graph or brain_regions_json without its argument
            (before any region run)
        FileNotFoundError: a '$local' supervised_output_dir and no
            share/cortical_tiles directory (before any region run)
        SeveralLabellingSetsError: graph discovery without a label meets a
            subject folder with several labelling sets (before any region run)

    Returns:
        (resolved_config, raised_sides), raised_sides being the set of the
        sides whose run_with_params call raised NoValidSubjectError
    """

    # Load and resolve the template ONCE — never written back
    pipeline_json = f"{path_dataset}/pipeline_loop_2mm.json"
    with open(pipeline_json, 'r') as f:
        resolved_config = json.load(f)

    if masks:
        resolved_config["masks_version"] = masks
    if skel_seed is not None:
        resolved_config["skel_seed"] = skel_seed
    _set_graph_inputs(resolved_config, graphs_file, graph_label)
    apply_given_paths(resolved_config, path_to_graph, sk_qc_path)

    if "$local" not in resolved_config.values():
        # Always overwrite skel_qc_path (even when empty) to prevent
        # stale values from a previous run persisting in the config
        resolved_config["skel_qc_path"] = sk_qc_path
    else:
        _check_local_arguments(
            resolved_config,
            {"path_to_graph": path_to_graph,
             "brain_regions_json": brain_regions_json})
        _resolve_local_values(
            resolved_config, path_dataset, output_dir,
            {"path_to_graph": path_to_graph,
             "skel_qc_path": sk_qc_path,
             "brain_regions_json": brain_regions_json})

    _check_graph_inputs(resolved_config)
    result = resolved_config, _run_regions(
        resolved_config, regions, sides, input_types, njobs)
    assert len(result) == 2, "generate_sulcal_regions post: len(result) == 2"
    assert "graphs" in result[0], \
        'generate_sulcal_regions post: "graphs" in result[0]'
    assert "graph_label" in result[0], \
        'generate_sulcal_regions post: "graph_label" in result[0]'
    return result


def _keeps_a_session(config, side, subject, skipped, rows):
    """Tells if a graph key of subject lies outside skipped and QC rows keep it

    A subject with no graph follows the QC verdict of its own folder. The
    subject folder is passed to the QC rule: a classic acquisition key without
    a row of its own follows the row of its folder.
    """
    graphs = resolve_subject_graphs(join(config["graphs_dir"], subject),
                                    _graph_spec(config))[side]
    bids = bool(config.get("bids"))
    keys = {session_key(subject, graph, bids) for graph in graphs}
    if not keys:
        result = scan_qc.is_scan_kept(subject, rows, subject)
    else:
        result = any(key not in skipped
                     and scan_qc.is_scan_kept(key, rows, subject)
                     for key in keys)
    assert isinstance(result, bool), \
        "_keeps_a_session post: isinstance(result, bool)"
    return result


def valid_subjects(config, side):
    """Returns the subjects of graphs_dir kept by QC and absent from the skip list of side

    A subject also needs one graph key outside the skip list that QC keeps.
    """
    names = [basename(path)
             for path in _graph_subject_folders(config["graphs_dir"])]
    skipped = load_skipped(config["output_dir"], side)
    rows = scan_qc.fetch_qc_rows(config.get("skel_qc_path", ""))
    kept = scan_qc.compute_kept_folders(names, rows)
    return {subject for subject in kept if subject not in skipped
            and _keeps_a_session(config, side, subject, skipped, rows)}


def _log_side_summary(side, side_entries, clause):
    """Logs one ERROR record per step holding an entry in side_entries"""
    by_step = {}
    for entry in side_entries:
        by_step.setdefault(entry.step, []).append(entry)
    for step, step_entries in by_step.items():
        subjects = sorted({entry.subject for entry in step_entries})
        causes = dict.fromkeys(f"{entry.exc_type}: {entry.message}"
                               for entry in step_entries)
        log.error("Run summary: side %s, step %s: %d skipped subject(s): %s; "
                  "causes: %s%s", side, step, len(subjects),
                  ", ".join(subjects), " | ".join(causes), clause)


def log_run_summary(entries, valid, raised_sides):
    """Logs the skipped subjects of each side and step, and the sides lost with no entry

    Args:
        entries: dict side -> list of SkipEntry, keyed by the sides of the run
        valid: dict side -> set of the valid subjects of that side
        raised_sides: set of the sides that raised NoValidSubjectError
    """
    for side, side_entries in entries.items():
        if side_entries:
            clause = ""
            if not valid[side] and any(valid.values()):
                clause = f"; side {side} keeps no valid subject"
            _log_side_summary(side, side_entries, clause)
        elif side in raised_sides:
            log.error("Run summary: side %s lost: NoValidSubjectError raised, "
                      "no skip entry", side)


def run_exit_code(entries, valid, raised_sides):
    """Returns the exit code of a run that finished the region loop

    Args:
        entries: dict side -> list of SkipEntry, keyed by the sides of the run
        valid: dict side -> set of the valid subjects of that side
        raised_sides: set of the sides that raised NoValidSubjectError

    Returns:
        1 when no side keeps a valid subject, else 3 when a subject was
        skipped or a side raised, else 0
    """
    if not any(valid.values()):
        return _EXIT_NO_VALID_SUBJECT
    if raised_sides or any(entries.values()):
        return _EXIT_PARTIAL
    return 0


@exception_handler
@stop_on_several_labelling_sets
@stop_on_subject_prefix_collision
def main(argv):
    """Reads argument line and generates sulcal regions
    Args:
        argv: a list containing command line arguments
    """
    setup_entry_point_logging()

    # Parsing arguments
    params = parse_args(argv)
    log.debug(params)

    # Actual API
    outcome = generate_sulcal_regions(**params)
    if outcome is None:
        return
    config, raised_sides = outcome
    sides = params["sides"]
    entries = {side: load_skip_entries(config["output_dir"], side)
               for side in sides}
    valid = {side: valid_subjects(config, side) for side in sides}
    log_run_summary(entries, valid, raised_sides)
    code = run_exit_code(entries, valid, raised_sides)
    if code:
        sys.exit(code)


######################################################################
# Main program
######################################################################

if __name__ == '__main__':
    # This permits to call main also from another python program
    # without having to make system calls
    main(argv=sys.argv[1:])
