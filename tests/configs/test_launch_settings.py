"""A setting a run does not have is refused at launch, never ignored (issue #301).

**The class.** *A name somebody typed is matched against a list that is not complete, so a name
off the list cannot be told from a mistake and is dropped.* A pydantic model ignores a key it
does not declare. Seven of the eight run types read keys their model did not declare (a prompt, a
compute target, a method's own settings), so the models could not be made strict, and a
misspelled or misplaced setting ran at its default: ``despike_k`` passed one level too high ran
at 3 for the 9 that was asked, and a batch's record listed ``every_n_framez: 5`` as though it
had been used.

**How it hid.** Nothing is wrong at any line: the run completes, and its outputs are those of a
legal run. Five places had each grown a check of their own (a method's parameters, a tracker's,
the location export's options, a bundle's keys, two removed settings), which is what made the
gap between them hard to see.

**The rule.** Each run type names one complete list, its ``launch_model``
(``detail/configs/launch.py``), and every launch checks against it before it writes anything.
What keeps the list complete is the scan here: it reads the source of every run type, and a key
the code uses that the list lacks fails. Exports declare theirs on ``ExportTarget.options``, and
the same scan follows each target's ``run`` and ``estimate``.

Stored settings are read past what this Detail does not know, never refused:
``tests/api/test_unknown_settings_at_use.py`` holds that half.
"""

import ast
import inspect
import sys
from pathlib import Path

import pytest

from detail.api import export_estimates
from detail.api import export_targets
from detail.api import exporters
from detail.api._runner_modules import PIPELINE_RUNNERS
from detail.configs import launch
from detail.configs.comparison import ComparisonConfig
from detail.configs.query import QueryBehavior
from detail.configs.query import QueryClip
from detail.core.errors import UnknownSettingError
from detail.core.registries import TOOLS
from detail.executor import runners
from detail.tools import import_tools

runners.import_runner_modules(PIPELINE_RUNNERS)
import_tools()

MODULES = {**runners.PROCESSING_MODULES, **runners.ANALYSIS_MODULES}
#: Shipped ones only: another test may have registered a stand-in in this process.
SHIPPED = sorted(
    i for i, m in MODULES.items() if type(m).__module__.startswith("detail.")
)
SHIPPED_TOOLS = sorted(
    i for i, t in TOOLS.items() if t.__module__.startswith("detail.")
)


# --- what the code reads --------------------------------------------------------------- #
def keys_read(source: str, name: str) -> set[str]:
    """Every string key the source takes out of, or looks for in, a variable ``name``."""
    found = set()

    def is_it(node) -> bool:
        return isinstance(node, ast.Name) and node.id == name

    def text(node) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    for node in ast.walk(ast.parse(source)):
        key = None
        if isinstance(node, ast.Subscript) and is_it(node.value):
            key = text(node.slice)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("get", "pop", "setdefault")
            and is_it(node.func.value)
            and node.args
        ):
            key = text(node.args[0])
        elif (
            isinstance(node, ast.Compare)
            and isinstance(node.ops[0], (ast.In, ast.NotIn))
            and is_it(node.comparators[0])
        ):
            key = text(node.left)
        if key is not None:
            found.add(key)
    return found


def _source_of(obj) -> str:
    return Path(sys.modules[obj.__module__].__file__).read_text(encoding="utf-8-sig")


def undeclared(source: str, name: str, declared: set[str]) -> set[str]:
    return keys_read(source, name) - declared


@pytest.mark.parametrize("module_id", SHIPPED)
def test_every_setting_a_run_type_uses_is_in_its_list(module_id):
    module = MODULES[module_id]
    declared = {
        *module.launch_model.model_fields,
        *module.reference_settings(),
        # Written by a launch's own resolution, and refused from a person by name.
        *(f"{ref}s" for _up, ref in [getattr(module, "selects", None) or ("", "")]),
    }
    read = keys_read(_source_of(type(module)), "config")
    assert read, "the scan found no setting: the run type no longer names it `config`"
    assert not read - declared, (
        f"{module_id} uses a setting its launch_model does not have: add it there, with "
        "a description, or launch.filled_in() when Detail writes it"
    )


@pytest.mark.parametrize("tool_id", SHIPPED_TOOLS)
def test_every_setting_a_tool_uses_is_in_its_list(tool_id):
    tool = TOOLS[tool_id]
    read = keys_read(_source_of(tool), "config")
    assert read and not read - set(tool.launch_model.model_fields)


@pytest.mark.parametrize(
    "name, model",
    [("raw", QueryBehavior), ("spec", QueryClip)],
    ids=["behavior", "clip"],
)
def test_every_key_of_a_query_behavior_and_clip_is_in_its_list(name, model):
    read = keys_read(_source_of(type(MODULES["query"])), name)
    assert read and not read - set(model.model_fields)


def test_the_scan_would_catch_a_setting_missing_from_the_list():
    source = """
def validate(self, config):
    a = config["one"]
    b = config.get("two", 3) or config.pop("three", None)
    config.setdefault("four", 4)
    if "five" in config and other["six"]:
        return config[key]
"""
    assert keys_read(source, "config") == {"one", "two", "three", "four", "five"}
    assert undeclared(source, "config", {"one", "two", "three", "four"}) == {"five"}


@pytest.mark.parametrize("module_id", SHIPPED)
def test_a_list_holds_everything_the_form_and_the_command_line_offer(module_id):
    module = MODULES[module_id]
    assert module.launch_model is not None, f"{module_id} names no launch_model"
    assert set(module.config_model.model_fields) <= set(
        launch.offered(module.launch_model)
    )


def test_every_setting_has_a_description():
    """It is what tells the next reader whose setting it is."""
    models = [MODULES[i].launch_model for i in SHIPPED]
    models += [TOOLS[i].launch_model for i in SHIPPED_TOOLS]
    bare = [
        f"{model.__name__}.{name}"
        for model in (*models, QueryBehavior, QueryClip)
        for name, field in model.model_fields.items()
        if not field.description
    ]
    assert not bare


# --- what a launch says ---------------------------------------------------------------- #
@pytest.mark.parametrize("module_id", SHIPPED)
def test_every_setting_misspelled_is_refused_and_the_right_name_given(module_id):
    module = MODULES[module_id]
    for name in launch.offered(module.launch_model):
        typo = name + "z"
        with pytest.raises(UnknownSettingError) as refused:
            runners.check_launch_settings(module, {typo: 1})
        assert f"{module_id} has no setting {typo!r}." in str(refused.value)
        assert "Did you mean" in str(refused.value), str(refused.value)


@pytest.mark.parametrize("module_id", SHIPPED)
def test_every_setting_the_list_offers_is_taken(module_id):
    module = MODULES[module_id]
    config = dict.fromkeys(launch.offered(module.launch_model))
    config |= dict.fromkeys(module.reference_settings())
    runners.check_launch_settings(module, config)


@pytest.mark.parametrize("module_id", SHIPPED)
def test_a_method_setting_at_the_top_is_told_where_it_goes(module_id):
    module = MODULES[module_id]
    for slot, owners in module.owned_settings().items():
        assert owners, f"{module_id}: {slot} belongs to nothing registered"
        for model in owners.values():
            for name in set(launch.offered(model)) - set(
                launch.offered(module.launch_model)
            ):
                with pytest.raises(UnknownSettingError) as refused:
                    runners.check_launch_settings(module, {name: 1})
                assert f"It belongs inside {slot!r}." in str(refused.value)


@pytest.mark.parametrize(
    "module_id, config, said",
    [
        (
            "keypoint_track",
            {"detect_run_id": "kd_01", "despike_k": 9},
            "has no setting 'despike_k'. It belongs inside 'config'.",
        ),
        (
            "keypoint_track",
            {"match_min_insid": 0.9},
            "has no setting 'match_min_insid'. Did you mean 'match_min_inside'?",
        ),
        (
            "keypoint_track",
            {"match": {"min_inside": 0.9}},
            "has no setting 'match'. Detail fills it in itself. Leave it out.",
        ),
        (
            "query",
            {"behaviors": [{"name": "rear", "examples": [{"trackid": 3}]}]},
            "has no setting 'trackid' in behaviors[0].examples[0]. "
            "Did you mean 'track_id'?",
        ),
        (
            "query",
            {"behaviors": [{"name": "rear", "negative": []}]},
            "has no setting 'negative' in behaviors[0]. Did you mean 'negatives'?",
        ),
        ("query", {"min_match": 1}, "Did you mean 'min_match_s'?"),
        ("location_export", {"sample_fp": 5}, "Did you mean 'sample_fps'?"),
        (
            "location_export",
            {"remove_thin_parts": True},
            "no longer removes thin parts",
        ),
        (
            "temporal_clustering",
            {"embed_run_ids": {"recording_000": "emb_02"}},
            "Did you mean 'embed_run_id'?",
        ),
        ("embedding", {"num_workers": 4}, "no longer uses it"),
    ],
)
def test_each_case_of_the_bug_is_refused_in_words(module_id, config, said):
    with pytest.raises(UnknownSettingError) as refused:
        runners.check_launch_settings(MODULES[module_id], config)
    assert said in str(refused.value)


def test_every_wrong_setting_is_named_at_once():
    with pytest.raises(UnknownSettingError) as refused:
        runners.check_launch_settings(
            MODULES["tracking"], {"every_n_framez": 5, "arena_nam": "home"}
        )
    assert "every_n_frames" in str(refused.value) and "arena_name" in str(refused.value)


def test_a_stored_runs_settings_are_read_past_what_is_not_known():
    stored = {
        "embed_run_id": "emb_01",
        "from_a_newer_detail": 1,
        "behaviors": [
            {"id": "b0", "examples": [{"n_rows": 4, "track_id": 1, "newer": 2}]}
        ],
    }
    assert launch.known_settings(MODULES["query"].launch_model, stored) == {
        "embed_run_id": "emb_01",
        "behaviors": [{"id": "b0", "examples": [{"n_rows": 4, "track_id": 1}]}],
    }


@pytest.mark.parametrize(
    "module_id", sorted(set(SHIPPED) & set(runners.PROCESSING_MODULES))
)
def test_a_stored_batch_reaches_each_recording_as_a_launch_takes_it(module_id):
    module = MODULES[module_id]
    stored = dict.fromkeys(module.launch_model.model_fields, 1)
    stored |= dict.fromkeys(module.reference_settings(), 1)
    config = runners.stored_launch_settings(module_id, {**stored, "newer": 1})
    assert "newer" not in config
    assert set(launch.offered(module.launch_model)) <= set(config)
    assert module.reference_settings() <= set(config)
    runners.check_launch_settings(module, {**config, "processing_run_id": "run_001"})


# --- exports ---------------------------------------------------------------------------- #
def options_read(function, name: str = "options", seen: set | None = None) -> set[str]:
    """Every key ``function`` takes out of its ``options``, following it into the functions
    of Detail's own modules it passes them to."""
    seen = set() if seen is None else seen
    if function in seen:
        return set()
    seen.add(function)
    source = inspect.cleandoc("\n" + inspect.getsource(function))
    found = keys_read(source, name)
    scope = sys.modules[function.__module__]
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        given = [*node.args, *(k.value for k in node.keywords)]
        if not any(isinstance(arg, ast.Name) and arg.id == name for arg in given):
            continue
        called = node.func
        if isinstance(called, ast.Name):
            target = getattr(scope, called.id, None)
        elif isinstance(called, ast.Attribute) and isinstance(called.value, ast.Name):
            target = getattr(export_targets, called.attr, None)
        else:
            target = None
        if inspect.isfunction(target) and target.__module__.startswith("detail."):
            found |= options_read(target, name, seen)
    return found


def _targets():
    exporters._load()
    return [t for t in exporters._TARGETS if t.run.__module__.startswith("detail.")]


@pytest.mark.parametrize("target", _targets(), ids=lambda t: f"{t.subject_kind}-{t.id}")
def test_an_export_target_declares_exactly_the_options_it_reads(target):
    """One declared and not read would be accepted and do nothing, the bug itself."""
    assert options_read(target.run) == set(target.options)
    # `destination` is estimate()'s own: where the export would go, never an option.
    priced = options_read(target.estimate) - {"destination"}
    assert priced <= set(target.options)


def test_the_option_scan_would_catch_one_read_through_a_helper():
    assert options_read(export_targets._run_keypoints_video) >= {"overlay", "cutoff"}
    assert options_read(export_estimates.bundle) >= {"include_video", "destination"}


def test_an_option_no_chosen_target_reads_is_refused():
    exporters._load()
    bundle = exporters.target("experiment", "bundle")
    said = exporters._option_problem([bundle], {"include_vidoe": True})
    assert "has no option 'include_vidoe'" in said
    assert "Did you mean 'include_video'?" in said
    instances = exporters.target("analysis_run", "instances")
    clips = exporters.target("analysis_run", "clips")
    assert "'crop' is for: Clip" in exporters._option_problem([instances], {"crop": 1})
    assert exporters._option_problem([instances, clips], {"crop": 1}) is None


def test_options_kept_for_the_targets_chosen():
    exporters._load()
    instances = exporters.target("analysis_run", "instances")
    given = {"theme": "dark", "crop": True, "newer": 1}
    assert exporters.known_options([instances], given) == {"theme": "dark"}


def test_a_comparison_has_a_list_too():
    with pytest.raises(UnknownSettingError, match="Did you mean 'aggregate_to'"):
        launch.refuse_unknown_settings(
            "comparison", ComparisonConfig, {"agregate_to": ["animal"]}
        )
