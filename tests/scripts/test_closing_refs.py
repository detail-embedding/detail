"""A part's issue closes when the part merges into its feature branch, and only the issues it names.

**The class: an issue closed that the pull request did not finish, or left open that it did.**
GitHub closes the issues a pull request names with ``Closes #N`` only when it merges into the
default branch. A large feature is built as parts, each a pull request into the feature's branch
(`CONTRIBUTING.md`, *Issues*), so without `.github/workflows/close-part-issues.yml` every part's
issue would stay open until the whole feature merged, and the next part's *Start after* check would
wait for ever. Reading the body more loosely than GitHub does closes issues nobody finished
(``prefixes #3``, ``See #5``, the second number of ``Closes #1, #2``); more strictly leaves open
the ones that were.

- **The form** — ``scripts/closing_refs.py``: each test below pins one edge of GitHub's.
- **The workflow running where it should and nowhere else** (into `main`, which GitHub already
  closes for; a fork's pull request; a body spliced into the shell) —
  ``test_the_workflow_runs_the_script_only_where_needed``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scripts import closing_refs

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = REPO / ".github/workflows/close-part-issues.yml"


@pytest.mark.parametrize("keyword", closing_refs.KEYWORDS)
def test_every_keyword_closes(keyword):
    assert closing_refs.closing_numbers(f"{keyword} #12") == [12]


@pytest.mark.parametrize(
    "body", ["CLOSES #7", "Fixes: #7", "Closes   #7", "closes #7."]
)
def test_case_and_colon(body):
    assert closing_refs.closing_numbers(body) == [7]


def test_no_space_after_the_colon_is_not_a_reference():
    assert closing_refs.closing_numbers("resolved:#7") == []


def test_one_keyword_names_one_issue():
    assert closing_refs.closing_numbers("Closes #1, #2") == [1]
    assert closing_refs.closing_numbers("Closes #1, closes #2") == [1, 2]


@pytest.mark.parametrize("body", ["prefixes #5", "See #5", "Closes #5abc", ""])
def test_what_is_not_a_closing_reference(body):
    assert closing_refs.closing_numbers(body) == []


@pytest.mark.parametrize(
    "body",
    [
        "Closes detail-embedding/detail#5",
        "Closes https://github.com/detail-embedding/detail/issues/5",
    ],
)
def test_the_long_forms_are_left_to_a_person(body):
    # GitHub closes a same-repository issue named either way; the rules here write `Closes #N`
    # (CLAUDE.md), so the script reads only that and says so rather than half-reading the rest.
    assert closing_refs.closing_numbers(body) == []


def test_each_number_once_in_order():
    body = "Fixes #30\nCloses #4\nfixes #30 again"
    assert closing_refs.closing_numbers(body) == [30, 4]


def test_main_prints_one_number_per_line(tmp_path, capsys):
    body = tmp_path / "body.md"
    body.write_text(
        "## Depends on\n\nnothing\n\nCloses #3\nFixes #9\n", encoding="utf-8"
    )
    assert closing_refs.main([str(body)]) == 0
    assert capsys.readouterr().out.split() == ["3", "9"]
    assert closing_refs.main([]) == 2
    assert "usage:" in capsys.readouterr().err


def _workflow() -> dict:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8-sig"))
    # YAML 1.1 reads a bare `on` key as True.
    workflow["on"] = workflow.pop(True, workflow.get("on"))
    return workflow


def test_the_workflow_runs_the_script_only_where_needed():
    workflow = _workflow()
    assert workflow["on"] == {"pull_request": {"types": ["closed"]}}
    assert workflow["permissions"] == {"contents": "read", "issues": "write"}

    job = workflow["jobs"]["close"]
    condition = job["if"]
    for clause in (
        "github.event.pull_request.merged",
        "github.event.pull_request.base.ref != github.event.repository.default_branch",
        "github.event.pull_request.head.repo.full_name == github.repository",
    ):
        assert clause in condition, f"the job runs without: {clause}"

    checkout = job["steps"][0]
    assert (
        checkout["with"]["ref"] == "${{ github.event.pull_request.merge_commit_sha }}"
    )
    assert checkout["with"]["sparse-checkout"].split() == ["scripts/closing_refs.py"]

    step = next(s for s in job["steps"] if "closing_refs.py" in s.get("run", ""))
    assert "gh issue close" in step["run"]
    assert "$BODY" in step["run"]
    assert step["env"]["BODY"] == "${{ github.event.pull_request.body }}"
    assert (
        "${{" not in step["run"]
    ), "an expression inside run: puts PR text in the shell"
