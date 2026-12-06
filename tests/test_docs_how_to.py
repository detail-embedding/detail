"""Every task section on a stage page has the same shape, and every one is on the index.

The class: **a task written as a long page, or written twice.** The user guide chapters
held every task's steps between the walk through the example, and grew to 2,000 to 6,300
words with 8 to 23 collapsed boxes each, so a reader who wanted one task read a chapter to
find it. The tasks then became 44 pages with 8 chapters linking them in order, and the same
task was reached by two lists. Now each stage is one page under ``docs/how-to/`` and each
task is one ``##`` section on it, with a fixed shape (``docs/docs_design.md`` §5). The
example experiment went too: its videos cannot be downloaded, so its values in ``!!! example``
boxes were reading a user could not follow.

How it hid: a section grows one useful paragraph at a time, and each paragraph is right.
Nothing compares a section with the shape it was meant to have, so the drift back to a
chapter is silent; and a task left off the index is reachable only from the sidebar.

The rule, checked here for the parts a script can read, per ``##`` section:

- a ``**Use this when**`` line and a ``**Where:**`` line before the first step;
- 3 to 7 numbered steps in each list at the top level;
- at most two pictures before the ``**Check:**`` line (a screen's picture and its control
  table go in a ``###`` section after it, §5);
- a ``**Check:**`` line;
- no collapsed box (``???``) anywhere on the page: everything shows, under plain headings;
- no ``!!! example`` box: the steps and their advice are for any experiment;
- a link from ``docs/how-to/index.md`` to the section's own anchor;

and per page: no two headings share a name (a repeat gets a ``_1`` anchor and links to it
break), and no stage is split back into a folder of task pages.

Word counts and step lengths are targets in §5, not checked: they are judged by reading.
"""

import re
from pathlib import Path

import pytest
from pymdownx.slugs import slugify

ROOT = Path(__file__).resolve().parents[1]
HOW_TO = ROOT / "docs" / "how-to"
INDEX = HOW_TO / "index.md"
MAX_PICTURES = 2
MIN_STEPS, MAX_STEPS = 3, 7

_STEP = re.compile(r"^(\d+)\. ")
_PICTURE = re.compile(r"^!\[")
_BOX = re.compile(r"^\s*\?\?\?\+? ")
_EXAMPLE = re.compile(r"^\s*(!!!|\?\?\?\+?) example\b")
_HEADING = re.compile(r"^(#{1,6}) (.+?)\s*$")
_CHECK = "**Check:**"
_SLUG = slugify(case="lower")


def anchor(heading: str) -> str:
    """The anchor the site gives a heading (``mkdocs.yml``'s toc slugify)."""
    return _SLUG(heading, "-")


def sections(text: str) -> list[tuple[str, list[str]]]:
    """Each ``##`` section of a page: its heading and its lines, up to the next ``##``."""
    out: list[tuple[str, list[str]]] = []
    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        heading = None if fenced else _HEADING.match(line)
        if heading and len(heading.group(1)) == 2:
            out.append((heading.group(2), []))
        elif out:
            out[-1][1].append(line)
    return out


def shape_problems(lines: list[str]) -> list[str]:
    """What one task section is missing from the §5 shape; empty when it fits."""
    problems = []
    first_step = next((i for i, line in enumerate(lines) if _STEP.match(line)), None)
    head = lines[: first_step if first_step is not None else len(lines)]
    for marker in ("**Use this when**", "**Where:**"):
        if not any(line.startswith(marker) for line in head):
            problems.append(f"no {marker} line before the first step")

    lists: list[int] = []
    for line in lines:
        step = _STEP.match(line)
        if step:
            number = int(step.group(1))
            if number == 1:
                lists.append(0)
            if lists:
                lists[-1] = number
    if not lists:
        problems.append("no numbered steps")
    for length in lists:
        if not MIN_STEPS <= length <= MAX_STEPS:
            problems.append(
                f"a list of {length} steps; a task has {MIN_STEPS} to {MAX_STEPS}"
            )

    check = next((i for i, line in enumerate(lines) if line.startswith(_CHECK)), None)
    if check is None:
        problems.append(f"no {_CHECK} line")
    pictures = sum(1 for line in lines[:check] if _PICTURE.match(line))
    if pictures > MAX_PICTURES:
        problems.append(
            f"{pictures} pictures before the {_CHECK} line; at most {MAX_PICTURES}"
        )
    return problems


def page_problems(text: str) -> list[str]:
    """Page-wide rules: nothing collapsed, no example box, no repeated heading."""
    problems = []
    lines = text.splitlines()
    if any(_BOX.match(line) for line in lines):
        problems.append("a collapsed box (???); show it under a plain heading")
    if any(_EXAMPLE.match(line) for line in lines):
        problems.append("an example box; write the advice for any experiment")
    seen: set[str] = set()
    fenced = False
    for line in lines:
        if line.lstrip().startswith("```"):
            fenced = not fenced
        heading = None if fenced else _HEADING.match(line)
        if heading:
            slug = anchor(heading.group(2))
            if slug in seen:
                problems.append(f"two headings make the anchor #{slug}; rename one")
            seen.add(slug)
    return problems


def _pages() -> list[Path]:
    """Every stage page: each ``.md`` directly in ``docs/how-to/`` but the index."""
    return sorted(p for p in HOW_TO.glob("*.md") if p.name != "index.md")


def _tasks() -> list[tuple[Path, str, list[str]]]:
    return [
        (page, heading, lines)
        for page in _pages()
        for heading, lines in sections(page.read_text(encoding="utf-8-sig"))
    ]


def _linked_anchors(index: Path) -> set[tuple[Path, str]]:
    """The (page, anchor) pairs ``index`` links to."""
    text = index.read_text(encoding="utf-8-sig")
    return {
        ((index.parent / target).resolve(), frag)
        for target, frag in re.findall(r"\]\(([^)#]+\.md)#([^)]+)\)", text)
    }


def test_there_are_stage_pages_with_tasks():
    assert (
        _pages()
    ), "docs/how-to/ holds no stage pages, so the checks below check nothing"
    assert _tasks(), "the stage pages hold no ## task sections"


def test_no_stage_is_a_folder_of_task_pages():
    folders = [
        p.relative_to(HOW_TO).as_posix()
        for p in HOW_TO.rglob("*.md")
        if p.parent != HOW_TO
    ]
    assert not folders, (
        "a stage is one page with a ## section per task (docs/docs_design.md §4); "
        "these pages sit in a folder instead:\n" + "\n".join(folders)
    )


@pytest.mark.parametrize(
    "page", _pages(), ids=lambda p: p.relative_to(HOW_TO).as_posix()
)
def test_every_stage_page_collapses_nothing_and_repeats_no_heading(page):
    problems = page_problems(page.read_text(encoding="utf-8-sig"))
    assert not problems, f"{page.relative_to(ROOT)}:\n" + "\n".join(problems)


@pytest.mark.parametrize(
    "page,heading,lines",
    _tasks(),
    ids=[f"{page.stem}::{anchor(heading)}" for page, heading, _ in _tasks()],
)
def test_every_task_section_has_the_shape(page, heading, lines):
    problems = shape_problems(lines)
    assert not problems, (
        f"{page.relative_to(ROOT)} › {heading} does not have the task shape "
        "(docs/docs_design.md §5; every ## on a stage page is one task):\n"
        + "\n".join(problems)
    )


def test_every_task_is_on_the_index():
    linked = _linked_anchors(INDEX)
    missing = [
        f"{page.name}#{anchor(heading)}"
        for page, heading, _ in _tasks()
        if (page.resolve(), anchor(heading)) not in linked
    ]
    assert not missing, (
        "these tasks are not linked from docs/how-to/index.md, so a reader finds them "
        "only in the sidebar. Add each to its stage's card, by its anchor:\n"
        + "\n".join(missing)
    )


_GOOD = """# Set up a recording

Draw where the animal can be.
{ .lead }

## Calibrate distance

**Use this when** you want millimetres.<br>
**Where:** a recording › Edit scene geometry…

1. Open the recording.
2. Click **Edit scene geometry…**.
3. Click **Save**.

![The editor.](x.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Save** | Saves. |

**Check:** the page shows it.

### The Scene geometry editor

![A third picture, after the Check.](y.png)
"""


def _one(text: str) -> list[str]:
    return shape_problems(sections(text)[0][1])


def test_the_shape_check_passes_a_section_with_the_shape():
    assert len(sections(_GOOD)) == 1
    assert _one(_GOOD) == []
    assert page_problems(_GOOD) == []


def test_the_shape_check_would_catch_each_missing_part():
    assert _one(_GOOD.replace("**Use this when**", "Use this when")) == [
        "no **Use this when** line before the first step"
    ]
    assert _one(_GOOD.replace("**Check:**", "Check:")) == ["no **Check:** line"]
    three_pictures = _GOOD.replace(
        "![The editor.](x.png)", "![a](x.png)\n![b](x.png)\n![c](x.png)"
    )
    assert _one(three_pictures) == ["3 pictures before the **Check:** line; at most 2"]
    eight_steps = _GOOD.replace(
        "3. Click **Save**.",
        "\n".join(f"{n}. Step." for n in range(3, 9)),
    )
    assert _one(eight_steps) == ["a list of 8 steps; a task has 3 to 7"]


def test_the_page_check_catches_a_box_an_example_and_a_repeated_heading():
    boxed = _GOOD.replace("### The Scene geometry editor", '??? info "The editor"')
    assert page_problems(boxed) == [
        "a collapsed box (???); show it under a plain heading"
    ]
    example = _GOOD.replace(
        "1. Open the recording.",
        '!!! example ""\n\n    200 mm.\n\n1. Open the recording.',
    )
    assert page_problems(example) == [
        "an example box; write the advice for any experiment"
    ]
    twice = _GOOD + "\n## Calibrate distance\n"
    assert page_problems(twice) == [
        "two headings make the anchor #calibrate-distance; rename one"
    ]


def test_a_non_task_heading_at_level_two_is_caught():
    """A ``##`` that is not a task (an "About" section) fails the shape, so it must be ###."""
    about = _GOOD + "\n## About distances\n\nSome text.\n"
    problems = shape_problems(sections(about)[1][1])
    assert "no numbered steps" in problems
