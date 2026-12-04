"""Every how-to page has the same shape, and every one is on the How to index.

The class: **a task written as a long page, or written twice.** The user guide chapters
held every task's steps between the walk through the example, and grew to 2,000 to 6,300
words with 8 to 23 collapsed boxes each, so a reader who wanted one task read a chapter to
find it. Each task now has one page under ``docs/how-to/`` with a fixed shape
(``docs/docs_design.md`` §5), and the chapters link to it.

How it hid: a page grows one useful paragraph at a time, and each paragraph is right. Nothing
compares a page with the shape it was meant to have, so the drift back to a chapter-length
page is silent; and a page left off the index is reachable only from the sidebar.

The rule, checked here for the parts a script can read:

- a ``**Use this when**`` line and a ``**Where:**`` line before the first step;
- 3 to 7 numbered steps in each list at the top level;
- at most two pictures before the ``**Check:**`` line (a screen's picture and its control
  table go in a section after it, §5);
- a ``**Check:**`` line;
- no collapsed box (``???``): a how-to page shows everything, under plain headings;
- a link from ``docs/how-to/index.md``, and one from its stage's page (the ``index.md`` in its
  folder, such as ``docs/how-to/set-up-a-recording/index.md``).

Word counts and step lengths are targets in §5, not checked: they are judged by reading.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOW_TO = ROOT / "docs" / "how-to"
INDEX = HOW_TO / "index.md"
MAX_PICTURES = 2
MIN_STEPS, MAX_STEPS = 3, 7

_STEP = re.compile(r"^(\d+)\. ")
_PICTURE = re.compile(r"^!\[")
_BOX = re.compile(r"^\s*\?\?\?\+? ")
_CHECK = "**Check:**"


def shape_problems(text: str) -> list[str]:
    """What a how-to page's markdown is missing from the §5 shape; empty when it fits."""
    lines = text.splitlines()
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
                f"a list of {length} steps; a how-to has {MIN_STEPS} to {MAX_STEPS}"
            )

    check = next((i for i, line in enumerate(lines) if line.startswith(_CHECK)), None)
    if check is None:
        problems.append(f"no {_CHECK} line")
    pictures = sum(1 for line in lines[:check] if _PICTURE.match(line))
    if pictures > MAX_PICTURES:
        problems.append(
            f"{pictures} pictures before the {_CHECK} line; at most {MAX_PICTURES}"
        )
    if any(_BOX.match(line) for line in lines):
        problems.append("a collapsed box (???); show it under a plain heading")
    return problems


def _pages() -> list[Path]:
    """Every task page: each ``.md`` under ``docs/how-to/`` but the index pages."""
    return sorted(p for p in HOW_TO.rglob("*.md") if p.name != "index.md")


def _linked_from(index: Path) -> set[Path]:
    """The pages ``index`` links to, as resolved paths."""
    text = index.read_text(encoding="utf-8-sig")
    return {
        (index.parent / target).resolve()
        for target in re.findall(r"\]\(([^)#]+\.md)", text)
    }


def test_there_are_how_to_pages():
    assert _pages(), "docs/how-to/ holds no pages, so the checks below check nothing"


@pytest.mark.parametrize(
    "page", _pages(), ids=lambda p: p.relative_to(HOW_TO).as_posix()
)
def test_every_how_to_page_has_the_shape(page):
    problems = shape_problems(page.read_text(encoding="utf-8-sig"))
    assert not problems, (
        f"{page.relative_to(ROOT)} does not have the how-to shape "
        "(docs/docs_design.md §5):\n" + "\n".join(problems)
    )


def test_every_how_to_page_is_on_the_index():
    linked = _linked_from(INDEX)
    missing = [p.relative_to(HOW_TO).as_posix() for p in _pages() if p not in linked]
    assert not missing, (
        "these how-to pages are not linked from docs/how-to/index.md, so a reader finds "
        "them only in the sidebar. Add each to the card of its stage:\n"
        + "\n".join(missing)
    )


def test_every_how_to_page_is_on_its_stage_page():
    pages = [p for p in _pages() if p.parent != HOW_TO]
    missing = [
        p.relative_to(HOW_TO).as_posix()
        for p in pages
        if not (p.parent / "index.md").exists()
        or p not in _linked_from(p.parent / "index.md")
    ]
    assert not missing, (
        "these how-to pages are not listed on their stage's page (the index.md in "
        "their folder), which is what the stage's card and sidebar entry open:\n"
        + "\n".join(missing)
    )


_GOOD = """# Calibrate distance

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

## The Scene geometry editor

![A third picture, after the Check.](y.png)
"""


def test_the_shape_check_passes_a_page_with_the_shape():
    assert shape_problems(_GOOD) == []


def test_the_shape_check_would_catch_each_missing_part():
    assert shape_problems(_GOOD.replace("**Use this when**", "Use this when")) == [
        "no **Use this when** line before the first step"
    ]
    assert shape_problems(_GOOD.replace("**Check:**", "Check:")) == [
        "no **Check:** line"
    ]
    three_pictures = _GOOD.replace(
        "![The editor.](x.png)", "![a](x.png)\n![b](x.png)\n![c](x.png)"
    )
    assert shape_problems(three_pictures) == [
        "3 pictures before the **Check:** line; at most 2"
    ]
    boxed = _GOOD.replace("## The Scene geometry editor", '??? info "The editor"')
    assert shape_problems(boxed) == [
        "a collapsed box (???); show it under a plain heading"
    ]
    eight_steps = _GOOD.replace(
        "3. Click **Save**.",
        "\n".join(f"{n}. Step." for n in range(3, 9)),
    )
    assert shape_problems(eight_steps) == ["a list of 8 steps; a how-to has 3 to 7"]
