"""A user guide's numbered screenshot and its legend must count the same.

The class: a legend written in step with its image's markers until one line describes two
of them (``2. **Zoom out**, 3. **Zoom in** and 4. **Fit**``). Markdown numbers list items,
not the numbers written in them, so that line renders as 2 and every line after it sits one
marker early: the Scene geometry editor showed 27 markers over 24 descriptions, each wrong
from **Zoom in** on, and nothing about the page looked broken.

``scripts/gen_docs_screens.py`` records how many markers it drew on each image in
``docs/assets/user-guides/callouts.json``. This checks every image listed there against its
legend, on the user guide or how-to page that shows it: one list item per marker, numbered
1 to N in order. The legend is either the ``??? info "What …"`` box after the image, or, for an
image inside such a box (a how-to page shows at most two pictures outside its boxes,
``docs/docs_design.md`` §5), the numbered list that follows it in the same box.
"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The pages that show numbered screens: the guide chapters and the how-to pages.
PAGE_DIRS = (ROOT / "docs" / "user-guides", ROOT / "docs" / "how-to")
CALLOUTS = ROOT / "docs" / "assets" / "user-guides" / "callouts.json"

_IMAGE = re.compile(r"\]\((?:\.\./)+assets/user-guides/(?P<path>[^)]+\.png)\)")
_LEGEND = re.compile(r'^\?\?\? info "What ')
_ITEM = re.compile(r"^    (\d+)\. ")
_BOX = re.compile(r'^(\s*)\?\?\? (\w+) "(?P<title>[^"]*)"')


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _numbers_in_box(lines: list[str], image_line: int, indent: int) -> list[int] | None:
    """The numbered list after an image that sits inside a ``??? info "What …"`` box."""
    opener = next(
        (
            lines[i]
            for i in range(image_line - 1, -1, -1)
            if lines[i].strip() and _indent(lines[i]) < indent
        ),
        "",
    )
    box = _BOX.match(opener)
    if not box or not box.group("title").startswith("What "):
        return None
    item = re.compile(rf"^{' ' * indent}(\d+)\. ")
    numbers = []
    for body in lines[image_line + 1 :]:
        if body.strip() and _indent(body) < indent:
            break
        if _IMAGE.search(body):
            break
        match = item.match(body)
        if match:
            numbers.append(int(match.group(1)))
    return numbers or None


def legend_numbers(lines: list[str], image_line: int) -> list[int] | None:
    """The list numbers of the legend for the image on ``image_line``, or None if it has none.

    An image at the top level is followed by its box: the first ``??? info "What …"`` before
    the next image or heading, whose items are the four-space-indented numbered lines inside
    it. An image inside such a box is followed by its list, at the image's own indent.
    """
    indent = _indent(lines[image_line])
    if indent:
        return _numbers_in_box(lines, image_line, indent)
    for i in range(image_line + 1, len(lines)):
        line = lines[i]
        if _IMAGE.search(line) or line.startswith("#"):
            return None
        if _LEGEND.match(line):
            numbers = []
            for body in lines[i + 1 :]:
                if body and not body.startswith(" "):
                    break
                match = _ITEM.match(body)
                if match:
                    numbers.append(int(match.group(1)))
            return numbers
    return None


def _legends() -> dict[str, list[int] | None]:
    found = {}
    pages = sorted(page for folder in PAGE_DIRS for page in folder.rglob("*.md"))
    for page in pages:
        lines = page.read_text(encoding="utf-8-sig").splitlines()
        for n, line in enumerate(lines):
            match = _IMAGE.search(line)
            if match:
                found[match.group("path")] = legend_numbers(lines, n)
    return found


def _counts() -> dict[str, int]:
    return json.loads(CALLOUTS.read_text(encoding="utf-8-sig"))


@pytest.mark.parametrize("image", sorted(_counts()))
def test_every_marker_has_its_own_legend_line(image):
    legends = _legends()
    assert image in legends, f"{image} has markers but no page shows it"
    numbers = legends[image]
    assert numbers is not None, f"{image} has markers but no legend box follows it"
    expected = list(range(1, _counts()[image] + 1))
    assert numbers == expected, (
        f"{image}: {len(expected)} markers but the legend numbers {numbers}. Give each "
        "marker its own list item, in order: a line that names two markers shifts every "
        "line after it."
    )


def test_the_check_catches_a_line_that_names_two_markers():
    combined = [
        "![A dialog.](../assets/user-guides/x.png)",
        "",
        '??? info "What everything on this screen does"',
        "    1. **Name**: what it is called.",
        "    2. **Zoom out** and 3. **Zoom in**: zoom the frame.",
        "    4. **Close**: closes it.",
    ]
    assert legend_numbers(combined, 0) == [1, 2, 4]
    assert legend_numbers(combined, 0) != [1, 2, 3, 4]


def test_the_check_reads_a_legend_inside_the_box_that_holds_its_image():
    boxed = [
        '??? info "What everything in the editor does"',
        "    ![The editor.](../assets/user-guides/x.png)",
        "",
        "    1. **Zoom out**: shows more.",
        "    2. **Zoom in**: shows less.",
        "",
        "**Next:** somewhere.",
        "    3. not part of the box",
    ]
    assert legend_numbers(boxed, 1) == [1, 2]
    # An image boxed under a title that is not a legend has none.
    boxed[0] = '??? info "About the pictures"'
    assert legend_numbers(boxed, 1) is None
