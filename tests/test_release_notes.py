"""A release cannot be numbered without its Release notes (#246).

**The class: a page a release owes, that nothing asks for.** `docs/changelog.md` says it covers
"each labelled release", and it opened with one section, v1.0.0. No rule, skill step or test made
the next release add its own: whether a release got notes depended on somebody remembering. The
same hand-testing found the two facts that had already drifted apart with nobody noticing: the
page said v1.0.0 while `pyproject.toml` and `detail/__init__.py` said 0.1.0.

**How it hid.** Nothing is wrong at any line. A page that is one section short reads as a
finished page, and a version number that was never moved is still a version number.

**The rule.** Notes are written when a release is made, not with each change (`CONTRIBUTING.md`,
*Make a release*): a line per pull request under an "Unreleased" heading is a line every open
branch edits. So the check is on the number. Moving Detail's version is the one step a release
cannot skip, and this file fails until the page's first section is that version:

- the page's first section is ``v<detail.__version__>``;
- every ``##`` heading on the page is a release, newest first, and none is empty, so an
  "Unreleased" section or a heading with nothing under it does not pass for notes;
- the three hand-kept copies of the number agree: `detail/__init__.py`, `pyproject.toml` and
  `uv.lock` (CI installs from the lock and refuses one that trails `pyproject.toml`).

**What it does not check.** That the release was labelled in git: a label is made after the
change that moves the number merges, and CI's checkout carries no labels. And that the notes are
any good: it counts a section with one bullet as written.
"""

import pathlib
import re
import tomllib

import detail

REPO = pathlib.Path(__file__).resolve().parent.parent
NOTES = REPO / "docs" / "changelog.md"

_HEADING = re.compile(r"^## +(.*?)\s*$", re.M)
_RELEASE = re.compile(r"v(\d+)\.(\d+)\.(\d+)")
_BULLET = re.compile(r"^- +\S", re.M)

FIX = "See CONTRIBUTING.md, *Make a release*."


def sections(notes: str) -> list[tuple[str, str]]:
    """The page's ``##`` sections in page order, as ``(heading, text under it)``."""
    found = list(_HEADING.finditer(notes))
    ends = [m.start() for m in found[1:]] + [len(notes)]
    return [(m.group(1), notes[m.end() : end]) for m, end in zip(found, ends)]


def problems(notes: str, version: str) -> list[str]:
    """What is wrong with the Release notes page for a Detail numbered ``version``."""
    out = []
    releases = []
    for heading, body in sections(notes):
        release = _RELEASE.fullmatch(heading)
        if release is None:
            out.append(
                f"'## {heading}' is not a release: every section is '## vN.N.N'. {FIX}"
            )
            continue
        releases.append((heading, tuple(int(part) for part in release.groups())))
        if not _BULLET.search(body):
            out.append(f"'## {heading}' has no bullet under it. {FIX}")
    if not releases or releases[0][0] != f"v{version}":
        first = releases[0][0] if releases else "nothing"
        out.append(
            f"Detail's version is {version} but the page's first release is {first}. "
            f"Add a '## v{version}' section at the top of docs/changelog.md. {FIX}"
        )
    numbers = [number for _heading, number in releases]
    if numbers != sorted(set(numbers), reverse=True):
        order = ", ".join(heading for heading, _number in releases)
        out.append(f"The releases are not newest first, each once: {order}. {FIX}")
    return out


def test_release_notes_open_with_this_version():
    assert problems(NOTES.read_text(encoding="utf-8-sig"), detail.__version__) == []


def test_the_three_copies_of_the_version_agree():
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8-sig"))
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8-sig"))
    locked = [p["version"] for p in lock["package"] if p["name"] == "detail"]
    assert {
        "detail/__init__.py": detail.__version__,
        "pyproject.toml": pyproject["project"]["version"],
        "uv.lock": locked[0] if len(locked) == 1 else locked,
    } == dict.fromkeys(
        ("detail/__init__.py", "pyproject.toml", "uv.lock"), detail.__version__
    ), f"Set all three to the same number. {FIX}"


_PAGE = """# Release notes

Intro.

## v1.1.0

- **A thing.** What it does.

## v1.0.0

The first labelled release.

- **Another.** Words.
"""


def test_the_example_page_is_clean():
    # The negative cases below each change one thing in this page, so it has to pass first.
    assert problems(_PAGE, "1.1.0") == []
    assert [heading for heading, _body in sections(_PAGE)] == ["v1.1.0", "v1.0.0"]


def test_the_check_would_catch_a_version_with_no_section():
    (problem,) = problems(_PAGE, "1.2.0")
    assert "version is 1.2.0 but the page's first release is v1.1.0" in problem
    # A page with no releases at all, and a section that exists but is not first.
    assert len(problems("# Release notes\n\nIntro.\n", "1.0.0")) == 1
    assert any("first release is v1.1.0" in p for p in problems(_PAGE, "1.0.0"))


def test_the_check_would_catch_an_unreleased_section():
    page = _PAGE.replace("## v1.1.0", "## Unreleased")
    assert any("'## Unreleased' is not a release" in p for p in problems(page, "1.0.0"))
    # A release heading with words after it is not one either.
    page = _PAGE.replace("## v1.1.0", "## v1.1.0 (draft)")
    assert any(
        "'## v1.1.0 (draft)' is not a release" in p for p in problems(page, "1.1.0")
    )


def test_the_check_would_catch_an_empty_section():
    page = _PAGE.replace("- **A thing.** What it does.\n", "Notes to come.\n")
    assert problems(page, "1.1.0") == [f"'## v1.1.0' has no bullet under it. {FIX}"]


def test_the_check_would_catch_releases_out_of_order_or_twice():
    swapped = _PAGE.replace("v1.1.0", "v0.9.0")
    assert any("not newest first" in p for p in problems(swapped, "0.9.0"))
    twice = _PAGE.replace("v1.0.0", "v1.1.0")
    assert any("not newest first" in p for p in problems(twice, "1.1.0"))
    # Numbers compare as numbers: v1.10.0 is newer than v1.9.0.
    assert (
        problems(
            _PAGE.replace("v1.1.0", "v1.10.0").replace("v1.0.0", "v1.9.0"), "1.10.0"
        )
        == []
    )
