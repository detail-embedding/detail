"""A docs page that moved still answers at its old address.

The class: **a published address that dies when its page moves.** The docs site is linked from
outside the repository (a paper, an issue, a bookmark), so renaming or removing a page breaks
links nothing in the repository can see. ``detail/docs_moves.py`` holds the table of moved pages,
and ``scripts/gen_docs_moved_pages.py`` writes a forwarding page at each old address.

How it hides: a forwarding page is generated at build time, so no file on disk shows whether it is
there. A row that points at a page since renamed forwards to a 404; a generator dropped from
``mkdocs.yml`` writes nothing; and a strict build passes both, because nothing links to the old
address from inside the site.

The rule: every row's target is a page on disk (or a full URL), no row's old address is a live
page, and the real build has a forwarding page at every old address whose link lands on a built
page. The last check is in ``tests/test_docs_map.py``, which owns the one site build of a session.

Why not a plugin: the app builds its own help with ``mkdocs``, so a build plugin added in an
update is missing for anyone who pulls without reinstalling, and a missing plugin stops the whole
build. ``test_the_docs_build_uses_no_redirects_plugin`` keeps it from coming back.
"""

import pathlib

import pytest
import yaml

from detail import docs_moves

REPO = pathlib.Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"
MKDOCS_YML = REPO / "mkdocs.yml"


class _TolerantLoader(yaml.SafeLoader):
    """SafeLoader that ignores mkdocs' custom tags (``!ENV``, ``!!python/...``)."""


_TolerantLoader.add_multi_constructor(None, lambda loader, suffix, node: None)


def _plugins() -> dict[str, dict]:
    """``mkdocs.yml``'s plugins as name → options."""
    config = yaml.load(
        MKDOCS_YML.read_text(encoding="utf-8-sig"), Loader=_TolerantLoader
    )
    out: dict[str, dict] = {}
    for entry in config["plugins"]:
        if isinstance(entry, str):
            out[entry] = {}
        else:
            out.update({name: options or {} for name, options in entry.items()})
    return out


def _dead_targets(moved: dict[str, str]) -> list[str]:
    """Rows whose target is neither a docs page on disk nor a full URL."""
    return [
        f"{old} -> {new}"
        for old, new in moved.items()
        if not docs_moves.is_url(new) and not (DOCS / new).is_file()
    ]


def test_every_moved_page_points_at_a_page_on_disk():
    assert not _dead_targets(docs_moves.MOVED_PAGES), (
        "these rows of detail/docs_moves.py::MOVED_PAGES forward to a page that is not in "
        "docs/. Point each at where the page is now."
    )


def test_a_target_that_is_not_a_page_is_caught():
    """The negative case: the check above can fail."""
    assert _dead_targets({"old.md": "how-to/no-such-page.md"}) == [
        "old.md -> how-to/no-such-page.md"
    ]
    assert _dead_targets({"old.md": "https://example.com/x"}) == []


def test_no_old_address_is_a_live_page():
    live = [old for old in docs_moves.MOVED_PAGES if (DOCS / old).is_file()]
    assert not live, (
        "these old addresses in detail/docs_moves.py::MOVED_PAGES are pages again, so the "
        f"forwarding page would replace a real one. Remove the row: {live}"
    )


@pytest.mark.parametrize(
    ("old", "new", "link"),
    [
        (
            "user-guides/single-animal/keypoints.md",
            "how-to/keypoints.md",
            "../../how-to/keypoints.html",
        ),
        ("user-guides/old.md", "user-guides/configure.md", "configure.html"),
        ("old.md", "how-to/index.md", "how-to/index.html"),
        ("known-issues.md", "https://example.com/issues", "https://example.com/issues"),
    ],
)
def test_forwarding_link_is_relative_to_the_old_address(old, new, link):
    assert docs_moves.forwarding_link(old, new) == link


def test_forwarding_page_sends_the_browser_on_and_keeps_the_anchor():
    page = docs_moves.forwarding_page("a/old.md", "b/new.md")
    assert '<meta http-equiv="refresh" content="0; url=../b/new.html">' in page
    assert 'location.replace("../b/new.html" + location.hash)' in page
    assert '<a href="../b/new.html">' in page


def test_a_path_that_is_not_a_page_is_refused():
    with pytest.raises(ValueError, match="ends in .md"):
        docs_moves.forwarding_link("old.html", "how-to/index.md")


def test_the_generator_is_wired_into_the_build():
    scripts = _plugins()["gen-files"]["scripts"]
    assert "scripts/gen_docs_moved_pages.py" in scripts


def test_the_docs_build_uses_no_redirects_plugin():
    assert "redirects" not in _plugins(), (
        "mkdocs.yml loads the redirects plugin. The app builds its own help, and a build plugin "
        "is missing for anyone who updates without reinstalling, which stops the build. Add the "
        "moved page to detail/docs_moves.py::MOVED_PAGES instead."
    )
