"""Docs pages that moved, and the page left at each old address to forward a reader on.

A published address outlives the page: the paper, an issue or a bookmark may point at it. When a
page moves or is removed, add its old path to ``MOVED_PAGES``; ``scripts/gen_docs_moved_pages.py``
writes a small HTML page at the old address, at ``mkdocs build``, that sends the browser to the new
one and keeps the ``#anchor``.

This is written here rather than taken from a plugin so the docs build needs nothing a reader's
install does not already have: the app builds its own help with ``mkdocs`` (``docs_access.py``),
and a plugin added later is missing for anyone who updates without reinstalling, which stops the
whole build. Guard: ``tests/test_docs_moves.py``.
"""

from __future__ import annotations

import html
import posixpath

#: Old docs path → where it went: a docs path, or a full URL for a page that left the site.
#: Both sides are source paths under ``docs/`` (``.md``), as they are written in ``mkdocs.yml``.
MOVED_PAGES: dict[str, str] = {
    "user-guides/single-animal/create-an-experiment.md": "how-to/build-an-experiment.md",
    "user-guides/single-animal/set-up-recordings.md": "how-to/set-up-a-recording.md",
    "user-guides/single-animal/detect-and-track.md": "how-to/detect-and-track.md",
    "user-guides/single-animal/keypoints.md": "how-to/keypoints.md",
    "user-guides/single-animal/embedding.md": "how-to/embedding.md",
    "user-guides/single-animal/location-export.md": "how-to/location-export.md",
    "user-guides/single-animal/behavior-scan.md": "how-to/behavior-scan.md",
    "user-guides/single-animal/clustering.md": "how-to/clustering.md",
    "known-issues.md": "https://github.com/detail-embedding/detail/issues",
}

_PAGE = """<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <title>This page has moved</title>
    <link rel="canonical" href="{url}">
    <script>location.replace({url_js} + location.hash)</script>
    <meta http-equiv="refresh" content="0; url={url}">
</head>
<body>
This page has moved to <a href="{url}">{url}</a>.
</body>
</html>
"""


def is_url(target: str) -> bool:
    """Whether a ``MOVED_PAGES`` target is a full URL rather than a docs path."""
    return target.startswith(("https://", "http://"))


def built_path(source: str) -> str:
    """The built ``.html`` path of a docs source path (the site uses flat URLs)."""
    if not source.endswith(".md"):
        raise ValueError(f"a docs page path ends in .md, got {source!r}")
    return source[: -len(".md")] + ".html"


def forwarding_link(old: str, new: str) -> str:
    """The link the page at ``old`` forwards to: ``new`` relative to it, or the URL as is."""
    if is_url(new):
        return new
    return posixpath.relpath(built_path(new), posixpath.dirname(built_path(old)) or ".")


def forwarding_page(old: str, new: str) -> str:
    """The HTML left at ``old``: it sends the browser to ``new`` and keeps the ``#anchor``."""
    link = forwarding_link(old, new)
    # A JS string literal inside <script>: quote it, and keep "</" from closing the tag.
    url_js = '"' + link.replace("\\", "\\\\").replace('"', '\\"').replace("</", "<\\/")
    return _PAGE.format(url=html.escape(link, quote=True), url_js=url_js + '"')


def forwarding_pages() -> dict[str, str]:
    """Every forwarding page to write: built path of the old address → its HTML."""
    return {
        built_path(old): forwarding_page(old, new) for old, new in MOVED_PAGES.items()
    }
