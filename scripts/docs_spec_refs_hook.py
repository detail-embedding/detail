"""mkdocs hook — the Python API page shows its docstrings without design-plan notes ("§16").

A shim; the rules and their reasons live in :mod:`detail.spec_refs`. Docstrings keep their notes
because the developer reading the code is who they are for. This page shows the same docstrings
to users, who cannot follow a note into the unpublished design plan.

Only the prose is cleaned. The collapsed "Source code" listings (``<pre>`` blocks) show the code
exactly as written, notes included, because a listing that differs from the file is worse than
a note.
"""

import re

from detail.spec_refs import strip_spec_refs

_API_PAGE = "reference/api.md"
_CODE_BLOCK = re.compile(r"(<pre\b.*?</pre>)", re.DOTALL)


def clean_api_html(html: str) -> str:
    """``html`` with the notes removed outside its ``<pre>`` code listings."""
    parts = _CODE_BLOCK.split(html)
    return "".join(
        part if part.startswith("<pre") else strip_spec_refs(part) for part in parts
    )


def on_page_content(html: str, page=None, **_kwargs) -> str:
    """Clean the Python API page; every other page is written without notes."""
    src = getattr(getattr(page, "file", None), "src_uri", None)
    return clean_api_html(html) if src == _API_PAGE else html
