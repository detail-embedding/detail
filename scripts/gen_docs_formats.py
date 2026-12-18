"""mkdocs-gen-files: the *Stored files* reference page, from the table of formats.

Every section comes off ``core/formats.py`` through ``detail.core.formats_docs``, so a
format added to the table is on the page with no edit here. The first release of each
shape is worked out (``formats_docs.shape_release``), never typed.

The hand-written prose is ``stored-files-intro.md`` (before the list).
"""

import functools
from pathlib import Path

import mkdocs_gen_files

from detail.core import formats_docs

_REPO = Path(__file__).resolve().parent.parent
# One git lookup per saved shape file, however many times the page asks.
_lookup = functools.lru_cache(maxsize=None)(formats_docs.first_release)
_intro = (_REPO / "docs" / "stored-files-intro.md").read_text(encoding="utf-8-sig")

with mkdocs_gen_files.open(
    "reference/stored-files.md", mode="w", encoding="utf-8"
) as f:
    f.write(
        formats_docs.page(
            _intro,
            lambda row, shape: formats_docs.shape_release(row, shape, _lookup),
        )
    )
