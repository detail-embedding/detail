"""mkdocs-gen-files script — leave a forwarding page at the address of every page that moved.

Runs at ``mkdocs build`` (wired in ``mkdocs.yml`` under the ``gen-files`` plugin). The table of
moved pages and the HTML are in ``detail/docs_moves.py``; add a moved or removed page there.
"""

import mkdocs_gen_files

from detail.docs_moves import forwarding_pages

for _path, _html in forwarding_pages().items():
    with mkdocs_gen_files.open(_path, "w", encoding="utf-8") as _f:
        _f.write(_html)
