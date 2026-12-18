"""The issue numbers a pull request's body closes, read the way GitHub reads ``Closes #N``.

Run by `.github/workflows/close-part-issues.yml` when a part of a large feature merges into the
feature's branch (`CONTRIBUTING.md`, *Issues*). GitHub closes the issues a pull request names with
``Closes #N`` only when it merges into the default branch, so without the workflow a part's issue
would stay open until the whole feature reached `main`, and the next part's *Start after* check
would wait for ever.

The form is GitHub's short one, the one this repository's rules write (``CLAUDE.md``, *Issues*):
a keyword (``close``, ``closes``, ``closed``, ``fix``, ``fixes``, ``fixed``, ``resolve``,
``resolves``, ``resolved``, any case), an optional colon, at least one space, then ``#N``. One
keyword names one issue: ``Closes #1, #2`` closes #1 only, as GitHub does. Not a closing
reference: a keyword inside a longer word (``prefixes #3``), a bare mention (``See #5``), or
``#5abc``. GitHub also reads two long forms for an issue in the same repository,
``owner/repo#N`` and the issue's URL; this does not, so a part that names its issue that way
leaves it to be closed by hand. Each number is returned once, in the order it first appears.

Usage (the workflow's form)::

    python3 scripts/closing_refs.py BODY_FILE

prints one number per line. Standard library only: the workflow checks out this file alone.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

KEYWORDS = (
    "close",
    "closes",
    "closed",
    "fix",
    "fixes",
    "fixed",
    "resolve",
    "resolves",
    "resolved",
)

_USAGE = "usage: python3 scripts/closing_refs.py BODY_FILE"

# Longest first, so `closes` is not read as `close` followed by "s".
_KEYWORD = "|".join(sorted(KEYWORDS, key=len, reverse=True))
_CLOSING = re.compile(rf"\b(?:{_KEYWORD}):?[ \t]+#(\d+)(?!\w)", re.IGNORECASE)


def closing_numbers(body: str) -> list[int]:
    """The issue numbers ``body`` closes, each once, in order."""
    seen: list[int] = []
    for match in _CLOSING.finditer(body):
        number = int(match.group(1))
        if number not in seen:
            seen.append(number)
    return seen


def main(argv: list[str]) -> int:
    """Print the numbers ``argv[0]``'s body closes; 2 on the wrong arguments."""
    if len(argv) != 1:
        print(_USAGE, file=sys.stderr)
        return 2
    body = Path(argv[0]).read_text(encoding="utf-8-sig")
    for number in closing_numbers(body):
        print(number)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
