"""Design-plan section notes ("§16") are for developers; text a user reads carries none.

A ``§N`` in this code points at section N of ``DESIGN_PLAN.md``, the internal spec, so the next
developer knows which rules govern the code in front of them. That file is not published, so to
a user the note is noise with nowhere to go. It reached users through every string that is
written in the code and shown outside it:

- a CLI command's docstring is its ``--help`` text, and the CLI commands page;
- a config field's description is its GUI tooltip, its ``--help`` line and its docs row;
- an exception message reaches the GUI's error dialog and the terminal;
- a docstring of the public API is the Python API page.

The first three are written without notes (``tests/test_spec_refs.py`` scans them). Docstrings
keep theirs, because there the developer is the reader; :func:`strip_spec_refs` removes them from
the Python API page as the site is built (``scripts/docs_spec_refs_hook.py``).
"""

from __future__ import annotations

import re

#: A section number: ``§16``, ``§6.5``, optionally named as the plan's (``DESIGN_PLAN §26``) and
#: followed by a sub-heading in emphasis (``§26 *Assignment*`` or its rendered ``<em>`` form).
_NUM = r"(?:DESIGN_PLAN(?:\.md)?\s+)?§\s?\d+(?:\.\d+)?"
_SUB = r"(?:\s+(?:\*[^*]+\*|<em>[^<]+</em>))?"
_NOTE = _NUM + _SUB
#: Verbs a note is the subject of in this codebase's prose ("§24 makes", "§19 reads").
_VERB = (
    r"(?:makes|requires|states|reads|says|keeps|is|has|does|forbids|allows|wants|needs"
    r"|defines|specifies|names|puts|asks|holds|records|gives|lists|calls|treats|expects)\b"
)

_RULES: list[tuple[re.Pattern, str]] = [
    # "(§16)", "(§16, §20)", "(DESIGN_PLAN §26)", "(§26 *Assignment*)" — the whole aside goes.
    (
        re.compile(r"\s*\(\s*" + _NOTE + r"(?:\s*(?:,|and|/)\s*" + _NOTE + r")*\s*\)"),
        "",
    ),
    # "(a fill-in template, §11)", "(it can't resume — §3)" — the note ends the aside.
    (re.compile(r"\s*(?:,|;|—|–)\s*" + _NOTE + r"(?=\s*\))"), ""),
    # "(§4, Tenet 8)" — the note starts the aside.
    (re.compile(r"(?<=\()" + _NOTE + r"\s*(?:,|;|/)\s*"), ""),
    # "(§14 egocentric alignment)" — the note qualifies words that stay.
    (re.compile(r"(?<=\()" + _NOTE + r"\s+"), ""),
    # "because §24 makes a comparison…" — the note is the subject, so the design stands in.
    (
        re.compile(
            r"(?:(?<=^)|(?<=[.!?]\s)|(?<=\"\"\"))" + _NOTE + r"(?=\s+" + _VERB + r")"
        ),
        "The design",
    ),
    (re.compile(_NOTE + r"(?=\s+" + _VERB + r")"), "the design"),
    # "§23's window model", "a §20 query run", "the §19 artifact" — the note is an adjective.
    (re.compile(_NOTE + r"(?:'s|’s)?\s+(?=[\w*<`(])"), ""),
    # "see §16." — nothing is left to say, so the pointer and its verb go.
    (
        re.compile(
            r"\s*\b(?:see|per|in|by|from|under)\s+" + _NOTE + r"(?=[.,;:)\s]|$)"
        ),
        "",
    ),
    # Whatever else: the bare note.
    (re.compile(r"\s*" + _NOTE), ""),
]


def strip_spec_refs(text: str) -> str:
    """``text`` with every design-plan section note removed.

    For text that was written for developers and is shown to users anyway (docstrings on the
    Python API page). Text written for users should carry no note in the first place.
    """
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    return text
