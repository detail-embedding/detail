"""Text a user reads carries no design-plan section notes ("§16").

**The class: a pointer written for developers, in a string that is shown to users.** A ``§N``
points at section N of ``DESIGN_PLAN.md``, which is not published. Every string written in the
code and shown outside it carried them to users: 45 in CLI help (``detail --help`` and the CLI
commands page), 5 in parameter descriptions (GUI tooltips, ``--help``, the Parameters and module
pages), error messages, two GUI messages, an exported NWB file's description, three lines of
hand-written docs, and 136 in the prose of the Python API page. Nothing failed: a note reads as
ordinary text to everyone who already knows the plan.

The rule (``detail/spec_refs.py``): those strings are written without notes, and this file scans
each kind. Docstrings keep their notes, because their reader is the developer; the Python API
page removes them from its prose as the site is built (``scripts/docs_spec_refs_hook.py``),
checked here against every docstring the page renders.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from pathlib import Path

from detail.configs.describe import describe_config
from detail.configs.describe import iter_config_models
from detail.spec_refs import strip_spec_refs
from tests.test_docs_voice import user_pages

_ROOT = Path(__file__).resolve().parent.parent
_DETAIL = _ROOT / "detail"
_DOCS = _ROOT / "docs"


def has_spec_ref(text: str) -> bool:
    """Whether ``text`` carries a design-plan section note."""
    return "§" in text


#: Files whose string literals may hold a "§" that is not a note: the console's
#: transliteration table maps the character itself, and the rules module matches it.
_NOT_NOTES = {"console.py", "spec_refs.py"}


# --- CLI help ---------------------------------------------------------------------------------


def _cli_help_offenders(command, path=("detail",)) -> list[str]:
    out = []
    for text in (command.help, command.short_help):
        if text and has_spec_ref(text):
            out.append(" ".join(path))
    for param in command.params:
        if has_spec_ref(getattr(param, "help", None) or ""):
            out.append(f"{' '.join(path)} --{param.name}")
    for name, sub in sorted(getattr(command, "commands", {}).items()):
        out += _cli_help_offenders(sub, (*path, name))
    return out


def test_cli_help_carries_no_section_notes():
    from detail.cli import main

    offenders = _cli_help_offenders(main)
    assert not offenders, (
        "CLI help is read in `detail --help` and on the CLI commands page, where a design-plan "
        f"note leads nowhere. Reword these: {sorted(set(offenders))}"
    )


def test_the_cli_scan_catches_a_note():
    import click

    @click.group()
    def root():
        """Root."""

    @root.command()
    @click.option("--x", help="An option (§16).")
    def sub(x):
        """A command (§16)."""

    assert _cli_help_offenders(root) == ["detail sub", "detail sub --x"]


# --- parameter descriptions -------------------------------------------------------------------


def test_parameter_descriptions_carry_no_section_notes():
    offenders = [
        f"{module_id}.{row['name']}"
        for module_id, model in iter_config_models()
        for row in describe_config(model)
        if has_spec_ref(row["help"] or "")
    ]
    assert not offenders, (
        "a field description is its GUI tooltip, its --help line and its docs row. Reword: "
        f"{offenders}"
    )


# --- string literals in the code ---------------------------------------------------------------


def _literal_offenders(source: str) -> list[int]:
    """Lines of string literals holding a note, other than docstrings and bare string statements."""
    tree = ast.parse(source)
    prose = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body:
            first = body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                prose.add(id(first.value))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            prose.add(id(node.value))
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and has_spec_ref(node.value)
        and id(node) not in prose
    )


def test_string_literals_carry_no_section_notes():
    """Error messages, GUI text and exported metadata are strings users read."""
    offenders = []
    for path in sorted(_DETAIL.rglob("*.py")):
        if path.name in _NOT_NOTES:
            continue
        for line in _literal_offenders(path.read_text(encoding="utf-8-sig")):
            offenders.append(f"{path.relative_to(_ROOT).as_posix()}:{line}")
    assert not offenders, (
        "these strings are shown to users (an error, a label, a file's metadata); a design-plan "
        f"note there leads nowhere. Reword: {offenders}"
    )


def test_the_literal_scan_catches_a_note_and_spares_docstrings():
    source = '''
def f():
    """A docstring may point at §16."""
    "So may a bare string statement (§16)."
    raise ValueError("but not a message (§16)")
'''
    assert _literal_offenders(source) == [5]


# --- hand-written user docs --------------------------------------------------------------------


def test_user_docs_carry_no_section_notes():
    """The same page set the voice and name checks read: the nav, plus the intros the
    generated pages inline."""
    pages = [_DOCS / rel for rel in user_pages()]
    assert len(pages) > 20, "the page list is too short to mean anything"
    offenders = [
        f"{page.relative_to(_ROOT).as_posix()}:{n}"
        for page in pages
        for n, line in enumerate(page.read_text(encoding="utf-8-sig").splitlines(), 1)
        if has_spec_ref(line)
    ]
    assert (
        not offenders
    ), f"user docs pointing into the unpublished design plan: {offenders}"


# --- the Python API page ----------------------------------------------------------------------


def _api_page_docstrings() -> list[tuple[str, str]]:
    """``(name, docstring)`` for every class on the API page and every member it renders."""
    targets = re.findall(
        r"^::: ([\w.]+)\s*$",
        (_DOCS / "reference" / "api.md").read_text(encoding="utf-8-sig"),
        re.MULTILINE,
    )
    assert targets, "reference/api.md names no objects; this check would pass vacuously"
    out = []
    for target in targets:
        module_name, _, attr = target.rpartition(".")
        obj = getattr(importlib.import_module(module_name), attr)
        out.append((target, inspect.getdoc(obj) or ""))
        for name, member in inspect.getmembers(obj):
            doc = inspect.getdoc(member) if not name.startswith("__") else None
            if doc:
                out.append((f"{target}.{name}", doc))
    return out


def test_the_api_page_build_step_removes_every_note():
    """The hook's rules cover every note the page's docstrings carry, not just the samples."""
    docs = _api_page_docstrings()
    assert (
        sum(has_spec_ref(doc) for _, doc in docs) > 50
    ), "the API docstrings carry almost no notes; this check no longer reaches them"
    left = [name for name, doc in docs if has_spec_ref(strip_spec_refs(doc))]
    assert not left, f"notes the build step leaves on the API page: {left}"


def test_the_build_step_leaves_code_listings_alone():
    from scripts.docs_spec_refs_hook import clean_api_html

    html = '<p>A run (§16).</p><pre><code>"""A run (§16)."""</code></pre>'
    assert (
        clean_api_html(html)
        == '<p>A run.</p><pre><code>"""A run (§16)."""</code></pre>'
    )


def test_the_rules_keep_the_sentence():
    cases = {
        "Import a bundle (§15).": "Import a bundle.",
        "a template, §11)": "a template)",
        "(§14 egocentric alignment)": "(egocentric alignment)",
        "(§4, Tenet 8)": "(Tenet 8)",
        "Calibrate a §20 query run": "Calibrate a query run",
        "because §24 makes a comparison": "because the design makes a comparison",
        "§22 requires it": "The design requires it",
        "(DESIGN_PLAN §26).": ".",
        "(§26 *Assignment*); next": "; next",
        "(§5/§12) and": " and",
    }
    for text, expected in cases.items():
        assert strip_spec_refs(text) == expected, text
