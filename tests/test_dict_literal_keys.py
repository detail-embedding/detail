"""Fail-closed guard: no dict literal in the repository writes the same key twice.

**The class.** Python keeps the last value of a key a dict literal repeats, and says nothing,
so the first entry is dead without a word. The repository's hand-kept tables are dict
literals (``tests/tiers.py``'s ``FILE_TIER``, the ``ALLOWED`` tables of the source scans, the
reasons in ``tests/test_no_orphan_functions.py``), and the checks that hold an entry to
"excuses something" look it up by key, so they only ever see the survivor. A second entry for a
file with another tier, or a second reason for one orphan, replaces the first silently.

**How it hid.** #189 added ``tests/storage/test_experiment_lock_processes.py`` to
``FILE_TIER`` twice, with two different comments and the same tier, and the suite was green:
``black`` does not look, and no linter runs here (``.pre-commit-config.yaml``). Swept when it
was found: it was the only one in ``detail/``, ``tests/`` and ``scripts/``.

**The rule.** A constant key appears once per dict literal.
"""

import ast
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_ROOTS = ("detail", "tests", "scripts")


def _repeated_keys(source: str) -> list[tuple[int, object]]:
    """``(line, key)`` for each constant key a dict literal in ``source`` writes again."""
    repeated = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Dict):
            continue
        seen = set()
        for key in node.keys:
            if isinstance(key, ast.Constant):
                if key.value in seen:
                    repeated.append((key.lineno, key.value))
                seen.add(key.value)
    return repeated


def test_no_dict_literal_repeats_a_key():
    found = [
        f"{path.relative_to(_REPO).as_posix()}:{line}: {key!r}"
        for root in _ROOTS
        for path in sorted((_REPO / root).rglob("*.py"))
        for line, key in _repeated_keys(path.read_text(encoding="utf-8-sig"))
    ]
    assert not found, (
        "a dict literal writes a key twice, and Python keeps only the last:\n"
        + "\n".join(found)
    )


def test_the_scan_would_catch_a_table_entry_written_twice():
    source = 'FILE_TIER = {\n    "a.py": "slow",\n    "b.py": "unit",\n    "a.py": "unit",\n}\n'
    assert _repeated_keys(source) == [(4, "a.py")]


def test_the_scan_passes_keys_that_only_look_alike():
    assert _repeated_keys('T = {"a": 1, "A": 2, "1": 3, 2: 4, **other}\n') == []
