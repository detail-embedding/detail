"""A stored file's format number comes from the table of formats, never from a module.

The class this guards: **a second copy of a format's number**. Each store used to hold
``SCHEMA_VERSION = 1`` and stamp it on what it wrote, and readers compared against their
own copy. Thirty-three constants agreed only because every one was 1: the first format to
move to 2 would have been written as 2 by its writer and refused, or worse read, by
whichever reader still held a 1. Nothing is wrong at the line where a copy is written.

The rule: the number is in ``core/formats.py``; the record doorway (``core/records.py``)
and the zarr doorway (``storage/zarr_store.py``) are the only code that writes it
(``DESIGN_PLAN.md`` §2 *Stored formats*). This scan finds a module-level
``SCHEMA_VERSION =``, a literal ``"schema_version": <int>`` in a mapping, and an
assignment to ``attrs["schema_version"]`` anywhere else in ``detail/``.
"""

from __future__ import annotations

import ast
import pathlib
import textwrap

PACKAGE = pathlib.Path(__file__).resolve().parents[2] / "detail"

#: The modules that write a format's number: the two doorways.
DOORWAYS = frozenset({"core/records.py", "storage/zarr_store.py"})

NUMBER_KEY = "schema_version"

#: ``{path under detail/: (copies, why)}``: copies that stay for now. **An entry is a
#: claim**: one the scan no longer finds, or finds a different count of, fails below.
ALLOWED: dict[str, tuple[int, str]] = {
    "storage/spatial.py": (
        4,
        "the calibration block inside recording.yaml carries a nested schema_version: 1 "
        "that nothing reads. Dropping it changes recording.yaml's shape, which is "
        "recorded as a ShapeChange with a new sample set named for the release; it goes "
        "when that set is built (#178, step 4)",
    ),
}


def copies(source: str) -> list[tuple[int, str]]:
    """``(line, what)`` for every copy of a format number in ``source``."""
    tree = ast.parse(source)
    found = []
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and target.id == "SCHEMA_VERSION":
                found.append((node.lineno, "a module-level SCHEMA_VERSION"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (
                    isinstance(key, ast.Constant)
                    and key.value == NUMBER_KEY
                    and isinstance(value, ast.Constant)
                    and isinstance(value.value, int)
                ):
                    found.append(
                        (key.lineno, f'a literal "{NUMBER_KEY}": {value.value}')
                    )
        elif isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.slice, ast.Constant)
                    and target.slice.value == NUMBER_KEY
                    and isinstance(target.value, ast.Attribute)
                    and target.value.attr == "attrs"
                ):
                    found.append(
                        (node.lineno, f'an assignment to attrs["{NUMBER_KEY}"]')
                    )
    return sorted(found)


def test_no_module_holds_a_copy_of_a_format_number():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel in DOORWAYS:
            continue
        found = copies(path.read_text(encoding="utf-8-sig"))
        allowed = ALLOWED.get(rel, (0, ""))[0]
        if len(found) != allowed:
            offenders += [f"detail/{rel}:{line}: {what}" for line, what in found]
            if allowed:
                offenders.append(f"detail/{rel}: ALLOWED says {allowed} copies")
    assert not offenders, (
        "a format's number lives in core/formats.py and is written by the doorways "
        "(records.write_record, zarr_store.open_group); name the format instead of "
        "writing a number:\n" + "\n".join(offenders)
    )


def test_the_scan_would_catch_each_copy():
    source = textwrap.dedent('''
        SCHEMA_VERSION = 1
        OTHER: int = 3

        def write(path, record, root):
            """Never write "schema_version": 1 here."""
            body = {"schema_version": 1, **record}
            root.attrs["schema_version"] = SCHEMA_VERSION
            self._root.attrs["schema_version"] = 2
            return body
        ''')
    assert [what for _line, what in copies(source)] == [
        "a module-level SCHEMA_VERSION",
        'a literal "schema_version": 1',
        'an assignment to attrs["schema_version"]',
        'an assignment to attrs["schema_version"]',
    ]


def test_the_scan_leaves_what_is_not_a_copy():
    source = textwrap.dedent("""
        SCHEMA_VERSION: int = 1 if False else 1  # annotated: still a copy

        def read(body, root):
            number = body.get("schema_version", 1)
            known = {"schema_version": number}
            first = next(iter(root.attrs)) == "schema_version"
            root.attrs["built_from"] = "digest"
            return number, known, first
        """)
    assert [what for _line, what in copies(source)] == ["a module-level SCHEMA_VERSION"]


def test_both_doorways_exist():
    for rel in DOORWAYS:
        assert (PACKAGE / rel).is_file(), rel


def test_every_exemption_names_a_file_and_says_why():
    for rel, (count, why) in ALLOWED.items():
        assert (PACKAGE / rel).is_file(), rel
        assert count > 0 and len(why) > 40, rel
