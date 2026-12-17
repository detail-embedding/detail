"""Every window a GUI test opens is destroyed at that test's end, by Qt, while it is whole.

**The class: a widget left for the cyclic collector**, written up on ``_windows_die_with_their_test``
in ``tests/gui/conftest.py``: a dropped window is cleared by the collector before Qt destroys it,
and its event filters and ``destroyed`` slots then run on objects with no attributes and functions
with no globals — a segfault and two "has no attribute" errors, each in a later test that never
touched the window.

- ``test_a_window_a_test_opens`` / ``test_is_gone_when_the_next_test_starts`` — the fixture runs, in
  order, in one file (``--dist loadfile`` keeps a file on one worker).
- ``test_only_windows_python_owns_are_destroyed`` — a top-level something else owns (a completer's
  popup) is left to its owner: deleting it here was a double free, a segfault in ``~QCompleter``.
- ``test_a_window_made_inside_dies_and_one_made_before_is_left`` and
  ``test_a_module_scoped_fixtures_windows_die_with_their_module`` — the windows a module-scoped
  fixture builds (``test_requirements.py``'s ``walked``) existed before every test, so the
  per-test fixture never destroys them; a module-scoped twin does, with the same body. A file
  cannot watch its own module end, so the second checks the twin is there, autouse and
  module-scoped, and the first checks the body. Measured with a probe after
  ``test_requirements.py``: 168 top-level windows alive without the twin, 0 with it.
"""

from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtWidgets import QCompleter, QLineEdit, QWidget

from tests.gui.conftest import destroy_new_windows, windows_die_after

_OPENED: list[QWidget] = []


def test_a_window_a_test_opens(qapp):
    window = QWidget()
    window.show()
    _OPENED.append(window)  # kept alive past the test, the way a leaked cycle keeps one


def test_is_gone_when_the_next_test_starts(qapp):
    assert _OPENED, "runs after test_a_window_a_test_opens"
    assert sip.isdeleted(_OPENED[0]), "the previous test's window outlived its test"


def test_only_windows_python_owns_are_destroyed(qapp):
    before = {int(sip.unwrapinstance(w)) for w in qapp.topLevelWidgets()}
    edit = QLineEdit()
    completer = QCompleter(["alpha", "beta"], edit)
    edit.setCompleter(completer)
    popup = completer.popup()  # a top-level the completer owns
    assert popup.isWindow()
    assert destroy_new_windows(qapp, before) == 1
    assert sip.isdeleted(edit)
    del completer, popup, edit


def test_a_window_made_inside_dies_and_one_made_before_is_left(qapp):
    earlier = QWidget()
    with windows_die_after(qapp):
        inside = QWidget()
        inside.show()
    assert sip.isdeleted(inside)
    assert not sip.isdeleted(earlier)


def test_a_module_scoped_fixtures_windows_die_with_their_module(request):
    name = "_windows_die_with_their_module"
    # Private, and fail-closed: a pytest that renames it fails here rather than passing.
    defs = request._fixturemanager.getfixturedefs(name, request.node)
    assert defs, "nothing destroys the windows a module-scoped fixture builds"
    assert defs[-1].scope == "module", defs[-1].scope
    assert (
        name in request.fixturenames
    ), "it must be autouse, so every GUI module has it"
