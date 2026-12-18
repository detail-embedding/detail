"""Home with an experiment this Detail cannot open beside one it can.

Two shapes of that experiment, each beside a healthy one:

- **made by a newer Detail**: ``config.yaml``'s number is above the one this copy reads. A
  later release raises it when an experiment first uses a feature an older copy would
  misread. Its card carries the sentence every surface uses, and a double-click explains it
  rather than opening it;
- **a pre-release folder** (``sessions/`` and no ``recordings/``), which raises a plain
  ``ValueError`` and not a ``UserInputError``. A listing that caught only the second would
  let one such folder stop the app's front door.

In both, Home builds and the healthy experiment's card fills in its counts. The card itself
and the general case are ``tests/gui/test_unreadable_records.py`` (#152, #157).
"""

from __future__ import annotations

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest

from detail.api.experiment import Experiment
from detail.gui import unreadable as unreadable_ui
from detail.storage import experiment as experiment_store
from detail.storage import locations
from tests.gui.conftest import drain_busy_calls


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(locations, "DEFAULT_ROOT", tmp_path / "DetailExperiments")
    healthy = Experiment.create("healthy")
    healthy.add_recording("boxA")
    return healthy


def _make_newer(name: str) -> Experiment:
    experiment = Experiment.create(name)
    config = experiment.dir / "config.yaml"
    config.write_text(
        config.read_text(encoding="utf-8-sig").replace(
            "schema_version: 1", "schema_version: 3"
        ),
        encoding="utf-8",
    )
    return experiment


def _home(qapp, opened: list):
    from detail.gui.pages import HomePage

    page = HomePage(on_open=opened.append)
    page.resize(900, 420)
    page.show()
    drain_busy_calls(qapp)
    return page


def _texts(widget) -> list[str]:
    from PyQt6.QtWidgets import QLabel

    return [label.text() for label in widget.findChildren(QLabel)]


def test_a_newer_experiment_has_a_card_that_says_to_update(qapp, workspace, tmp_path):
    newer = _make_newer("from_the_future")
    opened: list = []

    page = _home(qapp, opened)

    assert [card._experiment.name for card in page._cards] == ["healthy"]
    (card,) = page._unreadable_cards
    texts = _texts(card)
    assert "from_the_future" in texts
    assert experiment_store.NEWER_DETAIL in texts
    assert card._entry.reason.splitlines() == [
        experiment_store.NEWER_DETAIL,
        "config.yaml: number 3; this Detail reads up to 2",
    ]
    assert card._root == newer.dir
    assert card.height() == page._cards[0].height()
    # The healthy card still fills in: one recording, read on its own (#157).
    assert any("1 recording" in text for text in _texts(page._cards[0]))

    image = tmp_path / "home_newer.png"
    assert page.grab().save(str(image))
    assert image.stat().st_size > 0


def test_a_double_click_on_the_newer_card_explains_and_opens_nothing(
    qapp, workspace, monkeypatch
):
    _make_newer("from_the_future")
    opened: list = []
    page = _home(qapp, opened)
    (card,) = page._unreadable_cards
    shown = []
    monkeypatch.setattr(
        unreadable_ui.UnreadableDialog,
        "exec",
        lambda dialog: shown.append(_texts(dialog)),
    )

    QTest.mouseDClick(card, Qt.MouseButton.LeftButton)

    assert opened == []
    (texts,) = shown
    assert any(experiment_store.NEWER_DETAIL in text for text in texts)
    assert any("number 3; this Detail reads up to 2" in text for text in texts)
    assert any("Update Detail on this computer" in text for text in texts)
    assert not any("Fix or replace" in text for text in texts)


def test_a_pre_release_folder_does_not_stop_home(qapp, workspace):
    legacy = locations.DEFAULT_ROOT / "old_layout"
    (legacy / "sessions").mkdir(parents=True)
    (legacy / "config.yaml").write_text(
        "schema_version: 1\nname: old_layout\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="legacy 'sessions/' layout") as raised:
        experiment_store.read_config(legacy)
    from detail.core.errors import UserInputError

    assert not isinstance(raised.value, UserInputError)

    page = _home(qapp, [])

    assert [card._experiment.name for card in page._cards] == ["healthy"]
    (card,) = page._unreadable_cards
    assert card._entry.id == "old_layout"
    assert "legacy 'sessions/' layout" in card._entry.reason
    assert any("1 recording" in text for text in _texts(page._cards[0]))
