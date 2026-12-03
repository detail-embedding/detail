"""Each reader reaches the install page for their own system.

The class: a reader on one system is routed to an install page written for another, and
follows it. It happened on a Windows computer: the README's top **Install** link went to
Getting started, a terse page with a Windows tab that told the reader to run `pipx install uv`
(Windows does not ship pipx) and assumed Git, winget and administrator rights it never
mentioned. The step-by-step Windows guide that covers all of those was one link further down,
unread. Getting started is now the macOS / from-source install with no Windows steps, and the
README's Install link goes to the page that asks which computer you have.
"""

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_README = _REPO_ROOT / "README.md"
_MACOS_PAGE = _REPO_ROOT / "docs" / "getting-started.md"
_CHOOSER = "user-guides/index.html#choose-your-install-page"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def test_readme_install_link_asks_which_computer_you_have():
    first_link_line = next(
        line for line in _read(_README).splitlines() if "**[Install](" in line
    )
    assert _CHOOSER in first_link_line, first_link_line


def test_macos_install_page_has_no_windows_install_path():
    text = _read(_MACOS_PAGE)
    assert '=== "Windows"' not in text, "a Windows tab: Windows readers use the guide"
    assert "pipx" not in text, "pipx is not on Windows, and the page is not for Windows"
    assert (
        "user-guides/install-windows.md" in text
    ), "send a Windows reader to the guide"
    assert "user-guides/install-linux.md" in text, "send a Linux reader to the guide"
