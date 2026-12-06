"""The Linux install guide says the same thing in its summary, its steps and the app.

The class: **a page's statement about itself drifts from its own steps, or from the code
that writes the same command.** Three instances, all on the Linux install guide, all found
by following it on a real computer:

- *A sign-in the download does not need.* The guide installed the GitHub CLI and had a
  whole step, with a browser round trip, to sign in before downloading. The repository is
  public: ``git clone`` of its address needs no account. Nothing compared the download
  command with the address ``mkdocs.yml`` publishes.
- *Administrator rights nobody was told about.* The guide never said up front which steps
  need ``sudo``. A reader on a shared computer, with an account that cannot use it, found
  out at the first ``sudo`` command, after starting. The page now says it in three places
  (the *You will need* list, the at-a-glance boxes, the steps), and three statements of
  one fact drift.
- *A summary out of step with the steps.* The at-a-glance list links each step by its
  heading's anchor. ``mkdocs build --strict`` fails on a link to an anchor that is gone,
  but not on a step missing from the list, a step listed out of order, or a box whose
  words no longer match its heading.

How it hid: every existing docs guard checks a page against the site (links, nav, voice).
None reads a page's commands, so a page can be internally inconsistent, or disagree with
the command the app prints for the same job (``detail/checks/commands.py``), and stay
green.

The rule: the at-a-glance list is the numbered headings, in order; a step runs ``sudo``
exactly when the list and *You will need* say so; the download is a plain ``git clone`` of
the published address; and the install and activation lines are the ones the app writes.

Each predicate is a pure function over the page's text, so its negative case hands it a
literal. They are written for any install page, and applied to the Linux one only: the
Windows guide is being rewritten separately, and it can join the parametrization when it
has a *You will need* list of its own.
"""

import re
from pathlib import Path

from pymdownx.slugs import slugify

from detail.checks.commands import DETAIL_EXTRAS
from detail.checks import commands as app_commands

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LINUX_GUIDE = _REPO_ROOT / "docs" / "user-guides" / "install-linux.md"
# Launching again and updating moved off the install pages to one page, in a tab per computer.
_LAUNCH_PAGE = _REPO_ROOT / "docs" / "user-guides" / "launch-and-update.md"
_MKDOCS_YML = _REPO_ROOT / "mkdocs.yml"

# The same slug function, with the same setting, as `toc.slugify` in mkdocs.yml.
_slug = slugify(case="lower")

_STEP_HEADING = re.compile(r"^## (?P<number>\d+)\. (?P<title>.+)$")
_FLOW_ITEM = re.compile(r"^1\. \[(?P<text>[^\]]+)\]\(#(?P<anchor>[^)]+)\)(?P<rest>.*)$")
_NEEDS_SUDO = re.compile(
    r"Administrator rights \(`sudo`\) for steps? (?P<steps>\d+(?:(?:, | and )\d+)*)"
)
_SIGN_IN = re.compile(r"\bgh (?:auth|repo)\b|\binstall\b[^\n]*\bgh\b")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def step_headings(text: str) -> list[tuple[int, str]]:
    """Each numbered step heading as (number, title), in page order, step 0 included."""
    return [
        (int(m["number"]), m["title"])
        for m in map(_STEP_HEADING.match, text.splitlines())
        if m
    ]


def flow_items(text: str) -> list[tuple[str, str, str]]:
    """Each at-a-glance box as (link text, anchor, the rest of its line)."""
    inside = False
    items = []
    for line in text.splitlines():
        if line.startswith('<div class="guide-flow'):
            inside = True
        elif line.startswith("</div>"):
            inside = False
        elif inside:
            match = _FLOW_ITEM.match(line)
            if match:
                items.append((match["text"], match["anchor"], match["rest"]))
    return items


def flow_mismatches(text: str) -> list[str]:
    """Where the at-a-glance list and the numbered step headings disagree."""
    headings = step_headings(text)
    numbers = [number for number, _ in headings]
    problems = []
    start = numbers[0] if numbers else 1
    if start not in (0, 1) or numbers != list(range(start, start + len(numbers))):
        problems.append(f"steps are numbered {numbers}, not in order from 0 or 1")
    # The boxes are numbered by a CSS counter from 1; `from-zero` starts it at 0.
    if (start == 0) != _flow_counts_from_zero(text):
        problems.append(f"the steps start at {start}, and the list's numbers do not")
    wanted = [(title, _slug(f"{number}. {title}", "-")) for number, title in headings]
    listed = [(link_text, anchor) for link_text, anchor, _ in flow_items(text)]
    if listed != wanted:
        problems.append(f"the list has {listed}, the steps are {wanted}")
    return problems


def _flow_counts_from_zero(text: str) -> bool:
    return any(
        line.startswith('<div class="guide-flow') and "from-zero" in line
        for line in text.splitlines()
    )


def steps_running_sudo(text: str) -> set[int]:
    """The numbered steps with a `sudo` command in a fenced block.

    Only fenced blocks count: they are the commands a reader is told to run. A mention in
    running text ("run step 2's `sudo apt install` command") points at another step.
    """
    found = set()
    step = None
    fenced = False
    for line in text.splitlines():
        heading = _STEP_HEADING.match(line)
        if heading:
            step = int(heading["number"])
        elif line.startswith("## "):
            step = None
        elif line.strip().startswith("```"):
            fenced = not fenced
        elif fenced and step is not None and line.strip().startswith("sudo "):
            found.add(step)
    return found


def steps_the_flow_marks_sudo(text: str) -> set[int]:
    """The at-a-glance boxes whose note says the step needs sudo, by step number."""
    start = 0 if _flow_counts_from_zero(text) else 1
    return {
        number
        for number, (_, _, rest) in enumerate(flow_items(text), start=start)
        if "Needs sudo" in rest
    }


def steps_you_will_need_names(text: str) -> set[int]:
    """The steps the *You will need* list says need administrator rights."""
    match = _NEEDS_SUDO.search(text)
    if match is None:
        return set()
    return {int(number) for number in re.findall(r"\d+", match["steps"])}


def sign_in_commands(text: str) -> list[str]:
    """Every GitHub CLI command, or install of it, written on the page."""
    return [match.group(0) for match in _SIGN_IN.finditer(text)]


def published_clone_command() -> str:
    """`git clone` of the address mkdocs.yml publishes, into a `detail` folder."""
    match = re.search(r"^repo_url: (\S+)$", _read(_MKDOCS_YML), flags=re.MULTILINE)
    assert match is not None, "mkdocs.yml has no repo_url"
    return f"git clone {match.group(1)}.git detail"


def fenced_commands(text: str) -> list[str]:
    """Every line inside a fenced block, stripped: the commands a reader copies."""
    commands = []
    fenced = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
        elif fenced and line.strip():
            commands.append(line.strip())
    return commands


def content_tab(text: str, name: str) -> str:
    """Every `=== "name"` content tab on a page, joined: the tab's indented body only."""
    lines = []
    inside = False
    for line in text.splitlines():
        if line.startswith("=== "):
            inside = line.strip() == f'=== "{name}"'
        elif line.strip() and not line.startswith("    "):
            inside = False
        elif inside:
            lines.append(line)
    return "\n".join(lines)


# --- the at-a-glance list is the steps ------------------------------------------------ #


def test_the_list_at_the_top_is_the_numbered_steps_in_order():
    text = _read(_LINUX_GUIDE)
    assert len(step_headings(text)) > 1  # the page has steps for the list to match
    assert flow_mismatches(text) == []


_TWO_STEPS = """
<div class="guide-flow" markdown>

1. [Install uv](#1-install-uv) <span class="note">Needs sudo.</span>
1. [Install Python 3.12](#2-install-python-312)

</div>

## 1. Install uv

```
sudo apt install -y uv
```

## 2. Install Python 3.12

```
uv python install 3.12
```
"""


def test_the_list_check_passes_a_page_in_step():
    assert flow_mismatches(_TWO_STEPS) == []


def test_the_list_check_would_catch_a_step_missing_from_the_list():
    page = _TWO_STEPS + "\n## 3. Download Detail\n"
    assert flow_mismatches(page) != []


def test_the_list_check_would_catch_a_renamed_step():
    # The anchor still resolves if only the link text is stale, so --strict passes.
    page = _TWO_STEPS.replace("[Install uv]", "[Install the tools]")
    assert flow_mismatches(page) != []


def test_the_list_check_would_catch_steps_out_of_order():
    lines = _TWO_STEPS.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("1. [Install uv"))
    lines[first], lines[first + 1] = lines[first + 1], lines[first]
    assert flow_mismatches("\n".join(lines)) != []


_FROM_ZERO = _TWO_STEPS.replace(
    "## 1. Install uv", "## 0. Make a Hugging Face account\n\n## 1. Install uv"
).replace(
    '<div class="guide-flow" markdown>\n\n',
    '<div class="guide-flow from-zero" markdown>\n\n'
    "1. [Make a Hugging Face account](#0-make-a-hugging-face-account)\n",
)


def test_the_list_check_passes_a_page_that_starts_at_step_zero():
    assert flow_mismatches(_FROM_ZERO) == []


def test_the_list_check_would_catch_step_zero_missing_from_the_list():
    page = _FROM_ZERO.replace(
        "1. [Make a Hugging Face account](#0-make-a-hugging-face-account)\n", ""
    )
    assert flow_mismatches(page) != []


def test_the_list_check_would_catch_a_list_numbered_from_one_over_a_step_zero():
    page = _FROM_ZERO.replace("guide-flow from-zero", "guide-flow")
    assert flow_mismatches(page) != []


def test_the_sudo_scan_counts_from_step_zero():
    assert steps_running_sudo(_FROM_ZERO) == {1}
    assert steps_the_flow_marks_sudo(_FROM_ZERO) == {1}


def test_the_list_check_would_catch_a_skipped_number():
    page = _TWO_STEPS.replace("## 2. Install Python", "## 3. Install Python")
    assert flow_mismatches(page) != []


# --- sudo is where the page says it is ------------------------------------------------ #


def test_the_steps_that_run_sudo_are_the_ones_the_page_names():
    text = _read(_LINUX_GUIDE)
    running = steps_running_sudo(text)
    assert running, "no sudo command found: the scan is not reading the steps"
    assert steps_the_flow_marks_sudo(text) == running
    assert steps_you_will_need_names(text) == running


def test_the_sudo_scan_reads_the_sample_page():
    assert steps_running_sudo(_TWO_STEPS) == {1}
    assert steps_the_flow_marks_sudo(_TWO_STEPS) == {1}


def test_the_sudo_scan_would_catch_a_sudo_command_in_an_unmarked_step():
    page = _TWO_STEPS.replace(
        "uv python install 3.12", "sudo apt install -y python3.12"
    )
    assert steps_running_sudo(page) == {1, 2}
    assert steps_the_flow_marks_sudo(page) != steps_running_sudo(page)


def test_the_sudo_scan_ignores_a_mention_outside_a_command_block():
    page = _TWO_STEPS + "\nRun step 1's `sudo apt install` command again.\n"
    assert steps_running_sudo(page) == {1}


def test_you_will_need_is_read_as_the_steps_it_names():
    one = "- **Administrator rights (`sudo`) for step 2 only.**"
    three = "- **Administrator rights (`sudo`) for steps 1, 2 and 5 only.**"
    assert steps_you_will_need_names(one) == {2}
    assert steps_you_will_need_names(three) == {1, 2, 5}
    assert steps_you_will_need_names("Nothing about rights.") == set()


# --- the download needs no sign-in ---------------------------------------------------- #


def test_the_download_is_a_plain_clone_of_the_published_address():
    text = _read(_LINUX_GUIDE)
    assert published_clone_command() in fenced_commands(text)
    assert sign_in_commands(text) == []


def test_the_sign_in_scan_would_catch_each_way_the_page_asked_for_one():
    for written in (
        "gh auth login --hostname github.com --git-protocol https --web",
        "gh repo clone detail-embedding/detail detail",
        "sudo apt install -y git gh curl libxcb-cursor0",
    ):
        assert sign_in_commands(written) != [], written
    assert sign_in_commands("git clone https://example.com/x.git detail") == []


# --- the commands the app also writes ------------------------------------------------- #


def _app_activate_line() -> str:
    """The activate line the app writes for macOS / Linux, in its relative docs form."""
    script = app_commands._script(windows=False, is_current=False, repo=None, env=None)
    return next(c for c in script.commands if c.startswith("source "))


def test_the_install_and_activation_lines_are_the_ones_the_app_writes():
    commands = fenced_commands(_read(_LINUX_GUIDE))
    linux_tab = fenced_commands(content_tab(_read(_LAUNCH_PAGE), "Linux"))
    install = f'uv pip install -e ".[{DETAIL_EXTRAS}]"'
    # Written twice: once to install, on the Linux page, and once to update, in Launch and
    # update's Linux tab.
    assert commands.count(install) == 1, commands
    assert linux_tab.count(install) == 1, linux_tab
    # The app writes the environment's own folder; both pages run it from inside ~/detail.
    assert _app_activate_line() in commands
    assert _app_activate_line() in linux_tab


def test_a_content_tab_is_read_alone():
    page = """## Update

=== "macOS"

    ```
    mac-only
    ```

=== "Linux"

    ```
    linux-only
    ```

Then launch it.

=== "Linux"

    ```
    second-linux
    ```
"""
    linux = fenced_commands(content_tab(page, "Linux"))
    assert linux == ["linux-only", "second-linux"], linux
    assert "Then launch it." not in content_tab(page, "Linux")
