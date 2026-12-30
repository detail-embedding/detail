"""Which build of detail is running, and how far it trails ``origin/main``.

Read from git at run time rather than kept by hand: a user installs with ``git clone`` +
``pip install -e`` and updates with ``git pull``, so the checkout *is* the build, and a
hand-kept version number would need an edit per PR that dozens of parallel branches would all
collide on. ``__version__`` stays the coarse release name; the commit and its date are what say
whether a copy is current.

Every read is best-effort: outside a git checkout, or with no ``git`` on PATH, the facts come
back ``None`` rather than raising — the app still runs, it just cannot say which commit it is.
Only :func:`check_for_updates` touches the network, and only when a user asks.

**A copy of the code** (``DESIGN_PLAN.md`` §6 *A run keeps its code*). A run's processes
start from a copy of the package, which has no ``.git``. So this module also holds the one
list of the files a copy holds (:func:`package_files`), their fingerprint
(:func:`package_fingerprint`), and the two facts files written into a copy when it is made
(:func:`write_copy_facts`). Inside a copy every fact comes from those files and no git
runs: ``git -C <copy>`` would search upwards and could find an unrelated repository. For
the same reason git runs only where the package's folder is the top of its own checkout.
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import BinaryIO

from detail.core import atomic
from detail.core import child_python
from detail.core import records

UPSTREAM_REMOTE = "origin"
UPSTREAM_BRANCH = "main"
_FIELD_SEP = "\x1f"
_LOCAL_TIMEOUT_S = 10
_FETCH_TIMEOUT_S = 60

#: The folder, at the top of a copied package, that holds the copy's facts. A checkout
#: never has one.
COPY_FACTS_DIRNAME = "_copy"
COPY_BUILD_FILENAME = "build.yaml"
COPY_DEPENDENCIES_FILENAME = "dependencies.yaml"
#: The extras that are tooling, not something a run uses.
_TOOLING_EXTRAS = ("dev", "docs")
_DISTRIBUTION = "detail"
_HASH_CHUNK = 1 << 20


@dataclass(frozen=True)
class BuildInfo:
    """The running build: the release name plus the commit it was checked out at."""

    version: str
    commit: str | None = None  # short SHA
    date: str | None = None  # commit date, YYYY-MM-DD
    commit_count: int | None = None  # commits reachable from HEAD
    branch: str | None = None
    # A file under detail/ or pyproject.toml differs from the last change, untracked files
    # under detail/ included.
    local_changes: bool = False
    # "v" + version when the checkout has that tag at or before this commit; a copy's
    # facts file calls it `label`.
    release_label: str | None = None
    changes_since_label: int | None = None
    fingerprint: str | None = None  # package_fingerprint of the package's files
    commit_sha: str | None = None  # full SHA

    def label(self) -> str:
        """One line for the top bar: ``v1.0.0 · 2026-12-18 · 99a0378``."""
        return self.labels()[0]

    def labels(self) -> list[str]:
        """The label, then shorter forms for less room: the commit goes first, then the
        version, and the date — the "is my copy current?" part — goes last."""
        version = self.release_name()
        if not self.date:
            return [version]
        full = f"{version} · {self.date}"
        if self.commit:
            full += f" · {self.commit}" + ("+" if self.local_changes else "")
        return list(dict.fromkeys([full, f"{version} · {self.date}", self.date]))

    def describe(self) -> str:
        """The full build in a sentence — what the GUI panel and ``detail version`` print."""
        name = self.release_name()
        if self.commit is None:
            return f"detail {name} — not a git checkout, so the exact build is unknown."
        where = f" on {self.branch}" if self.branch else ""
        count = f", commit #{self.commit_count}" if self.commit_count else ""
        text = f"detail {name} — {self.commit}{where}, {self.date}{count}"
        if self.local_changes:
            text += " (with local changes)"
        return text

    def release_name(self) -> str:
        """The version number in the code, and how far the commit is past its tag:
        ``v1.2.0``, or ``v1.2.0 plus 14 changes``."""
        name = f"v{self.version}"
        if self.release_label is not None and (self.changes_since_label or 0) > 0:
            changes = "change" if self.changes_since_label == 1 else "changes"
            name += f" plus {self.changes_since_label} {changes}"
        return name

    def described(self) -> str:
        """How a build names itself in a record: :meth:`release_name`, then the short
        commit where no tag of the version places it (``v1.2.0, change 1a2b3c4``), then
        `` with local changes`` when so."""
        name = self.release_name()
        if self.release_label is None and self.commit:
            name += f", change {self.commit}"
        if self.local_changes:
            name += " with local changes"
        return name


@dataclass(frozen=True)
class HistoryEntry:
    """One commit on the checked-out branch's first-parent line — for main, one merged PR."""

    commit: str
    date: str
    subject: str


@dataclass(frozen=True)
class UpdateStatus:
    """How the checkout compares with ``origin/main`` after a fetch."""

    behind: int
    ahead: int
    upstream_date: str | None
    upstream: str = f"{UPSTREAM_REMOTE}/{UPSTREAM_BRANCH}"

    def describe(self) -> str:
        """What the check found, with the step to take when behind."""
        if self.behind == 0:
            text = f"Up to date with {self.upstream}."
        else:
            commits = "commit" if self.behind == 1 else "commits"
            text = (
                f"{self.behind} {commits} behind {self.upstream}"
                f" (latest {self.upstream_date}). To update: git pull, then reinstall."
            )
        if self.ahead:
            text += f" This checkout also has {self.ahead} commit(s) not on it."
        return text


class UpdateCheckError(RuntimeError):
    """The update check could not reach or read the upstream branch."""


def source_root() -> Path:
    """The directory holding the ``detail`` package's checkout (its parent)."""
    return Path(__file__).resolve().parents[2]


def _copy_build_path(root: Path) -> Path:
    return root / "detail" / COPY_FACTS_DIRNAME / COPY_BUILD_FILENAME


@functools.cache
def _is_own_checkout(root: str) -> bool:
    """Whether ``root`` is the top of a git checkout. Asked once per process and folder.

    A package folder inside somebody else's repository (Detail installed with pip into a
    project kept in git) is not that repository: its commit is not Detail's.
    """
    top = _run_git(Path(root), "rev-parse", "--show-toplevel")
    return bool(top) and child_python.same_folder(top, root)


def _git(
    *args: str, timeout: float = _LOCAL_TIMEOUT_S, root: Path | None = None
) -> str | None:
    """``git`` in the package's own checkout; its stdout, or ``None``.

    ``None`` when git is absent or failed, inside a copy of the code, and anywhere the
    folder holding the package is not the top of a checkout: nothing runs there.

    Args:
        root: The folder holding the ``detail`` package to ask about. Default: the one
            this process runs.
    """
    root = source_root() if root is None else Path(root)
    if _copy_build_path(root).is_file() or not _is_own_checkout(str(root)):
        return None
    return _run_git(root, *args, timeout=timeout)


def _run_git(root: Path, *args: str, timeout: float = _LOCAL_TIMEOUT_S) -> str | None:
    """``git -C root``; its stdout, or ``None`` if git is absent or it failed."""
    kwargs: dict = {}
    if os.name == "nt":
        # The GUI may run without a console; don't flash one per git call.
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        out = subprocess.run(
            ["git", "-C", str(root), *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            # A fetch against a private remote must fail, not wait on a password prompt.
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def package_files(package: Path) -> list[str]:
    """Relative POSIX paths, sorted, of the files of the package folder ``package`` that a
    code copy holds and its fingerprint covers.

    Every regular file at any depth, package data and files git does not track included,
    and a symbolic link to a regular file under its own path. Left out: bytecode
    (``__pycache__/``, ``*.pyc``, ``*.pyo``), the top ``_copy/`` folder (a copy's facts),
    folders whose name starts with ``.``, files whose name starts with ``.`` or ``#`` or
    ends with ``~`` (editor and system files), special files, and links to anything but a
    regular file.
    """
    # Plain strings, not Path objects: this runs on every launch and on the app's look
    # for an update, over some 430 files, and pathlib's relative_to alone cost 50 ms.
    top = os.fspath(package)
    listed = []
    for folder, dirnames, filenames in os.walk(top):
        below = os.path.relpath(folder, top)
        at_top = below == os.curdir
        dirnames[:] = [
            name
            for name in dirnames
            if name != "__pycache__"
            and not name.startswith(".")
            and not (at_top and name == COPY_FACTS_DIRNAME)
        ]
        inside = "" if at_top else below.replace(os.sep, "/") + "/"
        for name in filenames:
            if name.startswith((".", "#")) or name.endswith(("~", ".pyc", ".pyo")):
                continue
            # isfile follows a link; false for a socket, a pipe and a dead link.
            if os.path.isfile(os.path.join(folder, name)):
                listed.append(inside + name)
    return sorted(listed)


def _open_code(path: str) -> BinaryIO:
    """Open a code file to read it. An update may be replacing it at this moment, which
    Windows answers with a refused open for an instant (``core/atomic.py``)."""
    return atomic.retry_on_lock(lambda: open(path, "rb"), path=path)


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with _open_code(path) as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def package_fingerprint(package: Path) -> str:
    """The content fingerprint of ``package_files(package)``: ``"sha256:<64 hex>"``.

    sha256 over one line per file, ``"<relative POSIX path>\t<sha256 of its content>\n"``,
    in the list's order. Content only: not times, not permissions, never bytecode.
    """
    top = os.fspath(package)
    digest = hashlib.sha256()
    for rel in package_files(top):
        content = _file_sha256(os.path.join(top, rel))
        digest.update(f"{rel}\t{content}\n".encode("utf-8"))
    return f"sha256:{digest.hexdigest()}"


def copy_package(package: Path, target: Path) -> str:
    """Copy ``package_files(package)`` into the folder ``target`` and return the
    fingerprint of what was written, as :func:`package_fingerprint` gives it.

    One pass: each file is read once, and the bytes written are the bytes fingerprinted,
    so a file that changes while it is copied shows in the fingerprint. The new files are
    not opened a second time to be read back: that proves little (the read is answered
    from memory, not from the disk), and on Windows a first open of a new file costs a
    virus scanner's check of it. A launch that later reuses the copy reads it again then.

    Content only, so file times and permission bits are the copy's own, and a link
    arrives as a regular file holding its target's content.
    """
    top = os.fspath(package)
    digest = hashlib.sha256()
    for rel in package_files(top):
        written = Path(target) / rel
        written.parent.mkdir(parents=True, exist_ok=True)
        content = hashlib.sha256()
        with _open_code(os.path.join(top, rel)) as source, open(written, "wb") as out:
            while chunk := source.read(_HASH_CHUNK):
                content.update(chunk)
                out.write(chunk)
        digest.update(f"{rel}\t{content.hexdigest()}\n".encode("utf-8"))
    return f"sha256:{digest.hexdigest()}"


def copy_facts() -> dict | None:
    """The build facts of the copy this process runs from, or ``None`` when it does not
    run from a copy. The one test of "this process runs from a copy".

    Raises:
        StoredFormatError: the copy's ``_copy/build.yaml`` cannot be read.
    """
    try:
        return records.read_record(_copy_build_path(source_root()), "copy_build")
    except FileNotFoundError:
        return None


def _copy_version(copy_root: Path) -> str | None:
    """The version number in a copy's own ``detail/__init__.py``, read as text: the copy
    may be another version than the code reading it, and is never imported to ask."""
    try:
        text = (copy_root / "detail" / "__init__.py").read_text(encoding="utf-8-sig")
    except OSError:
        return None
    found = re.search(r"""^__version__\s*=\s*["']([^"']+)["']""", text, re.MULTILINE)
    return found.group(1) if found else None


def build_of_copy(copy_root: Path) -> BuildInfo:
    """The build of the copy of the code at ``copy_root``, from its own facts file.

    Raises:
        FileNotFoundError: the folder has no ``detail/_copy/build.yaml``.
        StoredFormatError: that file cannot be read.
    """
    from detail import __version__

    copy_root = Path(copy_root)
    facts = records.read_record(_copy_build_path(copy_root), "copy_build")
    return _from_facts(_copy_version(copy_root) or __version__, facts)


def _git_facts(root: Path, version: str) -> dict:
    """What git says about the checkout ``root``, as a copy's ``build.yaml`` names it.

    Every value is ``None`` (``local_changes`` false) where git does not answer. ``label``
    is the tag of the code's own version, only when that tag is this commit or before
    it: never the newest tag, which names another release wherever tags are missing.
    """
    facts: dict = {
        "label": None,
        "changes_since_label": None,
        "local_changes": False,
        "commit": None,
        "commit_sha": None,
        "commit_date": None,
    }
    # Three reads, not one per fact: a git call costs about half a second on Windows.
    head = _git("log", "-1", f"--format=%h{_FIELD_SEP}%cs{_FIELD_SEP}%H", root=root)
    if not head:
        return facts
    facts["commit"], facts["commit_date"], facts["commit_sha"] = head.split(_FIELD_SEP)
    # "<in the tag, not in HEAD> <in HEAD, not in the tag>". The first is 0 exactly when
    # the tag is this commit or before it; the second is then the changes since. A tag
    # that is not there fails the call.
    tag = f"refs/tags/v{version}"
    apart = _git("rev-list", "--left-right", "--count", f"{tag}...HEAD", root=root)
    counts = (apart or "").split()
    if len(counts) == 2 and counts[0] == "0" and counts[1].isdigit():
        facts["label"] = f"v{version}"
        facts["changes_since_label"] = int(counts[1])
    status = _git("status", "--porcelain", "--", "detail", "pyproject.toml", root=root)
    facts["local_changes"] = bool(status)
    return facts


def _from_facts(version: str, facts: dict, **more) -> BuildInfo:
    changes = facts.get("changes_since_label")
    return BuildInfo(
        version=version,
        commit=facts.get("commit"),
        date=facts.get("commit_date"),
        local_changes=bool(facts.get("local_changes")),
        release_label=facts.get("label"),
        changes_since_label=changes if isinstance(changes, int) else None,
        fingerprint=facts.get("fingerprint"),
        commit_sha=facts.get("commit_sha"),
        **more,
    )


_EXTRA_CLAUSE = r"""extra\s*==\s*["'](?P<extra>[^"']+)["']"""
_ONLY_THE_EXTRA = re.compile(rf"\s*{_EXTRA_CLAUSE}\s*")
_ENDS_WITH_THE_EXTRA = re.compile(rf"(?P<rest>.*\S)\s+and\s+{_EXTRA_CLAUSE}\s*")


def _wrapped_whole(marker: str) -> bool:
    """Whether ``marker`` is one parenthesised group from its first character to its
    last: the opening bracket closes at the very end, and nowhere before."""
    if not (marker.startswith("(") and marker.endswith(")")):
        return False
    depth = 0
    for index, char in enumerate(marker):
        depth += {"(": 1, ")": -1}.get(char, 0)
        if depth == 0 and index < len(marker) - 1:
            return False
    return depth == 0


def _without_extra(requirement: str) -> tuple[str, str | None]:
    """``(requirement, extra)`` of one ``Requires-Dist`` line of the installed metadata:
    the requirement as it was declared, and the extra that declared it, if one did.

    A build writes an extra's requirement in one of two shapes: ``name; extra == "x"``,
    or ``name; <its own marker> and extra == "x"``, the marker in brackets when it holds
    an ``or``. Those two are undone. A line that names an extra in any other way is not
    guessed at: it is returned whole, with no extra, so its marker still says when it
    applies.
    """
    name, separator, marker = requirement.partition(";")
    if not separator or "extra" not in marker:
        return requirement.strip(), None
    only = _ONLY_THE_EXTRA.fullmatch(marker)
    if only is not None:
        return name.strip(), only["extra"]
    ends = _ENDS_WITH_THE_EXTRA.fullmatch(marker)
    if ends is None or re.search(r"\bextra\b", ends["rest"]):
        return requirement.strip(), None
    rest = ends["rest"].strip()
    if _wrapped_whole(rest):
        rest = rest[1:-1].strip()
    return f"{name.strip()}; {rest}", ends["extra"]


def declared_dependencies(root: Path) -> dict:
    """What Detail's code at ``root`` needs: ``pyproject.toml``'s ranges where it is
    there (a checkout), else the installed metadata's (a regular install)."""
    project: dict = {}
    pyproject = Path(root) / "pyproject.toml"
    if pyproject.is_file():
        project = tomllib.loads(pyproject.read_text(encoding="utf-8-sig")).get(
            "project", {}
        )
    if project.get("name") == _DISTRIBUTION:
        extras = project.get("optional-dependencies", {})
        return {
            "requires_python": project.get("requires-python"),
            "dependencies": list(project.get("dependencies", [])),
            "optional": {
                extra: list(requirements)
                for extra, requirements in extras.items()
                if extra not in _TOOLING_EXTRAS
            },
        }
    try:
        declared = metadata.requires(_DISTRIBUTION) or []
        requires_python = metadata.metadata(_DISTRIBUTION).get("Requires-Python")
    except metadata.PackageNotFoundError:
        declared, requires_python = [], None
    dependencies: list[str] = []
    optional: dict[str, list[str]] = {}
    for line in declared:
        requirement, extra = _without_extra(line)
        if extra is None:
            dependencies.append(requirement)
        elif extra not in _TOOLING_EXTRAS:
            optional.setdefault(extra, []).append(requirement)
    return {
        "requires_python": requires_python,
        "dependencies": dependencies,
        "optional": optional,
    }


def write_copy_facts(
    copy_root: Path, source_root: Path, *, fingerprint: str | None = None
) -> BuildInfo:
    """Write the two facts files of a new copy of the code, and return its build.

    Writes ``detail/_copy/build.yaml`` and ``detail/_copy/dependencies.yaml`` into the
    copy from the checkout ``source_root``, the folder holding the ``detail/`` it was
    copied from. A copy has no ``.git`` and is not the installed package, so these two
    files are where its processes read what git and the installed metadata say elsewhere.

    Args:
        copy_root: The folder holding the copy's ``detail/``.
        source_root: The folder holding the ``detail/`` that was copied.
        fingerprint: The copy's fingerprint, when the copy step has it already
            (:func:`copy_package` returns it). Without it the copy's files are read to
            compute it.

    Returns:
        The copy's :class:`BuildInfo`.
    """
    from detail import __version__
    from detail.core.utils import utc_timestamp

    copy_root = Path(copy_root)
    git = _git_facts(Path(source_root), __version__)
    facts = {
        "label": git["label"],
        "changes_since_label": git["changes_since_label"],
        "local_changes": git["local_changes"],
        "fingerprint": fingerprint or package_fingerprint(copy_root / "detail"),
        "commit": git["commit"],
        "commit_sha": git["commit_sha"],
        "commit_date": git["commit_date"],
        "copied_at": utc_timestamp(),
    }
    folder = copy_root / "detail" / COPY_FACTS_DIRNAME
    records.write_record(folder / COPY_BUILD_FILENAME, "copy_build", facts)
    records.write_record(
        folder / COPY_DEPENDENCIES_FILENAME,
        "copy_dependencies",
        declared_dependencies(Path(source_root)),
    )
    return _from_facts(__version__, facts)


def head_sha() -> str | None:
    """Full SHA of the commit this code is from, or ``None`` where that is not known.

    In a checkout, the checked-out commit. Inside a copy, the commit its checkout was at
    when the copy was made, so what provenance records stays the id the checkout
    reported.
    """
    facts = copy_facts()
    if facts is not None:
        return facts.get("commit_sha")
    return _git("rev-parse", "HEAD")


@functools.cache
def build_info() -> BuildInfo:
    """The running build. Several local git calls — run it off the UI thread.

    Cached: the code in this process is what was imported at launch, so a ``git pull`` made
    while the app runs must not relabel it.
    """
    from detail import __version__

    copied = copy_facts()
    if copied is not None:
        return _from_facts(__version__, copied)
    root = source_root()
    facts = _git_facts(root, __version__)
    facts["fingerprint"] = package_fingerprint(root / "detail")
    if facts["commit"] is None:
        return _from_facts(__version__, facts)
    count = _git("rev-list", "--count", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    return _from_facts(
        __version__,
        facts,
        commit_count=int(count) if count and count.isdigit() else None,
        branch=None if branch in (None, "HEAD") else branch,
    )


def history(limit: int = 200) -> list[HistoryEntry]:
    """The newest ``limit`` first-parent commits of HEAD, newest first; empty outside git.

    First-parent so that on main each entry is one merged PR, with nothing to maintain by hand.
    The subject is the PR title for a squash merge, and ``Merge pull request #N from
    owner/branch`` for a GitHub merge commit, which carries the title on a later line.
    """
    out = _git(
        "log",
        "--first-parent",
        f"--max-count={limit}",
        f"--format=%h{_FIELD_SEP}%cs{_FIELD_SEP}%s",
        "HEAD",
    )
    entries = []
    for line in (out or "").splitlines():
        commit, date, subject = line.split(_FIELD_SEP, 2)
        entries.append(HistoryEntry(commit=commit, date=date, subject=subject))
    return entries


def check_for_updates() -> UpdateStatus:
    """Fetch ``origin/main`` and count how far the checkout is behind and ahead of it.

    The one network call here; run only on a user's request, off the UI thread.

    Raises:
        UpdateCheckError: not a git checkout, or the fetch failed (offline, no such remote,
            or a remote that needs credentials).
    """
    if copy_facts() is not None or head_sha() is None:
        raise UpdateCheckError(
            "This copy of detail is not a git checkout, so it cannot check for updates."
        )
    upstream = f"{UPSTREAM_REMOTE}/{UPSTREAM_BRANCH}"
    fetched = _git(
        "fetch", "--quiet", UPSTREAM_REMOTE, UPSTREAM_BRANCH, timeout=_FETCH_TIMEOUT_S
    )
    if fetched is None:
        raise UpdateCheckError(
            f"Could not fetch {upstream} — check the network connection and that the "
            f"'{UPSTREAM_REMOTE}' remote exists."
        )
    counts = _git("rev-list", "--left-right", "--count", f"HEAD...{upstream}")
    if not counts:
        raise UpdateCheckError(f"Could not compare this checkout with {upstream}.")
    ahead, behind = (int(n) for n in counts.split())
    return UpdateStatus(
        behind=behind,
        ahead=ahead,
        upstream_date=_git("log", "-1", "--format=%cs", upstream),
    )
