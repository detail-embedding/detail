"""The build facts and history are read from a real git checkout, never kept by hand.

Each test points ``buildinfo.source_root`` at a throwaway repository made with real ``git`` —
the facts are git's answers, so a stand-in for git would only test the stand-in. The update
check fetches from a second local repository playing ``origin``, so no network is touched.
"""

import os
import shutil
import socket
import subprocess
from pathlib import Path

import pytest
import yaml

import detail
from detail import __version__
from detail.core import buildinfo
from tests import code_package

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _git(cwd, *args) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout.strip()


def _commit(repo, name: str, subject: str) -> None:
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(subject, encoding="utf-8")
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", subject)


@pytest.fixture(autouse=True)
def _isolated_git(monkeypatch):
    # The developer's own git config (signing, hooks, a default branch) must not reach a repo
    # the test makes; the identity is what `commit` needs and nothing else.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for key, value in {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }.items():
        monkeypatch.setenv(key, value)
    buildinfo.build_info.cache_clear()
    buildinfo._is_own_checkout.cache_clear()
    yield
    buildinfo.build_info.cache_clear()
    buildinfo._is_own_checkout.cache_clear()


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _commit(repo, "a.txt", "first change (#1)")
    _commit(repo, "detail/b.py", "second change (#2)")
    monkeypatch.setattr(buildinfo, "source_root", lambda: repo)
    return repo


def test_build_info_names_the_checked_out_commit(checkout):
    info = buildinfo.build_info()
    assert info.version == __version__
    assert info.commit == _git(checkout, "rev-parse", "--short", "HEAD")
    assert info.date == _git(checkout, "log", "-1", "--format=%cs")
    assert info.commit_count == 2
    assert info.branch == "main"
    assert info.local_changes is False
    assert info.label() == f"v{__version__} · {info.date} · {info.commit}"


def test_an_edited_tracked_file_marks_the_build_as_locally_changed(checkout):
    (checkout / "detail" / "b.py").write_text("edited", encoding="utf-8")
    info = buildinfo.build_info()
    assert info.local_changes is True
    assert info.label().endswith(f"{info.commit}+")


def test_history_is_the_first_parent_line_newest_first(checkout):
    _git(checkout, "checkout", "-q", "-b", "feature")
    _commit(checkout, "c.txt", "side commit")
    _git(checkout, "checkout", "-q", "main")
    _git(checkout, "merge", "-q", "--no-ff", "feature", "-m", "merge the feature (#3)")
    subjects = [entry.subject for entry in buildinfo.history()]
    # The side commit is reached only through the merge's second parent, so it is not listed.
    assert subjects == [
        "merge the feature (#3)",
        "second change (#2)",
        "first change (#1)",
    ]
    assert [entry.subject for entry in buildinfo.history(limit=1)] == [subjects[0]]


def test_outside_a_git_checkout_the_facts_are_unknown_not_an_error(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(buildinfo, "source_root", lambda: tmp_path)
    info = buildinfo.build_info()
    assert info.commit is None
    assert info.label() == f"v{__version__}"
    assert buildinfo.history() == []
    assert buildinfo.head_sha() is None
    with pytest.raises(buildinfo.UpdateCheckError, match="not a git checkout"):
        buildinfo.check_for_updates()


def test_update_check_counts_commits_behind_and_ahead_of_origin_main(
    tmp_path, monkeypatch
):
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    _commit(origin, "a.txt", "first change (#1)")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    monkeypatch.setattr(buildinfo, "source_root", lambda: clone)

    status = buildinfo.check_for_updates()
    assert (status.behind, status.ahead) == (0, 0)

    _commit(origin, "b.txt", "second change (#2)")
    _commit(origin, "c.txt", "third change (#3)")
    _commit(clone, "local.txt", "an unpushed local commit")
    status = buildinfo.check_for_updates()
    assert (status.behind, status.ahead) == (2, 1)
    assert status.upstream == "origin/main"
    assert status.upstream_date == _git(origin, "log", "-1", "--format=%cs")


def test_update_check_without_the_remote_raises_an_actionable_error(checkout):
    with pytest.raises(buildinfo.UpdateCheckError, match="'origin' remote"):
        buildinfo.check_for_updates()


def test_describe_names_commit_branch_date_and_local_changes():
    info = buildinfo.BuildInfo(
        version="0.1.0",
        commit="abc1234",
        date="2026-09-20",
        commit_count=832,
        branch="main",
    )
    assert info.describe() == "detail v0.1.0 — abc1234 on main, 2026-09-20, commit #832"
    edited = buildinfo.BuildInfo(
        version="0.1.0", commit="abc1234", date="2026-09-20", local_changes=True
    )
    assert (
        edited.describe() == "detail v0.1.0 — abc1234, 2026-09-20 (with local changes)"
    )
    assert "not a git checkout" in buildinfo.BuildInfo(version="0.1.0").describe()


def test_update_status_says_how_far_behind_and_how_to_update():
    behind = buildinfo.UpdateStatus(behind=3, ahead=0, upstream_date="2026-09-22")
    assert behind.describe() == (
        "3 commits behind origin/main (latest 2026-09-22). "
        "To update: git pull, then reinstall."
    )
    one = buildinfo.UpdateStatus(behind=1, ahead=0, upstream_date="2026-09-22")
    assert one.describe().startswith("1 commit behind")
    current = buildinfo.UpdateStatus(behind=0, ahead=2, upstream_date="2026-09-20")
    assert current.describe() == (
        "Up to date with origin/main. This checkout also has 2 commit(s) not on it."
    )


def test_shorter_labels_drop_the_commit_then_the_version_and_keep_the_date():
    info = buildinfo.BuildInfo(
        version="0.1.0", commit="abc1234", date="2026-09-20", local_changes=True
    )
    assert info.labels() == [
        "v0.1.0 · 2026-09-20 · abc1234+",
        "v0.1.0 · 2026-09-20",
        "2026-09-20",
    ]
    assert info.label() == info.labels()[0]
    assert buildinfo.BuildInfo(version="0.1.0").labels() == ["v0.1.0"]


# --------------------------------------------------------------------------- #
# the files a copy of the code holds, and their fingerprint (§6 A run keeps its code)
# --------------------------------------------------------------------------- #
_LEFT_OUT = (
    "__pycache__/cli.cpython-312.pyc",
    "core/stray.pyc",
    "core/stray.pyo",
    "_copy/build.yaml",
    ".idea/workspace.xml",
    ".DS_Store",
    "core/.late.py.swp",
    "core/#late.py#",
    "core/.#late.py",
    "core/late.py~",
)


@pytest.fixture
def package(tmp_path):
    return code_package.make_package(tmp_path / "source")


def _add(package: Path, rel: str, text: str = "x") -> None:
    (package / rel).parent.mkdir(parents=True, exist_ok=True)
    (package / rel).write_text(text, encoding="utf-8")


def test_package_files_lists_code_and_package_data_and_leaves_out_what_is_not_code(
    package,
):
    for rel in _LEFT_OUT:
        _add(package, rel)
    _add(package, "core/untracked.py")
    expected = sorted([*code_package.FILES, "core/untracked.py"])
    assert buildinfo.package_files(package) == expected
    # However the folder is spelled.
    assert buildinfo.package_files(f"{package}{os.sep}") == expected
    assert buildinfo.package_files(package / "core" / "..") == expected


def test_a_copy_folder_below_the_top_is_code_like_any_other(package):
    """Only the top ``_copy/`` holds a copy's facts; the name is free anywhere else."""
    _add(package, "core/_copy/helper.py")
    assert "core/_copy/helper.py" in buildinfo.package_files(package)


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX links and sockets")
def test_package_files_follows_a_link_to_a_file_and_skips_special_files(package):
    outside = package.parent / "elsewhere.py"
    outside.write_text("LINKED = 1\n", encoding="utf-8")
    (package / "core" / "linked.py").symlink_to(outside)
    (package / "core" / "dead.py").symlink_to(package.parent / "nothing-here")
    (package / "linked_folder").symlink_to(package / "core", target_is_directory=True)
    listener = socket.socket(socket.AF_UNIX)
    try:
        listener.bind(str(package / "core" / "a.sock"))
        files = buildinfo.package_files(package)
    finally:
        listener.close()
    assert files == sorted([*code_package.FILES, "core/linked.py"])


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_name_rule_leaves_out_no_file_of_the_real_package():
    """Every file git tracks under ``detail/`` is in the list: the rule that leaves out
    editor files never leaves out code."""
    repo = Path(detail.__file__).resolve().parents[1]
    try:
        tracked = _git(repo, "ls-files", "-z", "--", "detail").split("\0")
    except subprocess.CalledProcessError:
        pytest.skip("not a git checkout")
    tracked = {name.removeprefix("detail/") for name in tracked if name}
    if not tracked:
        pytest.skip("git tracks nothing under detail/ here")
    assert tracked - set(buildinfo.package_files(repo / "detail")) == set()


def test_the_fingerprint_is_of_the_content_and_of_nothing_else(package, tmp_path):
    first = buildinfo.package_fingerprint(package)
    assert first.startswith("sha256:") and len(first) == len("sha256:") + 64
    twin = tmp_path / "twin" / "detail"
    shutil.copytree(package, twin)
    assert buildinfo.package_fingerprint(twin) == first

    _add(twin, "__pycache__/cli.cpython-312.pyc", "bytecode")
    # A time every file system stores as given (Windows keeps steps of 100 ns).
    os.utime(twin / "cli.py", ns=(5_000_000_000, 5_000_000_000))
    assert buildinfo.package_fingerprint(twin) == first

    (twin / "cli.py").write_text("# detail/cli.pY\n", encoding="utf-8")
    assert buildinfo.package_fingerprint(twin) != first
    shutil.copyfile(package / "cli.py", twin / "cli.py")
    assert buildinfo.package_fingerprint(twin) == first

    _add(twin, "core/new.py")
    assert buildinfo.package_fingerprint(twin) != first
    (twin / "core" / "new.py").unlink()
    (twin / "core" / "late.py").unlink()
    assert buildinfo.package_fingerprint(twin) != first


def test_a_copy_is_fingerprinted_as_it_is_written(package, tmp_path):
    """One pass: what ``copy_package`` returns is the fingerprint of the source it read
    and of the copy it wrote, and the copy holds the listed files and nothing else."""
    for rel in _LEFT_OUT:
        _add(package, rel)
    target = tmp_path / "copies" / "abc" / "detail"
    written = buildinfo.copy_package(package, target)
    assert written == buildinfo.package_fingerprint(package)
    assert written == buildinfo.package_fingerprint(target)
    copied = sorted(
        path.relative_to(target).as_posix()
        for path in target.rglob("*")
        if path.is_file()
    )
    assert copied == sorted(code_package.FILES)
    assert (target / "gui" / "resources" / "app_icon.png").read_bytes() == (
        package / "gui" / "resources" / "app_icon.png"
    ).read_bytes()


def test_a_file_larger_than_one_read_is_copied_and_fingerprinted_whole(
    package, tmp_path, monkeypatch
):
    monkeypatch.setattr(buildinfo, "_HASH_CHUNK", 4)
    (package / "cli.py").write_bytes(b"0123456789abcdef!")
    target = tmp_path / "copy" / "detail"
    assert buildinfo.copy_package(package, target) == buildinfo.package_fingerprint(
        package
    )
    assert (target / "cli.py").read_bytes() == b"0123456789abcdef!"


def test_the_facts_take_the_fingerprint_the_copy_step_hands_them(package, tmp_path):
    """The copy's files are not read a second time to compute it."""
    target = tmp_path / "copy"
    written = buildinfo.copy_package(package, target / "detail")
    (target / "detail" / "cli.py").write_text(
        "# changed after the copy\n", encoding="utf-8"
    )
    build = buildinfo.write_copy_facts(target, package.parent, fingerprint=written)
    assert build.fingerprint == written
    assert buildinfo.build_of_copy(target).fingerprint == written
    # Without one handed in, the copy is read.
    again = buildinfo.write_copy_facts(target, package.parent)
    assert again.fingerprint == buildinfo.package_fingerprint(target / "detail")
    assert again.fingerprint != written


# --------------------------------------------------------------------------- #
# how a build names itself, and the facts written into a copy
# --------------------------------------------------------------------------- #
@pytest.fixture
def code_checkout(tmp_path, monkeypatch):
    """A git checkout holding the stand-in package, as the package this process runs."""
    repo = tmp_path / "code"
    code_package.make_package(repo)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "the package")
    code_package.use_package(monkeypatch, repo / "detail")
    return repo


def _change(repo: Path, subject: str) -> None:
    _commit(repo, "detail/core/late.py", subject)
    buildinfo.build_info.cache_clear()


def _described() -> str:
    buildinfo.build_info.cache_clear()
    return buildinfo.build_info().described()


def test_a_build_with_no_git_is_named_by_its_version_alone(tmp_path, monkeypatch):
    code_package.use_package(monkeypatch, code_package.make_package(tmp_path))
    info = buildinfo.build_info()
    assert info.described() == info.release_name() == f"v{__version__}"
    assert info.fingerprint == buildinfo.package_fingerprint(tmp_path / "detail")
    assert (info.release_label, info.changes_since_label, info.commit_sha) == (
        None,
        None,
        None,
    )


def test_a_checkout_without_the_versions_tag_is_named_by_its_commit(code_checkout):
    """A clone without tags, as CI's: never "the newest tag", which is another release."""
    short = _git(code_checkout, "rev-parse", "--short", "HEAD")
    assert _described() == f"v{__version__}, change {short}"
    _git(code_checkout, "tag", "v0.0.1")
    _git(code_checkout, "tag", "v99.0.0")
    assert _described() == f"v{__version__}, change {short}"
    assert buildinfo.build_info().release_name() == f"v{__version__}"


def test_changes_are_counted_from_the_tag_of_the_codes_own_version(code_checkout):
    _git(code_checkout, "tag", f"v{__version__}")
    assert _described() == f"v{__version__}"
    _change(code_checkout, "one more")
    assert _described() == f"v{__version__} plus 1 change"
    _change(code_checkout, "and another")
    info = buildinfo.build_info()
    assert info.described() == info.release_name() == f"v{__version__} plus 2 changes"
    assert (info.release_label, info.changes_since_label) == (f"v{__version__}", 2)
    assert info.commit_sha == _git(code_checkout, "rev-parse", "HEAD")
    # A tag made after this commit is not before it, whatever its name says.
    _git(code_checkout, "tag", "v99.0.0")
    assert _described() == f"v{__version__} plus 2 changes"


def test_a_tag_of_the_version_on_another_line_of_history_names_nothing(code_checkout):
    _git(code_checkout, "checkout", "-q", "-b", "side")
    _change(code_checkout, "on the side")
    _git(code_checkout, "tag", f"v{__version__}")
    _git(code_checkout, "checkout", "-q", "main")
    short = _git(code_checkout, "rev-parse", "--short", "HEAD")
    assert _described() == f"v{__version__}, change {short}"


def test_local_changes_are_changes_to_the_code_or_its_requirements(code_checkout):
    def changed() -> bool:
        buildinfo.build_info.cache_clear()
        return buildinfo.build_info().local_changes

    assert changed() is False
    (code_checkout / "README.md").write_text("docs", encoding="utf-8")
    (code_checkout / "tests").mkdir()
    (code_checkout / "tests" / "test_x.py").write_text("", encoding="utf-8")
    assert changed() is False

    (code_checkout / "detail" / "cli.py").write_text("edited", encoding="utf-8")
    assert changed() is True
    assert _described().endswith(" with local changes")
    _git(code_checkout, "checkout", "-q", "--", "detail/cli.py")
    assert changed() is False

    (code_checkout / "detail" / "core" / "untracked.py").write_text(
        "", encoding="utf-8"
    )
    assert changed() is True
    (code_checkout / "detail" / "core" / "untracked.py").unlink()
    assert changed() is False

    with open(code_checkout / "pyproject.toml", "a", encoding="utf-8") as handle:
        handle.write("\n# edited\n")
    assert changed() is True


def test_a_package_inside_someone_elses_repository_reads_no_git_fact(
    tmp_path, monkeypatch
):
    """Detail installed with pip into a project kept in git: that repository's commit is
    not Detail's."""
    theirs = tmp_path / "their-project"
    theirs.mkdir()
    _git(theirs, "init", "-q", "-b", "main")
    _commit(theirs, "analysis.py", "their own work")
    _git(theirs, "tag", f"v{__version__}")
    package = code_package.make_package(theirs / "env" / "site-packages")
    code_package.use_package(monkeypatch, package)
    info = buildinfo.build_info()
    assert info.described() == f"v{__version__}"
    assert (info.commit, info.commit_sha, info.date, info.branch) == (None,) * 4
    assert info.local_changes is False
    assert buildinfo.head_sha() is None
    assert buildinfo.history() == []
    facts = _copy_of(package, tmp_path / "copy")[1]
    assert [facts[key] for key in _GIT_KEYS] == [None] * len(_GIT_KEYS)
    assert facts["local_changes"] is False


_GIT_KEYS = ("label", "changes_since_label", "commit", "commit_sha", "commit_date")


def _copy_of(package: Path, copy_root: Path) -> tuple[buildinfo.BuildInfo, dict]:
    """Copy ``package`` as the copy store does and write its facts; the build returned,
    and ``build.yaml`` as it is on disk."""
    for rel in buildinfo.package_files(package):
        target = copy_root / "detail" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(package / rel, target)
    build = buildinfo.write_copy_facts(copy_root, package.parent)
    text = (copy_root / "detail" / "_copy" / "build.yaml").read_text(
        encoding="utf-8-sig"
    )
    return build, yaml.safe_load(text)


def test_a_copys_facts_are_written_through_the_doorway(code_checkout, tmp_path):
    _git(code_checkout, "tag", f"v{__version__}")
    _change(code_checkout, "after the tag")
    (code_checkout / "detail" / "cli.py").write_text("edited", encoding="utf-8")
    package = code_checkout / "detail"
    build, facts = _copy_of(package, tmp_path / "copy")

    assert list(facts) == [
        "schema_version",
        "label",
        "changes_since_label",
        "local_changes",
        "fingerprint",
        "commit",
        "commit_sha",
        "commit_date",
        "copied_at",
    ]
    assert facts["schema_version"] == 1
    assert facts["fingerprint"] == buildinfo.package_fingerprint(package)
    assert facts["fingerprint"] == buildinfo.package_fingerprint(
        tmp_path / "copy" / "detail"
    )
    assert facts["commit_sha"] == _git(code_checkout, "rev-parse", "HEAD")
    assert facts["commit"] == _git(code_checkout, "rev-parse", "--short", "HEAD")
    assert (facts["label"], facts["changes_since_label"]) == (f"v{__version__}", 1)
    assert facts["local_changes"] is True
    assert build.described() == f"v{__version__} plus 1 change with local changes"
    assert build == buildinfo.build_of_copy(tmp_path / "copy")

    needs = yaml.safe_load(
        (tmp_path / "copy" / "detail" / "_copy" / "dependencies.yaml").read_text(
            encoding="utf-8-sig"
        )
    )
    assert needs == {
        "schema_version": 1,
        "requires_python": ">=3.12",
        "dependencies": ["numpy>=2", "zarr>=3.2"],
        "optional": {"torch": ["torch<2.16", "torchvision"]},
    }


def test_without_a_pyproject_the_requirements_come_from_the_installed_metadata(
    tmp_path,
):
    needs = buildinfo._declared_dependencies(tmp_path)
    assert needs["requires_python"]
    assert any(line.startswith("numpy") for line in needs["dependencies"])
    assert "dev" not in needs["optional"] and "docs" not in needs["optional"]
    assert not any(
        "extra ==" in line for lines in needs["optional"].values() for line in lines
    )


@pytest.mark.parametrize(
    "line, expected",
    [
        ("numpy>=2", ("numpy>=2", None)),
        ('torch<2.16; extra == "torch"', ("torch<2.16", "torch")),
        ("torch<2.16 ; extra == 'torch'", ("torch<2.16", "torch")),
        (
            'sam3; python_version < "3.13" and extra == "sam3"',
            ('sam3; python_version < "3.13"', "sam3"),
        ),
        # A marker of its own that holds an `or` arrives in brackets, which come off.
        (
            'x; (sys_platform == "win32" or sys_platform == "darwin") and extra == "y"',
            ('x; sys_platform == "win32" or sys_platform == "darwin"', "y"),
        ),
        # Two bracketed groups are not one group: nothing comes off.
        (
            'foo; (python_version < "3.13") and (sys_platform == "win32")'
            ' and extra == "x"',
            ('foo; (python_version < "3.13") and (sys_platform == "win32")', "x"),
        ),
        ('plain; python_version < "3.13"', ('plain; python_version < "3.13"', None)),
    ],
)
def test_an_installed_requirement_names_its_extra(line, expected):
    assert buildinfo._without_extra(line) == expected


@pytest.mark.parametrize(
    "line",
    [
        'bar; extra == "x" or extra == "y"',
        "x>=1; extra == 'yolo' and sys_platform != \"win32\"",
        'baz; python_version < "3.13" or extra == "x"',
        'qux; (extra == "x") and extra == "y"',
    ],
)
def test_an_extra_named_in_any_other_way_is_left_as_it_is(line):
    """Not guessed at: a half-undone marker would say something its writer did not."""
    assert buildinfo._without_extra(line) == (line, None)


def test_inside_a_copy_the_facts_are_the_copys_and_no_git_runs(
    code_checkout, tmp_path, monkeypatch
):
    sha = _git(code_checkout, "rev-parse", "HEAD")
    # The copy sits inside a git repository that is not its own.
    copy_root = code_checkout / "copies" / "abc"
    build, _ = _copy_of(code_checkout / "detail", copy_root)

    def no_git(*args, **kwargs):
        raise AssertionError(f"git ran inside a copy: {args}")

    monkeypatch.setattr(buildinfo, "_run_git", no_git)
    code_package.use_package(monkeypatch, copy_root / "detail")
    assert buildinfo.copy_facts()["commit_sha"] == sha
    assert buildinfo.head_sha() == sha
    assert buildinfo.history() == []
    info = buildinfo.build_info()
    assert info == build
    assert (info.branch, info.commit_count) == (None, None)
    with pytest.raises(buildinfo.UpdateCheckError, match="not a git checkout"):
        buildinfo.check_for_updates()


def test_a_checkout_is_not_a_copy(code_checkout):
    assert buildinfo.copy_facts() is None
