"""A process running from a copy of the code reads its build from the copy and runs no
git (``DESIGN_PLAN.md`` §6 *A run keeps its code*, *The two facts files in a copy*).

A copy has no ``.git``, and ``git -C <copy>`` does not fail for that: git looks in the
folders above and answers for the first repository it finds. Asked from a copy that
sits anywhere inside a repository, it would name that repository's commit as Detail's,
and the run's records would carry it.

``tests/core/test_buildinfo.py`` shows the rule inside one process, with the package
folder pointed at a copy and the one function that runs git replaced. Nothing is
replaced here. The copy is made by the copy store, inside a real repository that is not
Detail's; a fresh interpreter is started from it; and the ``git`` on that interpreter's
``PATH`` is a stand-in that writes down every call before it passes the call on to the
real one.
"""

import dataclasses
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

from detail.core import buildinfo
from detail.core import child_python
from detail.storage import code_copies

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

#: The stand-in process. It prints the build it reads, through every function that asks
#: git in a checkout, or with ``ask-git`` what git answers when it is asked from the
#: folder that holds the package.
_PROBE = """
import dataclasses, json, sys
import detail
from detail.core import buildinfo
if sys.argv[1:] == ["ask-git"]:
    said = buildinfo._run_git(buildinfo.source_root(), "rev-parse", "HEAD")
    told = {"git_said": said}
else:
    told = {
        "package": detail.__file__,
        "head_sha": buildinfo.head_sha(),
        "build": dataclasses.asdict(buildinfo.build_info()),
        "history": [dataclasses.asdict(entry) for entry in buildinfo.history()],
    }
print(json.dumps(told))
"""

#: The developer's own git settings (signing, hooks, a default branch) must not reach
#: the repository made here; the identity is what ``commit`` needs.
_GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        encoding="utf-8",
        check=True,
        env={**os.environ, **_GIT_ENV},
    ).stdout.strip()


@dataclasses.dataclass(frozen=True)
class _Scene:
    repository: Path  # a git repository that is not Detail's
    repository_head: str  # its commit
    code: code_copies.CodeCopy  # a copy of the running package, inside it
    stand_ins: Path  # holds the probe module, and `git/`, the child's whole PATH
    git_calls: Path  # written by the stand-in git, one line per call


@pytest.fixture(scope="module")
def scene(tmp_path_factory) -> _Scene:
    repository = tmp_path_factory.mktemp("someone_elses_repository")
    _git(repository, "init", "-q")
    (repository / "notes.txt").write_text("not Detail\n", encoding="utf-8")
    _git(repository, "add", "notes.txt")
    _git(repository, "commit", "-q", "-m", "a commit that is not Detail's")

    # A real copy of the package this process runs, made where a test may make one: a
    # copies folder of its own, here inside the repository.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(code_copies.COPIES_DIR_ENV, str(repository / "copies"))
        with code_copies.for_launch() as code:
            pass
    assert (code.root / "detail" / "__init__.py").is_file()
    assert not (code.root / ".git").exists()

    stand_ins = tmp_path_factory.mktemp("stand_ins")
    (stand_ins / "build_probe.py").write_text(_PROBE, encoding="utf-8")
    git_calls = stand_ins / "git_calls.txt"
    (stand_ins / "git").mkdir()
    if os.name != "nt":
        # On Windows the folder stays empty: there a program is found by its `.exe`
        # name, which a script cannot have, so the child simply has no git to run.
        stand_in = stand_ins / "git" / "git"
        stand_in.write_text(
            "#!/bin/sh\n"
            f'echo "$@" >> {shlex.quote(str(git_calls))}\n'
            f'exec {shlex.quote(shutil.which("git"))} "$@"\n',
            encoding="utf-8",
        )
        stand_in.chmod(0o755)
    return _Scene(
        repository=repository,
        repository_head=_git(repository, "rev-parse", "HEAD"),
        code=code,
        stand_ins=stand_ins,
        git_calls=git_calls,
    )


def _probe(scene: _Scene, *args: str) -> dict:
    """Start the stand-in from the copy, in the repository's folder; its answer."""
    env = child_python.module_env(
        {
            **os.environ,
            **_GIT_ENV,
            "PYTHONPATH": str(scene.stand_ins),
            "PATH": str(scene.stand_ins / "git"),
            "PYTHONIOENCODING": "utf-8",
        },
        root=scene.code.root,
    )
    done = subprocess.run(
        child_python.module_command("build_probe", *args, python=scene.code.python),
        env=env,
        cwd=scene.repository,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _same_file(a: str | Path, b: str | Path) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(
        os.path.realpath(b)
    )


def test_a_process_started_from_a_copy_reports_the_copys_build_and_runs_no_git(scene):
    if scene.git_calls.exists():
        scene.git_calls.unlink()

    told = _probe(scene)

    assert _same_file(told["package"], scene.code.root / "detail" / "__init__.py")
    # The build is the one written into the copy when it was made.
    copys = buildinfo.build_of_copy(scene.code.root)
    assert told["build"] == dataclasses.asdict(copys)
    assert told["build"]["fingerprint"] == scene.code.fingerprint
    # The commit is the one this checkout reports for itself, never the commit of the
    # repository the copy happens to sit in.
    assert told["head_sha"] == buildinfo.head_sha()
    assert told["head_sha"] == told["build"]["commit_sha"]
    assert told["head_sha"] != scene.repository_head
    # What only git can say is not said: that repository has a branch and one commit.
    assert told["build"]["branch"] is None
    assert told["build"]["commit_count"] is None
    assert told["history"] == []
    assert not scene.git_calls.exists(), scene.git_calls.read_text(encoding="utf-8-sig")


@pytest.mark.skipif(os.name == "nt", reason="the stand-in git is a sh script")
def test_git_asked_from_the_copy_would_be_seen_and_would_name_the_wrong_commit(scene):
    # The test above can fail. The same process, made to ask git the way a checkout
    # does, leaves a line in the stand-in's record, and git answers with the commit of
    # the repository around the copy.
    if scene.git_calls.exists():
        scene.git_calls.unlink()

    told = _probe(scene, "ask-git")

    assert told["git_said"] == scene.repository_head
    calls = scene.git_calls.read_text(encoding="utf-8-sig").splitlines()
    assert calls == [f"-C {scene.code.root} rev-parse HEAD"]
