"""What a process of a run is told when it starts (``DESIGN_PLAN.md`` §6
*`local.start_detached`*, *A run keeps its code*).

A run's process learns four things from its environment: the copy of the code it runs,
its experiment, the runner modules to import and, for a coordinator's worker, the run's
record of libraries. The process that starts it has the same four variables in its own
environment, about its own run or about nothing at all. So the rule is that **none of
them is ever inherited**: ``start_detached`` sets three from its arguments, and the
fourth reaches a process only when its caller names it.

The job queue adds five to that list (§6 *How a piece gets its GPUs*): the GPUs a process
was given, and where it reports to. The same rule holds, and it covers
``CUDA_VISIBLE_DEVICES`` when it is a grant: a process passes on no GPUs it was given, and
does pass on a ``CUDA_VISIBLE_DEVICES`` the user set. The queue also adds a process of no
run, its scheduler, which is told no experiment and no runner modules, and a way to build
a process's environment from the one its run was launched in (``base_env``). That
environment is kept in a file, so one more rule holds for it: a variable whose name
says it holds a secret is left out (``without_secrets``), and no token is written to
disk.

**One path has many spellings, and a live process is found by one.** Whether a pid is
still a run's process is told by the run's directory on its command line. The queue
starts a process with the resolved path, in lower case on Windows; whoever asks may have
opened the experiment through a link, a mapped drive or a relative path, or spell it as
the disk does. Compared as plain text, a live worker read as gone: a cancel did not reach
it, and its run could be taken for dead. The two are compared in one place
(``local.on_command_line``), without letter case where the system folds it and with the
asker's path resolved.

A unit test of ``copy_process_env`` can show the dictionary is built right. It cannot
show that the dictionary is what a started process finds, so each test here starts a
stand-in process that writes down the environment it was really given.

**How it writes its log** is told the same way. A run's process has no console: its output
goes to a file, and Python then takes the encoding from the locale. On Windows that is
cp1252, where printing one character it lacks raises, so a backend's progress line ended
the job. It is the class ``tests/test_console.py`` guards for a command, in the processes
no command's ``main`` reaches.
"""

import contextlib
import dataclasses
import json
import ntpath
import os
import posixpath
import re
import shlex
import signal
import subprocess
import time
from pathlib import Path

import psutil
import pytest

from detail.core import atomic
from detail.core import child_python
from detail.core import codefiles
from detail.core import gpus
from detail.executor import local
from detail.executor import rundir
from detail.executor.runners import JOB_RUNNERS
from detail.executor.runners import register_runner
from detail.storage import code_copies
from detail.storage import experiment_lock
from tests import code_stand_in
from tests.file_handles import link_folder

#: Hang detector for a stand-in to write what it was told, which takes it a moment.
_TIMEOUT_S = 60.0


def _is_the_started_process(proc: subprocess.Popen, own_pid: int) -> bool:
    """Whether the process that reported ``own_pid`` is the one ``proc`` started.

    Its own id is not always the id its starter holds: in a uv environment on Windows,
    ``python.exe`` is a launcher and the interpreter is its child. The in-use file is
    written for the starter's id, which is right (the launcher lives as long as its
    child, and killing it ends the child), so nothing may compare the two as equal.
    """
    if own_pid == proc.pid:
        return True
    return own_pid in {child.pid for child in psutil.Process(proc.pid).children()}


#: The stand-in process. argv: a folder. It writes what it was started with to
#: ``told.json`` there, in one step, then stays alive for as long as the folder holds a
#: file named ``hold``.
_PROBE = """
import json, os, sys, time
folder = sys.argv[1]
told = {
    "env": dict(os.environ),
    "pid": os.getpid(),
    "argv": sys.argv[1:],
    "safe_path": bool(sys.flags.safe_path),
    "cwd": os.getcwd(),
}
with open(os.path.join(folder, "told.json.tmp"), "w", encoding="utf-8") as handle:
    json.dump(told, handle)
os.replace(os.path.join(folder, "told.json.tmp"), os.path.join(folder, "told.json"))
print("probe ran")
deadline = time.monotonic() + 120
while os.path.exists(os.path.join(folder, "hold")) and time.monotonic() < deadline:
    time.sleep(0.01)
"""

#: A value for each variable a run's process is told through, as a process that was
#: itself started for some other run would hold them. The names are written out: they
#: are what a process of a run reads.
_STALE = {
    "DETAIL_CODE_COPY": "/another/run/copy",
    "DETAIL_EXPERIMENT_DIR": "/another/run/experiment",
    "DETAIL_LIBRARIES_FILE": "/another/run/libraries.yaml",
    "DETAIL_RUNNER_MODULES": "stale_a,stale_b",
    "DETAIL_GPUS": "97,98",
    "DETAIL_QUEUE_DIR": "/another/run/queue",
    "DETAIL_QUEUE_ENTRY": "qstale1",
    "DETAIL_QUEUE_STEP": "stale-step",
    "DETAIL_QUEUE_PIECE": "stale_piece",
}

#: The variable a grant of GPUs is made of beside ``DETAIL_GPUS``, and what the process
#: that holds ``_STALE`` holds in it: the GPUs of its own run.
_VISIBLE = "CUDA_VISIBLE_DEVICES"
_STALE_GRANT = "GPU-stale-97,GPU-stale-98"

#: What a child finds in its environment that nothing gave it. Left out of both sides
#: when a whole environment is compared.
_ADDED_IN_THE_CHILD = {
    # Python sets it for itself as it starts when the locale is the C locale (PEP 538).
    "LC_CTYPE",
    # macOS gives it to a process that has none.
    "__CF_USER_TEXT_ENCODING",
}


@dataclasses.dataclass
class _Start:
    """One call of ``start_detached``: what it was given, what ``copy_process_env`` made
    of the same arguments at that moment, and the process it returned."""

    module: str
    args: list[str]
    kwargs: dict
    expected_env: dict[str, str]
    proc: subprocess.Popen


def _end(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        if os.name == "nt":
            proc.kill()
        else:
            os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=30)


@pytest.fixture
def starts(monkeypatch):
    """Every process started through ``start_detached`` during the test, however it was
    reached, each ended and reaped when the test is over."""
    real = local.start_detached
    found: list[_Start] = []

    def start_detached(module, args, **kwargs):
        # Asked before the start, in the same breath: the environment of the test's own
        # process is one of the inputs, and pytest changes it between a test's phases.
        expected = local.copy_process_env(
            kwargs["code"],
            experiment_dir=kwargs["experiment_dir"],
            runner_modules=kwargs["runner_modules"],
            env=kwargs.get("env"),
            kind=kwargs.get("kind"),
            base_env=kwargs.get("base_env"),
        )
        proc = real(module, args, **kwargs)
        found.append(_Start(module, list(args), kwargs, expected, proc))
        return proc

    monkeypatch.setattr(local, "start_detached", start_detached)
    yield found
    for start in found:
        _end(start.proc)


@pytest.fixture
def probe(tmp_path, monkeypatch):
    """The stand-in module ``env_probe``, importable by every process the test starts:
    its folder is on this process's ``PYTHONPATH``, which a started process inherits."""
    folder = tmp_path / "probe_pkg"
    folder.mkdir()
    (folder / "env_probe.py").write_text(_PROBE, encoding="utf-8")
    inherited = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH", f"{folder}{os.pathsep}{inherited}" if inherited else str(folder)
    )
    return folder


@pytest.fixture
def stale(monkeypatch):
    """This process holds every variable of a run, about some other run.

    The one place a test sets these by hand, ``DETAIL_CODE_COPY`` included: the
    point of the tests that ask for this is that the values are *not* passed on. A test
    that needs a run's process to find its copy uses ``tests/code_stand_in.py``.

    With ``DETAIL_GPUS`` among them, this process is one the queue gave GPUs to, so its
    ``CUDA_VISIBLE_DEVICES`` is set too, to those GPUs.
    """
    assert set(_STALE) == set(local.RUN_ENV_VARIABLES)
    for name, value in _STALE.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(_VISIBLE, _STALE_GRANT)
    return {**_STALE, _VISIBLE: _STALE_GRANT}


def _folder(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / name
    folder.mkdir(parents=True)
    return folder


def _told(folder: Path, proc: subprocess.Popen) -> dict:
    """What the stand-in started into ``folder`` wrote down."""
    path = folder / "told.json"
    deadline = time.monotonic() + _TIMEOUT_S
    while not path.exists():
        if proc.poll() not in (None, 0):
            raise AssertionError(f"the stand-in failed with status {proc.returncode}")
        assert time.monotonic() < deadline, "the stand-in never wrote what it was told"
        time.sleep(0.01)
    # Through the retrying read: on Windows a file another process has just moved into
    # place can refuse a read for an instant.
    return json.loads(atomic.read_text(path))


def _start_probe(
    tmp_path: Path, name: str, *, held: bool = False, **kwargs
) -> tuple[Path, subprocess.Popen]:
    """Start the stand-in directly, with ``kwargs`` over arguments that say nothing.
    ``held``: it stays alive until the file ``hold`` in its folder is removed."""
    folder = _folder(tmp_path, name)
    if held:
        (folder / "hold").write_text("", encoding="utf-8")
    given = {
        "code": code_stand_in.session_copy(),
        "experiment_dir": tmp_path / "experiment",
        "runner_modules": (),
        "log_path": folder / "probe.log",
        **kwargs,
    }
    return folder, local.start_detached("env_probe", [str(folder)], **given)


# --- the four variables of a run ---------------------------------------------------- #


def test_a_process_is_told_its_run_by_the_arguments_and_inherits_the_rest(
    tmp_path, monkeypatch, probe, starts, stale
):
    monkeypatch.setenv("PROBE_UNRELATED", "kept")
    code = code_stand_in.session_copy()
    experiment = tmp_path / "experiment"

    folder, proc = _start_probe(
        tmp_path, "one", experiment_dir=experiment, runner_modules=("mod_a", "mod_b")
    )

    env = _told(folder, proc)["env"]
    assert env["DETAIL_CODE_COPY"] == str(code.root)
    assert env["DETAIL_EXPERIMENT_DIR"] == str(experiment)
    assert env["DETAIL_RUNNER_MODULES"] == "mod_a,mod_b"
    assert "DETAIL_LIBRARIES_FILE" not in env
    # Nothing of the other run got through under any name: not its place in the queue,
    # and not the GPUs it was given.
    assert not set(stale.values()) & set(env.values())
    for name in stale:
        if not name.startswith(("DETAIL_CODE", "DETAIL_EXPERIMENT", "DETAIL_RUNNER")):
            assert name not in env, name
    assert env["PATH"] == os.environ["PATH"]
    assert env["PROBE_UNRELATED"] == "kept"
    # The copy first, then the path this process had, as it was.
    assert env["PYTHONPATH"] == str(code.root) + os.pathsep + os.environ["PYTHONPATH"]
    assert env["PYTHONPATH"].split(os.pathsep)[1] == str(probe)


def test_no_runner_modules_sets_the_variable_empty(tmp_path, probe, starts, stale):
    folder, proc = _start_probe(tmp_path, "one", runner_modules=())
    env = _told(folder, proc)["env"]
    # Set, and empty: left unset, the process would be no better told than by a
    # leftover value, and here it would have been "stale_a,stale_b".
    assert env.get("DETAIL_RUNNER_MODULES") == ""


def test_the_callers_variables_come_after_the_inherited_and_before_the_arguments(
    tmp_path, monkeypatch, stale
):
    # The order the environment is built in, a later step winning. No process: the
    # tests around this one show that a started process finds exactly this dictionary.
    monkeypatch.setenv("PROBE_UNRELATED", "inherited")
    monkeypatch.setenv("PROBE_UNTOUCHED", "inherited")
    monkeypatch.setenv("PYTHONPATH", "inherited_path")
    code = code_stand_in.session_copy()
    before = dict(os.environ)

    env = local.copy_process_env(
        code,
        experiment_dir=tmp_path / "experiment",
        runner_modules=["mod_a"],
        env={
            "DETAIL_LIBRARIES_FILE": "/this/run/libraries.yaml",
            "DETAIL_CODE_COPY": "/the/callers/copy",
            "DETAIL_EXPERIMENT_DIR": "/the/callers/experiment",
            "DETAIL_RUNNER_MODULES": "the_callers",
            "PROBE_UNRELATED": "the caller's",
            "PYTHONPATH": "the_callers_path",
        },
    )

    # Named by the caller, so passed on: the one way this variable reaches a process.
    assert env["DETAIL_LIBRARIES_FILE"] == "/this/run/libraries.yaml"
    # The caller's wins over what was inherited.
    assert env["PROBE_UNRELATED"] == "the caller's"
    assert env["PROBE_UNTOUCHED"] == "inherited"
    # The arguments win over the caller's.
    assert env["DETAIL_CODE_COPY"] == str(code.root)
    assert env["DETAIL_EXPERIMENT_DIR"] == str(tmp_path / "experiment")
    assert env["DETAIL_RUNNER_MODULES"] == "mod_a"
    assert env["PYTHONPATH"] == str(code.root) + os.pathsep + "the_callers_path"
    assert dict(os.environ) == before  # a copy is built; this process's is not changed


# --- a grant of GPUs: given by the caller, never passed on ---------------------------- #

#: Where a process the queue started reports to, as the scheduler or a coordinator names
#: it for the process it starts.
_QUEUE = {
    "DETAIL_QUEUE_DIR": "/this/computers/queue",
    "DETAIL_QUEUE_ENTRY": "q3f9a1c",
    "DETAIL_QUEUE_STEP": "1",
    "DETAIL_QUEUE_PIECE": "job",
}


def test_the_queues_variables_are_among_those_no_process_inherits():
    assert set(local.RUN_ENV_VARIABLES) == {
        "DETAIL_CODE_COPY",
        "DETAIL_EXPERIMENT_DIR",
        "DETAIL_LIBRARIES_FILE",
        "DETAIL_RUNNER_MODULES",
        "DETAIL_GPUS",
        *_QUEUE,
    }
    assert len(set(local.RUN_ENV_VARIABLES)) == len(local.RUN_ENV_VARIABLES)
    # The names `core/gpus.py` builds a grant with, and reads one by.
    assert gpus.QUEUE_ENTRY_ENV in local.RUN_ENV_VARIABLES
    assert local._GIVEN_GPUS_ENV == gpus._GIVEN_ENV == "DETAIL_GPUS"
    assert local._VISIBLE_GPUS_ENV == gpus._VISIBLE_ENV == _VISIBLE


def test_a_process_that_was_given_gpus_passes_none_of_them_on(
    tmp_path, probe, starts, stale
):
    # This process stands in for a coordinator the queue gave GPUs to (`stale`). The
    # piece it starts needs no GPU: it must see neither variable, or it would record
    # GPUs it was never given, and could use them.
    folder, proc = _start_probe(tmp_path, "one")
    env = _told(folder, proc)["env"]
    assert _VISIBLE not in env
    assert "DETAIL_GPUS" not in env
    for name in _QUEUE:
        assert name not in env, name


def test_a_cuda_visible_devices_the_user_set_is_passed_on(
    tmp_path, monkeypatch, probe, starts
):
    # No `DETAIL_GPUS`: nothing was given, so the variable is the user's own choice.
    monkeypatch.delenv("DETAIL_GPUS", raising=False)
    monkeypatch.setenv(_VISIBLE, "1")
    folder, proc = _start_probe(tmp_path, "one")
    env = _told(folder, proc)["env"]
    assert env[_VISIBLE] == "1"
    assert "DETAIL_GPUS" not in env


@pytest.mark.parametrize(
    "held, passed_on",
    [
        ({_VISIBLE: "1"}, {_VISIBLE: "1"}),
        # Set and empty is not set, as `gpus.given_gpus` reads it.
        ({_VISIBLE: "1", "DETAIL_GPUS": ""}, {_VISIBLE: "1"}),
        ({_VISIBLE: "GPU-a,GPU-b", "DETAIL_GPUS": "2,0"}, {}),
        ({"DETAIL_GPUS": "2"}, {}),
        ({}, {}),
    ],
    ids=["the user's own", "an empty marker", "a grant", "a marker alone", "neither"],
)
def test_what_a_process_may_inherit_of_an_environment(held, passed_on):
    env = {"PATH": "/bin", **_STALE, **held}
    if "DETAIL_GPUS" not in held:
        del env["DETAIL_GPUS"]
    before = dict(env)
    assert local.inheritable_env(env) == {"PATH": "/bin", **passed_on}
    assert env == before  # a copy is built; the environment given is not changed


_SECRET_NAMES = [
    "DETAIL_HF_TOKEN",
    "GITHUB_PAT",
    "HF_TOKEN",
    "GITHUB_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "OPENAI_API_KEY",
    "SSH_PRIVATE_KEY",
    "CLIENT_SECRET",
    # A word that says so wherever it stands in the name, with no "_" before it.
    "PGPASSWORD",
    "MYAPIKEY",
    "GPG_PASSPHRASE",
    # PWD as a whole part of a longer name.
    "MYSQL_PWD",
    "GOOGLE_APPLICATION_CREDENTIALS",
    # One for each word the names above do not have, and a name in lower case.
    "DB_PASSWD",
    "AZURE_CREDENTIAL",
    "MYAPI_KEYS",
    "hf_token",
]
_PLAIN_NAMES = [
    # TOKEN and KEY count only as a whole part of the name.
    "TOKENIZERS_PARALLELISM",
    "MONKEY_PATH",
    "KEYBOARD_LAYOUT",
    "PATH",
    "HOME",
    # The shell's working folder and the one before it, by these two names only.
    "PWD",
    "OLDPWD",
    "CUDA_VISIBLE_DEVICES",
    "HF_HOME",
]


@pytest.mark.parametrize(
    "name, kept",
    [(name, False) for name in _SECRET_NAMES] + [(name, True) for name in _PLAIN_NAMES],
)
def test_a_variable_whose_name_says_it_holds_a_secret_is_left_out(name, kept):
    """The rule goes by the name: a word that says so anywhere in it, or ``TOKEN``,
    ``KEY`` or ``PWD`` as a whole part of it, split on ``_``. ``MONKEY_PATH`` and
    ``KEYBOARD_LAYOUT`` have no part ``KEY``, and ``PWD`` itself is the shell's."""
    env = {"LANG": "C", name: "its value"}
    before = dict(env)
    assert local.without_secrets(env) == (before if kept else {"LANG": "C"})
    assert env == before  # a copy is built; the environment given is not changed


def test_a_grant_named_by_the_caller_arrives(tmp_path, probe, starts, stale):
    # The one way GPUs reach a process: its starter names them, through `grant_env`.
    # The starter's own grant (`stale`) is not among them.
    grant = gpus.grant_env(
        [
            gpus.GrantedGpu(2, "GPU-b", "NVIDIA RTX A6000"),
            gpus.GrantedGpu(0, "GPU-a", "NVIDIA RTX A6000"),
        ]
    )
    assert grant == {_VISIBLE: "GPU-b,GPU-a", "DETAIL_GPUS": "2,0"}

    folder, proc = _start_probe(tmp_path, "one", env={**grant, **_QUEUE})

    env = _told(folder, proc)["env"]
    assert env[_VISIBLE] == "GPU-b,GPU-a"
    assert env["DETAIL_GPUS"] == "2,0"
    assert {name: env[name] for name in _QUEUE} == _QUEUE
    assert not set(stale.values()) & set(env.values())


# --- the environment a run was launched in (base_env) --------------------------------- #


def test_with_a_base_environment_a_process_gets_it_and_nothing_of_its_starters(
    tmp_path, monkeypatch, probe, starts, stale
):
    # This process stands in for the scheduler, started days ago for some other run.
    # The run it starts a process for was launched from `launch`.
    monkeypatch.setenv("PROBE_IN_BOTH", "the starter's")
    launch = {
        **{name: value for name, value in os.environ.items() if name not in stale},
        "PROBE_FROM_THE_LAUNCH": "1",
        "PROBE_IN_BOTH": "the launch's",
        "PATH": os.environ["PATH"] + os.pathsep + str(tmp_path / "launch_bin"),
    }
    monkeypatch.setenv("PROBE_ONLY_IN_THE_STARTER", "1")
    code = code_stand_in.session_copy()

    folder, proc = _start_probe(
        tmp_path, "one", base_env=launch, env={"PROBE_NAMED": "by the caller"}
    )

    env = _told(folder, proc)["env"]
    assert env["PROBE_FROM_THE_LAUNCH"] == "1"
    assert env["PROBE_IN_BOTH"] == "the launch's"
    assert env["PATH"] == launch["PATH"] != os.environ["PATH"]
    assert "PROBE_ONLY_IN_THE_STARTER" not in env
    assert env["PROBE_NAMED"] == "by the caller"
    # The other steps follow as always: nothing stale, the arguments set, the copy first.
    assert not set(stale.values()) & set(env.values())
    assert env["DETAIL_CODE_COPY"] == str(code.root)
    assert env["DETAIL_EXPERIMENT_DIR"] == str(tmp_path / "experiment")
    assert env["PYTHONPATH"] == str(code.root) + os.pathsep + launch["PYTHONPATH"]


def test_a_base_environment_says_what_is_a_grant_not_the_starter(tmp_path, stale):
    # No process: the rule of one step. The starter holds a grant (`stale`).
    code = code_stand_in.session_copy()
    given = {"experiment_dir": tmp_path / "experiment", "runner_modules": ()}

    users_own = local.copy_process_env(
        code, base_env={"PATH": "/bin", _VISIBLE: "1"}, **given
    )
    assert users_own[_VISIBLE] == "1"
    assert users_own["PATH"] == "/bin"

    a_grant = local.copy_process_env(
        code,
        base_env={"PATH": "/bin", _VISIBLE: "GPU-a", "DETAIL_GPUS": "0", **_QUEUE},
        **given,
    )
    assert _VISIBLE not in a_grant and "DETAIL_GPUS" not in a_grant
    assert not set(_QUEUE) & set(a_grant)
    assert set(a_grant) == {
        "PATH",
        "PYTHONPATH",
        "DETAIL_CODE_COPY",
        "DETAIL_EXPERIMENT_DIR",
        "DETAIL_RUNNER_MODULES",
        "PYTHONIOENCODING",
    }


# --- a process of no run: the scheduler ---------------------------------------------- #


def test_a_scheduler_is_told_its_copy_and_nothing_of_a_run(
    tmp_path, monkeypatch, probe, starts, stale
):
    # Started by a run's process (`stale`: a coordinator with a grant and a place in the
    # queue), as the first scheduler of a queue can be.
    monkeypatch.setenv("PROBE_UNRELATED", "kept")
    # The direct start; the one through a launcher is `test_detach.py`'s.
    monkeypatch.setattr(local, "_needs_launcher", lambda: False)
    code = code_stand_in.session_copy()
    before = _in_use_files(code)

    folder, proc = _start_probe(
        tmp_path, "one", held=True, experiment_dir=None, kind="scheduler"
    )

    env = _told(folder, proc)["env"]
    assert "DETAIL_EXPERIMENT_DIR" not in env
    assert "DETAIL_RUNNER_MODULES" not in env
    assert env["DETAIL_CODE_COPY"] == str(code.root)
    assert env["PYTHONPATH"] == str(code.root) + os.pathsep + os.environ["PYTHONPATH"]
    assert set(env) & {*local.RUN_ENV_VARIABLES, _VISIBLE} == {"DETAIL_CODE_COPY"}
    assert not set(stale.values()) & set(env.values())
    assert env["PROBE_UNRELATED"] == "kept"
    # Started like every process from a copy: the copy's Python, and its in-use file.
    assert proc.args == [code.python, "-P", "-m", "env_probe", str(folder)]
    (in_use,) = [
        path
        for path in _in_use_files(code) - before
        if path.name.startswith(f"{proc.pid}-")
    ]
    body = json.loads(in_use.read_text(encoding="utf-8-sig"))
    assert (body["pid"], body["key"]) == (proc.pid, code.key)


def test_a_scheduler_keeps_a_cuda_visible_devices_the_user_set(
    tmp_path, monkeypatch, probe, starts
):
    monkeypatch.delenv("DETAIL_GPUS", raising=False)
    monkeypatch.setenv(_VISIBLE, "1")
    folder, proc = _start_probe(tmp_path, "one", experiment_dir=None, kind="scheduler")
    assert _told(folder, proc)["env"][_VISIBLE] == "1"


_NO_RUN = "a scheduler belongs to no run: "
_REFUSED = [
    pytest.param(
        {"experiment_dir": None},
        "a run's process works in an experiment: experiment_dir is None",
        id="a run's process with no experiment",
    ),
    pytest.param(
        {"kind": "coordinator"},
        "unknown kind 'coordinator': it is None for a run's process, or 'scheduler'",
        id="an unknown kind",
    ),
    pytest.param(
        {"kind": "scheduler", "experiment_dir": "/an/experiment"},
        _NO_RUN + "experiment_dir must be None",
        id="a scheduler with an experiment",
    ),
    pytest.param(
        {"kind": "scheduler", "experiment_dir": None, "runner_modules": ("mod_a",)},
        _NO_RUN + "runner_modules must be empty",
        id="a scheduler with runner modules",
    ),
    *[
        pytest.param(
            {"kind": "scheduler", "experiment_dir": None, "env": {name: "x"}},
            _NO_RUN + f"env may not name {name}",
            id=f"a scheduler with {name}",
        )
        for name in (*_STALE, _VISIBLE)
    ],
    pytest.param(
        {
            "kind": "scheduler",
            "experiment_dir": None,
            "env": {"DETAIL_GPUS": "0", _VISIBLE: "GPU-a", "PROBE": "fine"},
        },
        _NO_RUN + f"env may not name {_VISIBLE}, DETAIL_GPUS",
        id="a scheduler with a grant",
    ),
]


@pytest.mark.parametrize("given, message", _REFUSED)
def test_arguments_that_do_not_fit_the_kind_are_refused_and_nothing_is_started(
    tmp_path, probe, started, given, message
):
    with pytest.raises(ValueError) as refused:
        _start_probe(tmp_path, "one", **given)
    assert str(refused.value) == message
    assert started == []

    arguments = {
        "experiment_dir": tmp_path / "experiment",
        "runner_modules": (),
        **given,
    }
    with pytest.raises(ValueError) as refused:
        local.copy_process_env(code_stand_in.session_copy(), **arguments)
    assert str(refused.value) == message


def test_a_scheduler_may_be_given_variables_of_its_own(tmp_path):
    env = local.copy_process_env(
        code_stand_in.session_copy(),
        experiment_dir=None,
        runner_modules=(),
        env={"DETAIL_SCHEDULER_IDLE_EXIT_S": "1"},
        kind="scheduler",
    )
    assert env["DETAIL_SCHEDULER_IDLE_EXIT_S"] == "1"


def test_start_scheduler_starts_a_queue_folders_scheduler_and_returns_its_pid(
    tmp_path, monkeypatch, probe, starts, stale
):
    assert local.SCHEDULER_MODULE == "detail.executor.scheduler"
    assert local.SCHEDULER_LOG_FILENAME == "scheduler.log"
    # The stand-in for the scheduler's module; and the direct start, which is the one
    # every system but Windows uses (the launcher's is in `test_detach.py`).
    monkeypatch.setattr(local, "SCHEDULER_MODULE", "env_probe")
    monkeypatch.setattr(local, "_needs_launcher", lambda: False)
    code = code_stand_in.session_copy()
    queue_dir = _folder(tmp_path, "queue")
    (queue_dir / "hold").write_text("", encoding="utf-8")
    monkeypatch.setattr(local, "_SPAWNED_SCHEDULERS", [])

    pid = local.start_scheduler(queue_dir, code=code)

    (start,) = starts
    assert (start.module, start.args) == ("env_probe", [str(queue_dir)])
    assert start.kwargs == {
        "code": code,
        "experiment_dir": None,
        "runner_modules": (),
        "log_path": queue_dir / "scheduler.log",
        "kind": "scheduler",
    }
    assert pid == start.proc.pid
    told = _told(queue_dir, start.proc)
    assert _is_the_started_process(start.proc, told["pid"])
    assert "DETAIL_EXPERIMENT_DIR" not in told["env"]
    assert not set(stale.values()) & set(told["env"].values())
    # Kept while it runs, so a running scheduler is never collected with a warning.
    assert local._SPAWNED_SCHEDULERS == [start.proc]

    (queue_dir / "hold").unlink()
    assert start.proc.wait(timeout=_TIMEOUT_S) == 0
    log = (queue_dir / "scheduler.log").read_text(encoding="utf-8-sig")
    assert "probe ran" in log
    # Dropped at the next start, once it has ended.
    (queue_dir / "told.json").unlink()
    again = local.start_scheduler(queue_dir, code=code)
    assert [kept.pid for kept in local._SPAWNED_SCHEDULERS] == [again]
    assert starts[1].proc.wait(timeout=_TIMEOUT_S) == 0


# --- no console window for what a scheduler starts (Windows) -------------------------- #


def test_the_process_group_flags_and_no_window():
    posix = {"start_new_session": True}
    assert local._group_kwargs(windows=False) == posix
    assert local._group_kwargs(windows=False, no_window=True) == posix
    assert local._group_kwargs(windows=True) == {"creationflags": 0x00000200}
    assert local._group_kwargs(windows=True, no_window=True) == {
        "creationflags": 0x00000200 | 0x08000000
    }
    # The values are Windows' own, wherever `subprocess` has the names.
    for name, value in (
        ("CREATE_NEW_PROCESS_GROUP", local._CREATE_NEW_PROCESS_GROUP),
        ("CREATE_NO_WINDOW", local._CREATE_NO_WINDOW),
    ):
        assert getattr(subprocess, name, value) == value
    assert local.new_process_group_kwargs() == local._group_kwargs(
        windows=os.name == "nt"
    )


@pytest.mark.parametrize(
    "kind, no_window",
    [("scheduler", True), ("coordinator", False), ("app", False), ("script", False)],
)
def test_only_a_scheduler_starts_its_processes_with_no_window(
    tmp_path, monkeypatch, probe, starts, kind, no_window
):
    # What this process said it is. Set where the lock keeps it: the scheduler names
    # itself with `set_process_kind`, as every process does.
    monkeypatch.setattr(experiment_lock, "_kind", kind)
    assert experiment_lock.process_kind() == kind
    asked = []
    real = local._group_kwargs

    def group_kwargs(**kwargs):
        asked.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(local, "_group_kwargs", group_kwargs)

    folder, proc = _start_probe(tmp_path, "one")

    assert asked == [{"windows": os.name == "nt", "no_window": no_window}]
    assert _told(folder, proc)["pid"]


def test_a_process_says_what_kind_it_is(monkeypatch):
    monkeypatch.setattr(experiment_lock, "_kind", "script")  # put back when this ends
    assert experiment_lock.process_kind() == "script"
    experiment_lock.set_process_kind("worker")
    assert experiment_lock.process_kind() == "worker"


# --- is a pid still that process ------------------------------------------------------ #


def test_process_is_ours_matches_a_mark_on_a_live_command_line_and_no_other(
    tmp_path, monkeypatch, probe, starts
):
    one, proc_one = _start_probe(tmp_path, "run_one", held=True)
    two, proc_two = _start_probe(tmp_path, "run_two", held=True)
    _told(one, proc_one)
    _told(two, proc_two)

    assert local.process_is_ours(proc_one.pid, str(one))
    assert local.process_is_ours(proc_two.pid, str(two))
    # A live process with another mark is not the one that was asked about.
    assert not local.process_is_ours(proc_one.pid, str(two))
    assert not local.process_is_ours(proc_two.pid, str(one))
    assert not local.process_is_ours(os.getpid(), str(one))
    # Any text of the command line is a mark, the module's name too.
    assert local.process_is_ours(proc_one.pid, "env_probe")
    # The spelling the job queue gives a path: in lower case on Windows.
    assert local.process_is_ours(proc_one.pid, os.path.normcase(str(one)))
    # The spellings of someone who opened the experiment by another path to it.
    link_folder(tmp_path / "linked", tmp_path)
    monkeypatch.chdir(two)
    for spelled in (tmp_path / "linked" / one.name, Path("..") / one.name):
        assert local._is_our_worker(proc_one.pid, spelled), spelled
        assert not local._is_our_worker(proc_two.pid, spelled), spelled
    # The run directory of a worker or a coordinator is the mark `_is_our_worker` asks by.
    assert local._is_our_worker(proc_one.pid, one)
    assert not local._is_our_worker(proc_one.pid, two)


# --- the log --------------------------------------------------------------------------- #


def test_a_process_writes_its_log_in_utf8_whatever_its_starters_encoding(
    tmp_path, monkeypatch, probe, starts
):
    """The starter's encoding is a narrow one, as a Windows computer's is for a file, so
    this fails on every platform when the process is left to inherit it. The last
    character is one no encoding holds (half of a pair, as a badly named file has): it is
    spelled out, because a log line must not end the work it reports."""
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    (probe / "env_probe.py").write_text(
        "import sys\n"
        "print('out \\u2192 Jos\\u00e9 \\udc81', flush=True)\n"
        "print('err \\u2192 Jos\\u00e9 \\udc81', file=sys.stderr, flush=True)\n",
        encoding="utf-8",
    )

    folder, proc = _start_probe(tmp_path, "one")

    assert proc.wait(timeout=_TIMEOUT_S) == 0
    lines = (folder / "probe.log").read_text(encoding="utf-8-sig").splitlines()
    assert lines[-2:] == ["out → José \\udc81", "err → José \\udc81"]


# --- the libraries record: to a coordinator's workers, and to nothing else ---------- #


@contextlib.contextmanager
def _worker_is_the_probe(monkeypatch):
    """``LocalExecutor.start`` as it is, except that the module its worker runs is the
    stand-in: the real worker would run a job, and would read the libraries record this
    test only names."""
    real = child_python.module_command

    def module_command(module, *args, python=None):
        assert module == "detail.executor.worker"
        return real("env_probe", *args, python=python)

    prior = JOB_RUNNERS.get("detection")
    register_runner(
        "detection", run_dir_for=lambda root, job: Path(root) / "runs" / job.job_id
    )(lambda *_args: None)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(local.child_python, "module_command", module_command)
            yield
    finally:
        if prior is not None:
            JOB_RUNNERS["detection"] = prior
        else:
            JOB_RUNNERS.pop("detection", None)


def _start_a_worker(tmp_path, monkeypatch) -> Path:
    """Start a stand-in worker through ``LocalExecutor.start``, as a coordinator that
    was given the piece does; its run folder."""
    experiment = tmp_path / "experiment"
    with _worker_is_the_probe(monkeypatch):
        executor = local.LocalExecutor(experiment)
        job_id = code_stand_in.start_job(
            executor, code_stand_in.detection_job(), monkeypatch
        )
    return experiment / "runs" / job_id


def _start_a_coordinator(tmp_path) -> Path:
    """Start a stand-in coordinator on a run folder, as the queue's scheduler starts a
    run's (``code_stand_in.start_coordinator``); its run folder."""
    run_dir = _folder(tmp_path, "experiment/runs/run_001")
    code_stand_in.start_coordinator(
        run_dir, ("mod_a",), entrypoint="env_probe", code=code_stand_in.session_copy()
    )
    return run_dir


def test_a_worker_is_handed_the_libraries_record_of_the_process_that_starts_it(
    tmp_path, monkeypatch, probe, starts
):
    # This process stands in for a coordinator: it runs from a run's copy (which is how
    # `start` knows a run's own process) and holds its run's record by name.
    libraries = str(tmp_path / "experiment" / "runs" / "run_001" / "libraries.yaml")
    monkeypatch.setenv("DETAIL_LIBRARIES_FILE", libraries)
    copy_root = code_stand_in.session_copy().root
    monkeypatch.setattr(codefiles, "running_copy", lambda: copy_root)

    run_dir = _start_a_worker(tmp_path, monkeypatch)

    (worker,) = starts
    env = _told(run_dir, worker.proc)["env"]
    assert env.get("DETAIL_LIBRARIES_FILE") == libraries
    assert env["DETAIL_EXPERIMENT_DIR"] == str(tmp_path / "experiment")


def test_a_worker_started_by_a_process_with_no_libraries_record_gets_none(
    tmp_path, monkeypatch, probe, starts
):
    # A process that is no run's own (it runs from a checkout): nothing to pass on.
    monkeypatch.delenv("DETAIL_LIBRARIES_FILE", raising=False)
    run_dir = _start_a_worker(tmp_path, monkeypatch)
    (worker,) = starts
    assert "DETAIL_LIBRARIES_FILE" not in _told(run_dir, worker.proc)["env"]


def test_a_coordinator_never_gets_the_libraries_record_of_the_process_that_starts_it(
    tmp_path, monkeypatch, probe, starts
):
    # The same process as in the worker's test, so the value was there to pass on. A
    # coordinator is a new run: the record this process holds is another run's.
    libraries = str(tmp_path / "another_run" / "libraries.yaml")
    monkeypatch.setenv("DETAIL_LIBRARIES_FILE", libraries)

    run_dir = _start_a_coordinator(tmp_path)

    (coordinator,) = starts
    env = _told(run_dir, coordinator.proc)["env"]
    assert "DETAIL_LIBRARIES_FILE" not in env
    assert libraries not in env.values()
    assert env["DETAIL_EXPERIMENT_DIR"] == str(tmp_path / "experiment")
    assert env["DETAIL_RUNNER_MODULES"] == "mod_a"


# --- the process itself ------------------------------------------------------------- #


def _in_use_files(code) -> set[Path]:
    folder = code.root.parent / "in_use"
    return set(folder.iterdir()) if folder.is_dir() else set()


def test_start_detached_returns_the_process_it_started_and_records_it_in_use(
    tmp_path, probe, starts
):
    code = code_stand_in.session_copy()
    folder = _folder(tmp_path, "held")
    (folder / "hold").write_text("", encoding="utf-8")  # alive until this is removed
    before = _in_use_files(code)

    proc = local.start_detached(
        "env_probe",
        [str(folder)],
        code=code,
        experiment_dir=tmp_path / "experiment",
        runner_modules=(),
        log_path=folder / "probe.log",
    )

    assert isinstance(proc, subprocess.Popen)
    assert proc.args == [code.python, "-P", "-m", "env_probe", str(folder)]
    told = _told(folder, proc)
    assert _is_the_started_process(proc, told["pid"])
    assert told["argv"] == [str(folder)]
    assert told["safe_path"] is True  # -P: the start folder is not on its import path
    # No working folder is set: no process of a run is started inside a copy.
    assert child_python.same_folder(told["cwd"], os.getcwd())
    assert not child_python.same_folder(told["cwd"], code.root)

    # The in-use file that keeps the copy while this process runs: beside the copies,
    # named for the process, and naming the copy.
    new = _in_use_files(code) - before
    assert len(new) == 1, f"one new in-use file expected: {sorted(map(str, new))}"
    (in_use,) = new
    assert in_use.parent == code.root.parent / "in_use"
    name = re.fullmatch(
        r"(?P<pid>\d+)-(?P<started_ms>\d+)-[0-9a-f]{6}\.json", in_use.name
    )
    assert name is not None, in_use.name
    assert int(name["pid"]) == proc.pid
    body = json.loads(in_use.read_text(encoding="utf-8-sig"))
    assert list(body)[0] == "schema_version"
    assert body["schema_version"] == 1
    assert body["pid"] == proc.pid
    assert body["key"] == code.key
    assert int(name["started_ms"]) == int(body["process_started"] * 1000)
    started = psutil.Process(proc.pid).create_time()
    assert body["process_started"] == pytest.approx(started, abs=0.01)

    (folder / "hold").unlink()
    assert proc.wait(timeout=_TIMEOUT_S) == 0
    assert "probe ran" in (folder / "probe.log").read_text(encoding="utf-8-sig")
    # A process does not delete its own file: a sweep does, once the process is gone.
    assert in_use.exists()


@pytest.mark.skipif(os.name == "nt", reason="the stand-in interpreter is a sh script")
def test_a_process_is_started_with_the_interpreter_its_copy_names(
    tmp_path, probe, starts
):
    # Every copy names the running interpreter today, so the tests above could not
    # tell `code.python` from it. This copy names a stand-in that says it ran, then
    # becomes the real one.
    stand_in = tmp_path / "copys_python"
    stand_in.write_text(
        "#!/bin/sh\n"
        ': > "$0.ran"\n'
        f'exec {shlex.quote(child_python.interpreter())} "$@"\n',
        encoding="utf-8",
    )
    stand_in.chmod(0o755)
    code = dataclasses.replace(code_stand_in.session_copy(), python=str(stand_in))

    folder, proc = _start_probe(tmp_path, "one", code=code)

    assert proc.args[0] == str(stand_in)
    assert _told(folder, proc)["pid"] == proc.pid
    assert (tmp_path / "copys_python.ran").exists()


# --- copy_process_env is the environment, whole ------------------------------------- #


def _without_what_a_child_adds(env: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in env.items() if k not in _ADDED_IN_THE_CHILD}


@pytest.mark.parametrize(
    "route",
    [
        "start_detached",
        "start_detached with env",
        "start_detached with base_env",
        "a scheduler",
        "LocalExecutor.start",
        "a coordinator",
    ],
)
def test_copy_process_env_is_exactly_what_a_started_process_finds(
    tmp_path, monkeypatch, probe, starts, stale, route
):
    if route == "start_detached":
        folder, _proc = _start_probe(tmp_path, "one", runner_modules=("mod_a", "mod_b"))
    elif route == "start_detached with env":
        folder, _proc = _start_probe(
            tmp_path,
            "one",
            env={"DETAIL_LIBRARIES_FILE": "/this/run/libraries.yaml", "PROBE": "1"},
        )
    elif route == "start_detached with base_env":
        launch = {**os.environ, "PROBE": "the launch's", _VISIBLE: "GPU-of-the-launch"}
        folder, _proc = _start_probe(tmp_path, "one", base_env=launch)
    elif route == "a scheduler":
        folder, _proc = _start_probe(
            tmp_path, "one", experiment_dir=None, kind="scheduler"
        )
    elif route == "LocalExecutor.start":
        folder = _start_a_worker(tmp_path, monkeypatch)
    else:
        folder = _start_a_coordinator(tmp_path)

    (start,) = starts
    found = _told(folder, start.proc)["env"]
    # `start.expected_env` is `copy_process_env` called with the arguments this
    # `start_detached` call was given (the `starts` fixture).
    assert _without_what_a_child_adds(found) == _without_what_a_child_adds(
        start.expected_env
    )
    # And the comparison is of a whole environment, with the run's variables in it.
    assert found["DETAIL_CODE_COPY"] == str(start.kwargs["code"].root)
    assert len(found) > len(local.RUN_ENV_VARIABLES)


# --- a start whose in-use file cannot be written -------------------------------------- #
@pytest.fixture
def started(monkeypatch):
    """Every ``Popen`` the module registers during the test: what ``start_detached``
    started, whether or not it went on to hand it back."""
    found: list[subprocess.Popen] = []
    real = local._own_child

    def own_child(proc):
        found.append(proc)
        return real(proc)

    monkeypatch.setattr(local, "_own_child", own_child)
    yield found
    for proc in found:
        if proc.poll() is None:
            proc.kill()
            proc.wait(_TIMEOUT_S)


def _refuse_the_in_use_file(monkeypatch) -> None:
    def refuse(code, pid):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(local.code_copies, "record_in_use", refuse)


def test_a_start_that_cannot_record_its_process_leaves_none_running(
    tmp_path, probe, started, monkeypatch
):
    """The in-use file is written after the process has started. If that write fails,
    no handle has left the call, so nothing else could ever stop the process: the start
    stops it itself before it raises (the class of #260)."""
    _refuse_the_in_use_file(monkeypatch)
    with pytest.raises(OSError, match="No space left"):
        _start_probe(tmp_path, "one")
    (proc,) = started
    assert proc.poll() is not None, "the process outlived the start that failed"


def test_a_worker_whose_start_fails_is_not_left_running_or_kept(
    tmp_path, probe, started, monkeypatch
):
    _refuse_the_in_use_file(monkeypatch)
    with _worker_is_the_probe(monkeypatch):
        executor = local.LocalExecutor(tmp_path / "experiment")
        with pytest.raises(OSError, match="No space left"):
            code_stand_in.start_job(
                executor, code_stand_in.detection_job(), monkeypatch
            )
    (proc,) = started
    assert proc.poll() is not None
    assert executor._procs == {} and executor._runs == {}


def test_a_job_that_could_not_be_started_says_it_failed(
    tmp_path, probe, started, monkeypatch
):
    """A piece's job is written ``pending`` before its worker is started. Left
    ``pending`` with no pid, the envelope of a job that never started reads as not
    started yet, so nothing ever settled it. The envelope is what the reconcile of
    every kind of job goes by."""
    _refuse_the_in_use_file(monkeypatch)
    with _worker_is_the_probe(monkeypatch):
        executor = local.LocalExecutor(tmp_path / "experiment")
        with pytest.raises(OSError) as raised:
            code_stand_in.start_job(
                executor, code_stand_in.detection_job(), monkeypatch
            )
    envelope = rundir.read_envelope(tmp_path / "experiment" / "runs" / "det_01")
    assert envelope["status"] == "failed"
    assert envelope["error"] == f"worker failed to launch: {raised.value}"
    assert all(proc.poll() is not None for proc in started)


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a folder this user cannot write in",
)
def test_a_real_failure_to_write_the_in_use_file_stops_the_process(
    tmp_path, probe, started, monkeypatch
):
    """Nothing replaced: the copies folder's ``in_use/`` cannot be written in."""
    monkeypatch.setenv(code_copies.COPIES_DIR_ENV, str(tmp_path / "copies"))
    with code_copies.for_launch() as code:
        in_use = code.root.parent / "in_use"
        in_use.chmod(0o500)
        try:
            with pytest.raises(PermissionError):
                _start_probe(tmp_path, "one", code=code)
        finally:
            in_use.chmod(0o700)
    (proc,) = started
    assert proc.poll() is not None


def test_two_spellings_of_a_path_are_one_where_the_system_folds_case(monkeypatch):
    """The job queue names an experiment in lower case on Windows and its worker may
    have it as the disk spells it. Taken for two, a live worker read as gone."""
    line = "python.exe -P -m detail.executor.worker C:\\Data\\Study\\runs\\run_001"
    monkeypatch.setattr(local, "_fold_path", ntpath.normcase)
    assert local.on_command_line("c:\\data\\study\\runs\\run_001", line)
    assert not local.on_command_line("c:\\data\\study\\runs\\run_002", line)
    # The same rule for a command line in pieces, where a whole argument must match.
    assert local.is_argument("c:\\data\\study\\runs\\run_001", line.split())
    assert not local.is_argument("c:\\data\\study\\runs", line.split())
    monkeypatch.setattr(local, "_fold_path", posixpath.normcase)
    assert not local.on_command_line("/data/study", "worker /Data/Study")
    assert not local.is_argument("/data/study", ["worker", "/Data/Study"])
    assert local.is_argument("/Data/Study", ["worker", "/Data/Study"])
