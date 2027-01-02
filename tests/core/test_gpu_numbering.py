"""One GPU numbering: every GPU list comes from the reading, and one module hands GPUs out.

**The class: a second source for a GPU number.** A GPU number a person sees, types or finds
in a record is the one ``nvidia-smi`` shows, which is ``GpuState.index`` of
``gpu_state.read_gpus()``. PyTorch numbers the same GPUs its own way (the fastest first) and
counts only the ones ``CUDA_VISIBLE_DEVICES`` lets a process see. Before #283 the check of a
listed GPU counted ``torch.cuda.device_count()``, ``detail doctor`` and the GPU / CUDA page
listed ``cuda_device_names()``, and two pool initializers wrote ``CUDA_VISIBLE_DEVICES``
themselves. Each was right on a computer whose two numberings agree, which is most of them,
so nothing failed: on a computer with GPUs of different models, ``--device 1`` could run on
the card ``nvidia-smi`` calls 0.

**How it hides.** Nothing is wrong at the line that asks PyTorch for a count or writes the
variable. It is wrong only beside the other numbering, on another kind of computer, and CI
has no GPU at all. So this is a source scan.

**The rule.**

- Nothing in ``detail/`` calls ``torch.cuda.device_count`` or names ``cuda_device_names``,
  except the sites in :data:`MAY_COUNT_PYTORCHS_DEVICES`. So every GPU list a user sees goes
  through the reading, and there is one conversion from ``nvidia-smi``'s numbers to a
  process's device numbers (``utils.cuda_ordinals``).
- Nothing in ``detail/`` outside ``core/gpus.py`` assigns ``CUDA_VISIBLE_DEVICES`` or puts it
  in an environment mapping. That module builds the variable for a process that is given
  GPUs and pins a pool child with it; a second writer would hand out a GPU the first knows
  nothing about. Reading the variable, or naming it in a list of variables, is not writing
  it.

Both scans read the parse tree, as ``tests/storage/test_path_serialization.py`` does: a text
search cannot tell a call from the docstring that explains why nobody makes it.
"""

from __future__ import annotations

import ast
import functools
import pathlib

import detail

PACKAGE = pathlib.Path(detail.__file__).parent

#: ``(file, function)`` → why it may ask PyTorch how many devices it has.
MAY_COUNT_PYTORCHS_DEVICES = {
    (
        "core/utils.py",
        "_visible_cuda_uuids",
    ): "walks this process's own devices to match "
    "their UUIDs to the reading's: the one conversion (cuda_ordinals)",
    (
        "core/resource_peaks.py",
        "_cuda_peaks",
    ): "a worker sums the peak memory of its own "
    "devices; no number from it is shown, stored or compared",
}

#: The file that may write the variable, and the variable.
_GIVES_OUT_GPUS = "core/gpus.py"
_VISIBLE = "CUDA_VISIBLE_DEVICES"

#: Calls that set one variable in an environment: ``env.setdefault(name, value)``,
#: ``os.putenv(name, value)``, ``monkeypatch.setenv(name, value)``.
_SETTERS = ("setdefault", "putenv", "setenv")


def _sources(root: pathlib.Path) -> tuple[tuple[str, ast.Module], ...]:
    """Every module under ``root`` as ``(file, parse tree)``. The package is parsed once
    for all the scans of it; a planted folder is read every time, because a negative case
    may write it again."""
    return _package_sources() if root == PACKAGE else _parse(root)


@functools.lru_cache(maxsize=None)
def _package_sources() -> tuple[tuple[str, ast.Module], ...]:
    return _parse(PACKAGE)


def _parse(root: pathlib.Path) -> tuple[tuple[str, ast.Module], ...]:
    return tuple(
        (py.relative_to(root).as_posix(), ast.parse(py.read_text(encoding="utf-8-sig")))
        for py in sorted(root.rglob("*.py"))
    )


def _functions(tree: ast.AST) -> dict[int, str]:
    """``id(node)`` → the name of the innermost function that holds it; module-level code
    is held by ``"<module>"``."""
    owner: dict[int, str] = {}

    def walk(node: ast.AST, name: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = name
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = child.name
            owner[id(child)] = inner
            walk(child, inner)

    walk(tree, "<module>")
    return owner


# --- scan 1: PyTorch's device count, and the old list of names ------------------------ #


def _pytorch_device_lists(root: pathlib.Path) -> list[tuple[str, str, int, str]]:
    """Every place under ``root`` that counts PyTorch's devices or names
    ``cuda_device_names``, as ``(file, function, line, what)``.

    ``device_count`` is matched as an attribute (``torch.cuda.device_count``,
    ``cuda.device_count``) and as an imported name, called or not: taking the function to
    call it later is the same count. ``cuda_device_names`` is matched in those forms, as a
    bare name and as a definition, because it is gone and must stay gone.
    """
    found = []
    for rel, tree in _sources(root):
        owner = None  # worked out only for a file that has something to report
        for node in ast.walk(tree):
            names, watched = [], ("device_count", "cuda_device_names")
            if isinstance(node, ast.Attribute):
                names = [node.attr]
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name.split(".")[-1] for alias in node.names]
            elif isinstance(node, ast.Name):
                names, watched = [node.id], ("cuda_device_names",)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names, watched = [node.name], ("cuda_device_names",)
            for name in names:
                if name in watched:
                    owner = _functions(tree) if owner is None else owner
                    function = owner.get(id(node), "<module>")
                    found.append((rel, function, node.lineno, name))
    return found


@functools.lru_cache(maxsize=None)
def _package_device_lists() -> tuple[tuple[str, str, int, str], ...]:
    """The scan of the package, made once for the two tests that read it."""
    return tuple(_pytorch_device_lists(PACKAGE))


def _offending_device_lists(root: pathlib.Path) -> list[str]:
    return [
        f"{rel}:{line} ({what} in {function})"
        for rel, function, line, what in (
            _package_device_lists() if root == PACKAGE else _pytorch_device_lists(root)
        )
        if what == "cuda_device_names"
        or (rel, function) not in MAY_COUNT_PYTORCHS_DEVICES
    ]


def test_every_gpu_list_goes_through_the_reading():
    offenders = _offending_device_lists(PACKAGE)
    assert not offenders, (
        "PyTorch's device count is not the computer's GPUs: it follows "
        "CUDA_VISIBLE_DEVICES and numbers the GPUs its own way. List or check GPUs with "
        "detail.core.gpu_state.read_gpus(), and turn nvidia-smi's numbers into a "
        "process's device numbers with detail.core.utils.cuda_ordinals:\n"
        + "\n".join(offenders)
    )


def test_every_site_that_may_count_pytorchs_devices_still_does():
    """An entry is a claim. One for a site that no longer counts excuses nothing."""
    counted = {
        (rel, function)
        for rel, function, _line, what in _package_device_lists()
        if what == "device_count"
    }
    stale = sorted(set(MAY_COUNT_PYTORCHS_DEVICES) - counted)
    assert not stale, f"no longer counts PyTorch's devices; delete the entry: {stale}"


def test_the_device_list_scan_would_catch_every_spelling(tmp_path):
    spellings = {
        "the_old_check": "def check(indices):\n    import torch\n"
        "    return torch.cuda.device_count()\n",
        "through_an_alias": "def check():\n    from torch import cuda\n"
        "    return range(cuda.device_count())\n",
        "imported_by_name": "def check():\n"
        "    from torch.cuda import device_count\n    return device_count()\n",
        "imported_under_another_name": "def check():\n"
        "    from torch.cuda import device_count as how_many\n"
        "    return how_many()\n",
        "taken_not_called": "def check(torch):\n"
        "    count = torch.cuda.device_count\n    return count\n",
        "wrapped_over_two_lines": "def check(torch):\n"
        "    return torch.cuda.device_count(\n    )\n",
        "the_old_names_called": "def row(utils):\n"
        "    return utils.cuda_device_names()[1:]\n",
        "the_old_names_imported": "def row():\n"
        "    from detail.core.utils import cuda_device_names\n"
        "    return cuda_device_names()\n",
        "the_old_names_defined_again": "def cuda_device_names():\n    return []\n",
    }
    for name, source in spellings.items():
        directory = tmp_path / name
        directory.mkdir()
        (directory / "offender.py").write_text(source, encoding="utf-8")
        assert _offending_device_lists(directory), f"the scan misses {name!r}"


def test_the_device_list_scan_would_catch_a_count_beside_an_allowed_one(tmp_path):
    """The allowance is for one function of a file, not for the file: a second count in
    ``core/utils.py`` is caught, and so is ``cuda_device_names`` inside an allowed function.
    """
    core = tmp_path / "core"
    core.mkdir()
    (core / "utils.py").write_text(
        "def _visible_cuda_uuids(torch):\n"
        "    return [str(i) for i in range(torch.cuda.device_count())]\n\n\n"
        "def check_cuda_indices(indices, torch):\n"
        "    return [i for i in indices if i >= torch.cuda.device_count()]\n",
        encoding="utf-8",
    )
    assert _offending_device_lists(tmp_path) == [
        "core/utils.py:6 (device_count in check_cuda_indices)"
    ]
    (core / "utils.py").write_text(
        "def _visible_cuda_uuids(utils):\n    return utils.cuda_device_names()\n",
        encoding="utf-8",
    )
    assert _offending_device_lists(tmp_path) == [
        "core/utils.py:2 (cuda_device_names in _visible_cuda_uuids)"
    ]


def test_the_device_list_scan_passes_what_is_correct(tmp_path):
    """The reading's list, the allowed walk, and text that only talks about the count."""
    core = tmp_path / "core"
    core.mkdir()
    (core / "utils.py").write_text(
        '"""Never torch.cuda.device_count(): see cuda_ordinals."""\n\n\n'
        "def _visible_cuda_uuids(torch):\n"
        "    return [\n"
        "        str(torch.cuda.get_device_properties(i).uuid)\n"
        "        for i in range(torch.cuda.device_count())\n"
        "    ]\n",
        encoding="utf-8",
    )
    (tmp_path / "doctor.py").write_text(
        "def row(gpu_state):\n"
        '    """Not cuda_device_names: the reading."""\n'
        "    reading = gpu_state.read_gpus()\n"
        "    device_count = len(reading.gpus)  # a count of the reading's GPUs\n"
        "    count = device_count\n"
        '    return [f"GPU {gpu.index}: {gpu.name}" for gpu in reading.gpus], count\n',
        encoding="utf-8",
    )
    assert not _offending_device_lists(tmp_path)


# --- scan 2: who writes CUDA_VISIBLE_DEVICES ------------------------------------------ #


def _names_of_the_variable(tree: ast.AST) -> set[str]:
    """Module-level names a file binds to the variable's name (``_VISIBLE_ENV =
    "CUDA_VISIBLE_DEVICES"``), so a write spelled through a constant is seen too."""
    names = set()
    for node in getattr(tree, "body", []):
        value = getattr(node, "value", None)
        if not (isinstance(value, ast.Constant) and value.value == _VISIBLE):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def _is_the_variable(node: ast.AST | None, constants: set[str]) -> bool:
    """Whether ``node`` spells the variable's name: the text itself, a constant bound to
    it in this file or in ``core/gpus.py`` (bare, or as ``gpus.NAME``)."""
    if isinstance(node, ast.Constant):
        return node.value == _VISIBLE
    if isinstance(node, ast.Name):
        return node.id in constants
    if isinstance(node, ast.Attribute):
        return node.attr in constants
    return False


def _docstrings(tree: ast.AST) -> set[int]:
    """``id`` of every docstring's text node in ``tree``: prose about the variable, which
    a module, a class or a function opens with."""
    found = set()
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        first = node.body[0] if node.body else None
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            found.add(id(first.value))
    return found


def _writes_of_the_variable(tree: ast.AST, constants: set[str]) -> list[int]:
    """The line of every place ``tree`` assigns the variable or puts it in a mapping.

    The spellings: a subscript that is assigned (``os.environ[NAME] = …``, ``env[NAME] +=
    …``); a key of a dict literal; a keyword argument (``dict(NAME=…)``,
    ``env.update(NAME=…)``); a call that sets one variable (``setdefault``, ``putenv``,
    ``setenv``) with it as the first argument; a ``(NAME, value)`` pair whose value is
    not itself fixed text, which is how a mapping is built from a list (a pair of two
    names is a list of variables, not a write); and text that holds ``NAME=``, the
    shell's spelling, outside a docstring.
    """
    docstrings = None  # worked out only for a file that spells ``NAME=`` somewhere
    lines = []
    for node in ast.walk(tree):
        hit = False
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            hit = _is_the_variable(node.slice, constants)
        elif isinstance(node, ast.Dict):
            hit = any(_is_the_variable(key, constants) for key in node.keys)
        elif isinstance(node, ast.keyword):
            hit = node.arg == _VISIBLE
        elif isinstance(node, ast.Call):
            called = node.func
            name = called.attr if isinstance(called, ast.Attribute) else None
            if isinstance(called, ast.Name):
                name = called.id
            hit = (
                name in _SETTERS
                and bool(node.args)
                and _is_the_variable(node.args[0], constants)
            )
        elif isinstance(node, ast.Tuple) and len(node.elts) == 2:
            hit = (
                isinstance(node.ctx, ast.Load)
                and _is_the_variable(node.elts[0], constants)
                and not isinstance(node.elts[1], ast.Constant)
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if f"{_VISIBLE}=" in node.value:
                docstrings = _docstrings(tree) if docstrings is None else docstrings
                hit = id(node) not in docstrings
        if hit:
            lines.append(node.lineno)
    return lines


def _offending_writes(root: pathlib.Path) -> list[str]:
    """Every write of the variable under ``root`` outside ``core/gpus.py``."""
    sources = dict(_sources(root))
    shared = set()
    if _GIVES_OUT_GPUS in sources:
        shared = _names_of_the_variable(sources[_GIVES_OUT_GPUS])
    found = []
    for rel, tree in sources.items():
        if rel == _GIVES_OUT_GPUS:
            continue
        constants = shared | _names_of_the_variable(tree)
        found += [f"{rel}:{line}" for line in _writes_of_the_variable(tree, constants)]
    return found


def test_only_core_gpus_writes_cuda_visible_devices():
    offenders = _offending_writes(PACKAGE)
    assert not offenders, (
        "CUDA_VISIBLE_DEVICES is written in one place, detail/core/gpus.py: grant_env "
        "builds it for a process that is given GPUs and pin_child pins a pool child with "
        "it. Call one of them:\n" + "\n".join(offenders)
    )


def test_core_gpus_is_where_the_variable_is_written():
    """The other half: the scan sees the writes it exempts. If ``core/gpus.py`` stopped
    writing the variable, or wrote it in a spelling the scan cannot see, the scan above
    would be passing a package it does not understand."""
    tree = ast.parse((PACKAGE / _GIVES_OUT_GPUS).read_text(encoding="utf-8-sig"))
    constants = _names_of_the_variable(tree)
    assert constants, "core/gpus.py no longer names CUDA_VISIBLE_DEVICES"
    assert len(_writes_of_the_variable(tree, constants)) >= 3  # grant_env, pin_child x2


def test_the_write_scan_would_catch_every_spelling(tmp_path):
    spellings = {
        "the_old_pool_initializer": "import os\n\n\ndef pool_initializer(gpu_idx):\n"
        '    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)\n',
        "a_child_environment": "def start(env, uuid):\n"
        '    child = {**env, "CUDA_VISIBLE_DEVICES": uuid}\n    return child\n',
        "a_copy_then_assigned": "import os\n\n\ndef start(uuid):\n"
        "    env = dict(os.environ)\n"
        '    env["CUDA_VISIBLE_DEVICES"] = uuid\n    return env\n',
        "a_keyword": "def start(env, uuid):\n"
        "    return dict(env, CUDA_VISIBLE_DEVICES=uuid)\n",
        "an_update": "def start(env, uuid):\n"
        "    env.update(CUDA_VISIBLE_DEVICES=uuid)\n",
        "setdefault": "import os\n\n\ndef start():\n"
        '    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")\n',
        "putenv": "import os\n\n\ndef start(uuid):\n"
        '    os.putenv("CUDA_VISIBLE_DEVICES", uuid)\n',
        "through_a_constant_of_its_own": '_VISIBLE = "CUDA_VISIBLE_DEVICES"\n\n\n'
        "def start(env, uuid):\n    env[_VISIBLE] = uuid\n",
        "from_a_list_of_pairs": "def start(env, uuid):\n"
        '    return dict([*env.items(), ("CUDA_VISIBLE_DEVICES", uuid)])\n',
        "the_shells_spelling": "def command(uuid):\n"
        '    return f"CUDA_VISIBLE_DEVICES={uuid} detail run"\n',
        "wrapped_over_two_lines": "import os\n\n\ndef start(uuid):\n"
        "    os.environ[\n"
        '        "CUDA_VISIBLE_DEVICES"\n'
        "    ] = uuid\n",
    }
    for name, source in spellings.items():
        directory = tmp_path / name
        directory.mkdir()
        (directory / "offender.py").write_text(source, encoding="utf-8")
        assert _offending_writes(directory), f"the scan misses {name!r}"


def test_the_write_scan_would_catch_a_write_through_core_gpus_own_constant(tmp_path):
    """``core/gpus.py`` keeps the variable's name in a constant. Another module that
    borrows the constant to write the variable is the same second writer."""
    core = tmp_path / "core"
    core.mkdir()
    (core / "gpus.py").write_text(
        'VISIBLE_ENV = "CUDA_VISIBLE_DEVICES"\n\n\n'
        "def pin_child(env, device):\n    env[VISIBLE_ENV] = str(device)\n",
        encoding="utf-8",
    )
    (tmp_path / "worker.py").write_text(
        "from core import gpus\n\n\n"
        "def pool_initializer(env, gpu_idx):\n"
        "    env[gpus.VISIBLE_ENV] = str(gpu_idx)\n",
        encoding="utf-8",
    )
    assert _offending_writes(tmp_path) == ["worker.py:5"]


def test_the_write_scan_passes_what_is_correct(tmp_path):
    """Reading the variable, listing its name, talking about it, and ``core/gpus.py``
    itself: none is a second writer."""
    core = tmp_path / "core"
    core.mkdir()
    (core / "gpus.py").write_text(
        'import os\n\n_VISIBLE_ENV = "CUDA_VISIBLE_DEVICES"\n\n\n'
        "def pin_child(device):\n    os.environ[_VISIBLE_ENV] = str(device)\n\n\n"
        "def grant_env(uuids):\n"
        '    return {_VISIBLE_ENV: ",".join(uuids)}\n',
        encoding="utf-8",
    )
    (tmp_path / "fine.py").write_text(
        '"""A worker is pinned with CUDA_VISIBLE_DEVICES=GPU-… before torch is imported."""\n'
        "import os\n\n"
        'RUN_ENV_VARIABLES = ("CUDA_VISIBLE_DEVICES", "DETAIL_GPUS")\n\n\n'
        "def seen():\n"
        '    """What CUDA_VISIBLE_DEVICES=… lets this process see."""\n'
        '    return os.environ.get("CUDA_VISIBLE_DEVICES")\n\n\n'
        "def without(env):\n"
        '    return {k: v for k, v in env.items() if k != "CUDA_VISIBLE_DEVICES"}\n\n\n'
        "def removed(env):\n"
        '    env.pop("CUDA_VISIBLE_DEVICES", None)\n'
        '    return "check CUDA_VISIBLE_DEVICES, or see `detail doctor`"\n\n\n'
        "def pinned(gpus, device):\n    gpus.pin_child(device)\n",
        encoding="utf-8",
    )
    assert not _offending_writes(tmp_path)
