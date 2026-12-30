"""Out of GPU memory in an interactive tool: told by the library's own error type, and
the GPU by where the tool put its model (``core/gpus.py::GpuMemoryGuard``;
``DESIGN_PLAN.md`` §6 *Interactive tools, and running out of GPU memory*).

**The class: a failure recognised by the words of its message.** A program that wants
to say "this failed for lack of GPU memory" has two things to hand: the error's type and
the error's text. The text is the easy one, and it is wrong twice. A message is not a
contract: the library rewords it, another library words its own, and a message that only
quotes the words is taken for the failure. And the text of PyTorch's error names the GPU
by this process's own CUDA device number, which is not the number ``nvidia-smi`` shows
on a computer whose two numberings differ, so a surface that read the GPU from the text
named the wrong card and asked which run of the queue was on the wrong card.

**How it hides.** On a computer with one GPU, or with GPUs of one model and nothing
hidden, the two numberings agree and the words are today's words. CI has no GPU at all.

**The rule.** The failure is caught as the class the library raises, where the tool's
model runs, and leaves there as one ``GpuMemoryError`` that carries the GPU's number, as
``nvidia-smi`` shows it. Every surface catches that one type. No code tells an
out-of-memory failure by searching text (:func:`_told_by_words`), with the sites that
still do listed in :data:`STILL_TOLD_BY_WORDS`.

Each tool's own call is held in the test file of its command
(``tests/pipeline/test_prompt_test.py``, ``tests/tools/test_quick_segment.py``,
``tests/pipeline/test_keypoint_preview.py``); the app's windows in
``tests/gui/test_gpu_memory.py``.
"""

from __future__ import annotations

import ast
import pathlib
import re
import sys
import types

import pytest

import detail
from detail.core import gpus
from detail.core.errors import GpuMemoryError
from tests import gpu_memory
from tests import gpu_readings

PACKAGE = pathlib.Path(detail.__file__).parent


def _raise_in_guard(device: str | None, error: BaseException) -> None:
    with gpus.GpuMemoryGuard(device):
        raise error


# --------------------------------------------------------------------------- #
# the library's error becomes the one Detail error, with the GPU's number
# --------------------------------------------------------------------------- #
def test_the_librarys_error_leaves_as_one_error_with_the_number_nvidia_smi_shows(
    monkeypatch, tmp_path
):
    """The tool's model is on this process's device 0, which is GPU 1. The library's
    text says "GPU 0": the number is not taken from it, and not from the device."""
    gpu_memory.two_numberings(monkeypatch, tmp_path)
    library_error = gpu_memory.out_of_memory()
    assert f"GPU {gpu_memory.PYTORCHS_NUMBER} " in str(library_error)
    with pytest.raises(GpuMemoryError) as raised:
        _raise_in_guard(str(gpu_memory.PYTORCHS_NUMBER), library_error)
    assert raised.value.gpu_index == gpu_memory.TOOL_GPU
    assert raised.value.__cause__ is library_error
    # Its text is the library's, unchanged: what a place that only shows a failure's
    # text showed before.
    assert str(raised.value) == str(library_error)
    assert isinstance(raised.value, RuntimeError)  # as the library's error is


@pytest.mark.parametrize("device, gpu", [("0", 1), ("1", 2), ("2", 0), ("1,0", 2)])
def test_the_gpu_is_the_first_device_the_model_was_loaded_on(
    monkeypatch, tmp_path, device, gpu
):
    """A model in one process uses the first device of the string
    (``utils.torch_device``)."""
    gpu_memory.two_numberings(monkeypatch, tmp_path)
    with pytest.raises(GpuMemoryError) as raised:
        _raise_in_guard(device, gpu_memory.out_of_memory())
    assert raised.value.gpu_index == gpu


def test_where_the_gpus_cannot_be_read_the_number_is_the_devices_own(monkeypatch):
    """No NVIDIA driver library to ask (the suite's default reading): PyTorch's numbers
    are the only ones there are, as for a run's record (``gpus.recorded_number``)."""
    gpu_readings.pytorch_must_not_be_asked(monkeypatch)
    with pytest.raises(GpuMemoryError) as raised:
        _raise_in_guard("3", gpu_memory.out_of_memory())
    assert raised.value.gpu_index == 3


@pytest.mark.parametrize("device", ["mps", "cpu", "", None])
def test_a_device_that_is_no_numbered_gpu_leaves_the_error_as_it_was(
    monkeypatch, tmp_path, device
):
    """An Apple GPU has no number and no queue slot of its own, and a tool that has not
    resolved a device yet has put nothing on a GPU: the failure is shown as before."""
    gpu_memory.two_numberings(monkeypatch, tmp_path)
    library_error = gpu_memory.out_of_memory()
    with pytest.raises(type(library_error)) as raised:
        _raise_in_guard(device, library_error)
    assert raised.value is library_error


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB."),
        RuntimeError("GPU 0 ran out of memory"),
        MemoryError("out of memory"),
        ValueError("the model stopped"),
        KeyboardInterrupt(),
    ],
    ids=lambda error: f"{type(error).__name__}:{error}",
)
def test_an_error_that_only_says_the_words_is_not_taken_for_one(
    monkeypatch, tmp_path, error
):
    """The words are not the test. An error of another type that says "out of memory"
    leaves the block as it was raised."""
    gpu_memory.two_numberings(monkeypatch, tmp_path)
    gpu_memory.out_of_memory()  # PyTorch is imported: its class is there to be told
    with pytest.raises(type(error)) as raised:
        _raise_in_guard("0", error)
    assert raised.value is error


def test_the_block_can_be_entered_again_and_passes_what_did_not_fail(
    monkeypatch, tmp_path
):
    """The keypoint test enters it around each call of its model, and sets the device
    once it has resolved one."""
    gpu_memory.two_numberings(monkeypatch, tmp_path)
    guard = gpus.GpuMemoryGuard()
    with guard:
        pass
    library_error = gpu_memory.out_of_memory()
    with pytest.raises(type(library_error)):  # no device yet: nothing is on a GPU
        with guard:
            raise library_error
    guard.device = "2"
    with guard as entered:
        assert entered is guard
    with pytest.raises(GpuMemoryError) as raised:
        with guard:
            raise gpu_memory.out_of_memory()
    assert raised.value.gpu_index == 0


# --------------------------------------------------------------------------- #
# the class the library raises, under each of its names
# --------------------------------------------------------------------------- #
def test_the_installed_pytorchs_error_is_found_under_either_of_its_names():
    """``torch.OutOfMemoryError`` since PyTorch 2.5, ``torch.cuda.OutOfMemoryError``
    before it and still: whichever the installed PyTorch has is the class caught."""
    import torch

    kinds = gpus._out_of_memory_types()
    assert kinds, "the installed PyTorch has no out-of-memory class under either name"
    assert torch.cuda.OutOfMemoryError in kinds
    assert all(issubclass(kind, RuntimeError) for kind in kinds)
    newer = getattr(torch, "OutOfMemoryError", None)
    if newer is not None:
        assert newer in kinds


@pytest.mark.parametrize("names", ["cuda only", "both", "top only"])
def test_a_pytorch_with_only_one_of_the_names_is_covered(monkeypatch, names):
    """An older PyTorch has the class under ``torch.cuda`` alone. The lookup is given
    the installed PyTorch's real class under each spelling of where it lives."""
    import torch

    real = torch.cuda.OutOfMemoryError
    cuda = types.SimpleNamespace()
    stand_in = types.SimpleNamespace(cuda=cuda)
    if names in ("cuda only", "both"):
        cuda.OutOfMemoryError = real
    if names in ("top only", "both"):
        stand_in.OutOfMemoryError = real
    monkeypatch.setitem(sys.modules, "torch", stand_in)
    assert gpus._out_of_memory_types() == (real,)
    with pytest.raises(GpuMemoryError):
        _raise_in_guard("0", real("CUDA out of memory."))


def test_a_process_that_never_imported_pytorch_imports_none_to_tell(monkeypatch):
    """No model of PyTorch ran in such a process, so no error of its class was raised.
    The lookup must not be what imports it (CLAUDE.md, *Lazy backend imports*)."""
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert gpus._out_of_memory_types() == ()
    error = RuntimeError("CUDA out of memory.")
    with pytest.raises(RuntimeError) as raised:
        _raise_in_guard("0", error)
    assert raised.value is error
    assert "torch" not in sys.modules


# --------------------------------------------------------------------------- #
# nothing tells the failure by its words
# --------------------------------------------------------------------------- #
#: ``file`` → why it still tells an out-of-memory failure by the words of a message.
#: This list only shrinks: a site moved to the library's type takes its line out.
STILL_TOLD_BY_WORDS: dict[str, str] = {
    "pipeline/_detection_worker.py": (
        "a queued detection run's worker rewords a forward pass that ran out of memory "
        "(`detection ran out of GPU memory at batch_size=N`, DESIGN_PLAN.md §7). It is "
        "a run's record, not an interactive tool's message, and was not changed with "
        "them"
    ),
}

#: The words, however they are joined, and ``oom`` as a word of its own (not ``zoom``).
_WORDS = re.compile(r"out[ _-]?of[ _-]?memory|\boom\b")


def _told_by_words(source: str) -> int:
    """How many times ``source`` looks for the words of an out-of-memory message in
    some text: ``"out of memory" in str(exc)``, in either case, and the same words
    handed to a search (``re.search("out of memory", text)``, ``text.find(...)``,
    ``text.count(...)``, ``text.startswith(...)``)."""

    def says(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _WORDS.search(node.value.lower()) is not None
        )

    found = 0
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Compare):
            if says(node.left) and any(
                isinstance(op, (ast.In, ast.NotIn)) for op in node.ops
            ):
                found += 1
        elif isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name in _SEARCHES and any(says(arg) for arg in node.args):
                found += 1
    return found


_SEARCHES = frozenset(
    {"search", "match", "fullmatch", "findall", "find", "index", "count"}
    | {"startswith", "endswith"}
)


def test_no_code_tells_an_out_of_memory_failure_by_its_words():
    offenders = {
        path.relative_to(PACKAGE).as_posix()
        for path in sorted(PACKAGE.rglob("*.py"))
        if _told_by_words(path.read_text(encoding="utf-8-sig"))
    }
    assert offenders - set(STILL_TOLD_BY_WORDS) == set(), (
        "tell an out-of-memory failure by the library's error type "
        "(core/gpus.py::GpuMemoryGuard), never by words in a message: "
        f"{sorted(offenders - set(STILL_TOLD_BY_WORDS))}"
    )
    stale = set(STILL_TOLD_BY_WORDS) - offenders
    assert stale == set(), f"no longer told by words, take the line out: {stale}"


@pytest.mark.parametrize(
    "source",
    [
        'if "out of memory" in str(exc).lower():\n    pass',
        'if "CUDA out of memory" in message:\n    pass',
        'if "OutOfMemory" not in type(exc).__name__:\n    pass',
        'found = re.search("out of memory", text)',
        'at = str(exc).find("out of memory")',
        'is_oom = text.lower().startswith("oom")',
    ],
)
def test_the_scan_would_catch_each_way_of_looking_for_the_words(source):
    assert _told_by_words(source) == 1


@pytest.mark.parametrize(
    "source",
    [
        'raise RuntimeError("detection ran out of GPU memory")',
        'text = f"GPU {n} ran out of memory."',
        "except torch.cuda.OutOfMemoryError:\n    pass",
        'kind = getattr(torch, "OutOfMemoryError", None)',
        '"""Docstring: tells "out of memory" in str(exc) by its type."""',
        'if "cuda" in backends:\n    pass',
        'at = name.find("zoom")',
    ],
)
def test_the_scan_leaves_alone_code_that_says_the_words_without_searching(source):
    if source.startswith("except"):
        source = "try:\n    pass\n" + source
    assert _told_by_words(source) == 0
